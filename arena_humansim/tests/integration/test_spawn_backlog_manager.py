"""A busy entrance in the running engine: arrivals that find no room wait outside, spawn clear of every body and wall
once there is room, the demand stays the drawn one, the backlog is published, and all of it is bit-identical for any
number of numba threads."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

import numba
import numpy as np
import pytest
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.core.pool import KIND_ROBOT
from arena_humansim.core.spawn_scheduler import SPAWN_GAP, SpawnScheduler
from arena_humansim.utils.rng import RNG
from arena_humansim.utils.scenario import ScenarioConfig
from arena_humansim.utils.types import (
    AgentTemplate,
    Pose2D,
    RateKeyframe,
    Shape,
    ShapeType,
    SinkAffinity,
    SinkConfig,
    SourceConfig,
    SourceType,
    SpawnRequest,
)
from arena_humansim_msgs.srv import AddWalls

from tests._lane_messages import walls_request

#: a 3 m corridor, closed behind the entrance: a 6 ped/s arrival rate is more than the entrance area takes
WALLS = [("north", (-1.0, 1.5), (14.0, 1.5)), ("south", (-1.0, -1.5), (14.0, -1.5)), ("back", (-1.0, -1.5), (-1.0, 1.5))]
ENTRANCE = [(-0.9, -1.4), (1.1, -1.4), (1.1, 1.4), (-0.9, 1.4)]
RATE = 6.0
TICKS = 300


def _source() -> SourceConfig:
    return SourceConfig(
        name="gate",
        pose=Pose2D(),
        shape=Shape(type=ShapeType.POLYGON, vertices=[Pose2D(x=x, y=y) for x, y in ENTRANCE]),
        type=SourceType.POISSON,
        rate_profile=[RateKeyframe(t=0.0, rate=RATE)],
        agent=AgentTemplate(desired_velocity_min=1.1, desired_velocity_max=1.4, sink_affinity=[SinkAffinity(sink_name="exit", weight=1.0)]),
    )


def _sink() -> SinkConfig:
    return SinkConfig(name="exit", pose=Pose2D(x=12.0, y=0.0), shape=Shape(type=ShapeType.CIRCLE, radius=1.4), absorption_radius=1.4)


def _manager(manager_factory: Callable[..., AgentManager], scenario: ScenarioConfig, name: str) -> AgentManager:
    mgr = manager_factory(scenario, node_name=name)
    mgr._add_walls_callback(walls_request(WALLS), AddWalls.Response())
    mgr._despawn_monitor.add_sink(_sink())
    mgr._spawn_scheduler.set_sinks(mgr._despawn_monitor.sinks)
    mgr._spawn_scheduler.add_source(_source())
    return mgr


class _Watch:
    """Bodies in the pool when each release is decided, the releases, the arrivals and the published backlog."""

    def __init__(self, mgr: AgentManager) -> None:
        self.mgr = mgr
        self.releases: list[tuple[int, SpawnRequest, np.ndarray, np.ndarray]] = []
        self.arrivals: list[tuple[int, int]] = []
        self.published: list[dict] = []
        sched = mgr._spawn_scheduler
        arrive, release = sched.arrive, sched.release

        def arrive_hook(tick: int, dt: float) -> list[SpawnRequest]:
            out = arrive(tick, dt)
            self.arrivals.extend((tick, req.agent_id) for req in out)
            return out

        def release_hook(tick: int, dt: float, space: object = None) -> list[SpawnRequest]:
            n = mgr._pool.n
            xy, r = mgr._pool.pos[:n].copy(), mgr._pool.agent_radius[:n].copy()
            out = release(tick, dt, space)  # pyright: ignore[reportArgumentType]
            self.releases.extend((tick, req, xy, r) for req in out)
            return out

        sched.arrive, sched.release = arrive_hook, release_hook  # type: ignore[method-assign]
        publish = mgr._spawn_backlog_pub.publish
        mgr._spawn_backlog_pub.publish = lambda msg: (self.published.append(json.loads(msg.data)), publish(msg))  # type: ignore[method-assign]

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.mgr.tick()


def test_a_busy_entrance_spawns_clear_of_bodies_and_walls_and_the_rest_wait(manager_factory: Callable[..., AgentManager], minimal_scenario: ScenarioConfig) -> None:
    mgr = _manager(manager_factory, minimal_scenario, "spawn_backlog_busy")
    watch = _Watch(mgr)
    watch.run(TICKS)

    assert len(watch.releases) > 20
    walls = mgr._spawn_space()._walls
    assert walls is not None
    same_tick: list[tuple[float, float, float]] = []
    last_tick = -1
    for tick, req, xy, r in watch.releases:
        if tick != last_tick:
            same_tick, last_tick = [], tick
        x, y, radius = req.pose.x, req.pose.y, req.agent_radius
        assert radius == pytest.approx(float(mgr._agents[req.agent_id].params.agent_radius) if req.agent_id in mgr._agents else radius)
        if len(r):
            gaps = np.hypot(xy[:, 0] - x, xy[:, 1] - y) - r - radius
            assert gaps.min() >= SPAWN_GAP - 1e-9, f"agent {req.agent_id} spawned {gaps.min():.3f} m from a body"
        for ox, oy, orad in same_tick:
            assert np.hypot(ox - x, oy - y) - orad - radius >= SPAWN_GAP - 1e-9
        assert walls.point_clearance(np.array([[x, y]]), 1.0)[0] >= radius + SPAWN_GAP - 1e-9
        same_tick.append((x, y, radius))

    sched = mgr._spawn_scheduler
    stats = sched._stats["gate"]
    assert stats.delayed > 0 and stats.wait_ticks_max > 0, "6 ped/s is more than the entrance takes: arrivals must have waited"
    assert stats.arrived == stats.released + sched.waiting
    assert len(mgr._staged) == sched.waiting
    seqs = [req.lifetime.source_seq for _, req, _, _ in watch.releases]
    assert seqs == sorted(seqs), "first come, first spawned"

    # the demand is the drawn one: a scheduler without any room check draws the same arrivals at the same ticks
    plain = SpawnScheduler(RNG(mgr._rng.seed))
    plain.add_source(_source())
    expected = [(tick, req.agent_id) for tick in range(TICKS) for req in plain.arrive(tick, mgr._dt)]
    assert watch.arrivals == expected

    # the published backlog tells waiting walkers from present ones
    last = watch.published[-1]
    gate = last["sources"]["gate"]
    assert last["waiting"] == gate["waiting"] == sched.waiting
    assert gate["arrived"] == stats.arrived and gate["released"] == stats.released
    assert max(state["sources"]["gate"]["waiting"] for state in watch.published) > 0
    humans = int((mgr._pool.kind[: mgr._pool.n] != KIND_ROBOT).sum())
    despawned = stats.released - humans
    assert despawned >= 0
    assert humans + despawned + gate["waiting"] == gate["arrived"]


def _digest(manager_factory: Callable[..., AgentManager], scenario: ScenarioConfig, name: str) -> str:
    mgr = _manager(manager_factory, scenario, name)
    watch = _Watch(mgr)
    watch.run(TICKS)
    h = hashlib.sha256()
    for tick, req, _, _ in watch.releases:
        h.update(np.array([tick, req.agent_id, req.lifetime.arrival_tick, req.pose.x, req.pose.y, req.pose.theta]).tobytes())
    n = mgr._pool.n
    h.update(np.asarray(mgr._pool_agent_ids).tobytes())
    h.update(mgr._pool.pos[:n].tobytes())
    h.update(json.dumps(watch.published).encode())
    return h.hexdigest()


def test_the_backlog_is_bit_identical_for_one_and_four_numba_threads(manager_factory: Callable[..., AgentManager], minimal_scenario: ScenarioConfig) -> None:
    most = numba.config.NUMBA_NUM_THREADS  # pyright: ignore[reportAttributeAccessIssue]
    if most < 2:
        pytest.skip("needs NUMBA_NUM_THREADS >= 2")
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = _digest(manager_factory, minimal_scenario, "spawn_backlog_threads_1")
        numba.set_num_threads(min(4, most))
        many = _digest(manager_factory, minimal_scenario, "spawn_backlog_threads_4")
    finally:
        numba.set_num_threads(before)
    assert one == many
