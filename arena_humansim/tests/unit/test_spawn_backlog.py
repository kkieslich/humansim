"""Arrivals wait in a per-source FIFO backlog until their body fits, and the arrival process does not depend on it."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rclpy")

from arena_humansim.core.spawn_scheduler import SPAWN_GAP, SpawnScheduler, SpawnSpace, _Arrival
from arena_humansim.utils.lanes import resolve_lane
from arena_humansim.utils.mesh import SegIndex
from arena_humansim.utils.rng import RNG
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

from tests._lane_layouts import corridor
from tests.unit.test_spawn_scheduler_lanes import CLEARANCE, END_SINK, lane_source

DT = 0.05
RADIUS = 0.3
BOX = [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]


def _box_source(name: str = "src", *, rate: float = 40.0, x0: float = 0.0, max_total: int = -1, type: SourceType = SourceType.POISSON, max_concurrent: int = -1) -> SourceConfig:
    return SourceConfig(
        name=name,
        pose=Pose2D(x=x0, y=0.0),
        shape=Shape(type=ShapeType.POLYGON, vertices=[Pose2D(x=x, y=y) for x, y in BOX]),
        type=type,
        rate_profile=[] if type is SourceType.MAX else [RateKeyframe(t=0.0, rate=rate)],
        max_concurrent=max_concurrent,
        max_total=max_total,
        agent=AgentTemplate(agent_radius=RADIUS, desired_velocity_min=1.0, desired_velocity_max=1.4, sink_affinity=[SinkAffinity(sink_name="exit", weight=1.0)]),
    )


def _box_walls(x0: float = 0.0) -> SegIndex:
    pts = np.array(BOX, dtype=np.float64) + [x0, 0.0]
    return SegIndex(pts, np.roll(pts, -1, axis=0))


def _scheduler(*sources: SourceConfig, seed: int = 7) -> SpawnScheduler:
    sched = SpawnScheduler(RNG(seed))
    sched.set_sinks({"exit": SinkConfig(name="exit", pose=Pose2D(x=20.0, y=1.5))})
    for src in sources:
        sched.add_source(src)
    return sched


class _Bodies:
    """Bodies that stay where they spawn: the area fills up and the backlog has to grow."""

    def __init__(self, walls: SegIndex | None) -> None:
        self.xy = np.zeros((0, 2))
        self.r = np.zeros(0)
        self.walls = walls

    def space(self) -> SpawnSpace:
        return SpawnSpace(self.xy, self.r, self.walls)

    def add(self, reqs: list[SpawnRequest]) -> None:
        for req in reqs:
            self.xy = np.vstack([self.xy, [[req.pose.x, req.pose.y]]])
            self.r = np.append(self.r, req.agent_radius)


def _run(sched: SpawnScheduler, bodies: _Bodies, ticks: int) -> list[tuple[int, SpawnRequest]]:
    released: list[tuple[int, SpawnRequest]] = []
    for tick in range(ticks):
        out = sched.tick(tick, DT, bodies.space())
        bodies.add(out)
        released.extend((tick, req) for req in out)
    return released


def test_high_rate_spawns_never_overlap_each_other_or_the_walls() -> None:
    sched = _scheduler(_box_source(rate=40.0))
    bodies = _Bodies(_box_walls())
    released = _run(sched, bodies, 200)

    xy, r = bodies.xy, bodies.r
    assert len(released) >= 8
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    need = r[:, None] + r[None, :] + SPAWN_GAP
    np.fill_diagonal(d, np.inf)
    assert (d >= need - 1e-9).all(), f"closest pair {float((d - need).min()):.4f} m inside the gap"
    clearance = bodies.walls.point_clearance(xy, 1.0)
    assert (clearance >= r + SPAWN_GAP - 1e-9).all()

    stats = sched._stats["src"]
    assert sched.waiting > 0, "a 3 x 3 m box cannot hold 40 arrivals a second: the rest must wait outside"
    assert stats.arrived == stats.released + sched.waiting
    assert stats.released == len(released)
    assert sched._alive_count["src"] == stats.arrived, "waiting arrivals count as alive"


def test_the_arrival_process_does_not_depend_on_the_room() -> None:
    """Same seed, one scheduler with no room check, one whose box fills up: the same arrivals at the same ticks with
    the same draws. The backlog only delays them."""
    free, full = _scheduler(_box_source(rate=25.0)), _scheduler(_box_source(rate=25.0))
    bodies = _Bodies(_box_walls())
    for tick in range(300):
        a = [(req.agent_id, req.lifetime.source_seq, req.desired_velocity, req.lifetime.target_sink_name) for req in free.arrive(tick, DT)]
        b = [(req.agent_id, req.lifetime.source_seq, req.desired_velocity, req.lifetime.target_sink_name) for req in full.arrive(tick, DT)]
        assert a == b, f"tick {tick}"
        free.release(tick, DT)
        bodies.add(full.release(tick, DT, bodies.space()))
    assert free._stats["src"].arrived == full._stats["src"].arrived
    assert full.waiting > 0


def test_an_uncongested_arrival_spawns_where_and_when_it_was_drawn() -> None:
    """With room, the backlog changes nothing: the drawn place, the arrival tick."""
    plain, checked = _scheduler(_box_source(rate=0.5)), _scheduler(_box_source(rate=0.5))
    for tick in range(400):
        a = plain.tick(tick, DT)
        b = checked.tick(tick, DT, SpawnSpace(np.zeros((0, 2)), np.zeros(0), None))
        assert [(q.agent_id, q.pose.x, q.pose.y, q.pose.theta) for q in a] == [(q.agent_id, q.pose.x, q.pose.y, q.pose.theta) for q in b]
        assert all(q.lifetime.spawn_tick == q.lifetime.arrival_tick == tick for q in b)


def test_the_backlog_is_fifo_and_its_head_holds_the_rest_back() -> None:
    sched = _scheduler(_box_source(rate=10.0))
    blocker = SpawnSpace(np.array([[1.5, 1.5]]), np.array([5.0]), None)
    for tick in range(40):
        assert sched.tick(tick, DT, blocker) == []
    waiting = sched.waiting
    assert waiting > 0
    first_tick = sched._backlog["src"][0].tick
    queued = [arrival.req.lifetime.source_seq for arrival in sched._backlog["src"]]
    assert queued == sorted(queued)

    bodies = _Bodies(None)
    released: list[SpawnRequest] = []
    tick = 40
    while sched._backlog["src"] and tick < 400:
        out = sched.release(tick, DT, bodies.space())
        released.extend(out)
        bodies.xy, bodies.r = np.zeros((0, 2)), np.zeros(0)  # everyone walks off at once: room for the next ones
        tick += 1
    seqs = [req.lifetime.source_seq for req in released]
    assert seqs[:waiting] == queued
    assert seqs == sorted(seqs)
    stats = sched._stats["src"]
    assert stats.delayed == waiting
    assert stats.wait_ticks_max >= 40 - first_tick
    for req in released:
        assert req.lifetime.spawn_tick - req.lifetime.arrival_tick >= 0


def test_one_sources_backlog_does_not_hold_back_another() -> None:
    a, b = _box_source("a", rate=10.0), _box_source("b", rate=10.0, x0=10.0)
    sched = _scheduler(a, b)
    blocker = SpawnSpace(np.array([[1.5, 1.5]]), np.array([5.0]), None)  # covers a's box only
    released = [req for tick in range(100) for req in sched.tick(tick, DT, blocker)]
    assert released and {req.lifetime.source_name for req in released} == {"b"}
    assert len(sched._backlog["a"]) == sched._stats["a"].arrived > 0


def test_same_seed_same_backlog_and_releases() -> None:
    def run() -> list[tuple[int, int, float, float, float]]:
        sched = _scheduler(_box_source(rate=30.0), _box_source("b", rate=30.0, x0=1.0))
        return [(tick, req.agent_id, req.pose.x, req.pose.y, req.pose.theta) for tick, req in _run(sched, _Bodies(None), 150)]

    first, second = run(), run()
    assert first == second
    assert len(first) > 10


def test_a_max_source_fills_up_to_its_count_as_room_allows() -> None:
    sched = _scheduler(_box_source(type=SourceType.MAX, max_concurrent=30))
    bodies = _Bodies(_box_walls())
    _run(sched, bodies, 20)
    stats = sched._stats["src"]
    assert stats.arrived == 30, "the population is drawn at once"
    assert 0 < stats.released < 30
    assert sched.waiting == 30 - stats.released


def test_removing_a_source_drops_its_backlog() -> None:
    sched = _scheduler(_box_source(rate=10.0))
    blocker = SpawnSpace(np.array([[1.5, 1.5]]), np.array([5.0]), None)
    for tick in range(20):
        sched.tick(tick, DT, blocker)
    queued = [arrival.req.agent_id for arrival in sched._backlog["src"]]
    assert queued
    assert sched.remove_source("src") == queued
    assert sched.waiting == 0
    assert sched._alive_count["src"] == 0
    assert sched._stats["src"].dropped == len(queued)


def test_backlog_state_reports_waiting_and_waits() -> None:
    sched = _scheduler(_box_source(rate=10.0))
    blocker = SpawnSpace(np.array([[1.5, 1.5]]), np.array([5.0]), None)
    for tick in range(40):
        sched.tick(tick, DT, blocker)
    assert sched.backlog_changed
    state = sched.backlog_state(40, DT)["src"]
    assert not sched.backlog_changed
    assert state["waiting"] == sched.waiting == state["arrived"]
    assert state["released"] == 0
    first = sched._backlog["src"][0].tick
    assert state["head_wait_s"] == pytest.approx((40 - first) * DT)


def test_a_blocked_lane_arrival_moves_along_the_spawn_length_and_keeps_its_offset() -> None:
    source = lane_source()
    source.lane = resolve_lane(source, corridor(4.0, 20.0), {"end": END_SINK}, CLEARANCE)
    lane = source.lane
    assert lane.settings.spawn_length > 0.0
    source.rate_profile = [RateKeyframe(t=0.0, rate=20.0)]
    sched = SpawnScheduler(RNG(3))
    sched.set_sinks({"end": END_SINK})
    sched.add_source(source)
    arrivals: list[_Arrival] = []
    tick = 0
    while not arrivals:
        sched.arrive(tick, DT)
        arrivals = list(sched._backlog["lane"])
        tick += 1
    head = arrivals[0]
    drawn = (head.req.pose.x, head.req.pose.y)
    end = (head.req.waypoints[-1].x, head.req.waypoints[-1].y)
    q = head.lane_q
    blocker = SpawnSpace(np.array([drawn]), np.array([0.01]), None, gap=0.0)
    out = sched.release(tick, DT, blocker)
    assert out and out[0] is head.req
    moved = out[0]
    assert (moved.pose.x, moved.pose.y) != drawn
    assert (moved.waypoints[0].x, moved.waypoints[0].y) == (moved.pose.x, moved.pose.y)
    assert np.hypot(moved.pose.x - drawn[0], moved.pose.y - drawn[1]) >= moved.agent_radius + 0.01
    assert head.lane_q == q
    assert (moved.waypoints[-1].x, moved.waypoints[-1].y) == pytest.approx(end), "same lane offset: same end of the track"
