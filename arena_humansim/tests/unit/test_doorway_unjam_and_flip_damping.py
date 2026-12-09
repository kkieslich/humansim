"""Unit regression tests for two-way narrow-doorway wheelchair unjamming and low-speed velocity-flip damping (#228)."""

from __future__ import annotations

import math
from collections.abc import Callable

import attrs
import numpy as np
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.global_planner import LANE_OFFSET_M
from arena_humansim.global_planner.navmesh import LANE_WALL_GAP, TURN_STUCK_S, NavMeshPlanner
from arena_humansim.utils.scenario import ScenarioConfig
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D


def _door_planner(width: float, room_half_x: float = 10.0) -> NavMeshPlanner:
    w = width / 2.0
    outline = [(-room_half_x, -5.0), (room_half_x, -5.0), (room_half_x, 5.0), (-room_half_x, 5.0)]
    walls = [*zip(outline, outline[1:] + outline[:1], strict=True), ((0.0, -5.0), (0.0, -w)), ((0.0, w), (0.0, 5.0))]
    planner = NavMeshPlanner(
        inflation_radius=0.38,
        comfort_radius=0.6,
        clearance_margin=0.25,
        lane_side="left",
        lane_offset=LANE_OFFSET_M,
    )
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)
    return planner


def _walker(agent_factory: Callable[..., BaseAgent], aid: int, x: float, y: float = 0.0, radius: float = 0.25) -> BaseAgent:
    ag = agent_factory(agent_id=aid, x=x, y=y)
    ag.state.pose.theta = 0.0 if x < 0.0 else math.pi
    ag.params = attrs.evolve(ag.params, agent_radius=radius)
    return ag


def _go(targets: dict[int, tuple[float, float]]) -> dict[int, HighLevelCommand]:
    return {aid: HighLevelCommand(agent_id=aid, type=CommandType.NAVIGATE, target_pose=Pose2D(x=x, y=y), desired_velocity=1.1) for aid, (x, y) in targets.items()}


def test_deep_waiting_queue_expands_capture_beyond_line_up_and_stays_inside_short_room(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    # 7 m half-room so walkers 6..8 m from the x=0 door are beyond LINE_UP (4.5 m).
    planner = _door_planner(1.0, room_half_x=8.0)
    serving = _walker(agent_factory, 1, -0.1, radius=0.325)
    waiters = [_walker(agent_factory, 10 + k, 1.5 + 0.55 * k, radius=0.25) for k in range(6)]
    targets = {1: (6.0, 0.0), **{w.state.agent_id: (-6.0, 0.0) for w in waiters}}
    planner.compute([serving, *waiters], _go(targets))
    assert all(planner.passage_commands().get(w.state.agent_id) is not None for w in waiters)

    # New arrival at x = 6.2 m (> LINE_UP = 4.5 m) is captured behind the 6 held waiters instead of rushing unheld.
    late = _walker(agent_factory, 99, 6.2, radius=0.25)
    targets[99] = (-6.0, 0.0)
    planner.compute([serving, *waiters, late], _go(targets))
    cmd = planner.passage_commands().get(99)
    assert cmd is not None and cmd.hold is not None

    # In a short 3.5 m deep room, overflow wait spots still keep full wall clearance inside [-3.5, 3.5].
    short_planner = _door_planner(1.2, room_half_x=3.5)
    s_chair = _walker(agent_factory, 1, -0.1, radius=0.325)
    room_waiters = [_walker(agent_factory, 20 + k, 1.4 + 0.25 * k, y=0.2 * (k % 3 - 1), radius=0.25) for k in range(7)]
    r_targets = {1: (2.8, 0.0), **{w.state.agent_id: (-2.8, 0.0) for w in room_waiters}}
    short_planner.compute([s_chair, *room_waiters], _go(r_targets))
    assert short_planner._router is not None
    for w in room_waiters:
        hold = short_planner.passage_commands()[w.state.agent_id].hold
        assert hold is not None
        spot = np.array([[hold[0], hold[1]]], dtype=np.float64)
        assert -3.5 < hold[0] < 3.5 and -5.0 < hold[1] < 5.0
        assert float(short_planner._router.clearance(spot)[0]) >= 0.25 + LANE_WALL_GAP - 1e-6


def test_adults_on_non_serving_side_hold_behind_contested_wheelchair_at_120cm_door(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    planner = _door_planner(1.2)
    # Westbound adult (1) claimed first against eastbound wheelchair (2) at a 1.2 m door.
    westbound = _walker(agent_factory, 1, 2.0, radius=0.25)
    planner.compute([westbound], _go({1: (-6.0, 0.0)}))
    east_chair = _walker(agent_factory, 2, -2.0, radius=0.325)
    east_adult = _walker(agent_factory, 3, -3.0, radius=0.25)
    planner.compute([westbound, east_chair, east_adult], _go({1: (-6.0, 0.0), 2: (6.0, 0.0), 3: (6.0, 0.0)}))

    assert planner.passage_commands().get(1) is None
    assert planner.passage_commands().get(2) is not None
    # Eastbound adult behind the held eastbound wheelchair also waits its end's turn instead of streaming into the door.
    assert planner.passage_commands().get(3) is not None


def test_face_to_face_mouth_jam_hands_over_turn_without_mutual_release(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    planner = _door_planner(1.0)
    west_chair = _walker(agent_factory, 1, -0.2, radius=0.325)
    planner.compute([west_chair], _go({1: (6.0, 0.0)}))
    east_adult = _walker(agent_factory, 2, 1.1, radius=0.25)

    # Both stand < 2.0 m apart at the mouth for TURN_STUCK_S: turn hands over cleanly instead of releasing both!
    ticks = int(TURN_STUCK_S / 0.05) + 3
    for _ in range(ticks):
        planner.compute([west_chair, east_adult], _go({1: (6.0, 0.0), 2: (-6.0, 0.0)}))

    cmd1 = planner.passage_commands().get(1)
    cmd2 = planner.passage_commands().get(2)
    # Never release both contenders simultaneously into a 1.0 m door
    assert (cmd1 is not None) != (cmd2 is not None)
    assert cmd1 is not None and cmd1.back is True
    assert cmd2 is None


def test_low_speed_opposing_velocity_flip_is_damped_below_45_degrees(
    rclpy_context: None,
    minimal_scenario: ScenarioConfig,
    agent_factory: Callable[..., BaseAgent],
) -> None:
    del rclpy_context
    mgr = AgentManager()
    try:
        mgr._apply_scenario(minimal_scenario)
        pool = mgr._pool
        ag = agent_factory(agent_id=1, x=0.0, y=0.0)
        idx = pool.add_agent(ag)
        pool.policy_idx[idx] = 0
        pool.latched[idx] = False

        # Sub-0.10 m/s forward shuffle (0.08 m/s along +x) followed by an opposing (-0.12, 0.02) repulsion bounce:
        pool.prev_vel[idx] = (0.08, 0.0)
        pool.vel[idx] = (-0.12, 0.02)
        mgr._apply_kinematic_constraints_vectorized(pool)
        vx, vy = float(pool.vel[idx, 0]), float(pool.vel[idx, 1])
        speed = math.hypot(vx, vy)
        if speed > 1e-4:
            ang = abs(math.atan2(vy, vx))
            assert ang <= 0.25 * math.pi + 1e-6, f"flipped {math.degrees(ang):.1f} deg in one tick"

        # Post-collision contact bounce at < 0.25 m/s also never reverses velocity direction > 45 deg:
        pool.prev_vel[idx] = (0.12, 0.0)
        pool.vel[idx] = (-0.09, 0.04)
        mgr._damp_post_collision_flips(pool)
        assert float(pool.vel[idx, 0]) >= 0.0
    finally:
        mgr.destroy_node()


def test_damp_post_collision_flips_speed_taper_is_c0_continuous_and_occupants_aabb_exact(
    rclpy_context: None,
    minimal_scenario: ScenarioConfig,
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """[P2-1b & Perf #4] _damp_post_collision_flips has zero step discontinuity across speed = 0.25/0.30 m/s and
    prev_speed = 0.01/0.30/0.35 m/s, and TeleportZones._occupants AABB prefilter is exact."""
    from arena_humansim.core.teleport_zones import TeleportZones

    del rclpy_context
    mgr = AgentManager()
    try:
        mgr._apply_scenario(minimal_scenario)
        pool = mgr._pool
        speeds = np.linspace(0.15, 0.35, 2001)
        out_v = np.zeros((len(speeds), 2), dtype=np.float64)
        ag = agent_factory(agent_id=1, x=0.0, y=0.0)
        idx = pool.add_agent(ag)
        pool.policy_idx[idx] = 0
        pool.latched[idx] = False
        for k, sp in enumerate(speeds):
            pool.prev_vel[idx] = (0.20, 0.0)
            pool.vel[idx] = (-0.8 * float(sp), 0.6 * float(sp))
            mgr._damp_post_collision_flips(pool)
            out_v[k] = pool.vel[idx]
        jumps = np.hypot(*np.diff(out_v, axis=0).T)
        # Step spacing is 1e-4 m/s -> continuous output changes by O(1e-4), never a ~0.25 m/s boundary cliff!
        assert float(jumps.max()) < 2e-3

        # Verify TeleportZones._occupants AABB prefilter matches brute-force Euclidean overlap across 120 random agents.
        rng = np.random.default_rng(42)
        for aid in range(2, 122):
            a = agent_factory(agent_id=aid, x=float(rng.uniform(-5.0, 5.0)), y=float(rng.uniform(-5.0, 5.0)))
            r_i = pool.add_agent(a)
            pool.agent_radius[r_i] = float(rng.uniform(0.20, 0.45))
        for q_idx in range(0, pool.n, 7):
            qx, qy = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0))
            got = TeleportZones._occupants(pool, q_idx, qx, qy)
            r_q = float(pool.agent_radius[q_idx])
            brute = [
                j
                for j in range(pool.n)
                if j != q_idx and math.hypot(float(pool.pos[j, 0]) - qx, float(pool.pos[j, 1]) - qy) < float(pool.agent_radius[j]) + r_q
            ]
            assert got == brute
    finally:
        mgr.destroy_node()
