"""Unit tests for v2 directional corridor lanes, continuous _keep_side, congestion replanning,
intent-based oncoming side_bias, moving-queue recovery gating, and BeliefState skip."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import attrs
import numpy as np
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS, SampledLocomotion
from arena_humansim.core.locomotion import MODE_NORMAL, MODE_ROTATE, LocomotionExtension
from arena_humansim.core.pool import AgentPool
from arena_humansim.global_planner import LANE_OFFSET_M
from arena_humansim.global_planner.navmesh import SIDE_GAP, NavMeshPlanner
from arena_humansim.local_planner.sfm import SFMPlanner
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D


def _y_at_x(path: list[Pose2D], x: float) -> float:
    for a, b in zip(path[:-1], path[1:], strict=True):
        if (a.x <= x <= b.x) or (b.x <= x <= a.x):
            dx = b.x - a.x
            if abs(dx) < 1e-9:
                return float(a.y)
            t = (x - a.x) / dx
            return float(a.y + t * (b.y - a.y))
    raise AssertionError(f"x={x} not covered by path {[(round(p.x, 2), round(p.y, 2)) for p in path]}")


def test_straight_corridor_routes_keep_directional_lanes_and_open_halls_do_not(
    agent_factory: Callable[..., BaseAgent],
    commands_factory: Callable[..., dict[int, Any]],
) -> None:
    walls_4m = [((0.0, -2.0), (30.0, -2.0)), ((0.0, 2.0), (30.0, 2.0)), ((0.0, -2.0), (0.0, 2.0)), ((30.0, -2.0), (30.0, 2.0))]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_offset=LANE_OFFSET_M)
    planner.set_walls(walls_4m)
    east = agent_factory(agent_id=1, x=2.0, y=0.0)
    west = agent_factory(agent_id=2, x=28.0, y=0.0)
    planner.compute([east, west], {**commands_factory(agent_ids=[1], target=(28.0, 0.0)), **commands_factory(agent_ids=[2], target=(2.0, 0.0))})
    paths = planner.get_cached_paths()
    assert all(_y_at_x(paths[1], x) >= 0.70 for x in (8.0, 15.0, 22.0))
    assert all(_y_at_x(paths[2], x) <= -0.70 for x in (8.0, 15.0, 22.0))

    # Wide 10 m open hall leaves straight routes unshifted
    walls_10m = [((0.0, -5.0), (30.0, -5.0)), ((0.0, 5.0), (30.0, 5.0)), ((0.0, -5.0), (0.0, 5.0)), ((30.0, -5.0), (30.0, 5.0))]
    planner.set_walls(walls_10m)
    planner.forget_agents()
    planner.compute([east, west], {**commands_factory(agent_ids=[1], target=(28.0, 0.0)), **commands_factory(agent_ids=[2], target=(2.0, 0.0))})
    hall_paths = planner.get_cached_paths()
    assert max(abs(_y_at_x(hall_paths[1], x)) for x in (8.0, 15.0, 22.0)) < 0.05


def test_keep_side_is_continuous_across_side_width_boundary(agent_factory: Callable[..., BaseAgent]) -> None:
    def _mid_y(width: float) -> float:
        w = width / 2.0
        outline = [(-10.0, -5.0), (10.0, -5.0), (10.0, 5.0), (-10.0, 5.0)]
        walls = [*zip(outline, outline[1:] + outline[:1], strict=True), ((0.0, -5.0), (0.0, -w)), ((0.0, w), (0.0, 5.0))]
        planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_offset=LANE_OFFSET_M)
        planner.set_walls(walls)
        ag = agent_factory(agent_id=1, x=-6.0, y=0.0)
        ag.params = attrs.evolve(ag.params, agent_radius=0.325, locomotion=SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading")))
        planner.compute([ag], {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=6.0, y=0.0), desired_velocity=0.9)})
        pts = np.array([(p.x, p.y) for p in planner.get_cached_paths()[1]])
        k = int(np.argmax(pts[:, 0] >= 0.0))
        a, b = pts[k - 1], pts[k]
        return float(a[1] + (b[1] - a[1]) * (0.0 - a[0]) / (b[0] - a[0]))

    widths = [1.75, 1.80, 1.85, 1.90, 1.95, 2.00, 2.05]
    ys = [_mid_y(w) for w in widths]
    assert ys[0] > 0.35
    assert abs(ys[-1]) < 0.05
    # Verify no discontinuous cliff across 1.80 -> 1.85 -> 1.90 -> 2.00
    assert max(abs(b - a) for a, b in zip(ys[:-1], ys[1:], strict=True)) < 0.16
    assert 1.75 / 2.0 - ys[0] >= 0.325 + SIDE_GAP - 0.02


def test_congestion_delta_replanning_switches_to_uncongested_branch(
    agent_factory: Callable[..., BaseAgent],
    commands_factory: Callable[..., dict[int, Any]],
) -> None:
    # Diamond/two-branch bypass: upper corridor (y ~ 5) vs lower corridor (y ~ -5) between x=-10 and x=10
    walls = [
        ((-12.0, -7.0), (12.0, -7.0)),
        ((12.0, -7.0), (12.0, 7.0)),
        ((12.0, 7.0), (-12.0, 7.0)),
        ((-12.0, 7.0), (-12.0, -7.0)),
        ((-6.0, -3.0), (6.0, -3.0)),
        ((6.0, -3.0), (6.0, 3.0)),
        ((6.0, 3.0), (-6.0, 3.0)),
        ((-6.0, 3.0), (-6.0, -3.0)),
    ]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="none", congestion_interval=0.2)
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)

    seeker = agent_factory(agent_id=1, x=-8.0, y=0.2)
    # Dense crowd filling the upper corridor cross-section y in [3.2, 6.8], x in [-4.0, 4.0]
    crowd = [agent_factory(agent_id=10 + k, x=-4.0 + 0.8 * (k % 11), y=3.3 + 0.4 * (k // 11)) for k in range(88)]
    cmds = commands_factory(agent_ids=[1], target=(8.0, 0.0))

    # First tick with only seeker -> routes via shorter upper branch (y > 0)
    planner.compute([seeker], cmds)
    upper_pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]])
    assert float(np.mean(upper_pts[:, 1])) > 0.0

    # Advance 4 ticks (= 0.2 s congestion update) with dense crowd blocking upper branch
    for _ in range(4):
        planner.compute([seeker, *crowd], cmds)
    rerouted_pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]])
    assert float(np.min(rerouted_pts[:, 1])) < -3.0


def test_sfm_intent_oncoming_applies_side_bias_against_stationary_opposing_walker(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = SFMPlanner()
    planner.set_side("left")
    pool = AgentPool(capacity=4)
    planner.attach(pool)
    a = agent_factory(agent_id=1, x=0.0, y=0.0)
    b = agent_factory(agent_id=2, x=1.0, y=0.0)
    pool.add_agent(a)
    pool.add_agent(b)
    pool.vel[:2] = 0.0
    pool.set_goals({1: Pose2D(x=10.0, y=0.0), 2: Pose2D(x=-10.0, y=0.0)})
    pool.set_neighbor_csr(np.array([0, 1, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32))
    _, f_rep, _, _ = planner._compute_forces_pool(pool)
    # Walker 1 heading +x with left bias sidesteps toward +y against stopped walker 2 heading -x
    assert float(f_rep[0, 1]) > 0.1


def test_locomotion_recovery_is_gated_in_moving_same_direction_queue(agent_factory: Callable[..., BaseAgent]) -> None:
    pool = AgentPool(capacity=4)
    ext = LocomotionExtension()
    ext.attach(pool)
    loc = SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading"), recovery_stall_after_s=0.4, recovery_reverse_m=0.0)
    w_back = agent_factory(agent_id=1, x=0.0, y=0.0)
    w_back.params = attrs.evolve(w_back.params, locomotion=loc)
    w_front = agent_factory(agent_id=2, x=1.2, y=0.0)
    pool.add_agent(w_back)
    pool.add_agent(w_front)
    pool.set_goals({1: Pose2D(x=10.0, y=0.0), 2: Pose2D(x=10.0, y=0.0)})
    pool.desired_vel[:2] = 1.0
    pool.set_neighbor_csr(np.array([0, 1, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32))

    # Moving same-direction leader ahead suppresses stall recovery past stall_after_s
    pool.vel[1] = (0.15, 0.0)
    for _ in range(15):
        ext.constrain(pool, 0.05, np.array([False, False]))
        assert ext.mode[0] == MODE_NORMAL
    assert float(ext.stall_timer[0]) == 0.0

    # Deadlocked leader (vel = 0) lets stall recovery trigger normally
    pool.vel[1] = (0.0, 0.0)
    entered_rotate = False
    for _ in range(12):
        ext.constrain(pool, 0.05, np.array([False, False]))
        entered_rotate = entered_rotate or (int(ext.mode[0]) == MODE_ROTATE)
    assert entered_rotate


def test_enclosed_bend_sweeps_outer_but_open_t_junction_skips_wide_swing(
    agent_factory: Callable[..., BaseAgent],
    commands_factory: Callable[..., dict[int, Any]],
) -> None:
    # Enclosed 8 m L-bend: corridor runs x in [0, 44], y in [-4, 4] then turns north into x in [36, 44], y in [4, 44]
    lbend_walls = [
        ((0.0, -4.0), (44.0, -4.0)),
        ((44.0, -4.0), (44.0, 44.0)),
        ((44.0, 44.0), (36.0, 44.0)),
        ((36.0, 44.0), (36.0, 4.0)),
        ((36.0, 4.0), (0.0, 4.0)),
        ((0.0, 4.0), (0.0, -4.0)),
    ]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_offset=LANE_OFFSET_M)
    planner.set_walls(lbend_walls)
    nw_bend = agent_factory(agent_id=1, x=40.0, y=38.0)
    planner.compute([nw_bend], commands_factory(agent_ids=[1], target=(4.0, 0.0)))
    bend_pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]])
    # Enclosed bend sweeps the outer-turn N->W path outward toward the outer wall (away from inner corner (36, 4))
    assert float(np.max(bend_pts[:, 0][(bend_pts[:, 1] >= -4.0) & (bend_pts[:, 1] <= 4.0)])) > 38.5

    # Open 3-way T-junction: main 12 m hall x in [-50, 50], y in [-6, 6] plus north stem x in [-4, 4], y in [6, 44]
    tee_walls = [
        ((-50.0, -6.0), (50.0, -6.0)),
        ((50.0, -6.0), (50.0, 6.0)),
        ((50.0, 6.0), (4.0, 6.0)),
        ((4.0, 6.0), (4.0, 44.0)),
        ((4.0, 44.0), (-4.0, 44.0)),
        ((-4.0, 44.0), (-4.0, 6.0)),
        ((-4.0, 6.0), (-50.0, 6.0)),
        ((-50.0, 6.0), (-50.0, -6.0)),
    ]
    planner.set_walls(tee_walls)
    planner.forget_agents()
    n_to_w = agent_factory(agent_id=1, x=1.0, y=40.0)
    e_to_n = agent_factory(agent_id=2, x=45.0, y=-1.0)
    planner.compute([n_to_w, e_to_n], {**commands_factory(agent_ids=[1], target=(-45.0, -1.0)), **commands_factory(agent_ids=[2], target=(-1.0, 40.0))})
    paths = planner.get_cached_paths()
    nw_pts = np.array([(w.x, w.y) for w in paths[1]])
    en_pts = np.array([(w.x, w.y) for w in paths[2]])
    # E->N keeps right-hand/north corner near x > 1.5 without swinging across to the opposite side (x < -1.5) of the stem
    en_mouth = en_pts[(en_pts[:, 1] >= 2.0) & (en_pts[:, 1] <= 8.0)]
    assert float(np.min(en_mouth[:, 0])) > 1.0
    # N->W does not swing east across x > 0 in the mouth before turning west
    nw_mouth = nw_pts[(nw_pts[:, 1] >= 2.0) & (nw_pts[:, 1] <= 8.0)]
    assert float(np.max(nw_mouth[:, 0])) < 0.0
