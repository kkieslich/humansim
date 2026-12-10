"""Unit tests for v2 directional corridor lanes, continuous _keep_side, congestion replanning,
intent-based oncoming side_bias, moving-queue recovery gating, and BeliefState skip."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import attrs
import numpy as np
from arena_humansim.core.agents.base import BaseAgent
import math

from arena_humansim.core.agents.types import KINEMATICS, SampledLocomotion, WallTrailing
from arena_humansim.global_planner.wall_following import sample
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

    # Wide 12 m open hall leaves straight routes unshifted (corridors up to 10.5 m keep lanes)
    walls_12m = [((0.0, -6.0), (40.0, -6.0)), ((0.0, 6.0), (40.0, 6.0)), ((0.0, -6.0), (0.0, 6.0)), ((40.0, -6.0), (40.0, 6.0))]
    planner.set_walls(walls_12m)
    east_12 = agent_factory(agent_id=1, x=2.0, y=0.0)
    west_12 = agent_factory(agent_id=2, x=38.0, y=0.0)
    planner.forget_agents()
    planner.compute([east_12, west_12], {**commands_factory(agent_ids=[1], target=(38.0, 0.0)), **commands_factory(agent_ids=[2], target=(2.0, 0.0))})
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


def _ring(cx: float, cy: float, r: float = 0.35, n: int = 16) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pts = [(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def test_8m_colonnade_bend_and_10m_corridor_center_lanes_cleanly(
    agent_factory: Callable[..., BaseAgent],
    commands_factory: Callable[..., dict[int, Any]],
) -> None:
    # 8 m L-bend with centerline colonnade pillars (y=0 on horizontal leg, x=40 on vertical leg)
    lbend_walls: list[tuple[tuple[float, float], tuple[float, float]]] = [
        ((0.0, -4.0), (44.0, -4.0)),
        ((44.0, -4.0), (44.0, 44.0)),
        ((44.0, 44.0), (36.0, 44.0)),
        ((36.0, 44.0), (36.0, 4.0)),
        ((36.0, 4.0), (0.0, 4.0)),
        ((0.0, 4.0), (0.0, -4.0)),
    ]
    for px in range(10, 38, 8):
        lbend_walls += _ring(float(px), 0.0)
    for py in range(10, 38, 8):
        lbend_walls += _ring(40.0, float(py))
    planner = NavMeshPlanner(inflation_radius=0.35, comfort_radius=0.6, clearance_margin=0.0, lane_side="left", lane_offset=LANE_OFFSET_M)
    planner.set_walls(lbend_walls)
    nw = agent_factory(agent_id=1, x=40.0, y=38.0)
    wn = agent_factory(agent_id=2, x=4.0, y=1.0)
    planner.compute([nw, wn], {**commands_factory(agent_ids=[1], target=(4.0, -1.0)), **commands_factory(agent_ids=[2], target=(40.0, 38.0))})
    paths = planner.get_cached_paths()
    nw_pts = sample(np.array([(w.x, w.y) for w in paths[1]]), 0.5)[0]
    wn_pts = sample(np.array([(w.x, w.y) for w in paths[2]]), 0.5)[0]
    # N->W stays cleanly in the outer half-corridor (y ~ -2.0, x ~ 42.0), well clear of the (36, 4) inner corner & centerline pillars
    nw_h = nw_pts[(nw_pts[:, 0] >= 12.0) & (nw_pts[:, 0] <= 32.0)]
    nw_v = nw_pts[(nw_pts[:, 1] >= 12.0) & (nw_pts[:, 1] <= 32.0)]
    assert float(np.max(nw_h[:, 1])) <= -1.7
    assert float(np.min(nw_v[:, 0])) >= 41.7
    # W->N keeps the opposite half-corridor cleanly (y ~ +2.0)
    wn_h = wn_pts[(wn_pts[:, 0] >= 12.0) & (wn_pts[:, 0] <= 32.0)]
    assert float(np.min(wn_h[:, 1])) >= 1.7

    # 10 m dual-colonnade straight corridor stays smooth without slalom around staggered pillars at y = +-2.25 m
    corr10: list[tuple[tuple[float, float], tuple[float, float]]] = [
        ((0.0, -5.0), (80.0, -5.0)),
        ((80.0, -5.0), (80.0, 5.0)),
        ((80.0, 5.0), (0.0, 5.0)),
        ((0.0, 5.0), (0.0, -5.0)),
    ]
    for px in range(12, 72, 9):
        corr10 += _ring(float(px), 2.25)
        corr10 += _ring(float(px) + 4.5, -2.25)
    planner.set_walls(corr10)
    planner.forget_agents()
    east = agent_factory(agent_id=1, x=2.0, y=-1.0)
    west = agent_factory(agent_id=2, x=78.0, y=1.0)
    planner.compute([east, west], {**commands_factory(agent_ids=[1], target=(78.0, 1.0)), **commands_factory(agent_ids=[2], target=(2.0, -1.0))})
    p1 = np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]])
    p2 = np.array([(w.x, w.y) for w in planner.get_cached_paths()[2]])
    assert all(_y_at_x(planner.get_cached_paths()[1], x) >= 0.70 for x in (20.0, 40.0, 60.0))
    assert all(_y_at_x(planner.get_cached_paths()[2], x) <= -0.70 for x in (20.0, 40.0, 60.0))
    s1 = sample(p1, 0.5)[0]
    s2 = sample(p2, 0.5)[0]
    mid1 = s1[(s1[:, 0] >= 20.0) & (s1[:, 0] <= 60.0), 1]
    mid2 = s2[(s2[:, 0] >= 20.0) & (s2[:, 0] <= 60.0), 1]
    assert float(np.ptp(mid1)) < 0.25 and float(np.ptp(mid2)) < 0.25


def test_non_tactile_cane_uses_lane_side_wall_while_tactile_strip_keeps_priority(
    agent_factory: Callable[..., BaseAgent],
    commands_factory: Callable[..., dict[int, Any]],
) -> None:
    def _make_cane(aid: int, x: float, y: float) -> BaseAgent:
        ag = agent_factory(agent_id=aid, x=x, y=y)
        ag.params = attrs.evolve(ag.params, agent_radius=0.25, wall_trailing=WallTrailing(offset=0.42, reach=4.5))
        return ag

    # 8 m L-bend without tactile strips: N->W cane starts near inner wall (38, 38) but shorelines outer lane_side walls (x=43.58, y=-3.58)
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
    cane_nw = _make_cane(1, 38.0, 38.0)
    planner.compute([cane_nw], commands_factory(agent_ids=[1], target=(4.0, 2.0)))
    pts_nw = sample(np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]]), 0.2)[0]
    horiz = pts_nw[(pts_nw[:, 0] >= 10.0) & (pts_nw[:, 0] <= 30.0)]
    vert = pts_nw[(pts_nw[:, 1] >= 10.0) & (pts_nw[:, 1] <= 30.0)]
    assert float(np.median(horiz[:, 1])) <= -3.50
    assert float(np.median(vert[:, 0])) >= 43.50

    # Tactile strip in a 5 m corridor keeps top priority over lane_side even when cane spans tactile -> non-tactile stretches
    corr5 = [((0.0, -2.5), (50.0, -2.5)), ((50.0, -2.5), (50.0, 2.5)), ((50.0, 2.5), (0.0, 2.5)), ((0.0, 2.5), (0.0, -2.5))]
    planner.set_walls(corr5)
    planner.set_tactile_paths([((0.0, -0.8), (20.0, -0.8))])
    planner.forget_agents()
    cane_tac = _make_cane(2, 1.0, 0.0)
    planner.compute([cane_tac], commands_factory(agent_ids=[2], target=(48.0, 1.5)))
    pts_tac = sample(np.array([(w.x, w.y) for w in planner.get_cached_paths()[2]]), 0.1)[0]
    on_tac = pts_tac[(pts_tac[:, 0] >= 3.0) & (pts_tac[:, 0] <= 18.0)]
    off_tac = pts_tac[(pts_tac[:, 0] >= 28.0) & (pts_tac[:, 0] <= 44.0)]
    assert float(np.max(np.abs(on_tac[:, 1] - (-0.8)))) < 0.05
    # After tactile ends at x=20, cane shifts onto lane_side (left=+y for W->E) and trails north wall y = +2.5 - 0.42 = 2.08
    assert float(np.min(off_tac[:, 1])) >= 2.00
