"""Unit tests for v2 directional corridor lanes, continuous _keep_side, congestion replanning,
intent-based oncoming side_bias and BeliefState skip."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import attrs
import numpy as np
import pytest
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS, SampledLocomotion
from arena_humansim.core.pool import AgentPool
from arena_humansim.global_planner import LANE_WEIGHT
from arena_humansim.global_planner.navmesh import SIDE_GAP, NavMeshPlanner
from arena_humansim.local_planner.sfm import SFMPlanner
from arena_humansim.utils.directional_lanes import LaneField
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
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls(walls_4m)
    # each direction starts and ends in its own half, as split docks place them
    east = agent_factory(agent_id=1, x=2.0, y=1.0)
    west = agent_factory(agent_id=2, x=28.0, y=-1.0)
    planner.compute([east, west], {**commands_factory(agent_ids=[1], target=(28.0, 1.0)), **commands_factory(agent_ids=[2], target=(2.0, -1.0))})
    paths = planner.get_cached_paths()
    # each direction keeps its own half (left of its way), the body clear of the centre line
    assert all(_y_at_x(paths[1], x) >= 0.45 for x in (8.0, 15.0, 22.0))
    assert all(_y_at_x(paths[2], x) <= -0.45 for x in (8.0, 15.0, 22.0))

    # a hall wider than lanes reach across (`LANE_CAST_FAR`) has no cross-section: straight routes stay straight
    walls_20m = [((0.0, -10.0), (30.0, -10.0)), ((0.0, 10.0), (30.0, 10.0)), ((0.0, -10.0), (0.0, 10.0)), ((30.0, -10.0), (30.0, 10.0))]
    planner.set_walls(walls_20m)
    planner.forget_agents()
    east, west = agent_factory(agent_id=1, x=2.0, y=0.0), agent_factory(agent_id=2, x=28.0, y=0.0)
    planner.compute([east, west], {**commands_factory(agent_ids=[1], target=(28.0, 0.0)), **commands_factory(agent_ids=[2], target=(2.0, 0.0))})
    hall_paths = planner.get_cached_paths()
    assert max(abs(_y_at_x(hall_paths[1], x)) for x in (8.0, 15.0, 22.0)) < 0.05


def test_keep_side_is_continuous_across_side_width_boundary(agent_factory: Callable[..., BaseAgent]) -> None:
    """A wheelchair user's move to its lane side through a door (`_keep_side`) fades out continuously as the door widens
    to `SIDE_WIDTH_HI`; beyond it the route is the one any walker of its size gets (the halls' own lanes)."""

    def _mid_y(width: float, rigid: bool = True) -> float:
        w = width / 2.0
        outline = [(-10.0, -5.0), (10.0, -5.0), (10.0, 5.0), (-10.0, 5.0)]
        walls = [*zip(outline, outline[1:] + outline[:1], strict=True), ((0.0, -5.0), (0.0, -w)), ((0.0, w), (0.0, 5.0))]
        planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
        planner.set_walls(walls)
        ag = agent_factory(agent_id=1, x=-6.0, y=0.0)
        ag.params = attrs.evolve(ag.params, agent_radius=0.325, locomotion=SampledLocomotion(active=rigid, kinematics=KINEMATICS.index("along_heading")))
        planner.compute([ag], {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=6.0, y=0.0), desired_velocity=0.9)})
        pts = np.array([(p.x, p.y) for p in planner.get_cached_paths()[1]])
        k = int(np.argmax(pts[:, 0] >= 0.0))
        a, b = pts[k - 1], pts[k]
        return float(a[1] + (b[1] - a[1]) * (0.0 - a[0]) / (b[0] - a[0]))

    widths = [1.75, 1.80, 1.85, 1.90, 1.95, 2.00, 2.05]
    ys = [_mid_y(w) for w in widths]
    assert ys[0] > 0.35
    assert abs(ys[-1] - _mid_y(widths[-1], rigid=False)) < 0.05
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
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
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

    # up the stem the E->N walker keeps its left (west) half, down it the N->W walker keeps its left (east) half
    def _x_at_y(pts: np.ndarray, y: float) -> float:
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:], strict=True):
            if min(y0, y1) <= y <= max(y0, y1) and y0 != y1:
                return float(x0 + (y - y0) / (y1 - y0) * (x1 - x0))
        raise AssertionError(f"route does not reach y={y}")

    assert all(_x_at_y(en_pts, y) < 0.0 for y in (14.0, 24.0, 34.0))
    assert all(_x_at_y(nw_pts, y) > 0.0 for y in (14.0, 24.0, 34.0))


def _outline(pts: list[tuple[float, float]]) -> np.ndarray:
    return np.array([[*a, *b] for a, b in zip(pts, pts[1:] + pts[:1], strict=True)])


def _cross(corner: Callable[[float, float], list[tuple[float, float]]], arm: float = 40.0) -> np.ndarray:
    """A crossing of four arms 10 m wide round a 10 m box at the origin; `corner(sx, sy)` runs round the box corner at
    (5 sx, 5 sy) from the x-arm's wall to the y-arm's."""
    pts: list[tuple[float, float]] = []
    for k, (sx, sy) in enumerate(((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))):
        if k % 2 == 0:
            pts += [(5.0 * sx + arm * sx, 5.0 * sy), *corner(sx, sy), (5.0 * sx, 5.0 * sy + arm * sy)]
        else:
            pts += [(5.0 * sx, 5.0 * sy + arm * sy), *corner(sx, sy)[::-1], (5.0 * sx + arm * sx, 5.0 * sy)]
    return _outline(pts)


@pytest.mark.parametrize(
    ("corner", "mouth"),
    [
        (lambda sx, sy: [(5.0 * sx, 5.0 * sy)], 5.0),
        # a 45-degree flare and a rounded corner: the walls end where they begin to turn away
        (lambda sx, sy: [(7.0 * sx, 5.0 * sy), (5.0 * sx, 7.0 * sy)], 7.0),
        (lambda sx, sy: [(5.0 * sx + 2.0 * sx * (1.0 - np.sin(t)), 5.0 * sy + 2.0 * sy * (1.0 - np.cos(t))) for t in np.linspace(0.0, np.pi / 2.0, 9)], 7.0),
    ],
    ids=["square", "flared", "rounded"],
)
def test_lane_holds_in_full_to_the_end_of_the_walls_and_none_inside_the_junction(corner: Callable[[float, float], list[tuple[float, float]]], mouth: float) -> None:
    # walkers keep their side up to the mouth and cross the other stream inside the junction, not a corridor's width
    # before the mouth (where the lane used to fade in)
    field = LaneField(_cross(corner), 1.0)
    across = np.array([-4.0, -2.5, -1.0, 1.0, 2.5, 4.0])
    along = np.arange(-mouth - 12.0, -mouth - 0.01, 0.25)
    pts = np.array([(x, y) for x in along for y in across])
    # every arm alike: the west arm and the south arm (its points turned a quarter)
    for p in (pts, pts[:, ::-1]):
        assert field.offsets(p)[2].min() == pytest.approx(1.0)
    inside = np.array([(x, y) for x in np.arange(-mouth, 5.01, 0.25) for y in across])
    inside = inside[np.max(np.abs(inside), axis=1) <= 5.0]  # the box (and the mouth's line)
    assert field.offsets(inside)[2].max() == 0.0


def test_a_niche_shallower_than_wide_keeps_no_lane() -> None:
    # a dock niche 4 m wide and 3 m deep off a 12 m hall: its side walls run alongside for less than it is wide (round its
    # back they add no length along them), so across between them it is no corridor, whatever the hall across its mouth
    # makes of its axis
    field = LaneField(_outline([(0.0, -6.0), (40.0, -6.0), (40.0, 6.0), (24.0, 6.0), (24.0, 9.0), (20.0, 9.0), (20.0, 6.0), (0.0, 6.0)]), 1.0)
    pts = np.array([(x, y) for x in (20.5, 21.0, 23.0, 23.5) for y in np.arange(6.25, 7.8, 0.25)])
    assert field.offsets(pts)[2].max() == 0.0


@pytest.mark.parametrize("wheelchair", [False, True], ids=["adult", "wheelchair"])
def test_a_far_turn_keeps_its_lane_to_the_mouth_and_crosses_inside_the_junction(agent_factory: Callable[..., BaseAgent], wheelchair: bool) -> None:
    # keep left: east in the north half of the west arm, then south in the east half of the south arm
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    walls = _cross(lambda sx, sy: [(5.0 * sx, 5.0 * sy)])
    planner.set_walls([((float(a), float(b)), (float(c), float(d))) for a, b, c, d in walls])
    ag = agent_factory(agent_id=1, x=-40.0, y=-2.0)
    if wheelchair:
        ag.params = attrs.evolve(ag.params, agent_radius=0.325, locomotion=SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading"), footprint_length=1.1))
    planner.compute([ag], {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=2.0, y=-40.0), desired_velocity=1.0)})
    pts = np.array([(p.x, p.y) for p in planner.get_cached_paths()[1]])
    seg = np.linspace(0.0, 1.0, 50)[:, None]
    dense = np.vstack([a + seg * (b - a) for a, b in zip(pts[:-1], pts[1:], strict=True)])
    # in the corridors each half is kept, from 15 m before the mouth up to it ...
    west = dense[(dense[:, 0] > -20.0) & (dense[:, 0] < -5.0)]
    south = dense[(dense[:, 1] > -20.0) & (dense[:, 1] < -5.0)]
    assert len(west) and west[:, 1].min() > 0.0
    assert len(south) and south[:, 0].min() > 0.0
    # ... and the crossing lies inside the box, cutting its corner, not through its far half
    box = dense[np.max(np.abs(dense), axis=1) <= 5.0]
    assert len(box) and box[:, 0].max() < 5.0 and box[:, 1].max() < 5.0
