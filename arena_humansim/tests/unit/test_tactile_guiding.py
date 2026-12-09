"""Unit tests for priority floor tactile-guide following (`tactile_paths`) with wall-shoreline fallback."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import attrs
import numpy as np
import pytest
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents import BUILTIN_AGENTS
from arena_humansim.global_planner import LANE_OFFSET_M
from arena_humansim.global_planner.navmesh import LANE_WALL_GAP, MIN_BODY_RADIUS, NavMeshPlanner
from arena_humansim.global_planner.wall_following import follow_walls, sample
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D
from arena_humansim.utils.wall_grid import WallGrid, cast_rays
from arena_humansim_msgs.srv import ResetSimulation, SetTactilePaths
from geometry_msgs.msg import Point32

Segment = tuple[tuple[float, float], tuple[float, float]]


def _box(x0: float, y0: float, x1: float, y1: float) -> list[Segment]:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def _make_planner(walls: list[Segment], *, lane_side: str = "none") -> NavMeshPlanner:
    planner = NavMeshPlanner(
        inflation_radius=0.38,
        comfort_radius=0.6,
        clearance_margin=0.25,
        lane_side=lane_side,
        lane_offset=LANE_OFFSET_M,
    )
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)
    return planner


def _cane(agent_factory: Callable[..., BaseAgent], aid: int, x: float, y: float) -> BaseAgent:
    ag = agent_factory(agent_id=aid, x=x, y=y)
    cane_type = BUILTIN_AGENTS["blind_white_cane"]
    ag.params = attrs.evolve(
        ag.params,
        agent_radius=cane_type.agent_radius.mean,
        wall_trailing=cane_type.wall_trailing,
    )
    return ag


def test_empty_tactile_paths_is_bit_identical_to_existing_follow_walls(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """(a) Empty tactile_paths executes the exact existing wall-trailing code path (100% bit-identical)."""
    walls = _box(0.0, -2.5, 30.0, 2.5) + _box(14.0, 1.9, 16.0, 2.5)
    grid = WallGrid(walls)
    seg = np.array(walls, dtype=np.float64).reshape(-1, 4)
    a, ab = seg[:, :2], seg[:, 2:] - seg[:, :2]

    def cast(origins: np.ndarray, directions: np.ndarray, far: float) -> np.ndarray:
        return cast_rays(grid, origins, directions, far)

    def clearance(points: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(points)
        t = np.clip(((p[:, None] - a[None]) * ab[None]).sum(axis=2) / (ab * ab).sum(axis=1)[None], 0.0, 1.0)
        gap = p[:, None] - (a[None] + t[..., None] * ab[None])
        return np.hypot(gap[..., 0], gap[..., 1]).min(axis=1)

    route = np.array([(1.0, 0.2), (15.0, 0.0), (29.0, -0.3)], dtype=np.float64)
    baseline = follow_walls(route, cast, clearance, body=0.30, offset=0.42, reach=4.5, prefer=1.0, either=True, ramp=1.0, bridge=4.5)
    empty_grid = WallGrid([])
    with_empty_grid = follow_walls(
        route,
        cast,
        clearance,
        body=0.30,
        offset=0.42,
        reach=4.5,
        prefer=1.0,
        either=True,
        ramp=1.0,
        bridge=4.5,
        tactile_cast=lambda o, d, f: cast_rays(empty_grid, o, d, f),
    )
    assert np.array_equal(baseline.points, with_empty_grid.points)
    assert np.array_equal(baseline.follows, with_empty_grid.follows)
    assert np.array_equal(baseline.side, with_empty_grid.side)
    assert np.array_equal(baseline.width, with_empty_grid.width)
    assert np.array_equal(baseline.line, with_empty_grid.line)

    # Also verify NavMeshPlanner route bit-identity before tactile_paths vs after clearing tactile_paths to empty.
    p_base = _make_planner(walls, lane_side="left")
    p_cleared = _make_planner(walls, lane_side="left")
    p_cleared.set_tactile_paths([((0.0, -0.8), (30.0, -0.8))])
    p_cleared.set_tactile_paths([])
    assert p_cleared._tactile_segments.shape == (0, 4)

    cmd = {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=28.5, y=0.0), desired_velocity=0.75)}
    p_base.compute([_cane(agent_factory, 1, 1.5, 0.0)], cmd)
    p_cleared.compute([_cane(agent_factory, 1, 1.5, 0.0)], cmd)
    pts_base = np.array([(w.x, w.y) for w in p_base.get_cached_paths()[1]])
    pts_cleared = np.array([(w.x, w.y) for w in p_cleared.get_cached_paths()[1]])
    assert np.array_equal(pts_base, pts_cleared)


@pytest.mark.parametrize("lane_side", ["none", "left", "right"])
@pytest.mark.parametrize("start_y", [0.0, -0.8, -1.0])
def test_cane_follows_tactile_centerline_at_zero_offset_over_corridor_walls(
    agent_factory: Callable[..., BaseAgent],
    lane_side: str,
    start_y: float,
) -> None:
    """(b) Corridor with walls at y = +-2.5 m and tactile guide at y = -0.8 m: blind_white_cane follows y = -0.8 m
    (offset = 0.0 m, within < 0.05 m) instead of trailing y = +-2.5 m walls at 0.42 m, including when starting on or
    crossing d ~ 0 along the tactile strip."""
    walls = _box(0.0, -2.5, 30.0, 2.5)
    planner = _make_planner(walls, lane_side=lane_side)
    planner.set_tactile_paths(np.array([[0.0, -0.8, 30.0, -0.8]], dtype=np.float64))
    # Tactile strips must never enter physical wall segments.
    assert len(planner._wall_segments) == len(walls)

    cane = _cane(agent_factory, 1, 1.0, start_y)
    goal_y = 0.4 if start_y == -1.0 else start_y  # start_y=-1.0 -> goal_y=+0.4 crosses y=-0.8 diagonally (d ~ 0)
    cmd = {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=29.0, y=goal_y), desired_velocity=0.75)}
    planner.compute([cane], cmd)

    pts = sample(np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]]), 0.05)[0]
    mid = pts[(pts[:, 0] >= 4.0) & (pts[:, 0] <= 26.0)]
    assert len(mid) > 0
    assert np.max(np.abs(mid[:, 1] - (-0.8))) < 0.05


def test_cane_transitions_from_tactile_centerline_to_wall_trailing_when_tactile_ends(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """(c) Corridor where tactile guide runs x = 0..15 m and ends while walls continue x = 0..30 m: cane user follows
    the tactile centerline on x = 0..15 m and transitions cleanly to wall trailing (offset = 0.42 m) on x = 17..28 m."""
    walls = _box(0.0, -2.5, 30.0, 2.5)
    planner = _make_planner(walls, lane_side="none")
    planner.set_tactile_paths([((0.0, -0.8), (15.0, -0.8))])

    cane = _cane(agent_factory, 1, 0.8, -0.8)
    cmd = {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=29.2, y=-2.08), desired_velocity=0.75)}
    planner.compute([cane], cmd)

    pts = sample(np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]]), 0.05)[0]
    on_tactile = pts[(pts[:, 0] >= 1.0) & (pts[:, 0] <= 14.5)]
    on_wall = pts[(pts[:, 0] >= 17.0) & (pts[:, 0] <= 28.0)]
    assert len(on_tactile) > 0 and len(on_wall) > 0
    assert np.max(np.abs(on_tactile[:, 1] - (-0.8))) < 0.05
    # Wall is at y = -2.5 m -> wall trailing offset 0.42 m places walker at y = -2.08 m.
    assert np.max(np.abs(on_wall[:, 1] - (-2.5 + 0.42))) < 0.05


@pytest.mark.parametrize(
    "obstacle_box",
    [
        (14.6, -1.2, 15.4, -0.4),   # directly blocking the y = -0.8 tactile strip
        (14.6, -1.4, 15.4, -0.92),  # directly beside y = -0.8 so clearance on tactile strip is 0.12 m < body
    ],
)
def test_obstacle_blocking_or_near_tactile_stretch_maintains_body_clearance(
    agent_factory: Callable[..., BaseAgent],
    obstacle_box: tuple[float, float, float, float],
) -> None:
    """(d) Obstacle placed near/blocking a tactile stretch (router.clearance < body): route stays clear of the obstacle
    (clearance >= body) without crashing or clipping, and follows the tactile strip before and after the obstacle."""
    walls = _box(0.0, -2.5, 30.0, 2.5) + _box(*obstacle_box)
    planner = _make_planner(walls, lane_side="left")
    planner.set_tactile_paths([((0.0, -0.8), (30.0, -0.8))])

    cane = _cane(agent_factory, 1, 1.0, -0.8)
    body = max(float(cane.params.agent_radius), MIN_BODY_RADIUS) + LANE_WALL_GAP
    assert planner._router is not None
    # Confirm the unshifted tactile stretch x = 14.5..15.5 at y = -0.8 violates body clearance due to the obstacle.
    tac_probe = np.column_stack([np.linspace(14.5, 15.5, 21), np.full(21, -0.8)])
    assert float(planner._router.clearance(tac_probe).min()) < body

    cmd = {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=29.0, y=-0.8), desired_velocity=0.75)}
    planner.compute([cane], cmd)

    pts = sample(np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]]), 0.05)[0]
    ox0, oy0, ox1, oy1 = obstacle_box
    inside_obs = (pts[:, 0] > ox0) & (pts[:, 0] < ox1) & (pts[:, 1] > oy0) & (pts[:, 1] < oy1)
    assert not inside_obs.any()
    assert float(planner._router.clearance(pts).min()) >= body - 5e-3
    before_obs = pts[(pts[:, 0] >= 4.0) & (pts[:, 0] <= 12.0)]
    after_obs = pts[(pts[:, 0] >= 18.0) & (pts[:, 0] <= 26.0)]
    assert np.max(np.abs(before_obs[:, 1] - (-0.8))) < 0.05
    assert np.max(np.abs(after_obs[:, 1] - (-0.8))) < 0.05


def test_set_tactile_paths_service_invalidates_routes_never_adds_walls_and_clears_on_reset(
    rclpy_context: object,
    minimal_scenario: Any,
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """AgentManager `set_tactile_paths` service updates NavMeshPlanner, invalidates cached routes, keeps collision
    walls untouched, validates request lengths, and resets `_tactile_segments` back to `(0, 4)` on `reset`."""
    if rclpy_context is None:
        pytest.skip("rclpy unavailable")
    from tests.integration._helpers import build_manager

    scenario = attrs.evolve(minimal_scenario, modules=attrs.evolve(minimal_scenario.modules, global_planner="navmesh"))
    mgr: Any = build_manager(scenario, node_name="test_tactile_paths_mgr")
    try:
        _verify_set_tactile_paths_service(mgr, agent_factory)
    finally:
        mgr.destroy_node()


def _verify_set_tactile_paths_service(
    mgr: Any,
    agent_factory: Callable[..., BaseAgent],
) -> None:
    walls = _box(0.0, -2.5, 30.0, 2.5)
    from arena_humansim_msgs.srv import AddWalls

    w_req = AddWalls.Request()
    w_req.names = [f"w{idx}" for idx in range(len(walls))]
    w_req.starts = [Point32(x=float(sx), y=float(sy), z=0.0) for (sx, sy), _ in walls]
    w_req.ends = [Point32(x=float(ex), y=float(ey), z=0.0) for _, (ex, ey) in walls]
    mgr._add_walls_callback(w_req, AddWalls.Response())
    wall_count_before = len(mgr._walls)

    cane = _cane(agent_factory, 1, 1.5, 0.0)
    cmd = {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=28.5, y=0.0), desired_velocity=0.75)}
    mgr._global_planner.compute([cane], cmd)
    pts_wall = sample(np.array([(w.x, w.y) for w in mgr._global_planner.get_cached_paths()[1]]), 0.05)[0]
    assert np.max(np.abs(np.abs(pts_wall[(pts_wall[:, 0] >= 6.0) & (pts_wall[:, 0] <= 24.0), 1]) - (2.5 - 0.42))) < 0.05

    # Mismatched request arrays are rejected cleanly.
    bad_req = SetTactilePaths.Request()
    bad_req.names = ["t0", "t1"]
    bad_req.starts = [Point32(x=0.0, y=-0.8, z=0.0)]
    bad_req.ends = [Point32(x=30.0, y=-0.8, z=0.0)]
    bad_res = mgr._set_tactile_paths_callback(bad_req, SetTactilePaths.Response())
    assert not bad_res.success

    # Valid SetTactilePaths request updates planner, invalidates cached route, and never adds collision walls.
    t_req = SetTactilePaths.Request()
    t_req.names = ["concourse_strip"]
    t_req.starts = [Point32(x=0.0, y=-0.8, z=0.0)]
    t_req.ends = [Point32(x=30.0, y=-0.8, z=0.0)]
    t_res = mgr._set_tactile_paths_callback(t_req, SetTactilePaths.Response())
    assert t_res.success
    assert len(mgr._walls) == wall_count_before
    assert len(mgr._global_planner._wall_segments) == wall_count_before
    assert mgr._global_planner._tactile_segments.shape == (1, 4)
    assert 1 not in mgr._global_planner.get_cached_paths()

    mgr._global_planner.compute([cane], cmd)
    pts_tac = sample(np.array([(w.x, w.y) for w in mgr._global_planner.get_cached_paths()[1]]), 0.05)[0]
    assert np.max(np.abs(pts_tac[(pts_tac[:, 0] >= 6.0) & (pts_tac[:, 0] <= 24.0), 1] - (-0.8))) < 0.05

    # Hard reset clears _tactile_segments back to empty (0, 4).
    r_req = ResetSimulation.Request(soft=False)
    mgr._reset_callback(r_req, ResetSimulation.Response())
    assert mgr._tactile_segments.shape == (0, 4)
    assert mgr._global_planner._tactile_segments.shape == (0, 4)


def test_90_degree_l_bend_tactile_path_tracks_true_corner_vertex(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """[P1-5a] A 90-degree L-bend tactile path offset from the inner wall corner synthesizes the true 90-degree tactile
    corner intersection vertex and tracks the L-turn within < 0.08 m without cutting a 45-degree diagonal chord."""
    # 4 m wide L-bend corridor: horizontal arm x in [0, 20], y in [-2, 2]; vertical arm x in [16, 20], y in [-2, 20].
    # Inner wall corner is at (16.0, 2.0); centerline tactile L-turn corner is at (18.0, 0.0).
    l_walls: list[Segment] = [
        ((0.0, -2.0), (20.0, -2.0)),
        ((20.0, -2.0), (20.0, 20.0)),
        ((20.0, 20.0), (16.0, 20.0)),
        ((16.0, 20.0), (16.0, 2.0)),
        ((16.0, 2.0), (0.0, 2.0)),
        ((0.0, 2.0), (0.0, -2.0)),
    ]
    planner = _make_planner(l_walls, lane_side="left")
    planner.set_tactile_paths([((1.0, 0.0), (18.0, 0.0)), ((18.0, 0.0), (18.0, 19.0))])

    cane = _cane(agent_factory, 1, 2.0, 0.0)
    cmd = {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=18.0, y=18.0), desired_velocity=0.75)}
    planner.compute([cane], cmd)

    raw_pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]])
    assert float(np.hypot(raw_pts[:, 0] - 18.0, raw_pts[:, 1] - 0.0).min()) < 0.08

    pts = sample(raw_pts, 0.05)[0]
    in_bend = pts[(pts[:, 0] >= 4.0) & (pts[:, 1] <= 16.0)]
    assert len(in_bend) > 0
    # Distance to the L-shaped tactile polyline (1,0)->(18,0)->(18,19) stays < 0.08 m right through the corner!
    d_horiz = np.where(in_bend[:, 0] <= 18.0, np.abs(in_bend[:, 1] - 0.0), np.hypot(in_bend[:, 0] - 18.0, in_bend[:, 1] - 0.0))
    d_vert = np.where(in_bend[:, 1] >= 0.0, np.abs(in_bend[:, 0] - 18.0), np.hypot(in_bend[:, 0] - 18.0, in_bend[:, 1] - 0.0))
    assert float(np.minimum(d_horiz, d_vert).max()) < 0.08
