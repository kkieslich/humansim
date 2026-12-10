"""Unit regression tests for long-cane shoreline trailing past free-standing pillar rings and narrow doorways (#217)."""

from __future__ import annotations

import math
from collections.abc import Callable

import attrs
import numpy as np
import pytest
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS, SampledLocomotion, WallTrailing
from arena_humansim.global_planner import LANE_WEIGHT
from arena_humansim.global_planner.navmesh import NavMeshPlanner
from arena_humansim.global_planner.wall_following import sample
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D

Segment = tuple[tuple[float, float], tuple[float, float]]


def _box(x0: float, y0: float, x1: float, y1: float) -> list[Segment]:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def _ring(cx: float, cy: float, r: float, n: int = 16) -> list[Segment]:
    pts = [(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def _decision5_neck_walls() -> list[Segment]:
    """Exact geometry from NECK_TRACES_FOR_HUMANSIM.json (syn_straight layout 71b7ea91)."""
    segs: list[Segment] = [
        ((115.0, -5.0), (155.0, -5.0)),
        ((115.0, 5.0), (155.0, 5.0)),
        ((115.0, -5.0), (115.0, 5.0)),
        ((155.0, -5.0), (155.0, 5.0)),
    ]
    segs += _box(130.75, -4.49, 131.75, -3.29)
    segs += _box(131.75, -4.49, 132.75, -3.29)
    segs += _box(130.86, -4.94, 131.64, -4.53)
    segs += _box(131.86, -4.94, 132.64, -4.53)
    segs += _ring(133.5, -2.25, 0.35, n=16)
    return segs


def _make_planner(walls: list[Segment]) -> NavMeshPlanner:
    planner = NavMeshPlanner(
        inflation_radius=0.38,
        comfort_radius=0.6,
        clearance_margin=0.25,
        lane_side="left",
        lane_weight=LANE_WEIGHT,
    )
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)
    return planner


def _cane(agent_factory: Callable[..., BaseAgent], aid: int, x: float, y: float) -> BaseAgent:
    ag = agent_factory(agent_id=aid, x=x, y=y)
    ag.params = attrs.evolve(ag.params, agent_radius=0.25, wall_trailing=WallTrailing(offset=0.42, reach=4.5))
    return ag


def test_long_cane_route_bypasses_dock_pillar_neck_without_trailing_pillar_ring(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    planner = _make_planner(_decision5_neck_walls())
    # Guide grid keeps only the 40x10 m concourse perimeter (4 segments), excluding pillar + detached docks/chargers.
    assert len(planner._guide_rays().segments) == 4

    westbound = _cane(agent_factory, 1, 148.0, -4.2)
    eastbound = _cane(agent_factory, 2, 120.0, -4.2)
    cmds = {
        1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=120.0, y=-4.2), desired_velocity=0.75),
        2: HighLevelCommand(agent_id=2, type=CommandType.NAVIGATE, target_pose=Pose2D(x=148.0, y=-4.2), desired_velocity=0.75),
    }
    planner.compute([westbound, eastbound], cmds)

    assert planner._router is not None
    for aid in (1, 2):
        pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[aid]])
        dense = sample(pts, 0.05)[0]
        assert planner._router.clearance(dense).min() >= 0.30 - 5e-3
        # Trails south_wall (y = -5 + 0.42 = -4.58) away from the dock+pillar obstacle cluster
        far_east = dense[(dense[:, 0] >= 139.0) & (dense[:, 0] <= 145.0)]
        assert len(far_east) > 0
        if aid == 1:
            assert far_east[:, 1] == pytest.approx(-5.0 + 0.42, abs=0.05)
        # Never threads through the 0.905 m dock-pillar neck around (133.0, -2.9)
        at_pillar_x = dense[(dense[:, 0] >= 133.1) & (dense[:, 0] <= 133.9)]
        assert len(at_pillar_x) > 0
        assert at_pillar_x[:, 1].min() > -1.90, f"agent {aid} routed below pillar north face: {at_pillar_x}"


def test_colonnade_pillars_in_open_hall_are_never_trailed(agent_factory: Callable[..., BaseAgent]) -> None:
    segs: list[Segment] = _box(0.0, -10.0, 40.0, 10.0)
    for px in (10.0, 13.5, 17.0, 20.5, 24.0):
        segs += _ring(px, 1.5, 0.35, n=16)
    planner = _make_planner(segs)
    cane = _cane(agent_factory, 1, 2.0, 0.0)
    planner.compute([cane], {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=38.0, y=0.0), desired_velocity=0.75)})
    pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]])
    # Both hall walls are 10 m away (> reach=4.5 m), and the colonnade pillars at y=1.5 are non-guide rings -> straight route!
    assert np.abs(pts[:, 1]).max() < 0.05


def test_narrow_bulkhead_doorway_has_no_pre_door_camel_hump_and_preserves_other_types(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """reading_corridor geometry: 1.5 m doorway at x=26, y in [19.25, 20.75] into a 4 m corridor y in [18, 22]."""
    segs: list[Segment] = [
        ((10.0, 14.0), (26.0, 14.0)),
        ((10.0, 26.0), (26.0, 26.0)),
        ((10.0, 14.0), (10.0, 26.0)),
        ((26.0, 14.0), (26.0, 19.25)),
        ((26.0, 20.75), (26.0, 26.0)),
        ((26.0, 18.0), (42.0, 18.0)),
        ((26.0, 22.0), (42.0, 22.0)),
        ((42.0, 18.0), (42.0, 22.0)),
    ]
    planner = _make_planner(segs)
    cane = _cane(agent_factory, 1, 16.0, 20.0)
    adult = agent_factory(agent_id=2, x=16.0, y=20.0)
    chair = agent_factory(agent_id=3, x=16.0, y=20.0)
    chair.params = attrs.evolve(
        chair.params,
        agent_radius=0.325,
        locomotion=SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading")),
    )
    goal = Pose2D(x=38.0, y=20.0)
    cmds = {aid: HighLevelCommand(agent_id=aid, type=CommandType.NAVIGATE, target_pose=goal, desired_velocity=0.8) for aid in (1, 2, 3)}
    planner.compute([cane, adult, chair], cmds)

    cane_pts = sample(np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]]), 0.05)[0]
    # In the 12 m hall the cane keeps its lane (north) half; through the mouth it keeps the north jamb's clearance
    # (20.75 - 0.30 = 20.45) with no camel-back overshoot
    before_door = cane_pts[(cane_pts[:, 0] >= 25.0) & (cane_pts[:, 0] <= 26.0)]
    assert len(before_door) and before_door[:, 1].max() <= 20.75 - 0.30 + 1e-2
    in_corridor = cane_pts[(cane_pts[:, 0] >= 30.0) & (cane_pts[:, 0] <= 35.0)]
    assert in_corridor[:, 1] == pytest.approx(22.0 - 0.42, abs=0.03)

    # Adult and wheelchair trajectories are unaffected by _guide_rays
    adult_pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[2]])
    chair_pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[3]])
    assert len(adult_pts) >= 2 and len(chair_pts) >= 2


def test_closed_interior_pillar_rings_0p7m_and_1p2m_are_excluded_from_guide_rays() -> None:
    """Closed 0.7 m x 0.7 m and 1.2 m x 1.2 m interior pillar loops (both polygonal rings and rectangular columns,
    even with sub-2 cm endpoint jitter across quantization boundaries) have zero free open ends and are excluded."""
    outer = _box(0.0, -6.0, 30.0, 6.0)
    pillar_0p7_ring = _ring(8.0, 0.0, 0.35, n=24)
    pillar_1p2_ring = _ring(15.0, 0.5, 0.60, n=24)
    # Square 1.2 m x 1.2 m column with a 9 mm seam split across a 0.02 m rounding boundary (19.996 vs 20.005).
    pillar_1p2_box: list[Segment] = [
        ((20.005, -0.6), (21.2, -0.6)),
        ((21.2, -0.6), (21.2, 0.6)),
        ((21.2, 0.6), (20.0, 0.6)),
        ((20.0, 0.6), (19.996, -0.6)),
    ]
    planner = _make_planner(outer + pillar_0p7_ring + pillar_1p2_ring + pillar_1p2_box)
    # Only the 4 outer room walls remain in _guide_rays; all three closed interior pillars are excluded.
    assert len(planner._guide_rays().segments) == 4


def test_2p4m_corridor_partition_wall_between_two_doorways_is_retained_in_guide_rays(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """A legitimate 2.4 m straight corridor partition wall segment between two open 1.5 m doorways has two free open
    ends (not a closed loop) and MUST be retained in _guide_rays and trailed as a shoreline guide wall."""
    # Outer building shell (y in [-8, +2]) so north side is open room space; south corridor wall is far at y = -8,
    # while the north side of the corridor at y = -1.5 has a 2.4 m doorway-to-doorway partition segment x in [8.8, 11.2]
    # flanked by two doorways x in [7.3, 8.8] and x in [11.2, 12.7], plus longer flanking walls.
    outer = _box(0.0, -8.0, 20.0, 4.0)
    west_flank: Segment = ((0.0, -1.5), (7.3, -1.5))
    short_partition_2p4m: Segment = ((8.8, -1.5), (11.2, -1.5))
    east_flank: Segment = ((12.7, -1.5), (20.0, -1.5))

    planner = _make_planner([*outer, west_flank, short_partition_2p4m, east_flank])
    guide_segs = planner._guide_rays().segments
    # All 4 outer segments + west_flank + short_partition_2p4m + east_flank = 7 segments retained!
    assert len(guide_segs) == 7
    assert any(math.isclose(float(s[0]), 8.8, abs_tol=1e-6) and math.isclose(float(s[1]), -1.5, abs_tol=1e-6) and math.isclose(float(s[2]), 11.2, abs_tol=1e-6) and math.isclose(float(s[3]), -1.5, abs_tol=1e-6) for s in guide_segs)

    # Verify a blind_white_cane walker heading eastbound (lane side left: the partition's side of the corridor) trails the
    # 2.4 m partition at y = -1.5 - 0.42 = -1.92.
    cane = _cane(agent_factory, 1, 1.5, -1.92)
    planner.compute(
        [cane],
        {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=18.5, y=-1.92), desired_velocity=0.75)},
    )
    pts = sample(np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]]), 0.05)[0]
    along_partition = pts[(pts[:, 0] >= 9.3) & (pts[:, 0] <= 10.7)]
    assert len(along_partition) > 0
    assert along_partition[:, 1] == pytest.approx(-1.5 - 0.42, abs=0.04)


def test_open_elevator_u_cabin_and_internal_divider_kiosk_are_excluded_from_guide_rays(
    agent_factory: Callable[..., BaseAgent],
) -> None:
    """[P1-5b] Compact detached open 3-wall elevator U-cabins (2.0 x 2.0 m, free_ends=2) and <= 3.5 m closed kiosks
    containing internal divider segments are excluded from _guide_rays, while open hall cane routes stay straight."""
    outer = _box(0.0, -10.0, 40.0, 10.0)
    # 2.0 x 2.0 m 3-wall open elevator U-cabin (__mech/elevator:*) opening south at y = 1.2:
    elevator_u_cabin: list[Segment] = [
        ((10.0, 1.2), (10.0, 3.2)),
        ((10.0, 3.2), (12.0, 3.2)),
        ((12.0, 3.2), (12.0, 1.2)),
    ]
    # 2.0 x 1.5 m closed kiosk containing both a 0.8 m and a 1.6 m internal divider segment:
    kiosk_box = _box(22.0, 1.2, 24.0, 2.7)
    kiosk_dividers: list[Segment] = [((22.6, 1.95), (23.4, 1.95)), ((22.2, 1.6), (23.8, 1.6))]
    # Freestanding 1.0 m sign board (< MIN_RUN = 1.5 m):
    short_sign: list[Segment] = [((30.0, 1.5), (31.0, 1.5))]

    planner = _make_planner([*outer, *elevator_u_cabin, *kiosk_box, *kiosk_dividers, *short_sign])
    # Only the 4 outer hall perimeter walls remain in _guide_rays.
    assert len(planner._guide_rays().segments) == 4

    cane = _cane(agent_factory, 1, 2.0, 0.0)
    planner.compute([cane], {1: HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=38.0, y=0.0), desired_velocity=0.75)})
    pts = np.array([(w.x, w.y) for w in planner.get_cached_paths()[1]])
    assert np.abs(pts[:, 1]).max() < 0.05
