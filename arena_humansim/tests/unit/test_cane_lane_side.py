"""Long-cane users keep to the crowd's side by the wall they trail, not by a lane line across open floor: they plan
without lane costs (`NavMeshPlanner._keeps_lanes`) and `follow_walls` takes the lane-side wall of a two-way corridor
where it can be reached without leaving the walls' reach."""

from __future__ import annotations

from collections.abc import Callable

import attrs
import numpy as np
import pytest
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import WallTrailing
from arena_humansim.global_planner import LANE_WEIGHT
from arena_humansim.global_planner.navmesh import NavMeshPlanner
from arena_humansim.global_planner.wall_following import sample
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D

Segment = tuple[tuple[float, float], tuple[float, float]]
OFFSET, REACH = 0.42, 4.5
#: an 8 m hall running north from y = -8 to 20, a 2 m corridor leaving its west wall at y in [-2, 0] (the
#: trailing-corner world, without the box)
HALL: list[Segment] = [
    ((0.0, 0.0), (0.0, 20.0)),
    ((0.0, 0.0), (-12.0, 0.0)),
    ((-12.0, -2.0), (0.0, -2.0)),
    ((0.0, -2.0), (0.0, -8.0)),
    ((0.0, -8.0), (8.0, -8.0)),
    ((8.0, -8.0), (8.0, 20.0)),
    ((0.0, 20.0), (8.0, 20.0)),
    ((-12.0, 0.0), (-12.0, -2.0)),
]
#: an 8 m wide L-bend: east leg y in [-4, 4] up to x = 44, north leg x in [36, 44] up to y = 44
BEND: list[Segment] = list(zip([(0.0, -4.0), (44.0, -4.0), (44.0, 44.0), (36.0, 44.0), (36.0, 4.0), (0.0, 4.0)], [(44.0, -4.0), (44.0, 44.0), (36.0, 44.0), (36.0, 4.0), (0.0, 4.0), (0.0, -4.0)], strict=True))


def _planner(walls: list[Segment], side: str) -> NavMeshPlanner:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side=side, lane_weight=LANE_WEIGHT)
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)
    return planner


def _canes(planner: NavMeshPlanner, agent_factory: Callable[..., BaseAgent], legs: list[tuple[tuple[float, float], tuple[float, float]]]) -> list[np.ndarray]:
    agents: list[BaseAgent] = []
    cmds = {}
    for aid, (start, goal) in enumerate(legs, 1):
        cane = agent_factory(agent_id=aid, x=start[0], y=start[1])
        cane.params = attrs.evolve(cane.params, agent_radius=0.25, wall_trailing=WallTrailing(offset=OFFSET, reach=REACH))
        agents.append(cane)
        cmds[aid] = HighLevelCommand(agent_id=aid, type=CommandType.NAVIGATE, target_pose=Pose2D(x=goal[0], y=goal[1]), desired_velocity=0.75)
    planner.compute(agents, cmds)
    paths = planner.get_cached_paths()
    return [sample(np.array([(w.x, w.y) for w in paths[aid]]), 0.1)[0] for aid in range(1, len(legs) + 1)]


def _wall_distance(points: np.ndarray, walls: list[Segment]) -> np.ndarray:
    seg = np.array(walls, dtype=np.float64)
    a, ab = seg[:, 0], seg[:, 1] - seg[:, 0]
    t = np.clip(((points[:, None] - a[None]) * ab[None]).sum(axis=2) / (ab * ab).sum(axis=1)[None], 0.0, 1.0)
    gap = points[:, None] - (a[None] + t[..., None] * ab[None])
    return np.hypot(gap[..., 0], gap[..., 1]).min(axis=1)


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_cane_heading_for_a_side_corridor_trails_the_wall_it_leaves_by_whatever_the_lane_side(side: str, agent_factory: Callable[..., BaseAgent]) -> None:
    """South down the hall to the west corridor: the west wall leads there. Keeping the lane side by the east wall
    would mean crossing the hall's floor to the corridor's mouth."""
    (route,) = _canes(_planner(HALL, side), agent_factory, [((3.0, 18.0), (-11.0, -1.0))])
    in_hall = route[(route[:, 1] > 1.0) & (route[:, 1] < 14.0)]
    assert in_hall[:, 0] == pytest.approx(OFFSET, abs=0.05)
    left_start = np.hypot(route[:, 0] - 3.0, route[:, 1] - 18.0) > 3.0
    assert _wall_distance(route[left_start], HALL).max() <= 1.0


def test_canes_both_ways_round_an_8m_bend_trail_their_own_lane_side_walls(agent_factory: Callable[..., BaseAgent]) -> None:
    """Keep left: eastbound-then-north trails the inner walls, southbound-then-west the outer ones, though the outer
    wall lies beyond the reach of the inner-hugging route; neither gets further from the walls than half the width."""
    planner = _planner(BEND, "left")
    out, back = _canes(planner, agent_factory, [((3.0, 0.0), (40.0, 41.0)), ((40.0, 41.0), (3.0, 0.0))])
    assert out[(out[:, 0] > 10.0) & (out[:, 0] < 30.0)][:, 1] == pytest.approx(4.0 - OFFSET, abs=0.05)
    assert out[(out[:, 1] > 12.0) & (out[:, 1] < 34.0)][:, 0] == pytest.approx(36.0 + OFFSET, abs=0.05)
    assert back[(back[:, 1] > 12.0) & (back[:, 1] < 34.0)][:, 0] == pytest.approx(44.0 - OFFSET, abs=0.05)
    assert back[(back[:, 0] > 10.0) & (back[:, 0] < 30.0)][:, 1] == pytest.approx(-4.0 + OFFSET, abs=0.05)
    for route in (out, back):
        assert _wall_distance(route, BEND).max() <= 4.0 + 1e-6


def test_canes_plan_on_lane_free_routers_and_others_keep_the_lanes(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(BEND, "left")
    _canes(planner, agent_factory, [((3.0, 0.0), (40.0, 41.0))])
    assert not planner._keeps_lanes(1)
    assert planner._keeps_lanes(9)
    clearance = planner.clearance_for(0.25)
    assert planner._router_for(clearance, lanes=False)._lane_weight == 0.0
    assert planner._router_for(clearance)._lane_weight == LANE_WEIGHT
    assert planner._router_for(clearance, lanes=False) is planner._router_for(clearance, lanes=False)
    none = _planner(BEND, "none")
    assert none._router_for(clearance, lanes=False) is none._router_for(clearance)
