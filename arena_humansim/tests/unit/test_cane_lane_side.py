"""Long-cane users keep to the crowd's side: their routes keep the lanes as everyone's do, and where the crowd keeps
lanes their cane trails only the wall on their own side (`follow_walls`, `lanes`; plans/CANE_ENCOUNTERS.md R8), however
far across the corridor it lies. Where their turn leaves that wall, they cross the open floor straight to the next."""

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


@pytest.mark.parametrize(("side", "x"), [("right", OFFSET), ("left", 8.0 - OFFSET)])
def test_a_cane_heading_for_a_side_corridor_trails_its_own_side_s_wall_and_crosses_where_its_turn_leaves_it(side: str, x: float, agent_factory: Callable[..., BaseAgent]) -> None:
    """South down the hall to the west corridor. Keeping right, the west wall is its own and leads there. Keeping left,
    its own is the east wall, the west one the other direction's: it trails the east wall and, where its turn leaves
    it, crosses the hall's floor straight to the corridor's mouth, and then keeps the corridor's south wall."""
    (route,) = _canes(_planner(HALL, side), agent_factory, [((3.0, 18.0), (-11.0, -1.0))])
    in_hall = route[(route[:, 1] > 4.0) & (route[:, 1] < 14.0)]
    assert in_hall[:, 0] == pytest.approx(x, abs=0.05)
    in_corridor = route[(route[:, 0] > -9.0) & (route[:, 0] < -2.0)]
    assert in_corridor[:, 1] == pytest.approx(-OFFSET if side == "right" else -2.0 + OFFSET, abs=0.05)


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


def test_canes_plan_on_the_lane_routers_and_find_their_way_round_corners_by_the_wall(agent_factory: Callable[..., BaseAgent]) -> None:
    """Every router keeps the lanes; a cane user trails walls (`_trails`), so it takes no corner as a gate."""
    planner = _planner(BEND, "left")
    _canes(planner, agent_factory, [((3.0, 0.0), (40.0, 41.0))])
    assert planner._trails(1)
    assert not planner._trails(9)
    assert planner._router_for(planner.clearance_for(0.25))._lane_weight == LANE_WEIGHT
