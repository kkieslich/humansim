"""Keep right through the turn at a tee (the g1_tee_a junction: a 12 m corridor with a row of pillars either side of
its middle, an 8 m branch north). Those turning left into the branch take the wide side of the junction, entering the
branch on their own side, and leave the inner corner to those coming out of the branch, for whom it is the right-hand
corner. A long-cane user trails only the wall on its own side and crosses the open floor where its turn leaves that
wall; it never trails a pillar. Keep-right convention: Moussaid et al. 2009; for cane users plans/CANE_ENCOUNTERS.md R8
(Osaka City tactile block guideline, NFB)."""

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
OFFSET, REACH = 0.42, 4.5
#: the branch's inner corners, west and east
WEST_CORNER, EAST_CORNER = (36.0, 6.0), (44.0, 6.0)
#: a pillar standing 1.05 m in front of the south wall, east of the junction
NEAR_WALL = (60.0, -4.6)


def _ring(cx: float, cy: float, r: float = 0.35, n: int = 24) -> list[Segment]:
    pts = [(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def _tee() -> list[Segment]:
    outline = [(0.0, -6.0), (0.0, 6.0), (36.0, 6.0), (36.0, 40.0), (44.0, 40.0), (44.0, 6.0), (80.0, 6.0), (80.0, -6.0)]
    walls = list(zip(outline, outline[1:] + outline[:1], strict=True))
    for x in range(10, 80, 10):
        walls += _ring(float(x), 3.025) + _ring(float(x), -3.025)
    return walls + _ring(*NEAR_WALL)


def _planner() -> NavMeshPlanner:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="right", lane_weight=LANE_WEIGHT)
    planner.set_walls(_tee())
    planner.set_timing(0.05, 8.0)
    return planner


def _walker(kind: str, agent_factory: Callable[..., BaseAgent], aid: int, at: tuple[float, float]) -> BaseAgent:
    agent = agent_factory(agent_id=aid, x=at[0], y=at[1])
    if kind == "cane":
        agent.params = attrs.evolve(agent.params, agent_radius=0.25, wall_trailing=WallTrailing(offset=OFFSET, reach=REACH))
    elif kind == "wheelchair":
        agent.params = attrs.evolve(agent.params, agent_radius=0.325, locomotion=SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading"), footprint_length=1.1))
    else:
        agent.params = attrs.evolve(agent.params, agent_radius=0.25)
    return agent


def _routes(kind: str, legs: list[tuple[tuple[float, float], tuple[float, float]]], agent_factory: Callable[..., BaseAgent]) -> list[np.ndarray]:
    planner = _planner()
    agents = [_walker(kind, agent_factory, aid, start) for aid, (start, _) in enumerate(legs, 1)]
    cmds = {aid: HighLevelCommand(agent_id=aid, type=CommandType.NAVIGATE, target_pose=Pose2D(x=goal[0], y=goal[1]), desired_velocity=1.0) for aid, (_, goal) in enumerate(legs, 1)}
    planner.compute(agents, cmds)
    paths = planner.get_cached_paths()
    return [sample(np.array([(w.x, w.y) for w in paths[aid]]), 0.1)[0] for aid in range(1, len(legs) + 1)]


def _gap(route: np.ndarray, corner: tuple[float, float]) -> float:
    return float(np.hypot(route[:, 0] - corner[0], route[:, 1] - corner[1]).min())


def _enters_at(route: np.ndarray, y: float) -> float:
    """Where the route first crosses the line `y` going north."""
    k = int(np.flatnonzero(route[:, 1] >= y)[0])
    return float(route[k, 0])


@pytest.mark.parametrize("kind", ["adult", "wheelchair", "cane"])
def test_left_turners_into_the_branch_take_the_wide_side_and_right_turners_the_inner_corner(kind: str, agent_factory: Callable[..., BaseAgent]) -> None:
    """From the west into the branch is a left turn: it enters the branch on its east half and keeps well off the west
    inner corner, which those coming out of the branch and turning west (right) go round."""
    into, out_of = _routes(kind, [((5.0, 0.0), (40.0, 35.0)), ((40.0, 35.0), (5.0, 0.0))], agent_factory)
    assert _enters_at(into, 10.0) > 40.0
    assert _gap(into, WEST_CORNER) > 2.5
    assert _gap(out_of, WEST_CORNER) < 1.5
    # the right turner from the east, symmetric: it takes the east inner corner
    (east_in,) = _routes(kind, [((75.0, 0.0), (40.0, 35.0))], agent_factory)
    assert _gap(east_in, EAST_CORNER) < 1.5


def test_a_cane_trails_only_the_wall_on_its_own_side_however_far_across(agent_factory: Callable[..., BaseAgent]) -> None:
    """In the 12 m corridor both through-routes trail their own walls, 6 m off the lane line: east on the south wall,
    west on the north wall, and the westbound one crosses the branch's 8 m mouth straight along its wall's line. The
    one turning left into the branch trails the south wall past the mouth, crosses the junction straight to the
    branch's east wall, its own there, and never trails the north wall."""
    east, west, into = _routes("cane", [((5.0, 0.0), (75.0, 0.0)), ((75.0, 0.0), (5.0, 0.0)), ((5.0, 0.0), (40.0, 35.0))], agent_factory)
    assert east[(east[:, 0] > 15.0) & (east[:, 0] < 55.0)][:, 1] == pytest.approx(-6.0 + OFFSET, abs=0.02)
    assert west[(west[:, 0] > 15.0) & (west[:, 0] < 65.0)][:, 1] == pytest.approx(6.0 - OFFSET, abs=0.02)
    assert into[(into[:, 0] > 15.0) & (into[:, 0] < 34.0)][:, 1] == pytest.approx(-6.0 + OFFSET, abs=0.02)
    assert into[(into[:, 1] > 14.0) & (into[:, 1] < 30.0)][:, 0] == pytest.approx(44.0 - OFFSET, abs=0.02)
    assert into[:, 1].max() > 30.0
    assert (into[into[:, 0] < 34.0][:, 1] <= 0.0).all()


def test_a_cane_passes_a_pillar_in_front_of_its_wall_along_the_wall_and_never_trails_a_pillar(agent_factory: Callable[..., BaseAgent]) -> None:
    """A pillar 1.05 m in front of the south wall hides the wall from the route's rays for a metre: the cane goes on
    along the wall's line behind it, where it fits, and comes no closer to any pillar than a wall's offset would put it
    from the wall."""
    (east,) = _routes("cane", [((5.0, 0.0), (75.0, 0.0))], agent_factory)
    assert east[(east[:, 0] > NEAR_WALL[0] - 3.0) & (east[:, 0] < NEAR_WALL[0] + 3.0)][:, 1] == pytest.approx(-6.0 + OFFSET, abs=0.02)
    pillars = [(float(x), y) for x in range(10, 80, 10) for y in (3.025, -3.025)] + [NEAR_WALL]
    assert min(_gap(east, pillar) for pillar in pillars) > 0.35 + OFFSET + 0.1
