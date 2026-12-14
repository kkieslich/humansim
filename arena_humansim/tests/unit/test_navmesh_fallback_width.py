"""A walker with no way at its planning clearance (radius plus the clearance margin) falls back to the inflation radius,
and takes the way with the least length closer than its planning clearance to a wall (`NavMeshPlanner._fallback`), not
the one that is a little shorter. Before, the fallback picked by length and lanes alone: on office_1 a wheelchair's
two ways into the east desks, a door with about 5 m below its 1.2 m and an aisle with 12-17 m, were priced within a few
per cent, and an object near either one tipped wheelchairs from one to the other.

Two halls joined by a south corridor 1.1 m wide and 10 m long, and a north corridor 3 m wide with a door 1.1 m wide in a
wall without thickness. A wheelchair (0.325 m, planning clearance 0.6 m: 1.2 m) fits neither way at that clearance; an
adult (0.25 m: 1.0 m) fits both."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import attrs
import numpy as np
import pytest
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.global_planner.navmesh import NavMeshPlanner

WALLS = [
    # outline: west hall, south corridor (y 1.0-2.1), east hall, north corridor (y 8-11)
    ((0.0, 0.0), (6.0, 0.0)),
    ((6.0, 0.0), (6.0, 1.0)),
    ((6.0, 1.0), (16.0, 1.0)),
    ((16.0, 1.0), (16.0, 0.0)),
    ((16.0, 0.0), (22.0, 0.0)),
    ((22.0, 0.0), (22.0, 12.0)),
    ((22.0, 12.0), (16.0, 12.0)),
    ((16.0, 12.0), (16.0, 11.0)),
    ((16.0, 11.0), (6.0, 11.0)),
    ((6.0, 11.0), (6.0, 12.0)),
    ((6.0, 12.0), (0.0, 12.0)),
    ((0.0, 12.0), (0.0, 0.0)),
    # the block between the corridors
    ((6.0, 2.1), (16.0, 2.1)),
    ((16.0, 2.1), (16.0, 8.0)),
    ((16.0, 8.0), (6.0, 8.0)),
    ((6.0, 8.0), (6.0, 2.1)),
    # the door across the north corridor, 1.1 m wide
    ((11.0, 8.0), (11.0, 9.7)),
    ((11.0, 10.8), (11.0, 11.0)),
]
#: between the two ways: the south one a few per cent shorter
START, TARGET = (3.0, 5.0), (19.0, 5.0)
#: on the south corridor's axis
AXIS = ((3.0, 1.6), (19.0, 1.6))
WHEELCHAIR, ADULT = 0.325, 0.25


def _box(x: float, y: float, half: float = 0.25) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    ring = [(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)]
    return list(zip(ring, ring[1:] + ring[:1], strict=True))


def _route(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]], radius: float, walls: list | None = None, start: tuple[float, float] = START, target: tuple[float, float] = TARGET) -> np.ndarray:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25)
    planner.set_walls(walls or WALLS)
    agent = agent_factory(agent_id=1, x=start[0], y=start[1])
    agent.params = attrs.evolve(agent.params, agent_radius=radius)
    planner.compute([agent], commands_factory(agent_ids=[1], target=target))
    path = planner.get_cached_paths()[1]
    assert (path[-1].x, path[-1].y) == pytest.approx(target)
    return np.array([(w.x, w.y) for w in path])


def _way(route: np.ndarray) -> str:
    """Which corridor the route runs through, from points every 0.1 m along it between the halls."""
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(route, axis=0).T))])
    at = np.arange(0.0, along[-1], 0.1)
    points = np.column_stack([np.interp(at, along, route[:, 0]), np.interp(at, along, route[:, 1])])
    middle = points[(points[:, 0] > 7.0) & (points[:, 0] < 15.0)]
    assert len(middle)
    return "north" if (middle[:, 1] > 8.0).all() else "south" if (middle[:, 1] < 2.1).all() else "both"


def test_the_corridors_are_narrower_than_a_wheelchairs_planning_clearance_and_wider_than_an_adults() -> None:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25)
    planner.set_walls(WALLS)
    assert 2.0 * planner.clearance_for(WHEELCHAIR) > 1.1 > 2.0 * planner.clearance_for(ADULT)


def test_a_wheelchair_with_no_way_at_its_planning_clearance_takes_the_way_with_the_least_of_it_too_narrow(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """The south way is about 0.7 m shorter, but all 10 m of its corridor are too narrow for a wheelchair, of the north
    way only the door."""
    assert _way(_route(agent_factory, commands_factory, WHEELCHAIR)) == "north"


def test_an_adult_that_fits_both_ways_takes_the_shorter(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """On the south corridor's axis: 16 m straight through it, or about 27 m round by the door."""
    assert _way(_route(agent_factory, commands_factory, ADULT, start=AXIS[0], target=AXIS[1])) == "south"


@pytest.mark.parametrize("box", [(4.6, 9.4), (4.6, 2.6), (17.4, 9.4), (17.4, 2.6)])
def test_an_object_beside_either_way_does_not_tip_a_wheelchair_into_the_other(box: tuple[float, float], agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """A box near either corridor's mouth makes that way a little longer; it changes neither way's length too narrow."""
    assert _way(_route(agent_factory, commands_factory, WHEELCHAIR, WALLS + _box(*box))) == "north"


def test_a_way_with_less_of_it_too_narrow_is_taken_however_much_longer(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """On the south corridor's axis: 16 m straight through it, or about 27 m round by the door."""
    route = _route(agent_factory, commands_factory, WHEELCHAIR, start=AXIS[0], target=AXIS[1])
    assert _way(route) == "north"
