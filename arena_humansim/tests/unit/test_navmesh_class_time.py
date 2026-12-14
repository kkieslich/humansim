"""Routes are priced by the time a walker of the same body class took there (`NavMeshPlanner._paced_router`, `Paces`):
where wheelchairs crept through a narrow corridor, the next wheelchair takes the other way, while adults, who walked it
at their speed, keep the short one; where no walker of a class walked, the crowd's density prices the way as before."""

from __future__ import annotations

from collections.abc import Callable

import attrs
import numpy as np
import pytest

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS, SampledLocomotion
from arena_humansim.global_planner.navmesh import NavMeshPlanner
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D

DT = 0.25
#: two halls joined by two corridors 0.9 m wide, both narrower than any walker's planning width here: the straight one
#: at y 0 and one at y 4, 2 m longer for a walker from (-12, 0) to (12, 0)
CORRIDORS = (0.0, 4.0)
HALF = 0.45


def _walls() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    walls = [((-15.0, -5.0), (-15.0, 5.0)), ((-15.0, 5.0), (-5.0, 5.0)), ((-15.0, -5.0), (-5.0, -5.0))]
    walls += [((15.0, -5.0), (15.0, 5.0)), ((5.0, 5.0), (15.0, 5.0)), ((5.0, -5.0), (15.0, -5.0))]
    ys = [-5.0, *[y for c in CORRIDORS for y in (c - HALF, c + HALF)], 5.0]
    for x in (-5.0, 5.0):
        walls += [((x, ys[i]), (x, ys[i + 1])) for i in range(0, len(ys), 2)]
    for c in CORRIDORS:
        walls += [((-5.0, c - HALF), (5.0, c - HALF)), ((-5.0, c + HALF), (5.0, c + HALF))]
    return walls


def _planner() -> NavMeshPlanner:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="none", congestion_interval=DT)
    planner.set_walls(_walls())
    planner.set_timing(DT, 8.0)
    return planner


def _walker(agent_factory: Callable[..., BaseAgent], aid: int, x: float, y: float, *, chair: bool, speed: float) -> BaseAgent:
    agent = agent_factory(agent_id=aid, x=x, y=y)
    if chair:
        agent.params = attrs.evolve(agent.params, agent_radius=0.325, locomotion=SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading"), footprint_length=1.1))
    agent.params = attrs.evolve(agent.params, desired_velocity=1.0)
    agent.state.velocity = (speed, 0.0)
    return agent


def _go(agents: list[BaseAgent], target: tuple[float, float]) -> dict[int, HighLevelCommand]:
    return {a.state.agent_id: HighLevelCommand(agent_id=a.state.agent_id, type=CommandType.NAVIGATE, target_pose=Pose2D(x=target[0], y=target[1]), desired_velocity=1.0) for a in agents}


def _observe(planner: NavMeshPlanner, agent_factory: Callable[..., BaseAgent], *, chair_speed: float, adult_speed: float, hall_speed: float = 1.0) -> None:
    """Wheelchairs and adults walk the straight corridor east, the wheelchairs at `chair_speed`, the adults at
    `adult_speed`, and as many of each cross the west hall at `hall_speed`, what they make good elsewhere; every call is
    a congestion update."""
    xs = np.arange(-4.75, 5.0, 0.5)
    chairs = [_walker(agent_factory, 100 + k, float(x), -0.2, chair=True, speed=chair_speed) for k, x in enumerate(xs)]
    adults = [_walker(agent_factory, 200 + k, float(x), 0.2, chair=False, speed=adult_speed) for k, x in enumerate(xs)]
    hall = np.linspace(-14.0, -7.0, len(xs))
    chairs += [_walker(agent_factory, 300 + k, float(x), -3.0, chair=True, speed=hall_speed) for k, x in enumerate(hall)]
    adults += [_walker(agent_factory, 400 + k, float(x), 3.0, chair=False, speed=hall_speed) for k, x in enumerate(hall)]
    for _ in range(4):
        planner.compute(chairs + adults, _go(chairs + adults, (12.0, 0.0)))
        for agent in chairs + adults:
            agent.state.pose.x += agent.state.velocity[0] * DT


def _route_y(planner: NavMeshPlanner, agent_factory: Callable[..., BaseAgent], *, chair: bool) -> float:
    """The y at which a fresh walker's route from (-12, 0) to (12, 0) crosses x 0."""
    walker = _walker(agent_factory, 1, -12.0, 0.0, chair=chair, speed=1.0)
    planner.compute([walker], _go([walker], (12.0, 0.0)))
    route = np.array([(p.x, p.y) for p in planner._path_cache[1][1]])
    return float(np.interp(0.0, route[:, 0], route[:, 1]))


def test_a_wheelchair_takes_the_way_where_wheelchairs_were_faster_and_an_adult_keeps_the_short_one(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner()
    assert abs(_route_y(planner, agent_factory, chair=True)) < HALF  # nobody walked yet: the straight corridor
    planner.forget_agents()
    _observe(planner, agent_factory, chair_speed=0.2, adult_speed=1.0)
    assert abs(_route_y(planner, agent_factory, chair=True) - CORRIDORS[1]) < HALF
    planner.forget_agents()
    _observe(planner, agent_factory, chair_speed=0.2, adult_speed=1.0)
    assert abs(_route_y(planner, agent_factory, chair=False)) < HALF


def test_a_way_no_walker_of_the_class_walked_keeps_the_crowds_density_price(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner()
    _observe(planner, agent_factory, chair_speed=0.2, adult_speed=1.0)
    chair = (planner.clearance_for(0.325), True)
    paced = planner._class_slowdown(frozenset(), chair)
    assert paced is not None and planner._slowdown is not None
    seen = planner._paces.wanted[chair] > 0.0
    assert seen.any() and not seen.all()
    assert np.array_equal(paced[~seen], planner._slowdown[~seen])
    assert (paced[seen] >= planner._slowdown[seen]).all()
    # 1.0 m/s wanted, 0.2 kept in the corridor, narrower than a wheelchair plans for, against 1.0 in the hall
    assert paced[seen].max() == pytest.approx(5.0)
    # a class that walked at its own speed is priced by the density alone
    adult = (planner.clearance_for(0.25), False)
    assert np.array_equal(planner._class_slowdown(frozenset(), adult), planner._slowdown)


def test_a_class_as_slow_everywhere_it_walked_is_priced_by_the_density_and_keeps_its_way(agent_factory: Callable[..., BaseAgent]) -> None:
    """Walkers make good less than the speed they want wherever they walk: a class that kept 0.75 of it in the corridor
    and in the hall alike is no slower in the corridor than it usually is, so the floor it walked costs no more than the
    floor it did not, and its next walker keeps the short way (the smoke corridors: priced above the unwalked floor, the
    walked floor sent wheelchair and long-cane users onto longer ways)."""
    planner = _planner()
    _observe(planner, agent_factory, chair_speed=0.75, adult_speed=0.75, hall_speed=0.75)
    chair = (planner.clearance_for(0.325), True)
    assert planner._paces.wanted[chair].any()
    assert np.array_equal(planner._class_slowdown(frozenset(), chair), planner._slowdown)
    assert abs(_route_y(planner, agent_factory, chair=True)) < HALF


def test_a_planner_that_forgot_its_crowd_forgets_the_paces(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner()
    _observe(planner, agent_factory, chair_speed=0.2, adult_speed=1.0)
    _route_y(planner, agent_factory, chair=True)
    assert planner._paces.wanted and planner._twins and planner._walked
    planner.forget_agents()
    assert not planner._paces.wanted and not planner._paces.kept and not planner._twins and not planner._walked
    assert abs(_route_y(planner, agent_factory, chair=True)) < HALF


def test_the_same_crowd_gives_the_same_paces_and_routes(agent_factory: Callable[..., BaseAgent]) -> None:
    runs = []
    for _ in range(2):
        planner = _planner()
        _observe(planner, agent_factory, chair_speed=0.3, adult_speed=0.9)
        runs.append(({k: v.copy() for k, v in planner._paces.wanted.items()}, {k: v.copy() for k, v in planner._paces.kept.items()}, _route_y(planner, agent_factory, chair=True)))
    (w0, k0, y0), (w1, k1, y1) = runs
    assert w0.keys() == w1.keys() and all(np.array_equal(w0[c], w1[c]) and np.array_equal(k0[c], k1[c]) for c in w0)
    assert y0 == y1


def test_a_pace_is_the_distance_made_good_since_the_last_update_not_the_speed_at_its_instant(agent_factory: Callable[..., BaseAgent]) -> None:
    """A wheelchair caught standing at an update, after it covered the interval at its own speed, walked at that speed;
    one new to the crowd adds nothing at its first update, where it has not yet been seen walking."""
    planner = _planner()
    chair = _walker(agent_factory, 1, -2.0, 0.0, chair=True, speed=0.0)
    klass = (planner.clearance_for(0.325), True)
    planner.compute([chair], _go([chair], (12.0, 0.0)))
    assert klass not in planner._paces.wanted
    chair.state.pose.x += 1.0 * DT
    planner.compute([chair], _go([chair], (12.0, 0.0)))
    wanted, kept = planner._paces.wanted[klass], planner._paces.kept[klass]
    assert np.allclose(kept[wanted > 0.0], wanted[wanted > 0.0])
    # walking to another target since: a new trip, the interval is not its pace
    chair.state.pose.x += 0.1 * DT
    planner.compute([chair], _go([chair], (-12.0, 0.0)))
    assert np.allclose(planner._paces.kept[klass], kept) and np.allclose(planner._paces.wanted[klass], wanted)


def test_a_class_slow_on_floor_wide_enough_for_it_is_priced_there_by_the_density(agent_factory: Callable[..., BaseAgent]) -> None:
    """Wheelchairs that crept across the hall, wide enough for them, and went through the narrow corridor at their speed:
    the hall is the crowd's to price, not the class's, and the corridor is no slower than they walk, so the next
    wheelchair keeps the short way."""
    planner = _planner()
    _observe(planner, agent_factory, chair_speed=1.0, adult_speed=1.0, hall_speed=0.2)
    chair = (planner.clearance_for(0.325), True)
    assert planner._paces.wanted[chair].any()
    assert np.array_equal(planner._class_slowdown(frozenset(), chair), planner._slowdown)
    assert abs(_route_y(planner, agent_factory, chair=True)) < HALF
