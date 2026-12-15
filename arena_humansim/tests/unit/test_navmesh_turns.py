"""Every walker without a `passage` block takes a passage too narrow to pass an oncoming walker by turns (navmesh
planner, `NavMeshPlanner._take_turns`): it holds before the stretch while one comes through the other way or one at the
other end claimed it first, two that met inside sort it out by the one that came less far rolling back, and a passage
wide enough for the two bodies is taken without waiting."""

from __future__ import annotations

import math
from collections.abc import Callable

import attrs
import numpy as np
import pytest
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import SampledLocomotion
from arena_humansim.global_planner import LANE_WEIGHT
from arena_humansim.global_planner.navmesh import PASS_GAP, TURN_HOLD, TURN_STEP, TURN_STUCK_S, TURN_YIELD_S, WIDEST_BODY, Narrow, NavMeshPlanner
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D

WEST, EAST = (-12.0, 0.0), (12.0, 0.0)


def _walls(width: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Two halls of 10 x 10 m joined by a passage 10 m long and `width` wide along x."""
    w = width / 2.0
    outline = [(-15.0, -5.0), (-5.0, -5.0), (-5.0, -w), (5.0, -w), (5.0, -5.0), (15.0, -5.0), (15.0, 5.0), (5.0, 5.0), (5.0, w), (-5.0, w), (-5.0, 5.0), (-15.0, 5.0)]
    return list(zip(outline, outline[1:] + outline[:1], strict=True))


def _planner(width: float) -> NavMeshPlanner:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls(_walls(width))
    planner.set_timing(0.05, 8.0)
    return planner


def _walker(agent_factory: Callable[..., BaseAgent], aid: int, x: float, y: float = 0.0, radius: float = 0.25) -> BaseAgent:
    agent = agent_factory(agent_id=aid, x=x, y=y)
    agent.state.pose.theta = 0.0 if x < 0.0 else np.pi
    agent.params = attrs.evolve(agent.params, agent_radius=radius)
    return agent


def _go(targets: dict[int, tuple[float, float]]) -> dict[int, HighLevelCommand]:
    return {aid: HighLevelCommand(agent_id=aid, type=CommandType.NAVIGATE, target_pose=Pose2D(x=x, y=y), desired_velocity=1.2) for aid, (x, y) in targets.items()}


def _hold(planner: NavMeshPlanner, aid: int) -> tuple[float, float, float, float] | None:
    command = planner.passage_commands().get(aid)
    return None if command is None else command.hold


def test_one_waits_before_the_passage_while_one_comes_through_the_other_way(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(1.0)
    inside = _walker(agent_factory, 1, 0.0)
    waiting = _walker(agent_factory, 2, 8.0)
    planner.compute([inside, waiting], _go({1: EAST, 2: WEST}))
    assert _hold(planner, 1) is None
    hold = _hold(planner, 2)
    assert hold is not None
    assert hold[0] == pytest.approx(5.0 + TURN_HOLD, abs=0.3)
    # it faces the passage (coming over from its lane in the hall, a little askew)
    assert hold[2] < -0.99 and abs(hold[3]) < 0.1

    inside.state.pose.x = 6.5
    planner.compute([inside, waiting], _go({1: EAST, 2: WEST}))
    assert _hold(planner, 2) is None


def test_the_end_that_claimed_the_passage_first_goes_first_with_those_behind_it(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(1.0)
    first = _walker(agent_factory, 5, -8.0)
    planner.compute([first], _go({5: EAST}))
    other = _walker(agent_factory, 2, 8.0)
    planner.compute([first, other], _go({5: EAST, 2: WEST}))
    behind = _walker(agent_factory, 9, -9.4)
    planner.compute([first, other, behind], _go({5: EAST, 2: WEST, 9: EAST}))
    assert _hold(planner, 5) is None
    assert _hold(planner, 2) is not None
    assert _hold(planner, 9) is None


def test_two_that_met_inside_the_one_that_came_less_far_walks_back(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(1.0)
    far_in = _walker(agent_factory, 1, 1.0)
    just_in = _walker(agent_factory, 2, 3.5)
    planner.compute([far_in, just_in], _go({1: EAST, 2: WEST}))
    assert _hold(planner, 1) is None
    command = planner.passage_commands()[2]
    assert command.back is True
    assert command.hold is not None and command.hold[0] > 5.0


def test_a_walker_between_two_narrow_stretches_with_no_room_to_wait_goes_on(agent_factory: Callable[..., BaseAgent]) -> None:
    """A passage 1 m wide with a bay of 1.4 m in its middle (an aisle along a row of chairs): the one inside comes out of
    it, whatever bay it stands in, and the one at the other end waits all the while."""
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    outline = [(-15.0, -5.0), (-5.0, -5.0), (-5.0, -0.5), (-0.7, -0.5), (-0.7, -1.6), (0.7, -1.6), (0.7, -0.5), (5.0, -0.5), (5.0, -5.0), (15.0, -5.0), (15.0, 5.0), (5.0, 5.0), (5.0, 0.5), (-5.0, 0.5), (-5.0, 5.0), (-15.0, 5.0)]
    planner.set_walls(list(zip(outline, outline[1:] + outline[:1], strict=True)))
    planner.set_timing(0.05, 8.0)
    inside = _walker(agent_factory, 1, 3.0, radius=0.325)
    inside.state.pose.theta = np.pi
    waiting = _walker(agent_factory, 2, -8.0)
    for x in np.arange(3.0, -4.0, -0.05):
        inside.state.pose.x = float(x)
        planner.compute([inside, waiting], _go({1: WEST, 2: EAST}))
        assert _hold(planner, 1) is None, x
        assert _hold(planner, 2) is not None, x


@pytest.mark.parametrize(("width", "radius", "waits"), [(1.3, 0.25, False), (1.0, 0.25, True), (1.15, 0.325, True), (1.3, 0.325, False)])
def test_a_passage_wide_enough_for_both_bodies_is_taken_without_waiting(width: float, radius: float, waits: bool, agent_factory: Callable[..., BaseAgent]) -> None:
    """Two adults (0.5 m) pass in 1.3 m, not in 1.0 m; an adult and a wheelchair user (0.65 m) not in 1.15 m."""
    planner = _planner(width)
    inside = _walker(agent_factory, 1, 0.0, radius=radius)
    coming = _walker(agent_factory, 2, 8.0)
    planner.compute([inside, coming], _go({1: EAST, 2: WEST}))
    assert (_hold(planner, 2) is not None) is waits


def test_a_walker_that_does_not_navigate_keeps_no_one_waiting(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(1.0)
    inside = _walker(agent_factory, 1, 0.0)
    coming = _walker(agent_factory, 2, 8.0)
    planner.compute([inside, coming], _go({1: EAST, 2: WEST}))
    assert _hold(planner, 2) is not None
    planner.compute([inside, coming], _go({2: WEST}))
    assert _hold(planner, 2) is None


def test_one_that_stands_inside_for_another_reason_stops_keeping_others_waiting(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(1.0)
    inside = _walker(agent_factory, 1, 0.0)
    coming = _walker(agent_factory, 2, 8.0)
    ticks = int(TURN_STUCK_S / 0.05) + 2
    held = []
    for _ in range(ticks):
        planner.compute([inside, coming], _go({1: EAST, 2: WEST}))
        held.append(_hold(planner, 2) is not None)
    assert held[0] and not held[-1]


def test_walkers_away_from_narrow_passages_get_no_commands(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(3.0)
    walkers = [_walker(agent_factory, 1, -8.0), _walker(agent_factory, 2, 8.0)]
    planner.compute(walkers, _go({1: EAST, 2: WEST}))
    assert planner.passage_commands() == {}


def _door_planner(width: float) -> NavMeshPlanner:
    """Two halls of 10 x 10 m on either side of a wall without thickness at x = 0 (as the arena-world walls are lines),
    with a door `width` wide in its middle."""
    w = width / 2.0
    outline = [(-10.0, -5.0), (10.0, -5.0), (10.0, 5.0), (-10.0, 5.0)]
    walls = [*zip(outline, outline[1:] + outline[:1], strict=True), ((0.0, -5.0), (0.0, -w)), ((0.0, w), (0.0, 5.0))]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)
    return planner


@pytest.mark.parametrize(("start", "goal"), [((-6.0, 0.0), (6.0, 0.0)), ((6.0, 0.0), (-6.0, 0.0)), ((-6.0, -2.0), (6.0, 2.5))])
def test_a_door_in_a_wall_without_thickness_is_a_narrow_stretch(start: tuple[float, float], goal: tuple[float, float]) -> None:
    """No chord through a point beside such a door ends on walls at both ends; its jambs make it as narrow as it is."""
    planner = _door_planner(1.2)
    path = planner.paths([(Pose2D(x=start[0], y=start[1]), Pose2D(x=goal[0], y=goal[1]))])[0]
    way = planner._turn_way(path, 2 * 0.325 + 0.8 + 0.1)
    assert len(way.narrows) == 1
    narrow, width = way.narrows[0]
    assert width == pytest.approx(1.2, abs=0.05)
    mouth = narrow.points[len(narrow.points) // 2]
    assert abs(mouth[0]) < 0.3 and abs(mouth[1]) < 0.6


def test_a_wide_door_and_the_walls_beside_it_are_no_narrow_stretch() -> None:
    planner = _door_planner(3.0)
    path = planner.paths([(Pose2D(x=-6.0, y=0.0), Pose2D(x=6.0, y=0.0))])[0]
    assert planner._turn_way(path, 2 * 0.325 + 0.8 + 0.1).narrows == []
    along = planner.paths([(Pose2D(x=-6.0, y=4.0), Pose2D(x=-6.0, y=-4.0))])[0]
    assert planner._turn_way(along, 2 * 0.325 + 0.8 + 0.1).narrows == []


@pytest.mark.parametrize(("width", "radius", "waits"), [(1.2, 0.325, True), (1.0, 0.25, True), (1.2, 0.25, False)])
def test_one_waits_before_a_door_in_a_wall_without_thickness_while_one_comes_through(width: float, radius: float, waits: bool, agent_factory: Callable[..., BaseAgent]) -> None:
    """A wheelchair user (0.65 m) and an adult do not pass in a 1.2 m door, two adults do not in a 1.0 m one."""
    planner = _door_planner(width)
    inside = _walker(agent_factory, 1, -0.1, radius=radius)
    coming = _walker(agent_factory, 2, 3.0)
    planner.compute([inside, coming], _go({1: (6.0, 0.0), 2: (-6.0, 0.0)}))
    assert _hold(planner, 1) is None
    hold = _hold(planner, 2)
    assert (hold is not None) is waits
    if waits:
        assert hold is not None and hold[0] > 0.5


def test_a_walker_the_crowd_pushed_back_keeps_its_place_in_the_order(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(1.0)
    early = _walker(agent_factory, 2, 8.0)
    planner.compute([early], _go({2: WEST}))
    stamp = planner._turn_claims[2][2]
    early.state.pose.x, early.state.pose.y = 12.0, 3.0  # pushed back beyond LINE_UP: its route still leads through the passage
    later = _walker(agent_factory, 5, -8.0)
    for _ in range(5):
        planner.compute([early, later], _go({2: WEST, 5: EAST}))
    assert planner._turn_claims[2][2] == stamp and 2 not in planner._turn_held
    early.state.pose.x, early.state.pose.y = 8.0, 0.0
    planner.compute([early, later], _go({2: WEST, 5: EAST}))
    assert _hold(planner, 2) is None
    assert _hold(planner, 5) is not None


def test_the_end_that_has_the_passage_yields_once_the_other_end_waited_its_time(agent_factory: Callable[..., BaseAgent]) -> None:
    """Platoons: the end that came first keeps the passage while its walkers come, at most `TURN_YIELD_S` while the
    other end waits (once the walker it got the passage for went in); then the other end gets it."""
    planner = _planner(1.0)
    east = _walker(agent_factory, 1, -7.0)
    planner.compute([east], _go({1: EAST}))
    west = _walker(agent_factory, 2, 8.0)
    planner.compute([east, west], _go({1: EAST, 2: WEST}))
    east.state.pose.x = 0.0
    planner.compute([east, west], _go({1: EAST, 2: WEST}))
    east.state.pose.x = 9.0
    follow = _walker(agent_factory, 3, -7.0)
    held = []
    for _ in range(int(TURN_YIELD_S / 0.05) + 3):
        planner.compute([east, west, follow], _go({1: EAST, 2: WEST, 3: EAST}))
        held.append((_hold(planner, 3) is not None, _hold(planner, 2) is not None))
    assert held[0] == (False, True)
    assert held[-1] == (True, False)


def test_the_end_keeps_the_passage_until_the_walker_it_got_it_for_went_in(agent_factory: Callable[..., BaseAgent]) -> None:
    """A slow walker the passage was given to (a wheelchair user beside the mouth, say) does not lose its turn while
    the other end waits longer than `TURN_YIELD_S`; only `TURN_STUCK_S` ends that."""
    planner = _planner(1.0)
    slow = _walker(agent_factory, 2, 8.0, radius=0.325)
    planner.compute([slow], _go({2: WEST}))
    other = _walker(agent_factory, 1, -7.0)
    held = []
    for _ in range(int((TURN_YIELD_S + 5.0) / 0.05)):
        planner.compute([slow, other], _go({2: WEST, 1: EAST}))
        held.append((_hold(planner, 2) is not None, _hold(planner, 1) is not None))
    assert all(h == (False, True) for h in held)


def test_the_waiting_walkers_of_one_end_line_up_in_the_order_they_came(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(1.0)
    inside = _walker(agent_factory, 1, 0.0)
    far = _walker(agent_factory, 3, 9.0)
    planner.compute([inside, far], _go({1: EAST, 3: WEST}))
    near = _walker(agent_factory, 4, 6.5)
    planner.compute([inside, far, near], _go({1: EAST, 3: WEST, 4: WEST}))
    spot_far, spot_near = _hold(planner, 3), _hold(planner, 4)
    assert spot_far is not None and spot_near is not None
    assert spot_far[0] < spot_near[0]  # the one that came first stands nearer the mouth (x = 5)


def test_one_of_the_waiting_end_pushed_to_the_mouth_rolls_back(agent_factory: Callable[..., BaseAgent]) -> None:
    """The crowd pushed a walker of the end that does not have the passage past its hold line, not yet into the
    stretch: it rolls back behind the line and keeps no one of the other end waiting."""
    planner = _planner(1.0)
    first = _walker(agent_factory, 1, -7.0)
    planner.compute([first], _go({1: EAST}))
    pushed = _walker(agent_factory, 2, 5.3)
    planner.compute([first, pushed], _go({1: EAST, 2: WEST}))
    assert _hold(planner, 1) is None
    command = planner.passage_commands()[2]
    assert command.back is True
    assert command.hold is not None and command.hold[0] > 5.3


def test_a_passage_no_call_saw_for_a_second_is_forgotten_with_its_end() -> None:
    planner = _planner(1.0)
    narrow = Narrow(0.0, 1.0, -TURN_HOLD, np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[1.0, 0.0], [1.0, 0.0]]))
    seen = {1: (0.0, 0.25, narrow, 1.0, "near")}
    first = planner._turn_passage([1], seen, 0)
    first.serving = -1
    assert planner._turn_passage([1], seen, int(0.5 / 0.05)) is first
    later = planner._turn_passage([1], seen, int(0.5 / 0.05) + int(1.5 / 0.05))
    assert later is not first
    assert later.serving == 0


@pytest.mark.parametrize("at", [(10.4, 21.03), (10.5, 20.9), (10.6, 20.7)])
def test_a_walker_with_its_back_to_a_dead_end_is_not_sent_back_into_it(at: tuple[float, float], agent_factory: Callable[..., BaseAgent]) -> None:
    """A machine on the wall, one beside it round the corner and a fountain between them: who drinks stands at the mouth
    of the corner, with a wall behind. The next one who comes to drink waits; the one who leaves has nowhere to step
    back to."""

    def box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return list(zip(ring, ring[1:] + ring[:1], strict=True))

    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls([*box(4.2, 19.5, 11.35, 25.5), *box(9.13, 19.6, 10.35, 20.44), *box(10.43, 21.47, 11.27, 22.69), *box(10.93, 20.36, 11.27, 20.78)])
    planner.set_timing(0.05, 8.0)
    coming = _walker(agent_factory, 2, 9.18, 21.01)
    planner.compute([coming], _go({2: (10.26, 20.71)}))
    leaving = _walker(agent_factory, 1, *at)
    planner.compute([coming, leaving], _go({1: (6.0, 23.0), 2: (10.26, 20.71)}))
    command = planner.passage_commands().get(1)
    assert command is None or not command.back, f"sent back towards {command.hold}"
    assert _hold(planner, 2) is not None


def _off(hold: tuple[float, float, float, float], route: np.ndarray) -> float:
    """How far the hold point lies from the route `route` (n, 2) [m]."""
    a, leg = route[:-1], np.diff(route, axis=0)
    u = np.clip(((hold[0] - a[:, 0]) * leg[:, 0] + (hold[1] - a[:, 1]) * leg[:, 1]) / np.maximum((leg**2).sum(axis=1), 1e-12), 0.0, 1.0)
    return float(np.hypot(a[:, 0] + u * leg[:, 0] - hold[0], a[:, 1] + u * leg[:, 1] - hold[1]).min())


def _aisle_planner() -> NavMeshPlanner:
    """Two halls of 10 x 10 m joined by an aisle 2.2 m wide and 10 m long (between a wall and a row of desks), in which a
    chair standing out 1.2 m from its north side leaves 1.0 m over x -0.25..0.25: too narrow for two adults to pass."""
    h = 1.1
    outline = [(-15.0, -5.0), (-5.0, -5.0), (-5.0, -h), (5.0, -h), (5.0, -5.0), (15.0, -5.0), (15.0, 5.0), (5.0, 5.0), (5.0, h), (-5.0, h), (-5.0, 5.0), (-15.0, 5.0)]
    chair = [(-0.25, -0.1), (0.25, -0.1), (0.25, h), (-0.25, h)]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls([*zip(outline, outline[1:] + outline[:1], strict=True), *zip(chair, chair[1:] + chair[:1], strict=True)])
    planner.set_timing(0.05, 8.0)
    return planner


def test_one_waiting_in_an_aisle_stands_beside_the_way_out_of_the_stretch(agent_factory: Callable[..., BaseAgent]) -> None:
    """Beside the chair the aisle leaves room for the one waiting to stand aside, though not the comfort radius (0.6 m)
    from the wall and the chair. It stands there, clear of the route of the one coming out of the stretch by both bodies
    and `PASS_GAP`, not on its own route, where it would block the walker it waits for (and both stand for good)."""
    planner = _aisle_planner()
    inside = _walker(agent_factory, 1, 0.0, -0.6)
    waiting = _walker(agent_factory, 2, -3.5, 0.0)
    planner.compute([inside, waiting], _go({1: WEST, 2: EAST}))
    assert _hold(planner, 1) is None
    hold = _hold(planner, 2)
    assert hold is not None
    gap = _off(hold, planner._path_cache[1][2])
    assert gap >= 0.25 + 0.25 + PASS_GAP, f"waits at ({hold[0]:.2f}, {hold[1]:.2f}), {gap:.2f} m from the way out"


def test_one_waiting_where_a_doorway_leaves_no_room_beside_its_route_waits_further_back(agent_factory: Callable[..., BaseAgent]) -> None:
    """A door 1.0 m wide (in a wall 0.2 m thick) at the end of a vestibule 1.5 m wide and 1.5 m deep: at the hold point,
    1 m before the door, the vestibule leaves no room beside the route, the hall behind it does. The one waiting stands
    in the hall beside its route, clear of the way out of the one coming through the door, not on its route in the
    vestibule."""
    outline = [(-10.0, -5.0), (-1.5, -5.0), (-1.5, -0.75), (0.0, -0.75), (0.0, -0.5), (0.2, -0.5), (0.2, -5.0), (10.0, -5.0), (10.0, 5.0), (0.2, 5.0), (0.2, 0.5), (0.0, 0.5), (0.0, 0.75), (-1.5, 0.75), (-1.5, 5.0), (-10.0, 5.0)]
    walls = list(zip(outline, outline[1:] + outline[:1], strict=True))
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)
    inside = _walker(agent_factory, 1, 0.1)
    waiting = _walker(agent_factory, 2, -4.0)
    planner.compute([inside, waiting], _go({1: (-8.0, 0.0), 2: (6.0, 0.0)}))
    assert _hold(planner, 1) is None
    hold = _hold(planner, 2)
    assert hold is not None
    gap = _off(hold, planner._path_cache[1][2])
    assert gap >= 0.25 + 0.25 + PASS_GAP, f"waits at ({hold[0]:.2f}, {hold[1]:.2f}), {gap:.2f} m from the way out"
    assert hold[0] < -1.5


def test_one_jammed_inside_by_one_waiting_for_it_rolls_back_once_the_other_end_has_the_passage(agent_factory: Callable[..., BaseAgent]) -> None:
    """The one inside got the passage first, then its end yielded it (`TURN_YIELD_S`) and it stands near the far mouth,
    face to face with the one waiting there, which waits for it to come out. Neither moves: after `TURN_STUCK_S` the one
    inside rolls back behind its hold line and the end that has the passage goes, instead of both waiting for good."""
    planner = _planner(1.0)
    inside = _walker(agent_factory, 1, 4.5)
    waiting = _walker(agent_factory, 2, 8.0)
    planner.compute([inside, waiting], _go({1: EAST, 2: WEST}))
    hold = _hold(planner, 2)
    assert hold is not None
    waiting.state.pose.x, waiting.state.pose.y = hold[0], hold[1]
    assert math.hypot(hold[0] - 4.5, hold[1]) < 2.0
    states = []
    for _ in range(int((TURN_YIELD_S + TURN_STUCK_S) / 0.05) + 40):
        planner.compute([inside, waiting], _go({1: EAST, 2: WEST}))
        command = planner.passage_commands().get(1)
        states.append((_hold(planner, 2) is not None, command is not None and command.back))
    assert states[0] == (True, False)
    assert states[-1] == (False, True)


def test_one_jammed_inside_that_cannot_step_back_keeps_no_one_waiting(agent_factory: Callable[..., BaseAgent]) -> None:
    """The fountain corner of `test_a_walker_with_its_back_to_a_dead_end_is_not_sent_back_into_it`: the one leaving has
    its back to the dead end and stands face to face with the one coming, which has the passage and waits for it to come
    out. After `TURN_STUCK_S` it keeps no one waiting (it cannot roll back), instead of both waiting for good."""

    def box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return list(zip(ring, ring[1:] + ring[:1], strict=True))

    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls([*box(4.2, 19.5, 11.35, 25.5), *box(9.13, 19.6, 10.35, 20.44), *box(10.43, 21.47, 11.27, 22.69), *box(10.93, 20.36, 11.27, 20.78)])
    planner.set_timing(0.05, 8.0)
    coming = _walker(agent_factory, 2, 9.18, 21.01)
    planner.compute([coming], _go({2: (10.26, 20.71)}))
    leaving = _walker(agent_factory, 1, 10.5, 20.9)
    states = []
    for _ in range(int(TURN_STUCK_S / 0.05) + 40):
        planner.compute([coming, leaving], _go({1: (6.0, 23.0), 2: (10.26, 20.71)}))
        command = planner.passage_commands().get(1)
        states.append((_hold(planner, 2) is not None, command is not None and command.back))
    assert states[0] == (True, False)
    assert states[-1] == (False, False)


def test_a_wheelchair_whose_way_back_cuts_a_corner_is_not_sent_back(agent_factory: Callable[..., BaseAgent]) -> None:
    """A corridor 1.2 m wide that bends round a corner, too narrow for a wheelchair and an adult to pass. The wheelchair
    came in from the east hall, went round the bend and meets an adult coming down from the north hall; it came less
    far, so it would be the one to roll back. It can only reverse straight to its hold line in the east hall
    (`LocomotionExtension._reverse_heading`), and that line cuts the inner corner within its body: it cannot step back
    (`Narrow.retreat`), so the adult, who can, walks back instead."""
    outline = [(1.5, -5.0), (11.5, -5.0), (11.5, 5.0), (1.5, 5.0), (1.5, 0.6), (0.6, 0.6), (0.6, 6.0), (5.0, 6.0), (5.0, 16.0), (-5.0, 16.0), (-5.0, 6.0), (-0.6, 6.0), (-0.6, -0.6), (1.5, -0.6)]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls(list(zip(outline, outline[1:] + outline[:1], strict=True)))
    planner.set_timing(0.05, 8.0)
    chair = agent_factory(agent_id=1, x=8.0, y=0.0)
    chair.state.pose.theta = math.pi
    chair.params = attrs.evolve(chair.params, agent_radius=0.325, locomotion=SampledLocomotion(active=True, kinematics=1, footprint_length=1.1))
    adult = _walker(agent_factory, 2, 0.0, 12.0)
    adult.state.pose.theta = -math.pi / 2.0
    targets = _go({1: (0.0, 12.0), 2: (8.0, 0.0)})
    planner.compute([chair, adult], targets)
    chair.state.pose.x, chair.state.pose.y, chair.state.pose.theta = 0.0, 1.0, math.pi / 2.0
    adult.state.pose.x, adult.state.pose.y = 0.0, 2.6
    planner.compute([chair, adult], targets)
    hold = planner.passage_commands().get(1)
    assert hold is None or not hold.back, f"sent back towards {hold.hold}"
    command = planner.passage_commands().get(2)
    assert command is not None and command.back


def _chairs_planner() -> NavMeshPlanner:
    """An aisle 1.8 m wide between rows of office chairs from x -5 to 5, pinched to 1.0 m at two chairs 1.4 m apart (x
    -1.0 to -0.7 and 0.7 to 1.0): the desk cross-aisle of office_1. The bay between the two is wider than the pinches."""

    def box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return list(zip(ring, ring[1:] + ring[:1], strict=True))

    outline = [(-15.0, -5.0), (-5.0, -5.0), (-5.0, -0.9), (5.0, -0.9), (5.0, -5.0), (15.0, -5.0), (15.0, 5.0), (5.0, 5.0), (5.0, 0.9), (-5.0, 0.9), (-5.0, 5.0), (-15.0, 5.0)]
    chairs = [*box(0.7, 0.5, 1.0, 0.9), *box(0.7, -0.9, 1.0, -0.5), *box(-1.0, 0.5, -0.7, 0.9), *box(-1.0, -0.9, -0.7, -0.5)]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls([*list(zip(outline, outline[1:] + outline[:1], strict=True)), *chairs])
    planner.set_timing(0.05, 8.0)
    return planner


def test_a_wheelchair_with_its_back_still_in_a_pinch_is_in_the_passage_not_waiting_at_the_next(agent_factory: Callable[..., BaseAgent]) -> None:
    """The aisle of `_chairs_planner`: the bay between its two pinches is room to wait for one body (`TURN_HOLD` and its
    radius) but not for a wheelchair 1.1 m long, whose back still stands in the first pinch at the hold line of the
    second. Two wheelchairs coming at the aisle from both ends: the one coming west came through the east pinch into the
    bay while the one coming east, which claimed the west pinch first, stands before it. The one in the bay is in the passage (both pinches are one for it),
    so it goes on and the other waits; else it would wait in the bay, in the other's way out of the west pinch and into
    the east one, and the two would meet head-on there with neither in the other's passage to give way."""

    planner = _chairs_planner()

    def chair(aid: int, x: float) -> BaseAgent:
        agent = _walker(agent_factory, aid, x, radius=0.325)
        agent.params = attrs.evolve(agent.params, locomotion=SampledLocomotion(active=True, kinematics=1, footprint_length=1.1))
        return agent

    coming_west, coming_east = chair(1, 8.0), chair(2, -2.5)
    targets = _go({1: WEST, 2: EAST})
    planner.compute([coming_west, coming_east], targets)
    assert _hold(planner, 2) is None
    # through the east pinch (x 0.7 to 1.0) and 0.4 m on: past it by more than its radius, by less than its half length
    coming_west.state.pose.x = 0.3
    planner.compute([coming_west, coming_east], targets)
    assert _hold(planner, 1) is None, f"held at {_hold(planner, 1)} in the bay"
    hold = _hold(planner, 2)
    assert hold is not None and hold[0] < -1.0


def test_one_held_just_beyond_a_pinch_stays_held_as_the_crowd_jostles_it_back(agent_factory: Callable[..., BaseAgent]) -> None:
    """The aisle of `_chairs_planner`: one coming east came through the west pinch and is held at the hold line of the east
    one, which the one coming west claimed first. The line lies a little beyond the west pinch and its body (by the room
    the bay has), and the crowd pushes the one waiting there back a little: it stays out of the west pinch, and held,
    rather than being taken into it (where it is not held) and out of it again by turns as it is jostled, never going
    on and keeping the one coming west waiting while it counts as inside."""
    planner = _chairs_planner()
    coming_west, coming_east = _walker(agent_factory, 1, 2.5), _walker(agent_factory, 2, -8.0)
    targets = _go({1: WEST, 2: EAST})
    planner.compute([coming_west, coming_east], targets)
    coming_east.state.pose.x = -0.3
    planner.compute([coming_west, coming_east], targets)
    hold = _hold(planner, 2)
    assert hold is not None and hold[0] == pytest.approx(-0.3, abs=0.3)
    assert _hold(planner, 1) is None
    coming_east.state.pose.x = -0.6
    planner.compute([coming_west, coming_east], targets)
    assert _hold(planner, 2) is not None
    assert _hold(planner, 1) is None


def test_a_planner_that_forgot_its_crowd_holds_no_turns(agent_factory: Callable[..., BaseAgent]) -> None:
    """`forget_agents` leaves the turns of the last crowd behind in nothing: the next crowd reuses the ids, and one sent
    back, or counted out of a stretch, under an id would hold the walker that has the id next. The passage of
    `test_one_jammed_inside_by_one_waiting_for_it_rolls_back_once_the_other_end_has_the_passage` sends one back."""
    planner = _planner(1.0)
    inside, waiting = _walker(agent_factory, 1, 4.5), _walker(agent_factory, 2, 8.0)
    planner.compute([inside, waiting], _go({1: EAST, 2: WEST}))
    hold = _hold(planner, 2)
    assert hold is not None
    waiting.state.pose.x, waiting.state.pose.y = hold[0], hold[1]
    for _ in range(int((TURN_YIELD_S + TURN_STUCK_S) / 0.05) + 40):
        planner.compute([inside, waiting], _go({1: EAST, 2: WEST}))
    assert planner._turn_rolled and planner._turn_out
    planner.forget_agents()
    new = _planner(1.0)
    turns = {name for name in vars(new) if name.startswith("_turn_")}
    assert {name: vars(planner)[name] for name in turns} == {name: vars(new)[name] for name in turns}


@pytest.mark.parametrize("x", [8.0 + k * TURN_STEP / 8.0 for k in range(8)])
def test_two_pinches_with_no_room_between_them_are_one_stretch_wherever_the_route_starts(x: float) -> None:
    """The aisle of `_chairs_planner`: its two pinches are 1.4 m apart, less than `TURN_HOLD` and half a wheelchair 1.1 m
    long, so they are one stretch for it. The route is measured at spots `TURN_STEP` apart from where it starts, so up to
    a step of each pinch lies beyond its last spot inside: the room between them is taken between where they end, not
    between those spots, else the two were one stretch or two by where along the aisle the walker stood."""
    planner = _chairs_planner()
    way = planner._turn_way([Pose2D(x=x, y=0.0), Pose2D(x=-12.0, y=0.0)], 2.0 * 0.325 + WIDEST_BODY + PASS_GAP, 0.55)
    assert len(way.narrows) == 1
    narrow, width = way.narrows[0]
    assert width == pytest.approx(1.0, abs=0.01)
    assert x - 1.0 - TURN_STEP <= narrow.start <= x - 1.0 + TURN_STEP and x + 1.0 - TURN_STEP <= narrow.end <= x + 1.0 + TURN_STEP


def _desk_aisle_planner() -> NavMeshPlanner:
    """Two halls of 10 x 10 m joined by an aisle 1.07 m wide and 10 m long between rows of desks (office_1's cross
    aisle), with a desk bay 1.0 m wide opening off its north side over x -0.5..0.5, 0.77 m deep: too narrow for an adult
    and a wheelchair to pass each other in the aisle, wide enough for one to stand in the bay while the other passes."""
    h = 0.535
    outline = [(-15.0, -5.0), (-5.0, -5.0), (-5.0, -h), (5.0, -h), (5.0, -5.0), (15.0, -5.0), (15.0, 5.0), (5.0, 5.0), (5.0, h), (0.5, h), (0.5, 1.3), (-0.5, 1.3), (-0.5, h), (-5.0, h), (-5.0, 5.0), (-15.0, 5.0)]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls(list(zip(outline, outline[1:] + outline[:1], strict=True)))
    planner.set_timing(0.05, 8.0)
    return planner


def test_one_getting_up_beside_an_aisle_waits_for_a_wheelchair_already_in_it(agent_factory: Callable[..., BaseAgent]) -> None:
    """A wheelchair came in at the east end of the aisle of `_desk_aisle_planner` and is 3 m in when an adult gets up in
    the desk bay and sets off east, against it. The adult's route starts in the stretch with the bay's back wall behind
    it: it cannot step back behind its hold line (`Narrow.retreat`), but it has not come in at either end and stands out
    of the wheelchair's way. It waits in the bay where it stands, and the wheelchair goes on, rather than the
    wheelchair rolling 3 m back out of the aisle for one that has not taken it."""
    planner = _desk_aisle_planner()
    chair = _walker(agent_factory, 1, 8.0, radius=0.325)
    chair.params = attrs.evolve(chair.params, locomotion=SampledLocomotion(active=True, kinematics=1, footprint_length=1.1))
    planner.compute([chair], _go({1: WEST}))
    chair.state.pose.x = 2.0
    planner.compute([chair], _go({1: WEST}))
    adult = _walker(agent_factory, 2, 0.0, 0.95)
    adult.state.pose.theta = -math.pi / 2.0
    planner.compute([chair, adult], _go({1: WEST, 2: EAST}))
    way = planner._turn_ways[2]
    narrow = way.narrows[0][0]
    assert narrow.start <= 0.0 and not narrow.retreat
    command = planner.passage_commands().get(1)
    assert command is None or (command.hold is None and not command.back), f"wheelchair held at {command.hold}, back {command.back}"
    hold = _hold(planner, 2)
    assert hold is not None and math.hypot(hold[0] - 0.0, hold[1] - 0.95) < 0.05, f"adult held at {hold}"


def test_one_waiting_stands_clear_of_the_way_out_of_one_that_turns_as_it_comes_out(agent_factory: Callable[..., BaseAgent]) -> None:
    """A stretch 0.93 m wide and 2 m long (x -2..0) opens into a hall. One comes through it east and turns north-east out
    of the mouth for (4, 2); one coming down from the north to go west through it waits for it. The spot beside its own
    line on its lane side lies on the way the first takes out of the stretch (office_1 seed 305: a wheelchair turning
    south-east out of a 0.93 m stretch onto the adult waiting there, and both stood). It waits clear of that way by both
    bodies and `PASS_GAP`."""
    h = 0.465
    outline = [(-15.0, -5.0), (-2.0, -5.0), (-2.0, -h), (0.0, -h), (0.0, -5.0), (10.0, -5.0), (10.0, 5.0), (0.0, 5.0), (0.0, h), (-2.0, h), (-2.0, 5.0), (-15.0, 5.0)]
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT)
    planner.set_walls(list(zip(outline, outline[1:] + outline[:1], strict=True)))
    planner.set_timing(0.05, 8.0)
    inside = _walker(agent_factory, 1, -8.0)
    targets = _go({1: (4.0, 2.0), 2: WEST})
    planner.compute([inside], _go({1: (4.0, 2.0)}))
    inside.state.pose.x = -1.0
    waiting = _walker(agent_factory, 2, 0.8, 4.0)
    waiting.state.pose.theta = -math.pi / 2.0
    planner.compute([inside, waiting], targets)
    assert _hold(planner, 1) is None
    hold = _hold(planner, 2)
    assert hold is not None
    gap = _off(hold, planner._path_cache[1][2])
    assert gap >= 0.25 + 0.25 + PASS_GAP, f"waits at ({hold[0]:.2f}, {hold[1]:.2f}), {gap:.2f} m from the way out"
