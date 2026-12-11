"""A route's corner is a gate across the walker's lane, not a point (`NavMeshPlanner._take_gates`): a stream turns in as many
files as it came in, and a walker who already sees the way on does not turn back to the corner.

All walkers going one way round a corner have the same route: its points lie as close to the corner as their clearance
allows. Steering at those points sent a stream in an 8 m wide corridor (g1_lbend_a) through the innermost metre of its
4 m wide half in one file, where each wheelchair user held everyone up, and walkers the crowd held off the corner turned
round to touch it."""

from __future__ import annotations

import math
from collections.abc import Callable

import attrs
import numpy as np
import pytest

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS, SampledLocomotion, WallTrailing
from arena_humansim.global_planner import LANE_WEIGHT, PlanRequest
from arena_humansim.global_planner.navmesh import SIDE_GAP, NavMeshPlanner, _gate
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D, Segments

Point = tuple[float, float]


def _pillar(x: float, y: float, radius: float = 0.3, sides: int = 12) -> Segments:
    ring = [(x + radius * math.cos(2 * math.pi * k / sides), y + radius * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    return list(zip(ring, ring[1:] + ring[:1], strict=True))


#: an 8 m wide L-bend: an east leg (y in [-4, 4]) and a north leg (x in [36, 44]), the inner corner at (36, 4). Keeping
#: left, the walkers from the west end walk round the inside of the bend, those from the north end round the outside
CORNER = np.array([36.0, 4.0])
OUTLINE: list[Point] = [(0.0, -4.0), (44.0, -4.0), (44.0, 44.0), (36.0, 44.0), (36.0, 4.0), (0.0, 4.0)]
BEND: Segments = list(zip(OUTLINE, OUTLINE[1:] + OUTLINE[:1], strict=True))
#: with a colonnade along its middle, as g1_lbend_a
COLONNADE: Segments = [*BEND, *(s for x, y in ((18.0, 0.0), (26.0, 0.0), (34.0, 0.0), (40.0, 3.7), (40.0, 11.7), (40.0, 19.7)) for s in _pillar(x, y))]
WEST, NORTH = (2.0, 0.0), (40.0, 42.0)
STEP = 0.25


def _planner(walls: Segments, lane_side: str = "left") -> NavMeshPlanner:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side=lane_side, lane_weight=LANE_WEIGHT)
    planner.set_walls(walls)
    planner.set_timing(0.05, 8.0)
    return planner


def _walker(agent_factory: Callable[..., BaseAgent], aid: int, at: Point, wheelchair: bool = False) -> BaseAgent:
    agent = agent_factory(agent_id=aid, x=at[0], y=at[1])
    if wheelchair:
        agent.params = attrs.evolve(agent.params, agent_radius=0.325, locomotion=SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading"), footprint_length=1.1))
    else:
        agent.params = attrs.evolve(agent.params, agent_radius=0.25)
    return agent


def _to(goals: dict[int, Point]) -> dict[int, HighLevelCommand]:
    return {aid: HighLevelCommand(agent_id=aid, type=CommandType.NAVIGATE, target_pose=Pose2D(x=x, y=y), desired_velocity=1.0) for aid, (x, y) in goals.items()}


def _move(agent: BaseAgent, at: Point) -> None:
    agent.state.pose.x, agent.state.pose.y = at


def _walk(planner: NavMeshPlanner, agents: list[BaseAgent], goals: dict[int, Point], steps: int = 600) -> dict[int, np.ndarray]:
    """Where each walker goes that walks straight at what the planner tells it, `STEP` at a time, no one in its way."""
    cmds = _to(goals)
    trace: dict[int, list[Point]] = {a.state.agent_id: [(a.state.pose.x, a.state.pose.y)] for a in agents}
    for _ in range(steps):
        steer = planner.compute(agents, cmds)
        for agent in agents:
            aid, pose = agent.state.agent_id, agent.state.pose
            dx, dy = steer[aid].x - pose.x, steer[aid].y - pose.y
            part = min(1.0, STEP / max(math.hypot(dx, dy), 1e-9))
            pose.x, pose.y = pose.x + part * dx, pose.y + part * dy
            trace[aid].append((pose.x, pose.y))
        if all(math.dist(trace[aid][-1], goal) < 0.5 for aid, goal in goals.items()):
            break
    return {aid: np.array(points) for aid, points in trace.items()}


def _clearance(points: np.ndarray, walls: Segments) -> np.ndarray:
    seg = np.array(walls, dtype=np.float64)
    a, ab = seg[:, 0], seg[:, 1] - seg[:, 0]
    t = np.clip(((points[:, None] - a[None]) * ab[None]).sum(axis=2) / (ab * ab).sum(axis=1)[None], 0.0, 1.0)
    gap = points[:, None] - (a[None] + t[..., None] * ab[None])
    return np.hypot(gap[..., 0], gap[..., 1]).min(axis=1)


def _at_gate(trace: np.ndarray) -> float:
    """How far from the corner a walker crosses the bend's diagonal."""
    q = trace - CORNER
    side = q[:, 0] + q[:, 1]
    k = int(np.flatnonzero((side[:-1] < 0.0) != (side[1:] < 0.0))[0])
    f = side[k] / (side[k] - side[k + 1])
    return float(np.hypot(*(q[k] + f * (q[k + 1] - q[k]))))


@pytest.mark.parametrize("inner", [True, False])
def test_a_stream_turns_a_corner_across_the_width_it_came_in(inner: bool, agent_factory: Callable[..., BaseAgent]) -> None:
    """The regression: walkers who come abreast across their half of the corridor go round the bend across it, the inner
    ones inside; all in one file before (within 5 cm), at the inner edge of their half."""
    planner = _planner(BEND)
    places = [0.8, 1.4, 2.0, 2.6, 3.2]  # from the wall they turn round (the inner stream) or from the middle (the outer)
    if inner:
        agents = [_walker(agent_factory, k, (22.0, 4.0 - d)) for k, d in enumerate(places)]
        goals = {k: (NORTH[0] - 2.0, NORTH[1]) for k in range(len(places))}
    else:
        agents = [_walker(agent_factory, k, (40.0 + d, 18.0)) for k, d in enumerate(places)]
        goals = {k: (WEST[0], WEST[1] - 2.0) for k in range(len(places))}
    trace = _walk(planner, agents, goals)
    gates = [_at_gate(trace[k]) for k in range(len(places))]
    assert max(gates) - min(gates) >= 0.5  # a body's width and more
    assert not inner or gates == sorted(gates)


def test_a_walker_held_off_the_corner_does_not_turn_back_to_it(agent_factory: Callable[..., BaseAgent]) -> None:
    """The crowd held it off the corner: it stands round it, the north leg open before it, and has not passed the
    corner's points yet."""
    planner = _planner(BEND)
    agent, cmds = _walker(agent_factory, 1, (33.0, 2.0)), _to({1: (38.0, 42.0)})
    planner.compute([agent], cmds)
    for at in ((37.0, 3.2), (37.4, 3.8), (38.2, 3.4)):
        _move(agent, at)
        goal = planner.compute([agent], cmds)[1]
        assert math.dist((goal.x, goal.y), CORNER) >= math.dist(at, CORNER), f"at {at} it walks to ({goal.x:.2f}, {goal.y:.2f})"


def test_the_corner_stays_ahead_until_the_way_on_is_in_sight(agent_factory: Callable[..., BaseAgent]) -> None:
    """Before the corner the way on is hidden: the walker heads for the gate, not into the wall."""
    planner = _planner(BEND)
    agent, cmds = _walker(agent_factory, 1, (20.0, 2.0)), _to({1: (38.0, 42.0)})
    planner.compute([agent], cmds)
    for at in ((24.0, 2.0), (30.0, 2.5), (34.0, 1.0)):
        _move(agent, at)
        goal = planner.compute([agent], cmds)[1]
        assert goal.y < 4.0
        assert goal.x > at[0] + 1.0


def test_the_points_round_one_corner_are_one_gate() -> None:
    route = np.array([(0.0, 0.0), (10.0, 0.0), (10.7, 0.3), (11.0, 1.0), (11.0, 10.0), (20.0, 10.0)])  # left, then right
    d = math.sqrt(0.5)
    for k in (1, 2, 3):
        gate = _gate(route, k)
        assert gate is not None
        assert (gate.last, gate.side) == (3, 1.0)
        assert gate.points == pytest.approx(route[1:4])
        assert gate.out[1:] == pytest.approx(np.array([(d, -d), (1.0, 0.0)]))
        assert gate.into == pytest.approx((1.0, 0.0))
        assert gate.half == pytest.approx((d, d))
        assert gate.on == pytest.approx(route[4])
        assert gate.far == pytest.approx(9.0)
    right = _gate(route, 4)
    assert right is not None
    assert (right.last, right.side) == (4, -1.0)
    assert right.points == pytest.approx(route[4:5])
    assert _gate(np.array([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]), 1) is None


@pytest.mark.parametrize("wheelchair", [False, True])
@pytest.mark.parametrize("walls", [BEND, COLONNADE], ids=["bend", "colonnade"])
def test_walkers_keep_their_half_of_the_bend_and_clear_of_its_walls(wheelchair: bool, walls: Segments, agent_factory: Callable[..., BaseAgent]) -> None:
    """Both streams at once, from every place across their halves: none cuts the bend through the other's half, none
    clips the corner, a pillar or a wall."""
    planner = _planner(walls)
    agents, goals = [], {}
    places = np.arange(0.9, 3.2, 0.45).tolist()
    for k, d in enumerate(places):
        agents += [_walker(agent_factory, k, (21.0, d), wheelchair), _walker(agent_factory, 100 + k, (40.0 + d, 16.0), wheelchair)]
        goals[k], goals[100 + k] = (NORTH[0] - 2.0, NORTH[1]), (WEST[0], WEST[1] - 2.0)
    trace = _walk(planner, agents, goals)
    body = 0.325 if wheelchair else 0.25
    for aid, points in trace.items():
        assert math.dist(points[-1], goals[aid]) < 0.5
        assert _clearance(points, walls).min() >= body + SIDE_GAP
        legs = points[(points[:, 1] > 4.0) | (points[:, 0] < 36.0)]
        bend = points[(points[:, 1] <= 4.0) & (points[:, 0] >= 36.0)]
        east = np.where(legs[:, 0] < 36.0, legs[:, 1], 40.0 - legs[:, 0])  # > 0 in the inner half
        own = east if aid < 100 else -east
        far = np.hypot(*(points[[0, -1], None] - legs[None]).transpose(2, 0, 1)).min(axis=0) > 6.0  # its ends lie as the test put them
        assert own[far].min() > -body
        out = np.hypot(*(bend - CORNER).T)
        if aid < 100:
            assert out.max() < 4.0 + body
        else:
            assert out.min() > 4.0 - body


def test_a_walker_at_its_own_place_is_not_planned_anew(agent_factory: Callable[..., BaseAgent], monkeypatch: pytest.MonkeyPatch) -> None:
    """Its own place round the corner is its route: far out from the corner's point it has not strayed from it."""
    planner = _planner(BEND)
    planned: list[int] = []
    plan = planner._plan

    def counted(requests: list[PlanRequest]) -> dict:
        planned.extend(aid for aid, _, _ in requests)
        return plan(requests)

    monkeypatch.setattr(planner, "_plan", counted)
    _walk(planner, [_walker(agent_factory, 1, (4.0, 0.9))], {1: (38.0, 42.0)})
    assert len(planned) <= 2


def test_a_walker_that_trails_a_wall_keeps_to_its_route(agent_factory: Callable[..., BaseAgent]) -> None:
    """The wall, met by the cane, leads it round the corner: no place further out, no point in sight."""
    planner = _planner(BEND)
    cane = _walker(agent_factory, 1, (20.0, 2.0))
    cane.params = attrs.evolve(cane.params, wall_trailing=WallTrailing(offset=0.42, reach=4.5))
    cmds = _to({1: (38.0, 42.0)})
    planner.compute([cane], cmds)
    for at in ((32.0, 3.0), (34.0, 2.9), (36.6, 3.4)):
        _move(cane, at)
        goal = planner.compute([cane], cmds)[1]
        route, idx = planner._path_cache[1][1], planner._path_cache[1][3]
        assert (goal.x, goal.y) == (route[idx + 1].x, route[idx + 1].y)
        assert idx == planner.advance_along_path(Pose2D(x=at[0], y=at[1]), route, 0, planner._arrive(1))


def test_a_narrow_door_is_taken_at_its_point(agent_factory: Callable[..., BaseAgent]) -> None:
    """Off a 5 m corridor into a room through a 1.0 m door: there are no files beyond the door to keep, so nobody walks on
    past it, and all go through clear of its jambs."""
    walls: Segments = [((0.0, 0.0), (10.0, 0.0)), ((11.0, 0.0), (30.0, 0.0)), ((30.0, 0.0), (30.0, -5.0)), ((30.0, -5.0), (0.0, -5.0)), ((0.0, -5.0), (0.0, 0.0)), ((4.0, 0.0), (4.0, 8.0)), ((4.0, 8.0), (18.0, 8.0)), ((18.0, 8.0), (18.0, 0.0))]
    planner = _planner(walls)
    agents = [_walker(agent_factory, k, (1.5, y)) for k, y in enumerate((-0.8, -1.6, -2.4))]
    trace = _walk(planner, agents, {k: (10.5, 5.0) for k in range(3)})
    for points in trace.values():
        assert math.dist(points[-1], (10.5, 5.0)) < 0.5
        assert points[:, 0].max() < 11.0
        assert _clearance(points, walls).min() >= 0.38 - 0.02


@pytest.mark.parametrize("door", [0.0, 1.0])
@pytest.mark.parametrize("start", [-3.0, -2.0, -1.0, 0.0, 1.0])
def test_a_wheelchair_user_does_not_turn_back_at_a_door(door: float, start: float, agent_factory: Callable[..., BaseAgent]) -> None:
    """Before a door its route moves to its lane side (`_keep_side`): a jog, to the left and at once straight on again.
    Taken as a corner at its own place, over a metre out, it rolled past the jog and came back to it (the twin's corner
    (116, 40): 7 of 9 wheelchair users)."""
    walls: Segments = [((0.0, -4.0), (30.0, -4.0)), ((30.0, -4.0), (30.0, 2.0)), ((30.0, 2.0), (0.0, 2.0)), ((0.0, 2.0), (0.0, -4.0)), ((14.0, -4.0), (14.0, door - 0.8)), ((14.0, door + 0.8), (14.0, 2.0))]
    planner = _planner(walls)
    trace = _walk(planner, [_walker(agent_factory, 1, (3.0, start), wheelchair=True)], {1: (27.0, door)})[1]
    assert math.dist(trace[-1], (27.0, door)) < 0.5
    assert _clearance(trace, walls).min() >= 0.325 + SIDE_GAP - 0.02
    metre = trace[4:] - trace[:-4]
    assert (metre[:-4] * metre[4:]).sum(axis=1).min() > 0.0  # no metre goes back on the one before


@pytest.mark.parametrize("pillar", [False, True])
def test_a_bend_round_no_wall_is_no_corner(pillar: bool, agent_factory: Callable[..., BaseAgent]) -> None:
    """Its route bends along a lane's edge or round a pillar, no corridor's wall between the points before and after the
    bend: it is laid that way, and the walker off to the side comes over to it. Taken as a corner at its own place, the
    walker stayed out there up to the bend and only then came across, into the stream at the next corner (the twin's
    (148, 140))."""
    walls: Segments = [((0.0, -4.0), (60.0, -4.0)), ((60.0, -4.0), (60.0, 4.0)), ((60.0, 4.0), (0.0, 4.0)), ((0.0, 4.0), (0.0, -4.0))]
    if pillar:
        walls += _pillar(30.0, 0.6)
    planner = _planner(walls)
    agent, cmds = _walker(agent_factory, 1, (6.0, 3.0)), _to({1: (55.0, 0.6)})
    planner.compute([agent], cmds)
    bend = (30.0, 1.5 if pillar else 1.0)
    route = [(5.0, 0.6 if pillar else 1.0), bend, (50.0, 0.6), (55.0, 0.6)]
    key, _, _, _ = planner._path_cache[1]
    planner._path_cache[1] = (key, [Pose2D(x=x, y=y) for x, y in route], np.array(route), 0)
    goals = {1: Pose2D(x=bend[0], y=bend[1])}
    planner._take_gates({1: agent.state.pose}, goals)
    assert (goals[1].x, goals[1].y) == bend
