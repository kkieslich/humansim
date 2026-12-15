"""A stall is judged by the walker's own progress along its route (arc length advanced on the route it followed), and a
stalled walker plans anew with the passage it is stuck in priced up for it alone (`GlobalPlanner._stalled`,
`Router.plan`'s `avoid`). The passages it stalled in add up until it advances again, and one that cannot step aside
switches route only where the new one pays for the turn on the spot (`NavMeshPlanner._keeps_route`)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import attrs
import numpy as np
import pytest
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS, SampledLocomotion
from arena_humansim.core.pool import AgentPool
from arena_humansim.global_planner import STALL_M, STUCK_AHEAD, PassageCommand, route_ahead, route_progress
from arena_humansim.global_planner.navmesh import NavMeshPlanner, _turn_to
from arena_humansim.utils.types import Pose2D

#: a 20 x 6 m hall with a 2 x 2 m pillar north of its middle: the gap south of it (2.5 m) is the short way along y = 2,
#: the gap north of it (1.5 m) the other way
HALL = [((0.0, 0.0), (20.0, 0.0)), ((20.0, 0.0), (20.0, 6.0)), ((20.0, 6.0), (0.0, 6.0)), ((0.0, 6.0), (0.0, 0.0))]
PILLAR = [((9.0, 2.5), (11.0, 2.5)), ((11.0, 2.5), (11.0, 4.5)), ((11.0, 4.5), (9.0, 4.5)), ((9.0, 4.5), (9.0, 2.5))]
L_ROUTE = np.array([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0)])


def test_progress_is_the_arc_length_advanced_along_the_route() -> None:
    before = np.array([(1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (3.5, 0.0)])
    after = np.array([(1.5, 0.0), (1.0, 0.8), (0.6, -0.3), (4.2, 1.0)])
    moved = route_progress([L_ROUTE] * 4, [0] * 4, before, after)
    # forward along the leg; pushed sideways (no progress); pushed back; round the corner onto the next leg (no reset)
    assert moved == pytest.approx([0.5, 0.0, -0.4, 0.5 + 1.0])


def test_progress_only_looks_at_the_legs_around_the_last_passed_waypoint() -> None:
    """A route that folds back runs past the walker again further on: that later leg must not catch its position."""
    hairpin = np.array([(0.0, 0.0), (10.0, 0.0), (10.0, 1.0), *[(10.0 - k, 1.0) for k in range(1, 8)], (0.0, 1.0)])
    moved = route_progress([hairpin], [0], np.array([(2.0, 0.4)]), np.array([(2.5, 0.6)]))
    assert moved == pytest.approx([0.5])


def test_the_stuck_stretch_runs_stuck_ahead_along_the_route_from_the_walker() -> None:
    stretch = route_ahead(L_ROUTE, 0, np.array([3.0, 0.2]), STUCK_AHEAD)
    assert stretch[0] == pytest.approx((3.0, 0.0))
    assert stretch[-1] == pytest.approx((4.0, STUCK_AHEAD - 1.0))
    assert float(np.hypot(*np.diff(stretch, axis=0).T).sum()) == pytest.approx(STUCK_AHEAD)


def _planner(stall_time: float = 2.0, call: float = 0.25) -> NavMeshPlanner:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6)
    planner.set_walls(HALL + PILLAR)
    planner.set_timing(call, stall_time)
    return planner


def _stall_calls(planner: NavMeshPlanner, agent: BaseAgent, cmds: dict[int, Any], spots: list[tuple[float, float]], hold: bool = False) -> int | None:
    """Walk the agent through `spots` one `compute` each; the call at which its stall asked for a plan, None if never."""
    for call, (x, y) in enumerate(spots, start=1):
        agent.state.pose = Pose2D(x=x, y=y)
        if hold:
            planner._commands = {agent.state.agent_id: PassageCommand(hold=(x + 1.0, y, 1.0, 0.0))}
        planner.compute([agent], cmds)
        if planner.stall_replans.get(agent.state.agent_id):
            return call
    return None


def test_a_walker_jostled_sideways_stalls_though_it_moves_and_one_that_creeps_on_does_not(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """Moving is not progress: a walker pushed 0.4 m to and fro across its way each call (more than `STALL_M`, which kept
    a moved-distance check from ever firing) has stalled after `stall_time`; one that advances a little more than
    `STALL_M` per `stall_time` has not."""
    cmds = commands_factory(agent_ids=[1], target=(18.0, 1.0))
    jostled = agent_factory(agent_id=1, x=3.0, y=1.0)
    spots = [(3.0, 1.0 + 0.4 * (k % 2)) for k in range(20)]
    assert _stall_calls(_planner(), jostled, cmds, spots) == 9  # the first call starts counting, 8 calls of 0.25 s later
    creeping = agent_factory(agent_id=1, x=3.0, y=1.0)
    per_call = 1.1 * STALL_M / 8
    spots = [(3.0 + per_call * k, 1.0 + 0.4 * (k % 2)) for k in range(40)]
    assert _stall_calls(_planner(), creeping, cmds, spots) is None


def test_a_walker_held_for_its_turn_waits_without_stalling(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    cmds = commands_factory(agent_ids=[1], target=(18.0, 1.0))
    spots = [(3.0, 1.0)] * 20
    assert _stall_calls(_planner(), agent_factory(agent_id=1, x=3.0, y=1.0), cmds, spots, hold=True) is None
    assert _stall_calls(_planner(), agent_factory(agent_id=1, x=3.0, y=1.0), cmds, spots) == 9


def test_a_walker_held_still_for_a_robot_waits_without_stalling_and_counts_afresh_after(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """One the local planner holds still for a robot in its path (`AgentPool.robot_halted`, e.g. a long-cane user with
    `robot_response: halt`) waits for the robot, as one held for its turn does: no stall however long the robot takes.
    Once the halt ends its progress counts from there, a full `stall_time` (8 calls of 0.25 s)."""
    cmds = commands_factory(agent_ids=[1], target=(18.0, 1.0))
    agent = agent_factory(agent_id=1, x=3.0, y=1.0)
    pool = AgentPool()
    pool.add_agent(agent)
    planner = _planner()
    planner.attach(pool)
    pool.robot_halted[pool.idx(1)] = True
    assert _stall_calls(planner, agent, cmds, [(3.0, 1.0)] * 20) is None
    pool.robot_halted[pool.idx(1)] = False
    assert _stall_calls(planner, agent, cmds, [(3.0, 1.0)] * 20) == 8


def test_a_walker_a_standing_robot_slides_sideways_is_blocked_by_it(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """A walker on its way along y = 1 meets a robot standing on its line, whose push slides it sideways 0.08 m a call: it
    moves on, more than `STALL_M` in `BLOCK_WAIT_S` (2 s, 8 calls), but not along its route, so it is blocked by the robot
    as one that stands, and gets the way round it that brings it back onto its route (`_reroute`). One that walks on along
    its route past the robot is not."""
    from arena_humansim.global_planner import BLOCK_WAIT_S, ROBOT_STILL_S

    cmds = commands_factory(agent_ids=[1], target=(18.0, 1.0))
    robot = {424242: (6.0, 1.0, 0.3)}
    for slide, along, blocked in ((0.08, 0.0, True), (0.0, 0.2, False)):
        planner = _planner()
        agent = agent_factory(agent_id=1, x=1.0, y=1.0)
        for _ in range(round(ROBOT_STILL_S / 0.25) + 1):
            planner.set_robots(robot)
            planner.compute([agent], cmds)
        start = (5.3 - along * 4, 1.0)
        for k in range(round(BLOCK_WAIT_S / 0.25) + 2):
            agent.state.pose = Pose2D(x=start[0] + along * k, y=start[1] + slide * k)
            planner.set_robots(robot)
            planner.compute([agent], cmds)
        assert (1 in planner.blockers()) is blocked


def test_a_walker_whose_target_moves_stalls_as_any_other(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """A follower's target moves every call: a target change is no reset, so a follower that makes no progress stalls."""
    planner = _planner()
    agent = agent_factory(agent_id=1, x=3.0, y=1.0)
    targets = [commands_factory(agent_ids=[1], target=(18.0, 1.0 + 0.05 * (k % 2))) for k in range(2)]
    stalled_at = None
    for call in range(1, 15):
        planner.compute([agent], targets[call % 2])
        if planner.stall_replans:
            stalled_at = call
            break
    assert stalled_at == 9


def _ys_between(path: list[Pose2D] | np.ndarray, x0: float, x1: float) -> np.ndarray:
    """The route's y every 5 cm along it where it is between x0 and x1."""
    pts = np.array([(p.x, p.y) for p in path]) if isinstance(path, list) else path
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    s = np.arange(0.0, along[-1], 0.05)
    xs, ys = np.interp(s, along, pts[:, 0]), np.interp(s, along, pts[:, 1])
    return ys[(xs >= x0) & (xs <= x1)]


def test_a_stalled_walker_plans_round_the_passage_it_is_stuck_in_and_others_keep_the_short_way(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """Stuck before the gap south of the pillar, the walker plans anew with that gap priced up for it alone and goes
    north of the pillar; a walker next to it that has not stalled still takes the short way south."""
    planner = _planner()
    stuck, free = agent_factory(agent_id=1, x=7.5, y=2.0), agent_factory(agent_id=2, x=7.5, y=1.2)
    cmds = commands_factory(agent_ids=[1, 2], target=(17.0, 2.0))
    planner.compute([stuck, free], cmds)
    assert _ys_between(planner.get_cached_paths()[1], 9.0, 11.0).max() < 2.5
    for call in range(1, 12):
        free.state.pose = Pose2D(x=7.5 + 0.2 * call, y=1.2)
        planner.compute([stuck, free], cmds)
        if planner.stall_replans:
            break
    assert planner.stall_replans == {1: 1}
    paths = planner.get_cached_paths()
    assert _ys_between(paths[1], 9.0, 11.0).min() > 4.5
    assert _ys_between(paths[2], 9.0, 11.0).max() < 2.5


def test_avoid_prices_edges_for_one_request_and_leaves_the_router_as_it_was(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    planner = _planner()
    planner.compute([agent_factory(agent_id=1, x=2.0, y=2.0)], commands_factory(agent_ids=[1], target=(17.0, 2.0)))
    router = planner._router
    start, goal = np.array([7.5, 2.0]), np.array([17.0, 2.0])
    plain = router.plan(start, goal, try_line_of_sight=False)
    assert plain is not None and _ys_between(plain[0], 9.0, 11.0).max() < 2.5
    avoid = planner._stuck_edges(router, [(np.array([(7.5, 2.0), (9.0, 2.0)]), 30.0)])
    assert avoid
    priced = router.plan(start, goal, try_line_of_sight=False, avoid=avoid)
    assert priced is not None and _ys_between(priced[0], 9.0, 11.0).min() > 4.5
    again = router.plan(start, goal, try_line_of_sight=False)
    assert again is not None and np.array_equal(again[0], plain[0])


def _wheelchair(agent: BaseAgent, pivot: float = 1.0) -> BaseAgent:
    """`agent` with a body that moves along its heading only and turns on the spot at `pivot` [rad/s]."""
    agent.params = attrs.evolve(agent.params, pivot_angular_velocity=pivot, locomotion=SampledLocomotion(active=True, kinematics=KINEMATICS.index("along_heading"), footprint_length=1.1))
    return agent


def _side(path: list[Pose2D]) -> str:
    """Which way round the pillar a route goes: north or south."""
    return "N" if _ys_between(path, 9.0, 11.0).max() > 3.5 else "S"


@pytest.mark.parametrize("wheelchair", [False, True])
def test_a_walker_stalled_at_both_ways_round_keeps_one_and_its_passages_add_up(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]], wheelchair: bool) -> None:
    """A walker that stalls again and again on the spot remembers every passage it stalled in: priced up for the gap
    south of the pillar it takes the way north, and stalled there too it does not swing back south (each stall priced
    only the passage of that stall before, and the walker went south, north, south, north ...). It faces the first leg of
    each new route, as a wheelchair that turned onto it would."""
    planner = _planner()
    agent = agent_factory(agent_id=1, x=7.5, y=2.0)
    if wheelchair:
        _wheelchair(agent)
    cmds = commands_factory(agent_ids=[1], target=(17.0, 2.0))
    sides, passages = [], []
    for _ in range(60):
        planner.compute([agent], cmds)
        if len(sides) <= planner.stall_replans.get(1, 0):
            path = planner.get_cached_paths()[1]
            sides.append(_side(path))
            passages.append(len(planner._stuck.get(1, ([], 0.0))[0]))
            agent.state.pose = Pose2D(x=7.5, y=2.0, theta=math.atan2(path[1].y - path[0].y, path[1].x - path[0].x))
    assert sides == ["S", "N", "N", "N", "N", "N", "N", "N"]
    assert passages == list(range(8))


def test_a_walker_forgets_its_passages_once_it_advances_again(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    planner = _planner()
    agent = agent_factory(agent_id=1, x=7.5, y=2.0)
    cmds = commands_factory(agent_ids=[1], target=(17.0, 2.0))
    for _ in range(20):
        planner.compute([agent], cmds)
    assert planner.stall_replans == {1: 2}
    assert len(planner._stuck[1][0]) == 2
    path = np.array([(p.x, p.y) for p in planner.get_cached_paths()[1]])
    way = (path[1] - path[0]) / np.hypot(*(path[1] - path[0]))
    agent.state.pose = Pose2D(x=7.5 + 0.5 * STALL_M * way[0], y=2.0 + 0.5 * STALL_M * way[1])
    planner.compute([agent], cmds)
    assert 1 in planner._stuck
    agent.state.pose = Pose2D(x=7.5 + 1.1 * STALL_M * way[0], y=2.0 + 1.1 * STALL_M * way[1])
    planner.compute([agent], cmds)
    assert 1 not in planner._stuck


def _cane_user(planner: NavMeshPlanner, agent: BaseAgent) -> AgentPool:
    """Make the agent a long-cane user (no sight, a cane) in a pool the planner sees."""
    pool = AgentPool()
    pool.add_agent(agent)
    i = pool.idx(agent.state.agent_id)
    pool.vision_range[i] = 0.0
    pool.cane_reach[i] = 1.05
    planner.attach(pool)
    return pool


def test_a_cane_user_keeps_its_passages_on_its_detour_and_forgets_them_once_past(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """A long-cane user cannot see the way round the other side of the pillar: advancing along its new route there is no
    news about the gaps it stalled in, and it keeps them priced. Once past the pillar, nearer its target than where it
    stalled, it forgets them. (A sighted walker forgets them as soon as it advances again, above.)"""
    planner = _planner()
    agent = agent_factory(agent_id=1, x=7.5, y=2.0)
    _cane_user(planner, agent)
    cmds = commands_factory(agent_ids=[1], target=(17.0, 2.0))
    for _ in range(20):
        planner.compute([agent], cmds)
    assert planner.stall_replans == {1: 2}
    assert len(planner._stuck[1][0]) == 2
    path = np.array([(p.x, p.y) for p in planner.get_cached_paths()[1]])
    way = (path[1] - path[0]) / np.hypot(*(path[1] - path[0]))
    agent.state.pose = Pose2D(x=7.5 + 1.1 * STALL_M * way[0], y=2.0 + 1.1 * STALL_M * way[1])
    planner.compute([agent], cmds)
    assert len(planner._stuck[1][0]) == 2, "it advanced along its route, but it has not got past where it stalled"
    for x in np.arange(path[1][0], 12.01, 0.25):
        agent.state.pose = Pose2D(x=float(x), y=float(np.interp(x, path[:, 0], path[:, 1])))
        planner.compute([agent], cmds)
    assert 1 not in planner._stuck


@pytest.mark.parametrize("cane", [True, False], ids=["cane_user", "sighted"])
def test_a_cane_user_that_stalls_on_both_sides_of_a_pillar_in_turn_does_not_swing_back(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]], cane: bool) -> None:
    """Stalled south of the pillar it takes the way north, walks a stretch of it (progress along its new route) and stalls
    there too. A long-cane user prices both gaps then and keeps the way north from where it stands. Forgetting the gap
    south when it advanced on the way north, it priced only the north one at its second stall and went back south: it
    swung from one side to the other at each stall (a long-cane user wedged at a pillar in a stream, nx66,
    g1_straight_a). A sighted walker forgets the gap south as it advances, as before."""
    planner = _planner()
    agent = agent_factory(agent_id=1, x=7.5, y=2.0)
    if cane:
        _cane_user(planner, agent)
    cmds = commands_factory(agent_ids=[1], target=(17.0, 2.0))
    while planner.stall_replans.get(1, 0) < 1:
        planner.compute([agent], cmds)
    path = planner.get_cached_paths()[1]
    assert _side(path) == "N"
    points = np.array([(p.x, p.y) for p in path])
    way = (points[1] - points[0]) / np.hypot(*(points[1] - points[0]))
    there = points[0] + 2.0 * STALL_M * way  # along the way north, not yet past the pillar
    agent.state.pose = Pose2D(x=float(there[0]), y=float(there[1]))
    while planner.stall_replans.get(1, 0) < 2:
        planner.compute([agent], cmds)
    assert len(planner._stuck[1][0]) == (2 if cane else 1)
    if cane:
        assert _side(planner.get_cached_paths()[1]) == "N"


def test_a_wheelchair_switches_route_only_where_the_new_one_pays_for_its_turn(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """A wheelchair stalled on the way north of the pillar, both gaps priced up for it, facing its way north: the way
    south costs it less, but it turns on the spot to face it. It switches where the gain is worth more than the turn at
    its pivot speed (at its desired speed, the walking that turn costs), keeps its route where not; a walker that steps
    any way at once switches."""
    planner = _planner()
    agent = agent_factory(agent_id=1, x=7.5, y=2.0)
    cmds = commands_factory(agent_ids=[1], target=(17.0, 2.0))
    for _ in range(20):
        planner.compute([agent], cmds)
    assert planner.stall_replans == {1: 2}
    cached = planner.get_cached_paths()[1]
    assert _side(cached) == "N"
    router, here, target = planner._router, np.array([7.5, 2.0]), cmds[1].target_pose
    south = router.plan(here, np.array([17.0, 2.0]), try_line_of_sight=False)
    assert south is not None and _side([Pose2D(x=x, y=y) for x, y in south[0]]) == "S"
    pose = Pose2D(x=7.5, y=2.0, theta=math.atan2(cached[1].y - cached[0].y, cached[1].x - cached[0].x))
    north = np.vstack([here, planner._path_cache[1][2][1:]])
    cost_now, cost_new = planner._priced_costs(router, 1, [north, south[0]])
    turn = _turn_to(south[0], here, pose.theta) - _turn_to(north, here, pose.theta)
    assert cost_new < cost_now and turn > 0.5
    speed = planner._stuck[1][1]
    pivot = speed * turn / (cost_now - cost_new)  # the pivot speed at which the turn costs what the way south gains
    assert not planner._keeps_route(router, 1, pose, target, south[0])
    planner._pivots = {1: 0.5 * pivot}
    assert planner._keeps_route(router, 1, pose, target, south[0])
    planner._pivots = {1: 2.0 * pivot}
    assert not planner._keeps_route(router, 1, pose, target, south[0])


def test_a_stuck_wheelchair_leaves_its_route_though_it_turns_round(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """The passage a wheelchair stalled in costs it far more than a turn on the spot: stalled in front of the gap south
    of the pillar, at a slow pivot, it still takes the way north."""
    planner = _planner()
    agent = _wheelchair(agent_factory(agent_id=1, x=7.5, y=2.0), pivot=0.6)
    cmds = commands_factory(agent_ids=[1], target=(17.0, 2.0))
    for _ in range(12):
        planner.compute([agent], cmds)
    assert planner.stall_replans == {1: 1}
    assert _side(planner.get_cached_paths()[1]) == "N"
