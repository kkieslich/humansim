"""A planner that forgot its crowd plans the next one as a new planner does: the same seed gives the same crowd however
long the planner ran, and whoever it planned for, before the episode began."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.global_planner import LANE_WEIGHT
from arena_humansim.global_planner.navmesh import NavMeshPlanner
from arena_humansim.utils.types import Pose2D

#: two rooms with two doors between them: a crowd at one door makes the other the faster way
WALLS = [
    *[((0.0, 0.0), (20.0, 0.0)), ((20.0, 0.0), (20.0, 12.0)), ((20.0, 12.0), (0.0, 12.0)), ((0.0, 12.0), (0.0, 0.0))],
    *[((10.0, 0.0), (10.0, 2.0)), ((10.0, 4.0), (10.0, 8.0)), ((10.0, 10.0), (10.0, 12.0))],
]
#: what a planner keeps for its map, not for its crowd: filled as it plans, the same whoever asks
OF_THE_MAP = {"_routers", "_body_routers", "_router", "_mesh", "_meshed", "_snapped", "_lane_field", "_guide_grid", "_tactile_grid", "_free", "_wall_grid", "_priced", "_priced_state", "nogo_builds"}


def _planner() -> NavMeshPlanner:
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side="left", lane_weight=LANE_WEIGHT, congestion_interval=1.0)
    planner.set_walls(WALLS)
    planner.set_timing(0.25, 2.0)
    return planner


def _walk(planner: NavMeshPlanner, agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]], starts: list[tuple[float, float]], calls: int) -> list[dict[int, tuple[float, float]]]:
    """Walkers from `starts` to the other room, each call a step at their goals; the goals of every call."""
    agents = [agent_factory(agent_id=k, x=x, y=y) for k, (x, y) in enumerate(starts, start=1)]
    commands = commands_factory(agent_ids=[a.state.agent_id for a in agents], target=(18.0, 6.0))
    out = []
    for _ in range(calls):
        goals = planner.compute(agents, commands)
        out.append({aid: (goal.x, goal.y) for aid, goal in goals.items()})
        for agent in agents:
            at, goal = agent.state.pose, goals[agent.state.agent_id]
            way = np.array([goal.x - at.x, goal.y - at.y])
            way *= 0.3 / max(float(np.hypot(*way)), 0.3)
            agent.state.pose = Pose2D(x=at.x + float(way[0]), y=at.y + float(way[1]), theta=float(np.arctan2(way[1], way[0])))
    return out


#: a crowd that holds up the lower door, and the next one, which starts between the doors
BEFORE = [(8.0 + 0.4 * (k % 4), 2.2 + 0.4 * (k // 4)) for k in range(16)]
NEXT = [(2.0, 5.0 + 0.5 * k) for k in range(6)]


def test_the_next_crowd_walks_as_on_a_new_planner(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    fresh = _walk(_planner(), agent_factory, commands_factory, NEXT, 40)
    for calls_before in (1, 2, 3, 5, 23):  # the next congestion update is 3, 2, 1, 3 or 1 calls away
        planner = _planner()
        _walk(planner, agent_factory, commands_factory, BEFORE, calls_before)
        planner.forget_agents()
        assert _walk(planner, agent_factory, commands_factory, NEXT, 40) == fresh, f"after {calls_before} calls"


def test_a_planner_that_ran_empty_updates_the_congestion_when_a_new_one_does(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    updates = []
    for calls_before in range(5):
        planner = _planner()
        for _ in range(calls_before):
            planner.compute([], {})
        planner.forget_agents()
        agents = [agent_factory(agent_id=k, x=x, y=y) for k, (x, y) in enumerate(NEXT, start=1)]
        commands = commands_factory(agent_ids=[a.state.agent_id for a in agents], target=(18.0, 6.0))
        call = 0
        while planner._slowdown is None and call < 10:
            planner.compute(agents, commands)
            call += 1
        updates.append(call)
    assert updates == [4] * 5


def test_nothing_of_a_crowd_is_left_behind(agent_factory: Callable[..., BaseAgent], commands_factory: Callable[..., dict[int, Any]]) -> None:
    """Guards the next state someone adds: whatever a planner holds must be as in a new one, or belong to the map."""
    planner, new = _planner(), _planner()
    _walk(planner, agent_factory, commands_factory, BEFORE, 23)
    planner.forget_agents()
    kept = {name for name, value in vars(planner).items() if name not in OF_THE_MAP and isinstance(value, (dict, set, list, int, float, type(None))) and value != vars(new)[name]}
    assert not kept
    assert all(router._slow is None for router in (planner._router, *planner._routers.values()) if router is not None)
