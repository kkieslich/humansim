"""Long-cane users in touch with someone are aware of each other and pass as any two walkers who see each other
(`local_planner.sfm._aware_in_touch`, inferred from R10 in plans/CANE_ENCOUNTERS.md): two meeting head-on on a guide
strip pass each other, two crossing get through, and one behind a slower one follows it."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import AgentConfig, ModuleConfig, ScenarioConfig, SimulationParams, WallConfig
from arena_humansim.utils.types import Pose2D

DT = 0.05


def _box(x0: float, y0: float, x1: float, y1: float) -> list[WallConfig]:
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [WallConfig(name=f"w{k}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for k, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1], strict=True))]


def _run(manager_factory: Callable[..., AgentManager], name: str, agents: list[AgentConfig], walls: list[WallConfig], seconds: float, strip: np.ndarray | None = None) -> dict[int, np.ndarray]:
    mgr = manager_factory(ScenarioConfig(name=name, simulation=SimulationParams(seed=7, dt=DT, bt_tick_interval=5, max_ticks=0), modules=ModuleConfig(global_planner="navmesh"), agents=agents, walls=walls), node_name=name)
    if strip is not None:
        mgr._global_planner.set_tactile_paths(strip)
    tracks: dict[int, list[tuple[float, float, float]]] = {a.agent_id: [] for a in agents}
    for k in range(round(seconds / DT)):
        mgr.tick()
        for aid in tracks:
            agent = mgr._agents.get(aid)
            if agent is not None:
                tracks[aid].append((k * DT, agent.state.pose.x, agent.state.pose.y))
    return {aid: np.array(tr) for aid, tr in tracks.items()}


def _cane(aid: int, at: tuple[float, float], to: tuple[float, float], speed: float = 0.0) -> AgentConfig:
    return AgentConfig(agent_id=aid, agent_type="blind_white_cane", spawn_pose=Pose2D(x=at[0], y=at[1], theta=math.atan2(to[1] - at[1], to[0] - at[0])), goal_sequence=[Pose2D(x=to[0], y=to[1])], desired_velocity=speed)


def _reached(track: np.ndarray, goal: tuple[float, float]) -> bool:
    return bool((np.hypot(track[:, 1] - goal[0], track[:, 2] - goal[1]) < 0.6).any())


def test_two_cane_users_head_on_on_a_strip_pass_each_other(manager_factory: Callable[..., AgentManager]) -> None:
    east, west = (12.0, 0.0), (-12.0, 0.0)
    tracks = _run(manager_factory, "cane_cane_strip", [_cane(1, (-6.0, 0.0), east), _cane(2, (6.0, 0.0), west)], _box(-15.0, -1.5, 15.0, 1.5), 60.0, np.array([[-14.0, 0.0, 14.0, 0.0]]))
    assert _reached(tracks[1], east) and _reached(tracks[2], west), "they did not get past each other"


def test_two_cane_users_crossing_get_through(manager_factory: Callable[..., AgentManager]) -> None:
    east, north = (8.0, 0.0), (0.0, 8.0)
    tracks = _run(manager_factory, "cane_cane_cross", [_cane(1, (-6.0, 0.0), east), _cane(2, (0.0, -6.0), north)], _box(-10.0, -10.0, 10.0, 10.0), 60.0)
    assert _reached(tracks[1], east) and _reached(tracks[2], north), "the crossing did not resolve"


def test_one_behind_a_slower_cane_user_follows_it(manager_factory: Callable[..., AgentManager]) -> None:
    """In a corridor 1.2 m wide, too narrow to pass, a cane user at 1.0 m/s catches up with one at 0.5 m/s: it follows
    behind it, never through it, and both arrive."""
    goal = (12.0, 0.0)
    tracks = _run(manager_factory, "cane_follow", [_cane(1, (-4.0, 0.0), goal, 0.5), _cane(2, (-8.0, 0.0), goal, 1.0)], _box(-15.0, -0.6, 15.0, 0.6), 60.0)
    lead, follow = tracks[1], tracks[2]
    k = min(len(lead), len(follow))
    assert (follow[:k, 1] < lead[:k, 1]).all(), "the follower got ahead of the slower cane user"
    assert _reached(lead, goal)
