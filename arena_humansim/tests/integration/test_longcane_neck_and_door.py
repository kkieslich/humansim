"""Integration tests for long-cane shoreline trailing past Decision-5 dock-pillar necks and 1.5 m doors (#217)."""

from __future__ import annotations

import math
from collections.abc import Callable

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import AgentConfig, ModuleConfig, ScenarioConfig, SimulationParams, WallConfig
from arena_humansim.utils.types import Pose2D
from rclpy.parameter import Parameter

DT = 0.05
PILLAR_X, PILLAR_Y, PILLAR_R = 133.5, -2.25, 0.35


def _box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def _ring(cx: float, cy: float, r: float, n: int = 16) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pts = [(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def test_long_cane_walkers_clear_decision5_dock_pillar_neck_with_zero_orbiting(
    manager_factory: Callable[..., AgentManager],
) -> None:
    segs = [
        ((118.0, -5.0), (148.0, -5.0)),
        ((118.0, 4.0), (148.0, 4.0)),
        ((118.0, -5.0), (118.0, 4.0)),
        ((148.0, -5.0), (148.0, 4.0)),
        *_box(130.75, -4.49, 131.75, -3.29),
        *_box(131.75, -4.49, 132.75, -3.29),
        *_box(130.86, -4.94, 131.64, -4.53),
        *_box(131.86, -4.94, 132.64, -4.53),
        *_ring(PILLAR_X, PILLAR_Y, PILLAR_R, n=16),
    ]
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(segs)]
    goals = {
        1: Pose2D(x=120.5, y=-4.2),
        2: Pose2D(x=120.5, y=-3.2),
        3: Pose2D(x=145.5, y=-4.2),
        4: Pose2D(x=145.5, y=-2.5),
        5: Pose2D(x=120.5, y=-1.5),
        6: Pose2D(x=145.5, y=-1.5),
    }
    agents = [
        AgentConfig(agent_id=1, agent_type="blind_white_cane", spawn_pose=Pose2D(x=145.5, y=-4.3, theta=math.pi), goal_sequence=[goals[1]]),
        AgentConfig(agent_id=2, agent_type="blind_white_cane", spawn_pose=Pose2D(x=143.0, y=-3.8, theta=math.pi), goal_sequence=[goals[2]]),
        AgentConfig(agent_id=3, agent_type="blind_white_cane", spawn_pose=Pose2D(x=120.5, y=-4.3, theta=0.0), goal_sequence=[goals[3]]),
        AgentConfig(agent_id=4, agent_type="blind_white_cane", spawn_pose=Pose2D(x=123.0, y=-2.0, theta=0.0), goal_sequence=[goals[4]]),
        AgentConfig(agent_id=5, agent_type="wheelchair_manual", spawn_pose=Pose2D(x=145.0, y=-1.5, theta=math.pi), goal_sequence=[goals[5]]),
        AgentConfig(agent_id=6, agent_type="adult", spawn_pose=Pose2D(x=121.0, y=-1.5, theta=0.0), goal_sequence=[goals[6]]),
    ]
    scenario = ScenarioConfig(
        name="d5_pillar_neck",
        simulation=SimulationParams(seed=7, dt=DT),
        modules=ModuleConfig(global_planner="navmesh", local_planner="sfm"),
        walls=walls,
        agents=agents,
    )
    mgr = manager_factory(
        scenario,
        node_name="test_d5_pillar_neck",
        extra_params=[
            Parameter("global_planner.lane_side", Parameter.Type.STRING, "left"),
            Parameter("global_planner.clearance_margin", Parameter.Type.DOUBLE, 0.25),
        ],
    )

    arrived: set[int] = set()
    near_pillar_s = {aid: 0.0 for aid in goals}
    prev_angle: dict[int, float] = {}
    signed_wind = {aid: 0.0 for aid in goals}
    unsigned_wind = {aid: 0.0 for aid in goals}

    for _ in range(int(75.0 / DT)):
        mgr.tick()
        for aid, goal in goals.items():
            if aid in arrived:
                continue
            idx = mgr._pool._id_to_idx.get(aid)
            if idx is None:
                arrived.add(aid)
                continue
            x, y = float(mgr._pool.pos[idx, 0]), float(mgr._pool.pos[idx, 1])
            dist_p = math.hypot(x - PILLAR_X, y - PILLAR_Y)
            if dist_p < PILLAR_R + 0.9:
                near_pillar_s[aid] += DT
                ang = math.atan2(y - PILLAR_Y, x - PILLAR_X)
                if aid in prev_angle:
                    d = math.remainder(ang - prev_angle[aid], math.tau)
                    signed_wind[aid] += d
                    unsigned_wind[aid] += abs(d)
                prev_angle[aid] = ang
            if math.hypot(x - goal.x, y - goal.y) < 0.6:
                arrived.add(aid)
        if len(arrived) == len(goals):
            break

    assert arrived == set(goals), f"unarrived walkers: {set(goals) - arrived}"
    for aid in (1, 2, 3, 4):
        turns = unsigned_wind[aid] / math.tau
        reversal_turns = (unsigned_wind[aid] - abs(signed_wind[aid])) / math.tau
        assert turns < 0.75, f"cane walker {aid} orbited pillar {turns:.2f} turns"
        assert reversal_turns < 0.10, f"cane walker {aid} oscillated {reversal_turns:.2f} turns around pillar"
        assert near_pillar_s[aid] < 10.0, f"cane walker {aid} lingered {near_pillar_s[aid]:.1f} s near pillar"


def test_long_cane_and_adult_walkers_clear_narrow_150cm_bulkhead_door_corridor(
    manager_factory: Callable[..., AgentManager],
) -> None:
    segs = [
        ((12.0, 14.0), (26.0, 14.0)),
        ((12.0, 26.0), (26.0, 26.0)),
        ((12.0, 14.0), (12.0, 26.0)),
        ((26.0, 14.0), (26.0, 19.25)),
        ((26.0, 20.75), (26.0, 26.0)),
        ((26.0, 18.0), (40.0, 18.0)),
        ((26.0, 22.0), (40.0, 22.0)),
        ((40.0, 18.0), (40.0, 22.0)),
    ]
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(segs)]
    goals = {
        1: Pose2D(x=37.0, y=20.0),
        2: Pose2D(x=37.0, y=19.2),
        3: Pose2D(x=15.0, y=20.0),
        4: Pose2D(x=15.0, y=21.5),
    }
    agents = [
        AgentConfig(agent_id=1, agent_type="blind_white_cane", spawn_pose=Pose2D(x=16.0, y=20.0, theta=0.0), goal_sequence=[goals[1]]),
        AgentConfig(agent_id=2, agent_type="adult", spawn_pose=Pose2D(x=18.0, y=21.2, theta=0.0), goal_sequence=[goals[2]]),
        AgentConfig(agent_id=3, agent_type="blind_white_cane", spawn_pose=Pose2D(x=37.0, y=20.0, theta=math.pi), goal_sequence=[goals[3]]),
        AgentConfig(agent_id=4, agent_type="adult", spawn_pose=Pose2D(x=35.0, y=19.0, theta=math.pi), goal_sequence=[goals[4]]),
    ]
    scenario = ScenarioConfig(
        name="reading_corridor_door",
        simulation=SimulationParams(seed=5, dt=DT),
        modules=ModuleConfig(global_planner="navmesh", local_planner="sfm"),
        walls=walls,
        agents=agents,
    )
    mgr = manager_factory(scenario, node_name="test_reading_corridor_door", extra_params=[Parameter("global_planner.lane_side", Parameter.Type.STRING, "left")])
    arrived: set[int] = set()
    for _ in range(int(60.0 / DT)):
        mgr.tick()
        for aid, goal in goals.items():
            idx = mgr._pool._id_to_idx.get(aid)
            if idx is None or math.hypot(float(mgr._pool.pos[idx, 0]) - goal.x, float(mgr._pool.pos[idx, 1]) - goal.y) < 0.6:
                arrived.add(aid)
        if len(arrived) == len(goals):
            break
    assert arrived == set(goals)
