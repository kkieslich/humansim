"""A long-cane user trailing a wall turns an outer corner where a box stands flush in it (two robot bays boxed off for
walkers at a hall corner) without stopping short of its route's corner point (navmesh, sfm, the type's own settings).

Before the corner points kept only the body clearance and the waypoint advanced only once passed, the walker spent
10-14 s within 1.5 m of the box corner, hovering short of a point the wall push kept it from reaching.

Keeping left, heading south with the corridor on the west side, it trails the east wall, its own side's (the west one
is the other direction's: plans/CANE_ENCOUNTERS.md R8), and where its turn leaves that wall it crosses the open floor
straight to the corridor's mouth, never further from a wall than its type's trailing reach."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import AgentConfig, ModuleConfig, ScenarioConfig, SimulationParams, WallConfig
from arena_humansim.utils.types import Pose2D
from rclpy.parameter import Parameter

DT = 0.05
#: the hall's west wall x = 0 runs north from its corner (0, 0), the side corridor (2 m wide) runs west from it, and a
#: 1.2 x 2 m box stands flush in the corner
WALLS = [
    ((0.0, 0.0), (0.0, 20.0)),
    ((0.0, 0.0), (-12.0, 0.0)),
    ((-12.0, -2.0), (0.0, -2.0)),
    ((0.0, -2.0), (0.0, -8.0)),
    ((0.0, -8.0), (8.0, -8.0)),
    ((8.0, -8.0), (8.0, 20.0)),
    ((0.0, 20.0), (8.0, 20.0)),
    ((-12.0, 0.0), (-12.0, -2.0)),
    ((0.0, 0.0), (1.2, 0.0)),
    ((1.2, 0.0), (1.2, 2.0)),
    ((1.2, 2.0), (0.0, 2.0)),
]
BOX_CORNER = (1.2, 0.0)
GOAL = Pose2D(x=-11.0, y=-1.0)
SPAWN = (3.0, 18.0)
#: once this far from its spawn (on open floor, 2-3 m from the walls), the walker stays within `NEAR_WALL` of a wall,
#: the blind_white_cane type's `wall_trailing.reach` [m]
LEFT_SPAWN, NEAR_WALL = 3.0, 4.5


def _wall_distance(x: float, y: float) -> float:
    seg = np.array(WALLS, dtype=np.float64)
    a, ab = seg[:, 0], seg[:, 1] - seg[:, 0]
    t = np.clip(((np.array([x, y]) - a) * ab).sum(axis=1) / (ab * ab).sum(axis=1), 0.0, 1.0)
    return float(np.hypot(*(np.array([x, y]) - (a + t[:, None] * ab)).T).min())


def test_a_long_cane_user_turns_a_boxed_corner_without_hovering_at_it(manager_factory: Callable[..., AgentManager]) -> None:
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(WALLS)]
    agent = AgentConfig(agent_id=1, agent_type="blind_white_cane", spawn_pose=Pose2D(x=SPAWN[0], y=SPAWN[1], theta=-np.pi / 2), goal_sequence=[GOAL])
    scenario = ScenarioConfig(name="trailing_corner", simulation=SimulationParams(seed=1, dt=DT), modules=ModuleConfig(global_planner="navmesh", local_planner="sfm"), walls=walls, agents=[agent])
    mgr = manager_factory(scenario, node_name="test_trailing_corner", extra_params=[Parameter("global_planner.lane_side", Parameter.Type.STRING, "left")])
    near = 0.0
    out = 0.0
    east = []
    arrived = False
    for _ in range(int(120.0 / DT)):
        mgr.tick()
        i = mgr._pool._id_to_idx.get(1)
        if i is None:
            arrived = True
            break
        x, y = float(mgr._pool.pos[i, 0]), float(mgr._pool.pos[i, 1])
        if np.hypot(x - BOX_CORNER[0], y - BOX_CORNER[1]) < 1.5:
            near += DT
        if np.hypot(x - SPAWN[0], y - SPAWN[1]) > LEFT_SPAWN:
            out = max(out, _wall_distance(x, y))
        if 6.0 < y < 14.0:
            east.append(x)
        if np.hypot(x - GOAL.x, y - GOAL.y) < 0.5:
            arrived = True
            break
    assert arrived
    assert 0.0 < near <= 8.0, f"{near:.1f} s within 1.5 m of the box corner"
    assert out <= NEAR_WALL, f"{out:.2f} m from the nearest wall on open floor"
    assert east and min(east) > 8.0 - 1.0, f"trails the west wall (x down to {min(east):.2f}), not its own, the east one"
