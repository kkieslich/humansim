"""A wheelchair (HSFM, `heading_source` total, `along_heading`) that stands facing away from its way beside furniture
turns round on the spot and drives off (office_1, seed 317: one stood 135 s rocking about its heading)."""

from __future__ import annotations

import math
from collections.abc import Callable

import attrs
import numpy as np

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import SampledLocomotion
from arena_humansim.core.locomotion import LocomotionExtension
from arena_humansim.core.pool import AgentPool
from arena_humansim.local_planner.hsfm import HSFMPlanner
from arena_humansim.utils.types import Pose2D

DT = 0.05
#: The walker, its goal and the furniture round it as they were (office_1_infra quickest stations, seed 317, 702 s):
#: a chair 0.65 m to the north-west, one to the south-west and one to the south-east, desks to the north and south
START, HEADING, GOAL = (33.3744, 19.6329), 1.2222, (32.7118, 19.6242)
BOXES = [
    [(33.147, 20.238), (32.616, 19.995), (32.33, 20.621), (32.86, 20.864)],
    [(32.658, 19.016), (33.161, 18.722), (32.814, 18.127), (32.31, 18.422)],
    [(34.035, 18.868), (34.61, 18.967), (34.727, 18.288), (34.152, 18.189)],
    [(31.85, 21.2), (33.55, 21.2), (33.55, 22.0), (31.85, 22.0)],
    [(31.85, 17.0), (33.55, 17.0), (33.55, 17.8), (31.85, 17.8)],
]


def _wheelchair(agent_factory: Callable[..., BaseAgent]) -> BaseAgent:
    chair = agent_factory(agent_id=1, x=START[0], y=START[1])
    chair.state.pose.theta = HEADING
    chair.state.desired_velocity = 0.511
    lp = {"relaxation_time": 0.602, "repulsion_strength": 2.246, "repulsion_range": 0.252, "anisotropy": 0.5, "side_bias": 0.5, "lateral_gain": 0.0, "lateral_damping": 1.5, "angular_gain": 4.0, "angular_damping": 4.0, "heading_source": 1.0}
    locomotion = SampledLocomotion(active=True, kinematics=1, footprint_length=1.1)
    chair.params = attrs.evolve(chair.params, agent_radius=0.325, max_velocity=1.335, min_turning_radius=0.05, pivot_angular_velocity=1.04, local_planner_params=lp, locomotion=locomotion)
    return chair


def test_a_wheelchair_facing_away_from_its_way_beside_furniture_turns_round_and_drives_off(agent_factory: Callable[..., BaseAgent]) -> None:
    pool = AgentPool(capacity=4)
    planner = HSFMPlanner()
    planner.attach(pool)
    locomotion = LocomotionExtension()
    locomotion.attach(pool)
    pool.add_agent(_wheelchair(agent_factory))
    pool.policy_idx[0] = 0
    planner.set_walls([(box[k], box[(k + 1) % 4]) for box in BOXES for k in range(4)])
    pool.set_goals({1: Pose2D(x=GOAL[0], y=GOAL[1])})
    pool.set_neighbor_csr(np.array([0, 0], dtype=np.int32), np.zeros(0, dtype=np.int32))
    facing = None
    for step in range(int(10.0 / DT)):
        planner.compute_pool(pool, dt=DT)
        locomotion.constrain(pool, DT, np.ones(1, dtype=np.bool_))
        pool.pos[0] += pool.vel[0] * DT
        to_goal = math.atan2(GOAL[1] - pool.pos[0, 1], GOAL[0] - pool.pos[0, 0])
        if facing is None and math.cos(to_goal - pool.theta[0]) > 0.0:
            facing = step * DT
    # turning half round at its 1.04 rad/s takes 3 s
    assert facing is not None and facing < 4.0, f"faces its way after {facing} s, heading {pool.theta[0]:.2f}"
    assert math.hypot(GOAL[0] - pool.pos[0, 0], GOAL[1] - pool.pos[0, 1]) < 0.3, f"stands at {pool.pos[0]}"
