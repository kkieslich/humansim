"""A long-cane user stops on contact and stands; it does not back off from its way (`sfm._stand_rather_than_back_off`,
plans/CANE_ENCOUNTERS.md R2). Pushed back, a walker turns round on a small loop (it turns no faster than its turn rate),
so a cane user backing off before every walker of a stream coming its way circles in place."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.pool import AgentPool
from arena_humansim.local_planner.sfm import SFMPlanner
from arena_humansim.utils.types import Pose2D


def _velocity_of_first(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent], blind: bool, at: tuple[float, float]) -> np.ndarray:
    """Walker 1 stands at the origin facing west, its goal 10 m west; walker 2 at `at` walks east into it. Walker 1
    perceives walker 2 (by its cane, or by sight) and walker 2 perceives walker 1."""
    pool = pool_empty(capacity=4)
    planner = SFMPlanner(occlusion=False)
    planner.attach(pool)
    pool.add_agent(agent_factory(agent_id=1, x=0.0, y=0.0))
    pool.add_agent(agent_factory(agent_id=2, x=at[0], y=at[1]))
    pool.theta[:2] = (np.pi, 0.0)
    pool.vel[:2] = ((0.0, 0.0), (1.0, 0.0))
    pool.desired_vel[:2] = (0.41, 1.2)
    pool.vision_range[:2] = (0.0 if blind else 5.0, 5.0)
    pool.cane_reach[:2] = (1.05 if blind else 0.0, 0.0)
    pool.cane_width[:2] = (0.6 if blind else 0.0, 0.0)
    pool.set_goals({1: Pose2D(x=-10.0, y=0.0), 2: Pose2D(x=10.0, y=at[1])})
    pool.set_neighbor_csr(np.array([0, 1, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32))
    planner.compute_pool(pool, dt=0.5)
    return pool.vel[0].copy()


def test_a_cane_user_pushed_back_by_whom_it_touches_stands_rather_than_backs_off(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    sighted = _velocity_of_first(pool_empty, agent_factory, blind=False, at=(-0.5, 0.0))
    assert sighted[0] > 0.0, "the push from one this close is stronger than the pull to the goal: a sighted walker backs off"
    cane = _velocity_of_first(pool_empty, agent_factory, blind=True, at=(-0.5, 0.0))
    assert cane[0] <= 0.0, "a cane user does not back off from its way: it stands"


def test_a_cane_user_keeps_the_part_of_the_push_to_the_side(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    sighted = _velocity_of_first(pool_empty, agent_factory, blind=False, at=(-0.5, 0.2))
    cane = _velocity_of_first(pool_empty, agent_factory, blind=True, at=(-0.5, 0.2))
    assert cane[0] <= 0.0
    assert cane[1] < 0.0, "pushed off to the side it steps aside"
    np.testing.assert_allclose(cane[1], sighted[1], rtol=1e-12, atol=1e-12)
