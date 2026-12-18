"""Whom a long-cane user's cane or body touches perceives it in turn (`_aware_in_touch`), and a cane user senses whom its
body touches as well as what its cane reaches (`perception.default._cane_pairs`)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.pool import AgentPool
from arena_humansim.local_planner.sfm import _aware_in_touch
from arena_humansim.perception.default import _cane_pairs


def _pool(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent], spots: list[tuple[float, float]], sight: list[float]) -> AgentPool:
    pool = pool_empty(capacity=8)
    for k, (x, y) in enumerate(spots, start=1):
        pool.add_agent(agent_factory(agent_id=k, x=x, y=y))
    n = pool.n
    pool.theta[:n] = 0.0
    pool.vision_range[:n] = sight
    pool.cane_reach[:n] = np.where(np.asarray(sight) <= 0.0, 1.05, 0.0)
    pool.cane_width[:n] = np.where(np.asarray(sight) <= 0.0, 0.6, 0.0)
    return pool


def test_whom_a_cane_user_touches_perceives_it_in_turn(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    pool = _pool(pool_empty, agent_factory, [(0.0, 0.0), (0.8, 0.0), (3.0, 0.0)], [0.0, 5.0, 5.0])
    obs, nbr = _aware_in_touch(pool, 3, np.array([0, 2], dtype=np.int32), np.array([1, 1], dtype=np.int32))
    pairs = set(zip(obs.tolist(), nbr.tolist(), strict=True))
    assert (1, 0) in pairs, "the one the cane touches perceives the cane user"
    assert (0, 2) not in pairs and (2, 0) not in pairs, "one out of touch stays as it was"


def test_two_cane_users_in_touch_perceive_each_other(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    pool = _pool(pool_empty, agent_factory, [(0.0, 0.0), (0.9, 0.0)], [0.0, 0.0])
    obs, nbr = _aware_in_touch(pool, 2, np.array([0], dtype=np.int32), np.array([1], dtype=np.int32))
    assert set(zip(obs.tolist(), nbr.tolist(), strict=True)) == {(0, 1), (1, 0)}


def test_a_cane_user_senses_whom_its_body_touches_beside_it(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    """Beside it (out of its cane's rectangle ahead), bodies touching: sensed; a step further off: not."""
    pool = _pool(pool_empty, agent_factory, [(0.0, 0.0), (0.0, 0.45), (0.0, 1.0)], [0.0, 5.0, 5.0])
    sensed = _cane_pairs(pool, pool.pos[:3], np.array([0, 0]), np.array([1, 2]), 3, None)
    assert sensed.tolist() == [True, False]
