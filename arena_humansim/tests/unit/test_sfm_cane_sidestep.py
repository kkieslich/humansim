"""A walker who sees a long-cane user coming that does not sense it steps aside for both (`SFMPlanner._compute_forces_pool`).

Two walkers who see each other coming each step aside by their share of the passing (the side bias, to the lane side).
A cane user senses others by its cane alone (vision_range 0): one that does not sense the walker keeps its line, so the
walker takes the whole sidestep. The push of the bodies stays as it is; a cane user whose cane touches the walker, two
cane users, and two sighted walkers part as before."""

from __future__ import annotations

from collections.abc import Callable

import attrs
import numpy as np
import pytest

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS
from arena_humansim.core.pool import AgentPool
from arena_humansim.local_planner.sfm import SFMPlanner
from arena_humansim.utils.types import Pose2D


def _push_on_first(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent], sight: tuple[float, float], second_sees_first: bool, side: str = "right", along_heading: bool = False) -> np.ndarray:
    """The social push on walker 1 at the origin heading east from walker 2 at (1.2, 0.1) coming west; `sight` is each one's
    vision range, walker 1 perceives walker 2, walker 2 perceives walker 1 if told so."""
    pool = pool_empty(capacity=4)
    planner = SFMPlanner(occlusion=False)
    planner.set_side(side)
    planner.attach(pool)
    first = agent_factory(agent_id=1, x=0.0, y=0.0)
    if along_heading:
        first.params = attrs.evolve(first.params, locomotion=attrs.evolve(first.params.locomotion, active=True, kinematics=KINEMATICS.index("along_heading")))
    pool.add_agent(first)
    pool.add_agent(agent_factory(agent_id=2, x=1.2, y=0.1))
    pool.theta[:2] = (0.0, np.pi)
    pool.vel[:2] = ((1.0, 0.0), (-0.8, 0.0))
    pool.vision_range[:2] = sight
    pool.set_goals({1: Pose2D(x=20.0, y=0.0), 2: Pose2D(x=-20.0, y=0.1)})
    if second_sees_first:
        pool.set_neighbor_csr(np.array([0, 1, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32))
    else:
        pool.set_neighbor_csr(np.array([0, 1, 1], dtype=np.int32), np.array([1], dtype=np.int32))
    _, f_rep, _, _ = planner._compute_forces_pool(pool)
    return f_rep[0]


def test_a_walker_takes_the_whole_sidestep_round_a_cane_user_that_does_not_sense_it(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    body = _push_on_first(pool_empty, agent_factory, (5.0, 5.0), second_sees_first=True, side="none")
    mutual = _push_on_first(pool_empty, agent_factory, (5.0, 5.0), second_sees_first=True)
    unaware_cane = _push_on_first(pool_empty, agent_factory, (5.0, 0.0), second_sees_first=False)
    step = mutual - body
    assert abs(step[1]) > 0.0 and step[1] < 0.0, "the sidestep of a walker heading east goes to its right (south)"
    np.testing.assert_allclose(unaware_cane, body + 2.0 * step, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_push_on_first(pool_empty, agent_factory, (5.0, 0.0), second_sees_first=False, side="none"), body, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("sight", "second_sees_first"), [((5.0, 0.0), True), ((0.0, 0.0), False), ((5.0, 5.0), False)])
def test_a_cane_user_whose_cane_touches_the_walker_two_cane_users_or_a_sighted_neighbour_part_as_before(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent], sight: tuple[float, float], second_sees_first: bool) -> None:
    mutual = _push_on_first(pool_empty, agent_factory, (5.0, 5.0), second_sees_first=True)
    np.testing.assert_allclose(_push_on_first(pool_empty, agent_factory, sight, second_sees_first), mutual, rtol=1e-12, atol=1e-12)


def test_a_walker_that_moves_only_along_its_heading_keeps_its_share(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    """A wheelchair, walking-frame or rollator user steps aside by turning: twice the sidestep would turn it across the
    stream, so it keeps its share of the sidestep round a cane user that does not sense it."""
    mutual = _push_on_first(pool_empty, agent_factory, (5.0, 5.0), second_sees_first=True, along_heading=True)
    unaware_cane = _push_on_first(pool_empty, agent_factory, (5.0, 0.0), second_sees_first=False, along_heading=True)
    np.testing.assert_allclose(unaware_cane, mutual, rtol=1e-12, atol=1e-12)
