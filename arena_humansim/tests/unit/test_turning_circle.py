"""A walker whose goal lies inside its turning circle slows down to reach it instead of circling it."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import attrs
import pytest
from arena_humansim.core.agent_manager import AgentManager, arrival_damp_step, arrival_latch_step
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.utils.scenario import ScenarioConfig
from arena_humansim.utils.types import Pose2D

DT = 0.05
#: desired speed, top speed, turning rate, turning radius, acceleration, deceleration, relaxation time of the agent types
TYPES = {
    "hurried": (1.7, 2.4, 2.5, 0.4, 2.2, 3.5, 0.35),
    "fast adult": (1.5, 1.6, 2.0, 0.3, 1.5, 2.5, 0.5),
    "wide turns": (1.2, 1.5, 1.0, 0.8, 1.5, 2.5, 0.5),
}


@pytest.fixture
def manager(rclpy_context: None, minimal_scenario: ScenarioConfig) -> Iterator[AgentManager]:
    del rclpy_context
    mgr = AgentManager()
    try:
        mgr._apply_scenario(minimal_scenario)
        yield mgr
    finally:
        mgr.destroy_node()


def _walker(manager: AgentManager, agent_factory: Callable[..., BaseAgent], kind: str, at: tuple[float, float], velocity: tuple[float, float]) -> int:
    desired, top, rate, radius, accel, decel, relax = TYPES[kind]
    agent = agent_factory(agent_id=1, x=at[0], y=at[1])
    params = {**agent.params.local_planner_params, "relaxation_time": relax}
    agent.params = attrs.evolve(agent.params, max_velocity=top, pivot_angular_velocity=rate, min_turning_radius=radius, max_acceleration=accel, max_deceleration=decel, local_planner_params=params)
    agent.state.desired_velocity = desired
    agent.state.velocity = velocity
    pool = manager._pool
    i = pool.add_agent(agent)
    pool.policy_idx[i] = 0
    pool.desired_vel[i] = desired
    return i


def _walk(manager: AgentManager, i: int, seconds: float) -> tuple[float | None, float]:
    """Walk to (0, 0) as a tick does. When the walker arrived, None if never, and how near it came."""
    pool, nearest = manager._pool, math.inf
    for k in range(round(seconds / DT)):
        pool.set_goals({1: Pose2D(x=0.0, y=0.0)})
        pool.set_terminals({1: Pose2D(x=0.0, y=0.0)})
        arrival_latch_step(pool, manager._arrival_r_enter, manager._arrival_r_exit)
        if pool.latched[i]:
            return k * DT, nearest
        pool.store_prev_vel()
        manager._local_planner.compute_pool(pool, dt=DT)
        arrival_damp_step(pool, DT, manager._arrival_tau_brake)
        manager._apply_kinematic_constraints_vectorized(pool)
        manager._integrate_state_vectorized(pool)
        nearest = min(nearest, math.hypot(*pool.pos[i]))
    return None, nearest


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("bearing", [60.0, 90.0, 120.0])
@pytest.mark.parametrize("distance", [0.2, 0.3, 0.5])
def test_a_walker_reaches_a_goal_beside_it(manager: AgentManager, agent_factory: Callable[..., BaseAgent], kind: str, bearing: float, distance: float) -> None:
    a = math.radians(bearing)
    i = _walker(manager, agent_factory, kind, (-distance * math.cos(a), -distance * math.sin(a)), (0.6, 0.0))
    arrived, nearest = _walk(manager, i, 20.0)
    assert arrived is not None, f"circles its goal, {nearest:.2f} m from it at the nearest"
    assert arrived < 4.0


def test_a_goal_straight_ahead_costs_no_time(manager: AgentManager, agent_factory: Callable[..., BaseAgent]) -> None:
    i = _walker(manager, agent_factory, "hurried", (-4.0, 0.0), (1.7, 0.0))
    arrived, _ = _walk(manager, i, 20.0)
    assert arrived == pytest.approx((4.0 - 0.15) / 1.7, abs=2 * DT)
