"""Integration tests for pocket-room fountain queue folding and tick-locked world_state determinism (#215)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rclpy")

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import (
    ScenarioConfig,
    load_scenario,
)
from arena_humansim_msgs.msg import AgentState as AgentStateMsg
from arena_humansim_msgs.msg import AgentStates as AgentStatesMsg
from arena_humansim_msgs.srv import RemoveAgents, StartClock
from geometry_msgs.msg import Pose2D as RosPose2D
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock

NS = 1_000_000_000
DT_NS = 50_000_000
EPOCH_NS = 20 * NS


def _ws_msg(stamp_ns: int, x: float, y: float = -0.5) -> AgentStatesMsg:
    msg = AgentStatesMsg()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, NS)
    a = AgentStateMsg()
    a.agent_id = 9001
    a.name = "jackal"
    a.pose = RosPose2D(x=x, y=y, theta=0.0)
    a.radius = 0.31
    msg.agents = [a]
    return msg


def _clock(ns: int) -> Clock:
    msg = Clock()
    msg.clock.sec, msg.clock.nanosec = divmod(ns, NS)
    return msg


def test_pre_epoch_world_state_dropped_and_catchup_batch_matches_single_step(
    manager_factory: Callable[..., AgentManager],
) -> None:
    scenarios = Path(__file__).resolve().parents[2] / "config" / "scenarios"
    scenario: ScenarioConfig = load_scenario(str(scenarios / "bottleneck.yaml"))

    def run_mode(batch_clocks: bool, name: str) -> np.ndarray:
        mgr = manager_factory(
            scenario,
            node_name=name,
            extra_params=[
                Parameter("mode", Parameter.Type.STRING, "subsystem"),
                Parameter("start_on_request", Parameter.Type.BOOL, True),
                Parameter("input_barrier", Parameter.Type.BOOL, False),
            ],
        )
        mgr._remove_agents_callback(RemoveAgents.Request(), RemoveAgents.Response())
        mgr._apply_scenario(scenario)

        mgr._world_state_callback(_ws_msg(EPOCH_NS - 3 * DT_NS, 99.0, 99.0))
        req = StartClock.Request()
        req.epoch.sec, req.epoch.nanosec = divmod(EPOCH_NS, NS)
        assert mgr._start_clock_callback(req, StartClock.Response()).success
        mgr._world_state_callback(_ws_msg(EPOCH_NS - DT_NS, 88.0, 88.0))

        for k in range(1, 21):
            mgr._world_state_callback(_ws_msg(EPOCH_NS + k * DT_NS, -1.5 + 0.05 * k))

        mgr._subsystem_timer_callback(_clock(EPOCH_NS))
        assert 9001 not in mgr._external_entities, "pre-epoch and future poses must not spawn mirror at tick 0"

        if batch_clocks:
            for k in (5, 10, 15, 20):
                mgr._subsystem_timer_callback(_clock(EPOCH_NS + k * DT_NS))
        else:
            for k in range(1, 21):
                mgr._subsystem_timer_callback(_clock(EPOCH_NS + k * DT_NS))

        assert mgr._tick_count == 21
        n = mgr._pool.n
        order = np.argsort(mgr._pool.agent_ids[:n])
        return np.column_stack([mgr._pool.agent_ids[:n][order], mgr._pool.pos[:n][order], mgr._pool.vel[:n][order]])

    single = run_mode(batch_clocks=False, name="ws_det_single")
    batched = run_mode(batch_clocks=True, name="ws_det_batched")
    assert single.shape == batched.shape
    assert np.array_equal(single, batched)


def test_saturated_pocket_fountain_queue_drains_without_60s_outer_wall_stall(
    manager_factory: Callable[..., AgentManager],
    tmp_path: Path,
) -> None:
    """7 walkers seeking a fountain inside a 6x6 m room (door at x=28, y in [8.4, 9.6]): queue folds inside the room so
    approaching walkers enter the room and join/drink instead of stalling outside the x=28 wall for >= 60 s."""
    yaml_path = tmp_path / "pocket_fountain.yaml"
    yaml_path.write_text(
        """
name: pocket_fountain
simulation: {seed: 3, dt: 0.05, bt_tick_interval: 5}
modules: {global_planner: navmesh, local_planner: sfm}
walls:
  - {name: w0, start: {x: 18.0, y: 4.0}, end: {x: 34.0, y: 4.0}}
  - {name: w1, start: {x: 34.0, y: 4.0}, end: {x: 34.0, y: 14.0}}
  - {name: w2, start: {x: 34.0, y: 14.0}, end: {x: 18.0, y: 14.0}}
  - {name: w3, start: {x: 18.0, y: 14.0}, end: {x: 18.0, y: 4.0}}
  - {name: w4, start: {x: 28.0, y: 4.0}, end: {x: 28.0, y: 8.4}}
  - {name: w5, start: {x: 28.0, y: 9.6}, end: {x: 28.0, y: 14.0}}
  - {name: w6, start: {x: 28.0, y: 6.0}, end: {x: 34.0, y: 6.0}}
  - {name: w7, start: {x: 28.0, y: 12.0}, end: {x: 34.0, y: 12.0}}
world_objects:
  - object_id: wc1_fountain
    type: fountain
    pose: {x: 29.8, y: 7.0, theta: 0.0}
    capacity: 1
    satisfies: {thirst: 80.0}
    formation: {type: line, params: {base_step: 1.0, front_offset: 0.5}}
agent_types:
  thirsty_visitor:
    extends: adult
    mode: behavior_tree
    needs:
      thirst: {initial: {mean: 10.0, std: 0.0}, decay_rate: {mean: 0.0, std: 0.0}}
    utility_weights: {thirst: 1.0}
    initial_sequence: main
    sequences:
      main:
        steps:
          wander: {kind: go_to, target_pose: {x: 20.0, y: 9.0, theta: 0.0}, patience: {mean: 30.0, std: 0.0}}
        then: main
        transitions:
          - when: {thirst: {below: 30.0}}
            goto: seek_thirst
      seek_thirst:
        steps:
          drink:
            target: fountain
            interaction: QUEUE_USE
            duration: {mean: 2.5, std: 0.0}
            patience: {mean: 45.0, std: 0.0}
            satisfies: {thirst: 80.0}
        then: main
        on_failure: main
agents:
  - {agent_id: 1, agent_type: thirsty_visitor, spawn_pose: {x: 29.0, y: 7.2, theta: 0.0}}
  - {agent_id: 2, agent_type: thirsty_visitor, spawn_pose: {x: 29.0, y: 8.5, theta: 0.0}}
  - {agent_id: 3, agent_type: thirsty_visitor, spawn_pose: {x: 29.0, y: 10.0, theta: 0.0}}
  - {agent_id: 4, agent_type: thirsty_visitor, spawn_pose: {x: 26.5, y: 8.8, theta: 0.0}}
  - {agent_id: 5, agent_type: thirsty_visitor, spawn_pose: {x: 25.0, y: 9.2, theta: 0.0}}
  - {agent_id: 6, agent_type: thirsty_visitor, spawn_pose: {x: 23.5, y: 8.6, theta: 0.0}}
  - {agent_id: 7, agent_type: thirsty_visitor, spawn_pose: {x: 22.0, y: 9.4, theta: 0.0}}
"""
    )
    scenario = load_scenario(str(yaml_path))
    mgr = manager_factory(scenario, node_name="test_pocket_fountain_queue")
    dt = 0.05
    outside_wall_ticks = {aid: 0 for aid in range(1, 8)}
    satisfied: set[int] = set()
    for _ in range(int(90.0 / dt)):
        mgr.tick()
        for aid, ag in mgr._agents.items():
            if ag.needs and ag.needs.needs["thirst"].value >= 50.0:
                satisfied.add(aid)
            if ag.state.pose.x < 28.0 and ag.state.pose.y < 8.0 and np.hypot(*ag.state.velocity) < 0.15:
                outside_wall_ticks[aid] += 1

    assert len(satisfied) == 7, f"only {sorted(satisfied)} drank within 90 s"
    assert max(outside_wall_ticks.values()) * dt < 10.0
