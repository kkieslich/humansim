"""Unit regression tests for queue-overflow folding and failed-sequence deferral (#215)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import py_trees
import pytest

pytest.importorskip("rclpy")

from arena_humansim.core.agents import ActionDef, BaseAgent, ParamDist, StepDef
from arena_humansim.core.agents.types import NeedCondition, SequenceDef, TransitionDef
from arena_humansim.core.behavior.nodes import AutonomousNode, ResolveObjectNode, SequenceStateMachine
from arena_humansim.core.behavior.nodes.autonomous import ACTION_FAIL_COOLDOWN_S
from arena_humansim.core.behavior.nodes.navigation import _approach_pose_for
from arena_humansim.core.behavior.nodes.state_machine import FAILURE_DEFER_S
from arena_humansim.core.behavior.step_context import StepContext
from arena_humansim.core.formation.anchor import PoseAnchor
from arena_humansim.core.formation.clearance import Clearance
from arena_humansim.core.formation.line import LINE_WALL_MARGIN, LineFormation
from arena_humansim.core.world_knowledge import WorldKnowledge, WorldObject
from arena_humansim.global_planner.navmesh import NavMeshPlanner
from arena_humansim.utils.event_bus import EventBus
from arena_humansim.utils.geometry import box_wall_segments
from arena_humansim.utils.types import (
    BehaviorTreeMovement,
    CommandType,
    FormationSpec,
    HighLevelCommand,
    NeedsState,
    NeedState,
    Pose2D,
)


def _wc1_walls() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """6 x 6 m pocket room (waiting_hall_clinic wc_1: x in [28, 34], y in [6, 12], door at x=28, y in [8.4, 9.6])."""
    return [
        ((28.0, 6.0), (34.0, 6.0)),
        ((34.0, 6.0), (34.0, 12.0)),
        ((34.0, 12.0), (28.0, 12.0)),
        ((28.0, 12.0), (28.0, 9.6)),
        ((28.0, 8.4), (28.0, 6.0)),
    ]


def test_line_formation_and_approach_fold_inside_pocket_room_walls(agent_factory: Callable[..., BaseAgent]) -> None:
    clearance = Clearance()
    clearance.set_walls(_wc1_walls())
    world = WorldKnowledge(clearance=clearance)

    # Fountain near west/south corner facing east (theta=0), so straight backward ray (-x) hits x=28 wall after ~1.8 m.
    fountain = WorldObject(
        object_id="wc1_fountain",
        type="fountain",
        pose=Pose2D(x=29.8, y=7.0, theta=0.0),
        capacity=1,
    )
    world.add_object(fountain)

    agents = {aid: agent_factory(agent_id=aid, x=27.0, y=9.0) for aid in range(1, 9)}
    line = LineFormation(
        anchor=PoseAnchor(fixed=fountain.pose),
        agent_lookup=lambda aid: agents.get(aid),
        base_step=1.0,
        front_offset=0.5,
    )
    line.clearance = clearance
    for aid in range(1, 9):
        line.on_join(aid)
    targets = line.tick(dt=0.05)

    assert len(targets) == 8
    for aid, pose in targets.items():
        assert 28.0 + LINE_WALL_MARGIN - 1e-6 <= pose.x <= 34.0 - LINE_WALL_MARGIN + 1e-6, (aid, pose)
        assert 6.0 + LINE_WALL_MARGIN - 1e-6 <= pose.y <= 12.0 - LINE_WALL_MARGIN + 1e-6, (aid, pose)

    # Even when WorldObject.formation is None, QUEUE_USE uses its default line formation and folds inside the room.
    world.set_counts({"wc1_fountain": 6}, {"wc1_fountain": 1})
    approach = _approach_pose_for(fountain, world, interaction_name="QUEUE_USE")
    assert 28.0 + LINE_WALL_MARGIN - 1e-6 <= approach.x <= 34.0 - LINE_WALL_MARGIN + 1e-6
    assert 6.0 + LINE_WALL_MARGIN - 1e-6 <= approach.y <= 12.0 - LINE_WALL_MARGIN + 1e-6

    ctx = StepContext()
    node = ResolveObjectNode("resolve_fountain", agents[1], world, target="fountain", ctx=ctx, interaction_name="QUEUE_USE")
    node.initialise()
    assert node.update() == py_trees.common.Status.SUCCESS
    assert ctx.target_pose == approach
    assert ctx.interaction_radius >= 1.5 - 1e-6


def _clinic_corner_walls() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """s2n_clinic_2's lounge_3 round coffee_machine_2's queue, as the crowd got it: the south wall with its door
    (x 24.186-26.086), the east wall, and the footprints of coffee_machine_2 (flush on the south wall, its front facing
    east along it) and fountain_1 (against the east wall, 0.75 m off the south wall)."""
    return [
        ((20.37, 8.69), (24.186, 8.69)),
        ((26.086, 8.69), (27.315, 8.69)),
        ((27.315, 8.69), (27.315, 17.08)),
        ((20.37, 8.69), (20.37, 17.08)),
        ((20.37, 17.08), (27.315, 17.08)),
        *box_wall_segments(Pose2D(x=21.18, y=8.95, theta=0.0), -0.1998, 0.2006, -0.17, 0.17),
        *box_wall_segments(Pose2D(x=27.03, y=9.61, theta=-math.pi), -0.1998, 0.2006, -0.17, 0.17),
    ]


def _wall_distance(walls: list[tuple[tuple[float, float], tuple[float, float]]], pose: Pose2D) -> float:
    p = np.array([pose.x, pose.y])
    best = math.inf
    for a, b in walls:
        a_, d = np.array(a), np.array(b) - np.array(a)
        s = float(np.clip(np.dot(p - a_, d) / max(float(np.dot(d, d)), 1e-18), 0.0, 1.0))
        best = min(best, float(np.hypot(*(p - a_ - s * d))))
    return best


def test_line_along_a_wall_keeps_the_margin_beside_it_and_stays_routable(agent_factory: Callable[..., BaseAgent]) -> None:
    """s2n_clinic_2 (humansim b1c67f5, seed 1): coffee_machine_2's line ran 0.26 m off the south wall, as its front does,
    since only the wall ahead was kept `LINE_WALL_MARGIN` off. Its sixth slot on stopped 0.45 m short of the east wall,
    under fountain_1, where the floor between fountain and wall (0.75 m) is narrower than two inflation radii: no point
    there keeps the navmesh's radius, the target does not snap onto the mesh and no route reaches it, so its walkers
    stood 'unroutable'. Every slot and approach target behind the front keeps the margin from every wall, so it lies
    on the routed floor."""
    walls = _clinic_corner_walls()
    clearance = Clearance()
    clearance.set_walls(walls)
    world = WorldKnowledge(clearance=clearance)
    machine = WorldObject(object_id="coffee_machine_2", type="coffee_machine", pose=Pose2D(x=21.18, y=8.95, theta=-math.pi), capacity=1, formation=FormationSpec(type="line", params={"base_step": 1.0, "front_offset": 0.8}))
    world.add_object(machine)
    agents = {aid: agent_factory(agent_id=aid, x=23.0, y=12.0) for aid in range(1, 9)}
    line = LineFormation(anchor=PoseAnchor(fixed=machine.pose), agent_lookup=lambda aid: agents.get(aid), base_step=1.0, front_offset=0.8)
    line.clearance = clearance
    for aid in agents:
        line.on_join(aid)
    targets = line.tick(dt=0.05)
    queued = [targets[aid] for aid in range(2, 9)]
    approaches = []
    for waiting in range(1, 9):
        world.set_counts({"coffee_machine_2": waiting}, {"coffee_machine_2": 1})
        approaches.append(_approach_pose_for(machine, world, interaction_name="QUEUE_USE"))
    planner = NavMeshPlanner()
    planner.set_walls(walls)
    lounge = Pose2D(x=23.5, y=13.0)
    paths = planner.paths([(lounge, pose) for pose in [*queued, *approaches]])
    assert [pose for pose, path in zip([*queued, *approaches], paths, strict=True) if path is None] == []
    for pose in [*queued, *approaches]:
        assert _wall_distance(walls, pose) >= LINE_WALL_MARGIN - 1e-6, pose
        assert planner.snap_terminal(pose) == pose, pose


def test_sequence_state_machine_defers_failed_need_sequence_and_clears_command(agent_factory: Callable[..., BaseAgent]) -> None:
    agent = agent_factory(agent_id=1)
    agent.movement = BehaviorTreeMovement(command=HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=30.0, y=7.0), desired_velocity=1.2))
    agent.needs = NeedsState(needs={"thirst": NeedState(value=15.0, decay_rate=0.0)})

    attempts = {"seek_thirst": 0}

    class _FailingSeek(py_trees.behaviour.Behaviour):
        def update(self) -> py_trees.common.Status:
            attempts["seek_thirst"] += 1
            return py_trees.common.Status.FAILURE

    sequences = {
        "main": py_trees.behaviours.Running(name="main"),
        "seek_thirst": _FailingSeek(name="seek_thirst"),
    }
    sequence_defs = {
        "main": SequenceDef(
            steps={},
            transitions=(TransitionDef(when={"thirst": NeedCondition(below=30.0)}, goto="seek_thirst"),),
        ),
        "seek_thirst": SequenceDef(steps={}, on_failure="main"),
    }
    dt = 0.25
    sm = SequenceStateMachine(name="sm", sequences=sequences, sequence_defs=sequence_defs, initial="main", agent=agent, dt=dt)
    sm.initialise()

    # Tick 1: main transitions to seek_thirst.
    sm.update()
    assert sm._current_name == "seek_thirst"

    # Tick 2: seek_thirst fails -> transitions to main, clears command, and defers seek_thirst for FAILURE_DEFER_S.
    sm.update()
    assert sm._current_name == "main"
    assert agent.movement.command is None
    assert attempts["seek_thirst"] == 1

    for _ in range(int(FAILURE_DEFER_S / dt) - 1):
        sm.update()
        assert sm._current_name == "main"
    assert attempts["seek_thirst"] == 1

    # After FAILURE_DEFER_S elapses, need transition is eligible again.
    sm.update()
    sm.update()
    assert attempts["seek_thirst"] == 2


def test_autonomous_node_cools_down_failed_action_and_picks_alternative(agent_factory: Callable[..., BaseAgent]) -> None:
    agent = agent_factory(agent_id=1)
    agent.movement = BehaviorTreeMovement(command=HighLevelCommand(agent_id=1, type=CommandType.NAVIGATE, target_pose=Pose2D(x=5.0, y=5.0), desired_velocity=1.1))
    agent.needs = NeedsState(
        needs={
            "thirst": NeedState(value=5.0, decay_rate=0.0),
            "rest": NeedState(value=20.0, decay_rate=0.0),
        }
    )
    world = WorldKnowledge()
    world.add_object(WorldObject(object_id="f1", type="fountain", pose=Pose2D(x=1.0, y=0.0), capacity=1))
    world.add_object(WorldObject(object_id="b1", type="bench", pose=Pose2D(x=2.0, y=0.0), capacity=2))

    action_defs = {
        "drink": ActionDef(target="fountain", satisfies={"thirst": 80.0}, duration=ParamDist(1.0)),
        "sit": ActionDef(target="bench", satisfies={"rest": 50.0}, duration=ParamDist(1.0)),
    }
    ran: list[str] = []

    class _FailDrink(py_trees.behaviour.Behaviour):
        def update(self) -> py_trees.common.Status:
            ran.append("drink")
            return py_trees.common.Status.FAILURE

    class _RunSit(py_trees.behaviour.Behaviour):
        def update(self) -> py_trees.common.Status:
            ran.append("sit")
            return py_trees.common.Status.RUNNING

    node = AutonomousNode(
        name="auto",
        step_def=StepDef(autonomous=True),
        agent=agent,
        action_defs=action_defs,
        action_trees={"drink": _FailDrink("drink"), "sit": _RunSit("sit")},
        utility_weights={"thirst": 2.0, "rest": 1.0},
        world=world,
        event_bus=EventBus(),
        rng=np.random.default_rng(0),
        dt=0.25,
    )
    node.initialise()

    node.update()
    assert ran == ["drink"]
    assert agent.movement.command is None
    assert node._cooldown_until["drink"] >= ACTION_FAIL_COOLDOWN_S - 1e-6

    node.update()
    assert ran == ["drink", "sit"]


def test_narrow_alcove_blocks_antiparallel_u_fold_and_caches_slot_poses(
    agent_factory: Callable[..., BaseAgent],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P1-5c & Perf #2] A narrow dead-end alcove whose middle leg is shorter than max(base_step, 0.75) never executes
    a second same-chirality 90-degree fold placing Leg 2 antiparallel on top of Leg 0, and LineFormation caches
    _slot_poses() across repeated slot_of() queries within a tick until anchor, members, or walls change."""
    # 1.2 m wide dead-end alcove: back wall x = -2.0, side walls y = +-0.6, open toward +x.
    alcove_walls = [
        ((-2.0, -0.6), (-2.0, 0.6)),
        ((-2.0, 0.6), (4.0, 0.6)),
        ((-2.0, -0.6), (4.0, -0.6)),
    ]
    clearance = Clearance()
    clearance.set_walls(alcove_walls)
    agents = {aid: agent_factory(agent_id=aid, x=2.0, y=0.0) for aid in range(1, 7)}
    anchor = PoseAnchor(fixed=Pose2D(x=0.0, y=0.0, theta=0.0))
    line = LineFormation(anchor=anchor, agent_lookup=lambda aid: agents.get(aid), base_step=1.0)
    line.clearance = clearance
    for aid in range(1, 7):
        line.on_join(aid)

    targets = line.tick(dt=0.05)
    # Slot 1 is at (0, 0), Slot 2 is at (-1, 0); hitting back wall x = -2.0 leaves only 0.15 m sideways to y = +-0.6,
    # which is < max(base_step=1.0, 0.75), so overflow slots must clamp at the back corner instead of U-turning toward +x!
    for aid in (3, 4, 5, 6):
        assert targets[aid].x <= -1.55 + 1e-6, f"slot {aid} folded antiparallel back onto Leg 0: {targets[aid]}"

    # Verify _slot_poses() cache avoids redundant raycasts across K slot_of() calls in the same tick.
    calls = {"n": 0}
    orig_free = clearance.free

    def counted_free(*args: object, **kwargs: object) -> np.ndarray:
        calls["n"] += 1
        return orig_free(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(clearance, "free", counted_free)
    line._cached_slots_key = None
    line.tick(dt=0.05)
    first_tick_calls = calls["n"]
    assert first_tick_calls > 0
    for aid in range(1, 7):
        assert line.slot_of(aid) == targets[aid]
    assert calls["n"] == first_tick_calls

    # Invalidates when walls change:
    clearance.set_walls(alcove_walls)
    _ = line.slot_of(3)
    assert calls["n"] > first_tick_calls
