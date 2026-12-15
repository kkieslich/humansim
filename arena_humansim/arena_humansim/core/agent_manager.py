from __future__ import annotations

import array
import gc
import hashlib
import json
import math
import os
import time
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import attrs
import numpy as np
import rclpy
import rclpy.executors
import rclpy.service
import rclpy.subscription
import rclpy.timer
from arena_humansim_msgs.msg import AgentFrame as AgentFrameMsg
from arena_humansim_msgs.msg import AgentGestures as AgentGesturesMsg
from arena_humansim_msgs.msg import AgentMeta as AgentMetaMsg
from arena_humansim_msgs.msg import AgentState as AgentStateMsg
from arena_humansim_msgs.msg import AgentStates as AgentStatesMsg
from arena_humansim_msgs.msg import AgentViz as AgentVizMsg
from arena_humansim_msgs.msg import Gesture as GestureMsg
from arena_humansim_msgs.msg import InteractionEvent as InteractionEventMsg
from arena_humansim_msgs.msg import InteractionFrame as InteractionFrameMsg
from arena_humansim_msgs.msg import ObstacleConfig as ObstacleConfigMsg
from arena_humansim_msgs.msg import Shape as ShapeMsg
from arena_humansim_msgs.msg import SinkConfig as SinkConfigMsg
from arena_humansim_msgs.msg import SourceConfig as SourceConfigMsg
from arena_humansim_msgs.msg import TeleportZone as TeleportZoneMsg
from arena_humansim_msgs.msg import WorldGeometry as WorldGeometryMsg
from arena_humansim_msgs.msg import WorldObjectInfo as WorldObjectInfoMsg
from arena_humansim_msgs.srv import (
    AddObstacles,
    AddSink,
    AddSource,
    AddWalls,
    AddWorldObjects,
    Feedback,
    GetProfile,
    NotifyStimulus,
    RemoveAgents,
    RemoveObstacles,
    RemoveSink,
    RemoveSource,
    RemoveWalls,
    RemoveWorldObjects,
    ResetSimulation,
    SetFlow,
    SetTactilePaths,
    SetTeleportZones,
    SetWaypoints,
    SetZoneAccess,
    SpawnAgents,
    StartClock,
    TeleportAgents,
    UpdateRobot,
)
from arena_rclpy_mixins.params import Param, declare
from arena_rclpy_mixins.Time import TimeNode
from geometry_msgs.msg import Point32, Vector3
from geometry_msgs.msg import Pose2D as Pose2DMsg
from py_trees.common import Status
from py_trees.trees import BehaviourTree
from rcl_interfaces.msg import SetParametersResult
from rclpy.clock import Clock as RclClock
from rclpy.clock import ClockType
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import serialize_message
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Header, UInt32
from std_msgs.msg import String as StringMsg

from arena_humansim.animation import MotionAnimation
from arena_humansim.collision import CollisionResolver
from arena_humansim.core import interaction_classes
from arena_humansim.core.agents import (
    BUILTIN_AGENTS,
    AgentType,
    BaseAgent,
    SampledParams,
    TickPhase,
    create_agent,
    rebase,
    spawn_params,
)
from arena_humansim.core.agents.loader import resolve_agent_type_name
from arena_humansim.core.agents.types import (
    ATTENTION_KEYWORDS,
    STAIRS_KINDS,
    AwarenessSpec,
    ParamDist,
    as_awareness_spec,
    awareness_from_text,
    sample_awareness,
    with_robot_awareness,
)
from arena_humansim.core.animation_kinds import AnimationType, locomotion_states
from arena_humansim.core.behavior.compiler import BehaviorTreeFactory
from arena_humansim.core.carry import Carrier
from arena_humansim.core.despawn_monitor import DespawnMonitor
from arena_humansim.core.formation.clearance import Clearance
from arena_humansim.core.interaction_kinds import InteractionType, MembershipRole
from arena_humansim.core.interaction_manager import InteractionEdge, InteractionManager, InteractionRow, check_gesture_mode
from arena_humansim.core.locomotion import LocomotionExtension, body_heading_target
from arena_humansim.core.logger import SimulationLogger
from arena_humansim.core.pool import KIND_ROBOT, AgentPool, PoolAware
from arena_humansim.core.recorder import BagRecorder, default_record_dir
from arena_humansim.core.replay import ReplayManager, ReplayResult
from arena_humansim.core.robot_services import RobotServiceAdvertiser
from arena_humansim.core.spawn_scheduler import SpawnScheduler, SpawnSpace
from arena_humansim.core.teleport_zones import HOLD_CLEARANCE, TeleportZones, Zone
from arena_humansim.core.viz import MarkerPublisher, publish_infrastructure, publish_module_markers
from arena_humansim.core.world_knowledge import FormationSpec, WorldKnowledge, WorldObject
from arena_humansim.global_planner import LANE_SIDES, GlobalPlanner, PassageCommand
from arena_humansim.local_planner import LocalPlanner
from arena_humansim.occlusion import Occluder
from arena_humansim.params import AGENT_MANAGER_PARAMS, GESTURE_ENABLED, MODE_MASTER, MODE_SUBSYSTEM
from arena_humansim.perception import Perception
from arena_humansim.utils import RNG
from arena_humansim.utils.event_bus import EventBus
from arena_humansim.utils.geometry import box_wall_segments
from arena_humansim.utils.lanes import lane_affected, resolve_clearance, resolve_lane, segments_array, sigma_meters, with_goal_corners
from arena_humansim.utils.loggable import Loggable
from arena_humansim.utils.mesh import SegIndex
from arena_humansim.utils.scenario import EventScript, InteractionScript, ScenarioConfig
from arena_humansim.utils.types import (
    AgentKind,
    AgentState,
    BehaviorTreeMovement,
    BeliefState,
    CommandType,
    GestureIntent,
    HighLevelCommand,
    InteractionOutcome,
    InteractionState,
    Lane,
    LaneConfig,
    LaneSide,
    Pose2D,
    SeekSpec,
    Segments,
    Shape,
    SinkConfig,
    SourceConfig,
    SourceType,
    SpawnRequest,
    WallAware,
    WaypointMode,
    WaypointMovement,
    WorldAgentState,
    WorldState,
)


def _positive_or_none(value: float) -> float | None:
    return value if value > 0.0 else None


@attrs.define
class ObstacleData:
    name: str
    pose: Pose2D
    bb: tuple[float, float, float, float, float, float]  # x_min, x_max, y_min, y_max, z_min, z_max
    interaction_types: tuple[str, ...]
    obstacle_type: str
    wall_segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...]


def _resolve_awareness(robot_awareness: object, robot_aware: bool | None) -> AwarenessSpec | None:
    if robot_awareness is not None:
        return as_awareness_spec(robot_awareness)
    if robot_aware is not None:
        return as_awareness_spec(robot_aware)
    return None


_TUNABLE_PARAMS = frozenset(
    {
        "force_local_planner",
        "waypoint_threshold",
        "min_speed_for_heading",
        "arrival_r_enter",
        "arrival_r_exit",
        "arrival_tau_brake",
        "zone_wait_timeout",
        "zone_let_out_timeout",
        "zone_route_choice",
        "profile_phases",
        "profile_interval",
    }
)
_RECONFIGURABLE_PARAMS = _TUNABLE_PARAMS | {
    "global_planner",
    "global_planner.inflation_radius",
    "global_planner.resolution",
    "global_planner.comfort_radius",
    "global_planner.clearance_margin",
    "global_planner.lane_side",
    "global_planner.lane_weight",
    "global_planner.congestion_interval",
    "global_planner.stall_time",
    "local_planner",
    "publish_markers",
    "rtf",
    "contact_mode",
    "locomotion_standing_distance",
    "gesture_mode",
    # takes effect at the next reset or remove-all, the running crowd keeps its streams
    "seed",
    # takes effect at the next reset or remove-all
    "start_on_request",
    "input_barrier",
    "input_barrier_timeout",
}

#: jsonl file the engine writes every input it takes to, with the tick it lands before (debugging run-to-run differences)
_INPUT_TRACE = os.environ.get("HS_INPUT_TRACE", "")

#: Without lockstep a /clock callback that finds ticks owed runs them for at most this long [wall s]; the rest follow
#: from a catch-up timer, so services (parameter and health pings) are answered between slices of a long catch-up
CATCH_UP_SLICE_S = 0.5
#: The catch-up state (`catch_up` topic) is sent at most this often while ticks are owed [wall s]
CATCH_UP_REPORT_S = 1.0
#: An agent type's radii are prepared for (`_prepare_for`) over its mean +- this many standard deviations (within its
#: clip), at points this far apart [m]: finer than the planners' clearance step (0.05 m), so every step its agents'
#: clearances round to is among them
PREPARE_RADIUS_SIGMAS, PREPARE_RADIUS_STEP = 4.0, 0.025

_EXTERNAL_TIMEOUT_S = 2.0
_EXTERNAL_ADOPT_RADIUS = 1.0
_EXTERNAL_VELOCITY_WINDOW_S = 0.2
_EXTERNAL_MAX_SPEED = 10.0
_START_CLOCK_MAX_LAG_TICKS = 4


@attrs.frozen
class _Pinned:
    """What an agent's spawn request or agent type fixed, so a reset leaves it alone."""

    policy: bool = False
    local_planner: bool = False
    global_planner: bool = False
    lp_keys: frozenset[str] = frozenset()


@attrs.define
class _ExternalEntity:
    """Pool binding for a world_state agent id, saved_policy_idx is None for spawned mirrors."""

    agent_id: int
    last_seen: int = 0
    owned: bool = True
    saved_policy_idx: int | None = None
    vel: tuple[float, float] = (0.0, 0.0)
    pose: tuple[float, float] | None = None
    #: header stamp of the last fed pose in ns: velocities from whole-ns differences are the same floats on every epoch
    stamp_ns: int = 0


_NP_TYPES: dict[str, type[np.generic]] = {"B": np.uint8, "H": np.uint16, "h": np.int16, "i": np.int32, "I": np.uint32, "f": np.float32, "d": np.float64}

_CMD_LABELS = (*(c.name for c in CommandType), "INTR")
_CMD_LABEL_IDX = {c: i for i, c in enumerate(CommandType)}
_INTR_LABEL_IDX = len(_CMD_LABELS) - 1

_LATCHED_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
#: `spawn_backlog` keeps a few states for the recorder; its counters are cumulative, so a dropped state loses nothing
_BACKLOG_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def _flat(code: str, values: np.ndarray) -> array.array:
    out = array.array(code)
    out.frombytes(values.astype(_NP_TYPES[code]).tobytes())
    return out


def _interaction_frame(header: Header, table: tuple[InteractionRow, ...], edges: Sequence[InteractionEdge] = ()) -> InteractionFrameMsg:
    msg = InteractionFrameMsg(header=header)
    offsets = [0]
    members: list[int] = []
    roles: list[int] = []
    seats: list[int] = []
    for row in table:
        members.extend(row.participants)
        members.extend(row.queue)
        roles.extend([MembershipRole.PARTICIPANT] * len(row.participants))
        roles.extend([MembershipRole.QUEUED] * len(row.queue))
        seats.extend(row.seats)
        seats.extend([-1] * len(row.queue))
        offsets.append(len(members))
    msg.interaction_id = array.array("i", [row.interaction_id for row in table])
    msg.interaction_type = array.array("B", [row.interaction_type for row in table])
    msg.outcome = array.array("B", [row.outcome for row in table])
    msg.object_id = [row.object_id for row in table]
    msg.arrived = [row.arrived for row in table]
    msg.holding = [row.holding for row in table]
    msg.duration = array.array("d", [row.duration for row in table])
    msg.member_offset = array.array("I", offsets)
    msg.member_id = array.array("i", members)
    msg.member_role = array.array("B", roles)
    msg.member_seat = array.array("i", seats)
    for edge in edges:
        event = InteractionEventMsg()
        event.interaction_id = int(edge.interaction_id)
        event.interaction_type = int(edge.interaction_type)
        event.event = int(edge.edge)
        event.participants = [int(p) for p in edge.participants]
        msg.events.append(event)  # pyright: ignore[reportAttributeAccessIssue]
    return msg


def _seat_conflicts(info: WorldObjectInfoMsg) -> list[frozenset[int]]:
    """Per-seat conflict sets of a world object, empty when it sends none."""
    offsets, conflicts = list(info.seat_conflict_offset), list(info.seat_conflicts)
    if not offsets:
        return []
    if len(offsets) != len(info.seats) + 1 or offsets[-1] != len(conflicts):
        raise ValueError(f"world object {info.object_id!r}: seat_conflict_offset needs {len(info.seats) + 1} offsets ending at {len(conflicts)}, got {offsets}")
    return [frozenset(int(c) for c in conflicts[offsets[i] : offsets[i + 1]]) for i in range(len(info.seats))]


def _group_by[T, K: Hashable](agents: Iterable[T], key: Callable[[T], K]) -> Iterable[tuple[K, list[T]]]:
    groups: dict[K, list[T]] = {}
    for agent in agents:
        k = key(agent)
        groups.setdefault(k, []).append(agent)
    return groups.items()


def arrival_latch_step(pool: AgentPool, r_enter: float, r_exit: float) -> None:
    n = pool.n
    if n == 0:
        return
    pos = pool.pos[:n]
    # Must run after pool.set_goals / pool.set_terminals - reads fresh goal_pos on release.
    goal = pool.goal_pos[:n]
    has_goal = pool.has_goal[:n]
    term = pool.terminal_pos[:n]
    has_term = pool.has_terminal[:n]
    latched = pool.latched[:n]

    d_term = np.hypot(term[:, 0] - pos[:, 0], term[:, 1] - pos[:, 1])

    release = latched & ((d_term > r_exit) | ~has_term)
    enter = (~latched) & has_term & (d_term < r_enter)
    new_latched = np.where(release, False, np.where(enter, True, latched))
    pool.latched[:n] = new_latched

    pool.goal_pos[:n] = np.where(new_latched[:, None], pos, goal)
    pool.has_goal[:n] = has_goal & (~new_latched)


def arrival_damp_step(pool: AgentPool, dt: float, tau_brake: float) -> None:
    n = pool.n
    if n == 0:
        return
    latched = pool.latched[:n]
    if not np.any(latched):
        return
    decay = float(np.exp(-dt / tau_brake))
    pool.vel[:n] = np.where(latched[:, None], pool.vel[:n] * decay, pool.vel[:n])


PRONE_RADIUS = 0.9  # half a body length, the disc a lying agent occupies
SEAT_RISE_S = 1.5  # s, a released agent stays where it stood while its body gets up


def _gesture_msg(intent: GestureIntent) -> GestureMsg:
    g = GestureMsg()
    g.slot = intent.slot
    g.at.x, g.at.y, g.at.z = intent.x, intent.y, intent.z
    g.clip = intent.clip
    g.hand = intent.hand
    g.render_pose_override = intent.render_pose_override
    return g


class AgentManager(TimeNode):
    def __init__(self, **node_kwargs: Any) -> None:
        super().__init__("arena_humansim", **node_kwargs)
        self._logger = self.get_logger()
        Loggable.init_logging(self)

        inherited = set(self.list_parameters([], 0).names)
        for param in AGENT_MANAGER_PARAMS:
            declare(self, param)
        self._static_params = frozenset(self.list_parameters([], 0).names) - inherited - _RECONFIGURABLE_PARAMS

        seed = self._int_param("seed")
        self._dt = self._float_param("dt")
        self._bt_tick_interval = self._int_param("bt_tick_interval")
        self._mode = str(self.get_parameter("mode").value)
        self._frame_id = str(self.get_parameter("frame_id").value)
        log_dir = str(self.get_parameter("log_dir").value)
        replay_mode = str(self.get_parameter("replay_mode").value)
        self._load_tunables()
        if not (0.0 < self._arrival_r_enter < self._arrival_r_exit):
            raise ValueError(f"arrival_r_enter ({self._arrival_r_enter}) must be >0 and < arrival_r_exit ({self._arrival_r_exit})")
        self._ticks_limit = self._int_param("ticks")
        time_limit = float(self._float_param("time"))
        if self._ticks_limit == 0 and time_limit > 0.0:
            self._ticks_limit = max(1, int(round(time_limit / self._dt)))
        self._rtf = float(self._float_param("rtf"))
        self._subsystem_overrun_policy = str(self.get_parameter("subsystem_overrun_policy").value)
        if self._mode == MODE_SUBSYSTEM and self._subsystem_overrun_policy != "lag":
            raise ValueError(f"subsystem_overrun_policy={self._subsystem_overrun_policy!r} not implemented; only 'lag' is available")
        self._robot_policy_override = str(self.get_parameter("robot_policy").value)
        self._trial_id = str(self.get_parameter("trial_id").value)
        self._robot_shutdown_override = str(self.get_parameter("robot_shutdown").value).strip().lower()
        self._robot_shutdown = False  # resolved against scenario.simulation.robot_shutdown after load
        fwm_raw = str(self.get_parameter("force_waypoint_mode").value).strip().lower()
        if fwm_raw == "":
            self._force_waypoint_mode: WaypointMode | None = None
        else:
            try:
                self._force_waypoint_mode = WaypointMode[fwm_raw.upper()]
            except KeyError:
                valid = ", ".join(m.name.lower() for m in WaypointMode)
                raise ValueError(f"force_waypoint_mode must be empty or one of {{{valid}}}; got {fwm_raw!r}") from None
        _pm = self._int_param("publish_markers")
        if isinstance(_pm, bool):
            self._publish_markers = 2 if _pm else 0
        else:
            self._publish_markers = _pm
        self._phase_accum: dict[str, list[float]] = {}

        self._module_selections = {
            "perception": str(self.get_parameter("perception").value),
            "global_planner": str(self.get_parameter("global_planner").value),
            "local_planner": str(self.get_parameter("local_planner").value),
            "robot_policy": self._robot_policy_override or "(none)",
            "animation": str(self.get_parameter("animation").value),
            "collision": str(self.get_parameter("collision").value),
            "occlusion": str(self.get_parameter("occlusion").value),
        }

        self._rng = RNG(seed)

        self._occluder: Occluder = Occluder.get(self._module_selections["occlusion"])()
        self._perception_cache: dict[str, Perception] = {}
        default_name = self._module_selections["perception"]
        perception_cls = Perception.get(default_name)
        from arena_humansim.perception.default import DefaultPerception

        if issubclass(perception_cls, DefaultPerception):
            self._perception_cache[default_name] = perception_cls(occluder=self._occluder)
        else:
            self._perception_cache[default_name] = perception_cls()
        #: per agent type and spawn radius (0: drawn from the type) what `_prepare_for` built: the stair kinds its agents
        #: climb (None: all), their radii, their local planner and global planner (None: the defaults)
        self._prepared_types: dict[tuple[str, float], tuple[tuple[str, ...] | None, tuple[float, ...], str | None, str | None]] = {}
        self._global_planner = GlobalPlanner.create(
            self._module_selections["global_planner"],
        )
        self._configure_global_planner()
        self.add_pre_set_parameters_callback(self._widen_ints)
        self.add_on_set_parameters_callback(self._validate_parameters)
        self.add_post_set_parameters_callback(self._on_parameters_set)
        self._local_planner = LocalPlanner.create(
            self._module_selections["local_planner"],
        )
        self._declare_local_planner_params(type(self._local_planner))
        self._local_planner_params = str(self.get_parameter("local_planner_params").value)
        try:
            self._tune_local_planner()
        except ValueError as exc:
            raise ValueError(f"local_planner_params for {self._module_selections['local_planner']}: {exc}") from None
        self._lp_means = self._read_lp_means()
        self._pinned: dict[int, _Pinned] = {}
        self._carrier = Carrier()
        self._default_policy_idx: int = 0
        self._policy_names = [self._module_selections["local_planner"]]
        self._policy_name_to_idx = {self._module_selections["local_planner"]: 0}
        self._policies = [self._local_planner]
        self._set_side(self._local_planner)
        self._interaction_manager = InteractionManager(rng_manager=self._rng)
        self._interaction_manager.set_contact_mode(
            str(self.get_parameter("contact_mode").value),
            float(self._float_param("locomotion_standing_distance")),
        )
        self._gesture_mode = check_gesture_mode(str(self.get_parameter("gesture_mode").value))
        self.add_on_set_parameters_callback(self._on_contact_params)
        self._animation = MotionAnimation.create(
            self._module_selections["animation"],
        )
        self._collision = CollisionResolver.create(
            self._module_selections["collision"],
        )
        self._clearance = Clearance()
        self._locomotion = LocomotionExtension()
        self._wall_aware: tuple[WallAware, ...] = (
            self._local_planner,
            self._global_planner,
            self._collision,
            self._occluder,
            self._clearance,
        )
        self._pool_aware: tuple[PoolAware, ...] = (
            self._local_planner,
            self._global_planner,
            self._animation,
            self._collision,
            self._occluder,
            self._clearance,
            self._locomotion,
            *self._perception_cache.values(),
        )

        self._module_pool: dict[str, dict[str, Any]] = {
            "perception": {default_name: self._perception_cache[default_name]},
            "local_planner": {self._module_selections["local_planner"]: self._local_planner},
            "global_planner": {self._module_selections["global_planner"]: self._global_planner},
            "animation": {self._module_selections["animation"]: self._animation},
        }

        self._behavior_trees: dict[int, BehaviourTree | None] = {}
        self._bt_factories: dict[tuple, BehaviorTreeFactory] = {}
        self._world_knowledge = WorldKnowledge(clearance=self._clearance)
        self._interaction_manager.set_context(
            world_knowledge=self._world_knowledge,
            agent_lookup=lambda aid: self._agents.get(aid),
            visibility_lookup=lambda aid: self._pool.visible_agent_ids(aid),
            clearance=self._clearance,
        )
        self._event_bus = EventBus()
        self._event_scripts: list[EventScript] = []
        self._event_scripts_by_tick: dict[int, list[EventScript]] = {}
        self._interaction_scripts: list[InteractionScript] = []
        self._interaction_scripts_by_tick: dict[int, list[InteractionScript]] = {}

        self._spawn_scheduler = SpawnScheduler(rng=self._rng, allocate_id=self._allocate_agent_id)
        self._despawn_monitor = DespawnMonitor()
        self._last_spawned_ids: list[int] = []
        self._last_despawned_ids: list[int] = []

        self._pool = AgentPool()
        for sub in self._pool_aware:
            sub.attach(self._pool)

        self._agent_types: dict[str, AgentType] = dict(BUILTIN_AGENTS)
        self._agents: dict[int, BaseAgent] = {}
        self._pool_agent_ids: list[int] = []
        self._agent_name_to_id: dict[str, int] = {}
        self._external_entities: dict[int, _ExternalEntity] = {}
        self._external_timeout_ticks = max(1, int(round(_EXTERNAL_TIMEOUT_S / self._dt)))
        self._external_velocity_ticks = max(1, int(round(_EXTERNAL_VELOCITY_WINDOW_S / self._dt)))
        self._walls: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        #: bumped at every change of `_walls`: the wall markers are sent again only then, without comparing every wall each tick
        self._walls_rev = 0
        self._tactile_segments: np.ndarray = np.zeros((0, 4), dtype=np.float64)
        self._obstacles: dict[str, ObstacleData] = {}
        self._lane_sources: dict[str, SourceConfig] = {}
        self._zones = TeleportZones()
        self._zones.route_choice = self._zone_route_choice
        self._prone: set[int] = set()
        self._parked_from: dict[int, tuple[float, float, float]] = {}
        self._rising: dict[int, tuple[float, float, float, int]] = {}
        self._marker_pub = MarkerPublisher(self, self._frame_id) if self._publish_markers > 0 else None
        self._tick_count: int = 0
        self._sim_time_ns: int = 0
        self._subsystem_epoch_ns: int = 0
        self._last_clock_ns: int = -1
        self._last_frame: AgentFrameMsg | None = None
        # start_on_request: no tick until start_clock, which gives the epoch of the next first tick
        self._clock_held = False
        self._start_epoch_ns: int | None = None
        # input_barrier: stamp of the newest tick the orchestrator has acknowledged with a world_state, the clock time
        # the barrier holds back (None while nothing waits) and since when, in wall seconds, nothing has moved
        self._barrier_ns: int = -1
        self._barrier_covered: int | None = None
        self._barrier_wait_since: float | None = None
        self._barrier_timeouts = 0
        self._pending_scenario_spawns: deque[tuple[int, AgentStateMsg]] = deque()
        self._scenario_awareness_overrides: dict[int, AwarenessSpec] = {}
        #: arrivals waiting in a source backlog, built at their arrival and added to the pool when they spawn
        self._staged: dict[int, BaseAgent] = {}
        #: the walls a spawn keeps clear of, rebuilt after the walls or obstacles changed
        self._spawn_walls: SegIndex | None = None
        self._spawn_walls_stale = True
        self._pending_stimuli: deque[tuple[int, int, str, float]] = deque()
        self._stimulus_levels: dict[str, float] = {}
        self._meta_dirty = True
        self._meta_published: tuple | None = None
        self._gestures_dirty = True
        self._gestures_published: list[tuple[int, GestureIntent]] | None = None
        self._interactions_published: tuple[InteractionRow, ...] | None = None
        self._interactions_had_edges = False
        self._tick_phases: dict[str, float] = {}
        self._overrun_count: int = 0
        self._last_overrun_log: float = 0.0
        #: the catch-up of this clock (since the last reset): the most ticks any /clock covered, its peaks, when it was
        #: last sent, whether ticks are owed, the timer that runs what a slice left, whether it left any (and the end of a
        #: run forced past the input barrier that it left unfinished)
        self._newest_covered: int = 0
        self._catch_up_peaks: dict[str, float] = {}
        self._catch_up_sent = -math.inf
        self._catch_up_behind = False
        self._catch_up_timer: rclpy.timer.Timer | None = None
        self._catch_up_left = False
        self._forced_covered: int | None = None
        self._tick_wall_start: float | None = None
        self._total_tick_compute_s: float = 0.0
        self._high_level_cmds: dict[int, HighLevelCommand] = {}
        self._robot_service_advertiser = RobotServiceAdvertiser()
        self._cached_intermediate_goals: dict[int, Pose2D] = {}
        self._next_agent_id: int = 1
        self._next_robot_id: int = -1

        self._agent_states_pub = self.create_publisher(
            AgentFrameMsg,
            "agent_states",
            10,
        )
        self._agent_meta_pub = self.create_publisher(AgentMetaMsg, "agent_meta", _LATCHED_QOS)
        self._agent_gestures_pub = self.create_publisher(AgentGesturesMsg, "agent_gestures", _LATCHED_QOS)
        self._viz_state_pub = self.create_publisher(
            AgentVizMsg,
            "viz_state",
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE),
        )

        self._interactions_pub = self.create_publisher(InteractionFrameMsg, "interactions", QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._catch_up_pub = self.create_publisher(StringMsg, "catch_up", _LATCHED_QOS)
        self._spawn_backlog_pub = self.create_publisher(StringMsg, "spawn_backlog", _BACKLOG_QOS)

        self._world_geometry_pub = self.create_publisher(
            WorldGeometryMsg,
            "world_geometry",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

        self._world_state_sub = self.create_subscription(
            AgentStatesMsg,
            "world_state",
            self._world_state_callback,
            10,
        )
        self._world_state_queue: deque[tuple[int, int, AgentStatesMsg]] = deque()
        self._world_state_seq: int = 0

        self._spawn_srv = self.create_service(
            SpawnAgents,
            "spawn_agents",
            self._spawn_agents_callback,
        )
        self._remove_srv = self.create_service(
            RemoveAgents,
            "remove_agents",
            self._remove_agents_callback,
        )
        self._update_robot_srv = self.create_service(
            UpdateRobot,
            "update_robot",
            self._update_robot_callback,
        )
        self._set_waypoints_srv = self.create_service(
            SetWaypoints,
            "set_waypoints",
            self._set_waypoints_callback,
        )

        self._set_flow_srv = self.create_service(
            SetFlow,
            "set_flow",
            self._set_flow_callback,
        )
        self._notify_stimulus_srv = self.create_service(
            NotifyStimulus,
            "notify_stimulus",
            self._notify_stimulus_callback,
        )
        self._add_source_srv = self.create_service(
            AddSource,
            "add_source",
            self._add_source_callback,
        )
        self._remove_source_srv = self.create_service(
            RemoveSource,
            "remove_source",
            self._remove_source_callback,
        )
        self._add_sink_srv = self.create_service(
            AddSink,
            "add_sink",
            self._add_sink_callback,
        )
        self._remove_sink_srv = self.create_service(
            RemoveSink,
            "remove_sink",
            self._remove_sink_callback,
        )
        self._add_walls_srv = self.create_service(
            AddWalls,
            "add_walls",
            self._add_walls_callback,
        )
        self._remove_walls_srv = self.create_service(
            RemoveWalls,
            "remove_walls",
            self._remove_walls_callback,
        )
        self._add_obstacles_srv = self.create_service(
            AddObstacles,
            "add_obstacles",
            self._add_obstacles_callback,
        )
        self._remove_obstacles_srv = self.create_service(
            RemoveObstacles,
            "remove_obstacles",
            self._remove_obstacles_callback,
        )
        self._add_world_objects_srv = self.create_service(
            AddWorldObjects,
            "add_world_objects",
            self._add_world_objects_callback,
        )
        self._remove_world_objects_srv = self.create_service(
            RemoveWorldObjects,
            "remove_world_objects",
            self._remove_world_objects_callback,
        )
        self._set_tactile_paths_srv = self.create_service(
            SetTactilePaths,
            "set_tactile_paths",
            self._set_tactile_paths_callback,
        )
        self._set_teleport_zones_srv = self.create_service(
            SetTeleportZones,
            "set_teleport_zones",
            self._set_teleport_zones_callback,
        )
        self._set_zone_access_srv = self.create_service(
            SetZoneAccess,
            "set_zone_access",
            self._set_zone_access_callback,
        )
        self._teleport_agents_srv = self.create_service(
            TeleportAgents,
            "teleport_agents",
            self._teleport_agents_callback,
        )
        self._reset_srv = self.create_service(
            ResetSimulation,
            "reset",
            self._reset_callback,
        )
        self._start_clock_srv = self.create_service(
            StartClock,
            "start_clock",
            self._start_clock_callback,
        )
        self._get_profile_srv = self.create_service(
            GetProfile,
            "get_profile",
            self._get_profile_callback,
        )

        self._timer: rclpy.timer.Timer | None = None
        self._clock_sub: rclpy.subscription.Subscription | None = None
        if self._mode == MODE_MASTER:
            self._setup_master_mode()
        elif self._mode == MODE_SUBSYSTEM:
            self._setup_subsystem_mode()
        else:
            raise ValueError(f"Unknown mode '{self._mode}'. Use '{MODE_MASTER}' or '{MODE_SUBSYSTEM}'.")
        self._hold_clock()

        self._sim_logger = None
        if log_dir:
            config_snapshot = {
                "seed": seed,
                "dt": self._dt,
                "bt_tick_interval": self._bt_tick_interval,
                "modules": self._module_selections,
                "parameters": self._collect_ros_parameters(),
            }
            self._sim_logger = SimulationLogger(log_dir, seed, config_snapshot)
            self._logger.info(f"Logging enabled: {log_dir}")

        self._replay = None
        if replay_mode:
            self._replay = ReplayManager()
            self._replay.load(replay_mode)
            self._logger.info(f"Replay mode: loaded {self._replay.tick_count} ticks from {replay_mode}")

        self._recorder: BagRecorder | None = None
        if self.get_parameter("record_bag").value:
            from pathlib import Path

            record_dir = str(self.get_parameter("record_dir").value)
            if not record_dir:
                self._logger.warning("record_bag=true but record_dir empty; using default")
                target = default_record_dir()
            else:
                target = Path(record_dir)
            self._recorder = BagRecorder(
                self,
                target,
                strict=bool(self.get_parameter("strict_recording").value),
                on_contamination=self._abort_contaminated,
                provenance={
                    "trial_id": self._trial_id,
                    "seed": seed,
                    "local_planner": self._module_selections["local_planner"],
                    "robot_policy": self._robot_policy_override,
                },
            )

        scenario_arg = str(self.get_parameter("scenario").value)
        if scenario_arg and self._mode == MODE_MASTER:
            self._load_scenario_file(scenario_arg)
        elif scenario_arg:
            self._logger.warning(f"scenario='{scenario_arg}' ignored in mode={self._mode} (orchestrator-driven)")

        self._logger.info(f"AgentManager initialized (seed={seed}, dt={self._dt}, mode={self._mode})")
        self._logger.info("Modules: " + ", ".join(f"{k}={v}" for k, v in self._module_selections.items()))

    def _int_param(self, name: str) -> int:
        value = self.get_parameter(name).value
        if not isinstance(value, int):
            raise TypeError(f"parameter {name!r} must be an integer, got {value!r}")
        return value

    def _float_param(self, name: str) -> float:
        value = self.get_parameter(name).value
        if not isinstance(value, (int, float)):
            raise TypeError(f"parameter {name!r} must be a number, got {value!r}")
        return value

    def _collect_ros_parameters(self) -> dict[str, Any]:
        params = {}
        for name in (
            "seed",
            "dt",
            "bt_tick_interval",
            "mode",
            "perception",
            "global_planner",
            "local_planner",
            "animation",
            "log_dir",
            "replay_mode",
        ):
            try:
                params[name] = self.get_parameter(name).value
            except Exception:
                pass
        return params

    def _allocate_agent_id(self) -> int:
        aid = self._next_agent_id
        self._next_agent_id += 1
        return aid

    def _allocate_robot_id(self) -> int:
        aid = self._next_robot_id
        self._next_robot_id -= 1
        return aid

    def _widen_ints(self, params: list[Parameter]) -> list[Parameter]:
        def widen(p: Parameter) -> Parameter:
            if p.type_ == Parameter.Type.INTEGER and isinstance(p.value, int) and self.has_parameter(p.name) and self.get_parameter(p.name).type_ == Parameter.Type.DOUBLE:
                return Parameter(p.name, Parameter.Type.DOUBLE, float(p.value))
            return p

        return [widen(p) for p in params]

    def _load_tunables(self) -> None:
        self._force_local_planner = bool(self.get_parameter("force_local_planner").value)
        self._waypoint_threshold = self._float_param("waypoint_threshold")
        self._min_speed_for_heading = self._float_param("min_speed_for_heading")
        self._arrival_r_enter = float(self._float_param("arrival_r_enter"))
        self._arrival_r_exit = float(self._float_param("arrival_r_exit"))
        self._arrival_tau_brake = float(self._float_param("arrival_tau_brake"))
        if self._arrival_tau_brake < self._dt:
            self._logger.warning(f"arrival_tau_brake ({self._arrival_tau_brake}) < dt ({self._dt}), clamping to dt")
            self._arrival_tau_brake = float(self._dt)
        self._zone_wait_ticks = max(1, int(round(self._float_param("zone_wait_timeout") / self._dt)))
        self._zone_let_out_ticks = max(0, int(round(self._float_param("zone_let_out_timeout") / self._dt)))
        self._zone_route_choice = bool(self.get_parameter("zone_route_choice").value)
        if hasattr(self, "_zones"):
            self._zones.route_choice = self._zone_route_choice
        self._profile_phases = self.get_parameter("profile_phases").value
        self._profile_interval = self._int_param("profile_interval")

    def _validate_parameters(self, params: list[Parameter]) -> SetParametersResult:
        incoming = {p.name: p.value for p in params}
        static = sorted(self._static_params & incoming.keys())
        if static:
            return SetParametersResult(successful=False, reason=f"not reconfigurable at runtime: {', '.join(static)}")
        r_enter = incoming.get("arrival_r_enter", self._float_param("arrival_r_enter"))
        r_exit = incoming.get("arrival_r_exit", self._float_param("arrival_r_exit"))
        if not (isinstance(r_enter, (int, float)) and isinstance(r_exit, (int, float)) and 0.0 < r_enter < r_exit):
            return SetParametersResult(successful=False, reason=f"arrival_r_enter ({r_enter}) must be >0 and < arrival_r_exit ({r_exit})")
        for name, registry in (("local_planner", LocalPlanner), ("global_planner", GlobalPlanner)):
            if name in incoming and incoming[name] not in registry.list_available():
                return SetParametersResult(successful=False, reason=f"{name}: unknown module {incoming[name]!r}, available: {', '.join(registry.list_available())}")
        if "global_planner.lane_side" in incoming and incoming["global_planner.lane_side"] not in LANE_SIDES:
            return SetParametersResult(successful=False, reason=f"global_planner.lane_side must be one of {', '.join(LANE_SIDES)}, not {incoming['global_planner.lane_side']!r}")
        return SetParametersResult(successful=True)

    def set_parameters_atomically(self, parameter_list: list[Parameter]) -> SetParametersResult:
        ordered = sorted(parameter_list, key=lambda p: p.name)
        self._declare_selected_planner_params(ordered)
        return super().set_parameters_atomically(ordered)

    def _on_parameters_set(self, params: list[Parameter]) -> None:
        self._declare_selected_planner_params(params)
        if any(p.name == "start_on_request" and not p.value for p in params):
            self._clock_held = False

    def _declare_selected_planner_params(self, params: list[Parameter]) -> None:
        for p in params:
            if p.name == "local_planner" and p.value in LocalPlanner.list_available():
                self._declare_local_planner_params(LocalPlanner.get_class(p.value))

    def _apply_parameters(self) -> None:
        self._load_tunables()
        self._select_local_planner(str(self.get_parameter("local_planner").value))
        self._select_global_planner(str(self.get_parameter("global_planner").value))
        self._configure_global_planner()
        self._set_marker_level(self._int_param("publish_markers"))
        self._set_rtf(self._float_param("rtf"))
        old_means, self._lp_means = self._lp_means, self._read_lp_means()
        self._reseat_agents(old_means)
        self._prune_planners()

    def _select_local_planner(self, name: str) -> None:
        idx = self._resolve_policy_idx(name)
        self._default_policy_idx = idx
        previous, self._local_planner = self._local_planner, self._policies[idx]
        if self._local_planner is not previous:
            try:
                self._tune_local_planner()
            except ValueError as exc:
                self._logger.error(f"local_planner_params not applied to {name}: {exc}")
        self._module_pool["local_planner"][name] = self._local_planner
        self._module_selections["local_planner"] = name

    def _tune_local_planner(self) -> None:
        if not self._local_planner_params:
            return
        self._local_planner.apply_policy_params(self._local_planner_params)
        self._logger.info(f"local_planner_params applied to {type(self._local_planner).__name__}: {self._local_planner_params}")

    def _select_global_planner(self, name: str) -> None:
        global_planners = self._module_pool["global_planner"]
        if name not in global_planners:
            global_planners[name] = GlobalPlanner.create(name)
            self._attach_late(global_planners[name])
        self._global_planner = global_planners[name]
        self._module_selections["global_planner"] = name

    def _set_marker_level(self, level: int) -> None:
        if level == self._publish_markers:
            return
        self._publish_markers = level
        if level == 0:
            self._viz_state_pub.publish(AgentVizMsg(header=self._header()))
            if self._marker_pub is not None:
                self._marker_pub.forget_all()
        if level > 0 and self._marker_pub is None:
            self._marker_pub = MarkerPublisher(self, self._frame_id)

    def _set_rtf(self, rtf: float) -> None:
        if rtf == self._rtf:
            return
        self._rtf = rtf
        if self._mode == MODE_MASTER:
            assert self._timer is not None
            self._timer.timer_period_ns = int(1e9 * self._dt / rtf) if rtf > 0.0 else 0

    def _declare_local_planner_params(self, planner_cls: type[LocalPlanner]) -> None:
        for key in planner_cls.PARAM_DEFAULTS:
            if not self.has_parameter(f"local_planner.{key}"):
                declare(self, Param[float](f"local_planner.{key}", 0.0, f"Mean of {key} (0 = agent type's own value, a per-agent spawn value still wins)."))

    def _read_lp_means(self) -> dict[str, float]:
        prefix = "local_planner."
        means = {name.removeprefix(prefix): self._float_param(name) for name in self.list_parameters([], 0).names if name.startswith(prefix)}
        return {key: mean for key, mean in means.items() if mean > 0.0}

    def _local_planner_means(self, planner_name: str) -> dict[str, float]:
        return {key: mean for key, mean in self._lp_means.items() if key in LocalPlanner.get_class(planner_name).PARAM_DEFAULTS}

    def _lp_dist(self, agent: BaseAgent, key: str) -> ParamDist | None:
        agent_type = self._agent_types.get(agent.params.name)
        if agent_type is not None and key in agent_type.local_planner_params:
            return agent_type.local_planner_params[key]
        return next((p.PARAM_DEFAULTS[key] for p in self._policies if key in p.PARAM_DEFAULTS), None)

    def _reseat_agents(self, old_means: dict[str, float]) -> None:
        """Move every agent that follows the defaults onto the current planners and planner means."""
        saved = {e.agent_id: e for e in self._external_entities.values() if e.saved_policy_idx is not None}
        for aid, agent in self._agents.items():
            pinned = self._pinned[aid]
            idx = self._pool.idx(aid)
            if not pinned.local_planner:
                agent.local_planner = self._local_planner
            if not pinned.global_planner:
                agent.global_planner = self._global_planner
            if not pinned.policy:
                if aid in saved:
                    saved[aid].saved_policy_idx = self._default_policy_idx
                elif self._pool.policy_idx[idx] >= 0:
                    self._pool.policy_idx[idx] = self._default_policy_idx

            spawn = spawn_params(agent)
            lp = dict(spawn.local_planner_params)
            for key in {*lp, *type(agent.local_planner).PARAM_DEFAULTS} - pinned.lp_keys:
                dist = self._lp_dist(agent, key)
                if dist is None:
                    continue
                old = old_means.get(key, dist.mean)
                new = dist.with_mean(self._lp_means.get(key, dist.mean))
                lp[key] = float(np.clip(lp.get(key, old) + new.mean - old, new.clip_low, new.clip_high))
            if lp != spawn.local_planner_params:
                rebase(agent, attrs.evolve(spawn, local_planner_params=lp))
                for planner in self._policies:
                    if planner.PARAM_DEFAULTS:
                        planner.on_pool_add(idx, agent)

    def _prune_planners(self) -> None:
        """Drop every planner that no agent uses and keep the defaults."""
        agents = list(self._agents.values())
        n = self._pool.n
        used = {int(i) for i in self._pool.policy_idx[:n]} | {e.saved_policy_idx for e in self._external_entities.values()} | {self._default_policy_idx}
        # the planners of the agent types prepared for (`_prepare_for`) stay: their agents come from the sources
        used |= {self._policy_name_to_idx[lp] for _, _, lp, _ in self._prepared_types.values() if lp in self._policy_name_to_idx}
        keep = [i for i, p in enumerate(self._policies) if i in used or any(a.local_planner is p for a in agents)]
        dropped: list[LocalPlanner | GlobalPlanner] = [p for i, p in enumerate(self._policies) if i not in keep]
        remap = np.full(len(self._policies) + 1, -1, dtype=self._pool.policy_idx.dtype)
        remap[keep] = np.arange(len(keep))
        self._pool.policy_idx[:n] = remap[self._pool.policy_idx[:n]]
        for entity in self._external_entities.values():
            if entity.saved_policy_idx is not None:
                entity.saved_policy_idx = int(remap[entity.saved_policy_idx])
        self._default_policy_idx = int(remap[self._default_policy_idx])
        self._policies = [self._policies[i] for i in keep]
        self._policy_names = [self._policy_names[i] for i in keep]
        self._policy_name_to_idx = {name: i for i, name in enumerate(self._policy_names)}
        self._meta_dirty = True

        global_planners = list(self._module_pool["global_planner"].values())
        prepared = {self._module_pool["global_planner"].get(gp) for _, _, _, gp in self._prepared_types.values() if gp}
        dropped += [p for p in global_planners if p is not self._global_planner and p not in prepared and not any(a.global_planner is p for a in agents)]

        for planner in dropped:
            self._pool.unregister_extension(planner)
        self._wall_aware = tuple(w for w in self._wall_aware if not any(w is p for p in dropped))
        self._module_pool = {kind: {name: m for name, m in pool.items() if not any(m is p for p in dropped)} for kind, pool in self._module_pool.items()}

    def _configure_global_planner(self) -> None:
        self._global_planner.configure(
            inflation_radius=self._float_param("global_planner.inflation_radius"),
            resolution=self._float_param("global_planner.resolution"),
            comfort_radius=self._float_param("global_planner.comfort_radius"),
            clearance_margin=self._float_param("global_planner.clearance_margin"),
            lane_side=str(self.get_parameter("global_planner.lane_side").value),
            lane_weight=self._float_param("global_planner.lane_weight"),
            congestion_interval=self._float_param("global_planner.congestion_interval"),
        )
        # the global planner runs on behaviour-tree ticks: its windows count calls of dt * bt_tick_interval seconds
        self._global_planner.set_timing(self._dt * self._bt_tick_interval, self._float_param("global_planner.stall_time"))
        for planner in getattr(self, "_policies", ()):
            self._set_side(planner)

    def _set_side(self, planner: object) -> None:
        """The lane side for a local planner that sidesteps oncoming walkers (`set_side`)."""
        set_side = getattr(planner, "set_side", None)
        if callable(set_side):
            set_side(str(self.get_parameter("global_planner.lane_side").value))

    def _give_areas(self, planners: Sequence[object] | None = None) -> None:
        """The stair and escalator halves to each planner that keeps them (`NavMeshPlanner.set_areas`)."""
        areas = {name: (z.kind, z.footprint) for name, z in self._zones.zones.items() if z.kind}
        for planner in self._wall_aware if planners is None else planners:
            set_areas = getattr(planner, "set_areas", None)
            if callable(set_areas):
                set_areas(areas)

    def _attach_late(self, planner: LocalPlanner | GlobalPlanner) -> None:
        """Wire a planner created after __init__ into the pool and the walls."""
        agents = [self._agents[aid] for aid in self._pool_agent_ids if aid in self._agents]
        self._pool.attach_late(planner, agents)
        self._wall_aware = (*self._wall_aware, planner)
        segments = self._walls_of(planner, self._all_wall_segments())
        if segments:
            planner.set_walls(segments)
        self._give_areas([planner])
        self._set_side(planner)
        if isinstance(planner, GlobalPlanner):
            if len(self._tactile_segments):
                planner.set_tactile_paths(self._tactile_segments)
            for climbs, radii, _, _ in self._prepared_types.values():
                planner.prepare(climbs, radii)

    def _prepare_for(self, type_name: str, radius: float) -> None:
        """Build, before the clock runs, what agents of this type spawned with this radius (0: drawn from the type) plan
        with: their local planner and, on their global planner, the walled-off mesh of the stair kinds they do not
        climb and the routers of their clearances (`GlobalPlanner.prepare`). Called where a source is added or agents
        are spawned on request, so the first route of such an agent (a wheelchair user's: the walled-off mesh) builds
        nothing within a tick. Once per type and radius; a type not known yet is tried again at the next call."""
        key = (type_name or "adult", round(float(radius), 6))
        if key in self._prepared_types:
            return
        agent_type = resolve_agent_type_name(key[0], self._agent_types)
        if agent_type is None:
            return
        if key[1] > 0.0:
            radii: tuple[float, ...] = (key[1],)
        else:
            dist = agent_type.agent_radius
            low = max(dist.clip_low, dist.mean - PREPARE_RADIUS_SIGMAS * dist.std)
            high = max(low, min(dist.clip_high, dist.mean + PREPARE_RADIUS_SIGMAS * dist.std))
            radii = tuple(dict.fromkeys([*np.arange(low, high, PREPARE_RADIUS_STEP).round(6).tolist(), round(high, 6)]))
        self._prepared_types[key] = (tuple(agent_type.climbs), radii, agent_type.local_planner, agent_type.global_planner)
        if agent_type.local_planner and not self._force_local_planner:
            self._resolve_policy_idx(agent_type.local_planner)
        planner = self._module_pool["global_planner"].get(agent_type.global_planner or self._module_selections["global_planner"])
        if planner is not None:
            planner.prepare(tuple(agent_type.climbs), radii)

    def _resolve_policy_idx(self, name: str) -> int:
        if not name:
            return -1
        idx = self._policy_name_to_idx.get(name)
        if idx is not None:
            return idx
        planner = LocalPlanner.create(name)
        self._attach_late(planner)
        self._declare_local_planner_params(type(planner))
        idx = len(self._policies)
        self._policies.append(planner)
        self._policy_names.append(name)
        self._policy_name_to_idx[name] = idx
        self._meta_dirty = True
        return idx

    def _resolve_perception_layer(self, name: str) -> Perception:
        if name not in self._perception_cache:
            from arena_humansim.perception.default import DefaultPerception

            perception_cls = Perception.get(name)
            if issubclass(perception_cls, DefaultPerception):
                instance: Perception = perception_cls(occluder=self._occluder)
            else:
                instance = perception_cls()
            self._perception_cache[name] = instance
            self._module_pool["perception"][name] = instance
        return self._perception_cache[name]

    def _resolve_scenario_path(self, name_or_path: str) -> Path:
        from arena_humansim.utils.scenario_discovery import find_scenario_path

        return find_scenario_path(name_or_path)

    def _load_scenario_file(self, name_or_path: str) -> None:
        from arena_humansim.utils.scenario import dump_resolved_scenario, load_scenario

        path = self._resolve_scenario_path(name_or_path)
        scenario = load_scenario(str(path))
        self._logger.info(f"Loading scenario '{scenario.name}' from {path}")

        if self._recorder is not None:
            try:
                snapshot_path = self._recorder.record_dir / "scenario.yaml"
                dump_resolved_scenario(path, snapshot_path)
                self._logger.info(f"Snapshotted resolved scenario to {snapshot_path}")
            except Exception as exc:
                self._logger.warning(f"Failed to snapshot scenario: {exc}")

        self._apply_scenario(scenario)

    def _apply_scenario(self, scenario: ScenarioConfig) -> None:
        self._init_world_knowledge(scenario)

        if self._ticks_limit == 0 and scenario.simulation.max_ticks > 0:
            self._ticks_limit = int(scenario.simulation.max_ticks)

        if self._robot_shutdown_override in ("true", "1"):
            self._robot_shutdown = True
        elif self._robot_shutdown_override in ("false", "0"):
            self._robot_shutdown = False
        elif self._robot_shutdown_override == "":
            self._robot_shutdown = bool(scenario.simulation.robot_shutdown)
        else:
            raise ValueError(f"robot_shutdown must be 'true', 'false', or empty; got {self._robot_shutdown_override!r}")
        if self._robot_shutdown:
            robots = [a for a in scenario.agents if int(a.kind) == int(AgentKind.ROBOT)]
            if not robots:
                self._logger.warning("robot_shutdown=true but scenario has no robot agents; the run will not auto-terminate")
            else:
                non_once = [a for a in robots if a.waypoint_mode != WaypointMode.ONCE]
                if non_once:
                    ids = ", ".join(str(a.agent_id) for a in non_once)
                    self._logger.warning(f"robot_shutdown=true but robot agents [{ids}] use non-ONCE waypoint mode; they will never satisfy the goal-reached condition")

        self._interaction_manager.set_context(
            formation_scale=float(scenario.simulation.formation_scale),
        )

        if scenario.walls:
            walls_req = AddWalls.Request()
            for w in scenario.walls:
                walls_req.names.append(w.name)  # pyright: ignore[reportAttributeAccessIssue]
                walls_req.starts.append(Point32(x=float(w.start.x), y=float(w.start.y), z=0.0))  # pyright: ignore[reportAttributeAccessIssue]
                walls_req.ends.append(Point32(x=float(w.end.x), y=float(w.end.y), z=0.0))  # pyright: ignore[reportAttributeAccessIssue]
            self._add_walls_callback(walls_req, AddWalls.Response())

        if scenario.obstacles:
            obs_req = AddObstacles.Request()
            for o in scenario.obstacles:
                m = ObstacleConfigMsg()
                m.name = o.name
                m.pose = Pose2DMsg(x=o.pose.x, y=o.pose.y, theta=o.pose.theta)
                m.bb_x_min, m.bb_x_max = o.bb.x_min, o.bb.x_max
                m.bb_y_min, m.bb_y_max = o.bb.y_min, o.bb.y_max
                m.bb_z_min, m.bb_z_max = o.bb.z_min, o.bb.z_max
                m.obstacle_type = o.obstacle_type
                m.interaction_types = list(o.interaction_types)
                obs_req.obstacles.append(m)  # pyright: ignore[reportAttributeAccessIssue]
            self._add_obstacles_callback(obs_req, AddObstacles.Response())

        if scenario.teleport_zones:
            zones_req = SetTeleportZones.Request()
            for z in scenario.teleport_zones:
                m = TeleportZoneMsg()
                m.name = z.name
                m.destinations = list(z.destinations)
                m.entry = Pose2DMsg(x=z.entry.x, y=z.entry.y, theta=z.entry.theta)
                m.wait = Pose2DMsg(x=z.wait.x, y=z.wait.y, theta=z.wait.theta)
                m.hold = Pose2DMsg(x=z.hold.x, y=z.hold.y, theta=z.hold.theta)
                m.footprint = [Point32(x=float(p.x), y=float(p.y), z=0.0) for p in z.footprint]
                m.open = bool(z.open)
                m.delay = float(z.delay)
                m.kind = z.kind
                m.belt = float(z.belt)
                zones_req.zones.append(m)  # pyright: ignore[reportAttributeAccessIssue]
            resp = self._set_teleport_zones_callback(zones_req, SetTeleportZones.Response())
            if not resp.success:
                self._logger.error(f"scenario teleport zones failed: {resp.message}")

        self._init_scenario_agents(scenario)

    def _init_scenario_agents(self, scenario: ScenarioConfig) -> None:
        if not scenario.agents:
            return

        from arena_humansim_msgs.msg import Waypoint as WaypointMsg
        from arena_humansim_msgs.msg import Waypoints as WaypointsMsg

        immediate = SpawnAgents.Request()
        pending: list[tuple[int, AgentStateMsg]] = []
        for a in scenario.agents:
            if int(a.agent_id) == 0:
                a.agent_id = self._allocate_robot_id() if int(a.kind) == int(AgentKind.ROBOT) else self._allocate_agent_id()
            spec = _resolve_awareness(a.robot_awareness, a.robot_aware)
            if spec is not None:
                self._scenario_awareness_overrides[int(a.agent_id)] = spec
            if int(a.kind) == int(AgentKind.ROBOT) and a.services:
                self._robot_service_advertiser.register(int(a.agent_id), a.services)
            msg = AgentStateMsg()
            msg.agent_id = int(a.agent_id)
            msg.pose = Pose2DMsg(x=a.spawn_pose.x, y=a.spawn_pose.y, theta=a.spawn_pose.theta)
            msg.velocity = Vector3(x=0.0, y=0.0, z=0.0)
            msg.desired_velocity = float(a.desired_velocity)
            msg.radius = float(a.agent_radius)
            msg.agent_type = a.agent_type
            msg.kind = int(a.kind)
            if int(a.kind) == int(AgentKind.ROBOT) and self._robot_policy_override:
                msg.policy = self._robot_policy_override
            else:
                msg.policy = a.policy
            msg.policy_params = a.policy_params

            resolved_mode = self._force_waypoint_mode if (self._force_waypoint_mode is not None and int(a.kind) != int(AgentKind.ROBOT)) else a.waypoint_mode
            wps = WaypointsMsg()
            wps.mode = int(resolved_mode)
            seq = list(a.goal_sequence)
            if resolved_mode != WaypointMode.ONCE and len(seq) < 2:
                seq = [*seq, a.spawn_pose]
            for gp in seq:
                w = WaypointMsg()
                w.pose = Pose2DMsg(x=gp.x, y=gp.y, theta=gp.theta)
                w.radius = 0.0
                wps.points.append(w)  # pyright: ignore[reportAttributeAccessIssue]
            msg.waypoints = wps

            if a.spawn_tick > 0:
                pending.append((int(a.spawn_tick), msg))
                if int(a.kind) != int(AgentKind.ROBOT):
                    self._prepare_for(msg.agent_type, msg.radius)
            else:
                immediate.agents.append(msg)  # pyright: ignore[reportAttributeAccessIssue]

        pending.sort(key=lambda item: item[0])
        self._pending_scenario_spawns.extend(pending)

        if immediate.agents:
            resp = self._spawn_agents_callback(immediate, SpawnAgents.Response())
            if not resp.success:
                self._logger.error(f"scenario spawn failed: {resp.message}")
            else:
                self._logger.info(f"scenario spawned {len(resp.spawned_ids)} agent(s) immediately")

        if self._pending_scenario_spawns:
            self._logger.info(f"scenario has {len(self._pending_scenario_spawns)} deferred agent(s)")

    def _init_world_knowledge(self, scenario: ScenarioConfig) -> None:
        if scenario.agent_types:
            self._agent_types = {**BUILTIN_AGENTS, **scenario.agent_types}
        self._world_knowledge.clear()
        for wo_cfg in scenario.world_objects:
            obj = WorldObject(
                object_id=wo_cfg.object_id,
                type=wo_cfg.type,
                pose=Pose2D(x=wo_cfg.pose.x, y=wo_cfg.pose.y, theta=wo_cfg.pose.theta),
                capacity=wo_cfg.capacity,
                satisfies=dict(wo_cfg.satisfies),
                formation=FormationSpec.from_config(wo_cfg.formation),
                interaction_radius=wo_cfg.interaction_radius,
            )
            self._world_knowledge.add_object(obj)
        self._event_scripts = list(scenario.event_scripts)
        self._event_scripts_by_tick = {}
        for script in self._event_scripts:
            self._event_scripts_by_tick.setdefault(script.tick, []).append(script)
        self._interaction_scripts = list(scenario.interaction_scripts)
        self._interaction_scripts_by_tick = {}
        for iscript in self._interaction_scripts:
            self._interaction_scripts_by_tick.setdefault(iscript.tick, []).append(iscript)
        self._init_flow(scenario)
        self._publish_world_geometry()

    def _init_flow(self, scenario: ScenarioConfig) -> None:
        flow = scenario.flow
        if flow is None or (not flow.sources and not flow.sinks):
            return
        from arena_humansim.utils.scenario import ShapeModel
        from arena_humansim.utils.types import AgentTemplate, RateKeyframe, Shape, ShapeType, SinkAffinity, SinkConfig, SourceConfig

        def _shape_from_cfg(cfg: ShapeModel) -> Shape:
            try:
                stype = ShapeType(cfg.type) if cfg.type else ShapeType.POLYGON
            except ValueError:
                stype = ShapeType.POLYGON
            return Shape(type=stype, radius=float(cfg.radius))

        sinks: dict[str, SinkConfig] = {}
        for i, sink_cfg in enumerate(flow.sinks):
            name = f"sink_{i}"
            sink = SinkConfig(
                name=name,
                pose=Pose2D(x=sink_cfg.pose.x, y=sink_cfg.pose.y, theta=sink_cfg.pose.theta),
                shape=_shape_from_cfg(sink_cfg.shape),
                absorption_radius=float(sink_cfg.absorption_radius),
                capacity=int(sink_cfg.capacity),
            )
            sinks[name] = sink
            self._despawn_monitor.add_sink(sink)
        if sinks:
            self._spawn_scheduler.set_sinks(sinks)

        for i, src_cfg in enumerate(flow.sources):
            tmpl = src_cfg.agent_template
            src = SourceConfig(
                name=f"source_{i}",
                pose=Pose2D(x=src_cfg.pose.x, y=src_cfg.pose.y, theta=src_cfg.pose.theta),
                shape=_shape_from_cfg(src_cfg.shape),
                type=SourceType(src_cfg.type),
                rate_profile=[RateKeyframe(t=float(kf.t), rate=float(kf.rate)) for kf in src_cfg.rate_profile],
                max_concurrent=int(src_cfg.max_concurrent),
                max_total=int(src_cfg.max_total),
                agent=AgentTemplate(
                    desired_velocity_min=float(tmpl.desired_velocity_min),
                    desired_velocity_max=float(tmpl.desired_velocity_max),
                    agent_radius=float(tmpl.agent_radius),
                    agent_type=tmpl.agent_type,
                    sink_affinity=[SinkAffinity(sink_name=f"sink_{sa.sink_idx}", weight=float(sa.weight)) for sa in tmpl.sink_affinity],
                    robot_awareness=tmpl.robot_awareness,
                    robot_aware=tmpl.robot_aware,
                ),
            )
            self._spawn_scheduler.add_source(src)
            self._prepare_for(src.agent.agent_type, src.agent.agent_radius)

    def _build_base_agent(
        self,
        aid: int,
        agent_msg: AgentStateMsg,
        waypoints: list[Pose2D],
    ) -> BaseAgent:
        import attrs

        type_name = agent_msg.agent_type or "adult"

        state = AgentState(
            agent_id=aid,
            pose=Pose2D(
                x=agent_msg.pose.x,
                y=agent_msg.pose.y,
                theta=agent_msg.pose.theta,
            ),
            velocity=(agent_msg.velocity.x, agent_msg.velocity.y),
            desired_velocity=agent_msg.desired_velocity if agent_msg.desired_velocity > 0 else 1.3,
        )

        agent_type = resolve_agent_type_name(type_name, self._agent_types)
        if agent_type is not None:
            self._agent_types[agent_type.name] = agent_type
            rng = self._rng.get_agent_substream(aid, "params")
            planner_name = agent_type.local_planner or self._module_selections["local_planner"]
            if agent_type.local_planner:
                self._module_pool["local_planner"][planner_name] = self._policies[self._resolve_policy_idx(planner_name)]
            agent = create_agent(agent_type, state, self._module_pool, self._module_selections, rng, local_planner_means=self._local_planner_means(planner_name))
        else:
            planner_name = self._module_selections["local_planner"]
            lp_defaults = {k: v.mean for k, v in LocalPlanner.get_class(planner_name).PARAM_DEFAULTS.items()} | self._local_planner_means(planner_name)
            params = SampledParams(
                name=type_name,
                desired_velocity=state.desired_velocity,
                agent_radius=0.35,
                max_velocity=2.0,
                max_acceleration=1.5,
                max_deceleration=2.5,
                min_turning_radius=0.3,
                pivot_angular_velocity=2.0,
                reaction_time=0.4,
                personal_space_min=0.6,
                perception_stack=("default",),
                local_planner=planner_name,
                global_planner=self._module_selections["global_planner"],
                animation=self._module_selections["animation"],
                local_planner_params=lp_defaults,
            )
            agent = create_agent(params, state, self._module_pool, self._module_selections)

        overrides = {}
        if agent_msg.radius > 0.0:
            overrides["agent_radius"] = agent_msg.radius
        if agent_msg.handedness in ("l", "r"):
            overrides["handedness"] = agent_msg.handedness
        vel_val = agent_msg.desired_velocity
        if vel_val > 0.0:
            overrides["desired_velocity"] = vel_val
            if vel_val > agent.params.max_velocity:
                overrides["max_velocity"] = vel_val

        perception_overrides = {}
        for field_name in ("vision_range", "vision_fov"):
            val = getattr(agent_msg, field_name)
            if val > 0.0:
                perception_overrides[field_name] = val
        if perception_overrides:
            overrides["perception"] = attrs.evolve(
                agent.params.perception,
                **perception_overrides,
            )

        lp_overrides = {}
        for field_name in ("relaxation_time", "repulsion_strength", "repulsion_range"):
            val = getattr(agent_msg, field_name)
            if val > 0.0:
                lp_overrides[field_name] = val
        if lp_overrides:
            overrides["local_planner_params"] = {**agent.params.local_planner_params, **lp_overrides}
        self._pinned[aid] = _Pinned(
            local_planner=agent_type is not None and bool(agent_type.local_planner),
            global_planner=agent_type is not None and bool(agent_type.global_planner),
            lp_keys=frozenset(lp_overrides),
        )

        if overrides:
            agent.params = attrs.evolve(agent.params, **overrides)
            if "desired_velocity" in overrides:
                agent.state.desired_velocity = overrides["desired_velocity"]

        agent.movement = WaypointMovement(waypoints=waypoints)
        return agent

    def _spawn_policy_idx(self, aid: int, agent: BaseAgent) -> int:
        """Policy of a human spawned without an explicit one: the planner its type pins, else the default."""
        if not self._pinned[aid].local_planner or self._force_local_planner:
            return self._default_policy_idx
        self._pinned[aid] = attrs.evolve(self._pinned[aid], policy=True)
        assert agent.params.local_planner is not None
        return self._policy_name_to_idx[agent.params.local_planner]

    def _build_base_agent_from_spawn(
        self,
        aid: int,
        spawn_req: SpawnRequest,
    ) -> BaseAgent:
        agent_msg = AgentStateMsg()
        agent_msg.agent_id = aid
        agent_msg.pose = Pose2DMsg(
            x=spawn_req.pose.x,
            y=spawn_req.pose.y,
            theta=spawn_req.pose.theta,
        )
        agent_msg.velocity = Vector3(x=0.0, y=0.0, z=0.0)
        agent_msg.desired_velocity = spawn_req.desired_velocity
        agent_msg.radius = spawn_req.agent_radius
        agent_msg.agent_type = spawn_req.agent_type
        spec = _resolve_awareness(spawn_req.robot_awareness, None)
        if spec is not None:
            self._scenario_awareness_overrides[aid] = spec
        agent = self._build_base_agent(aid, agent_msg, list(spawn_req.waypoints))
        agent.movement = spawn_req.waypoint_movement()
        return agent

    def _stage_arrival(self, spawn_req: SpawnRequest) -> None:
        """Build an arrival's agent when it arrives, so its sampled body size is known while it waits for room. Its
        streams are keyed on its source and release index, so the agent is the same whenever it spawns."""
        aid = spawn_req.agent_id
        self._rng.bind_agent(aid, f"{spawn_req.lifetime.source_name}/{spawn_req.lifetime.source_seq}")
        agent = self._build_base_agent_from_spawn(aid, spawn_req)
        spawn_req.agent_radius = float(agent.params.agent_radius)
        self._staged[aid] = agent

    def _drop_staged(self, agent_ids: Iterable[int]) -> None:
        """Forget arrivals dropped from a backlog before they spawned."""
        for aid in agent_ids:
            if self._staged.pop(aid, None) is None:
                continue
            self._pinned.pop(aid, None)
            self._scenario_awareness_overrides.pop(aid, None)
            self._rng.remove_agent_substreams(aid)

    def _spawn_space(self) -> SpawnSpace:
        """Every body in the pool and every wall, for the arrivals waiting to spawn."""
        if self._spawn_walls_stale:
            segments = self._all_wall_segments()
            ends = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 2)
            self._spawn_walls = SegIndex(ends[:, 0].copy(), ends[:, 1].copy()) if len(ends) else None
            self._spawn_walls_stale = False
        n = self._pool.n
        return SpawnSpace(self._pool.pos[:n], self._pool.agent_radius[:n], self._spawn_walls)

    def _publish_spawn_backlog(self) -> None:
        """The arrivals waiting outside each source and their waits on `spawn_backlog` (a JSON string, latched, sent
        at every change): walkers in the backlog are not in `agent_states`, these counts tell them apart."""
        sources = self._spawn_scheduler.backlog_state(self._tick_count, self._dt)
        state = {"sim_s": round(self._tick_count * self._dt, 3), "tick": self._tick_count, "waiting": sum(int(v["waiting"]) for v in sources.values()), "sources": sources}
        self._spawn_backlog_pub.publish(StringMsg(data=json.dumps(state, separators=(",", ":"))))

    def _apply_awareness_overrides(self, aid: int, idx: int, agent: BaseAgent) -> None:
        if aid not in self._scenario_awareness_overrides:
            return
        draw = sample_awareness(self._scenario_awareness_overrides[aid], self._rng.get_agent_substream(aid, "awareness"))
        perception = with_robot_awareness(agent.params.perception, draw)
        agent.params = attrs.evolve(agent.params, perception=perception)
        self._pool.robot_range_offset[idx] = perception.robot_range_offset
        self._pool.robot_fov_offset[idx] = perception.robot_fov_offset
        self._pool.robot_repulsion_gain[idx] = perception.robot_repulsion_gain
        self._pool.robot_reaction_gain[idx] = perception.robot_reaction_gain
        self._pool.robot_blind[idx] = perception.robot_blind
        self._pool.robot_yields[idx] = perception.robot_yields

    def _lookup_agent_name(self, name: str, kind: int | None = None) -> int | None:
        """Exact name, else the unique agent whose name ends in ``/name``, optionally restricted to one AgentState kind."""
        pool = self._pool
        candidates = self._agent_name_to_id if kind is None else {n: a for n, a in self._agent_name_to_id.items() if a in pool._id_to_idx and int(pool.kind[pool.idx(a)]) == kind}
        aid = candidates.get(name)
        if aid is not None:
            return aid
        hits = [a for n, a in candidates.items() if n.rsplit("/", 1)[-1] == name]
        return hits[0] if len(hits) == 1 else None

    def _apply_stimulus_levels(self, agent: BaseAgent) -> None:
        """Start a new agent's needs from the current broadcast stimulus levels."""
        if agent.needs is None:
            return
        for stimulus, intensity in self._stimulus_levels.items():
            agent.needs.set(stimulus, 100.0 * intensity)

    def _compile_behavior_tree(self, agent: BaseAgent) -> None:
        self._apply_stimulus_levels(agent)
        aid = agent.state.agent_id
        type_name = agent.params.name
        agent_type = resolve_agent_type_name(type_name, self._agent_types)
        if agent_type is None or agent_type.mode == "simple" or not agent_type.sequences:
            self._behavior_trees[aid] = None
            return

        if agent_type.source_path is not None:
            key = ("path", str(agent_type.source_path))
        else:
            key = ("content", id(agent_type))
        factory = self._bt_factories.get(key)
        if factory is None:
            factory = BehaviorTreeFactory(agent_type)
            self._bt_factories[key] = factory

        bt = factory.build(
            agent=agent,
            world=self._world_knowledge,
            event_bus=self._event_bus,
            rng=self._rng.get_agent_substream(aid, "behavior"),
            dt=self._dt * self._bt_tick_interval,
            agent_lookup=lambda aid: self._agents.get(aid),
            pool=self._pool,
            is_bound_lookup=self._interaction_manager.is_bound,
            im=self._interaction_manager,
            name_lookup=self._lookup_agent_name,
        )
        self._behavior_trees[aid] = bt
        if bt is not None:
            agent.movement = BehaviorTreeMovement()

    def _remove_agent(self, aid: int) -> None:
        self._mark_roster_dirty()
        self._agents.pop(aid, None)
        self._prone.discard(aid)
        self._parked_from.pop(aid, None)
        self._rising.pop(aid, None)
        self._scenario_awareness_overrides.pop(aid, None)
        if aid in self._pool._id_to_idx:
            idx = self._pool._id_to_idx[aid]
            swapped_id = self._pool.swap_remove(aid)
            if swapped_id is not None:
                self._pool_agent_ids[idx] = swapped_id
            self._pool_agent_ids.pop()
        self._high_level_cmds.pop(aid, None)
        self._zones.forget(aid)
        self._behavior_trees.pop(aid, None)
        self._pinned.pop(aid, None)
        self._robot_service_advertiser.unregister(aid)
        self._interaction_manager.force_stop(aid)
        self._event_bus.clear_agent(aid)
        self._rng.remove_agent_substreams(aid)
        for name, mapped_id in list(self._agent_name_to_id.items()):
            if mapped_id == aid:
                del self._agent_name_to_id[name]
        for ext_id, entity in list(self._external_entities.items()):
            if entity.agent_id == aid:
                del self._external_entities[ext_id]

    def create_service(self, srv_type: Any, srv_name: str, callback: Callable[..., Any], **kwargs: Any) -> rclpy.service.Service:  # noqa: ANN401
        """With HS_INPUT_TRACE set, every request a service takes is noted with the tick it lands before."""
        if not _INPUT_TRACE or srv_name == "get_profile":
            return super().create_service(srv_type, srv_name, callback, **kwargs)

        def traced(request: Any, response: Any) -> Any:  # noqa: ANN401
            detail = {key: getattr(request, key) for key in ("agent_id", "stimulus", "intensity") if isinstance(getattr(request, key, None), int | float | str)}
            self._trace_input(srv_name, serialize_message(request), **detail)
            return callback(request, response)

        return super().create_service(srv_type, srv_name, traced, **kwargs)

    def _trace_input(self, name: str, payload: bytes, **extra: object) -> None:
        trace = getattr(self, "_input_trace_file", None)
        if trace is None:
            trace = self._input_trace_file = open(_INPUT_TRACE, "a", buffering=1)  # noqa: SIM115
        record = {"tick": getattr(self, "_tick_count", 0), "clock_ns": getattr(self, "_last_clock_ns", -1), "input": name, "digest": hashlib.blake2b(payload, digest_size=6).hexdigest(), **extra}
        trace.write(json.dumps(record) + "\n")

    def _phase_end(self, name: str, t0: float):
        self._tick_phases[name] = (time.perf_counter() - t0) * 1000.0

    def _get_profile_callback(self, request: GetProfile.Request, response: GetProfile.Response) -> GetProfile.Response:
        for name, times in self._phase_accum.items():
            response.phase_names.append(name)  # pyright: ignore[reportAttributeAccessIssue]
            response.phase_means_ms.append(float(np.mean(times)))
            response.phase_p95s_ms.append(float(np.percentile(times, 95)))
        response.n_ticks = sum(len(t) for t in self._phase_accum.values()) // max(len(self._phase_accum), 1)
        response.n_agents = self._pool.n
        if request.reset:
            self._phase_accum.clear()
        return response

    def _flush_profile(self):
        if not self._phase_accum:
            return
        n_agents = self._pool.n
        parts = [f"tick profile ({n_agents} agents, {self._profile_interval} ticks):"]
        means = {name: float(np.mean(times)) for name, times in self._phase_accum.items()}
        total = sum(means.values())
        for name, times in self._phase_accum.items():
            mean = means[name]
            pct = mean / total * 100 if total > 0 else 0
            p95 = np.percentile(times, 95)
            parts.append(f"  {name:<16s} {pct:5.1f}%  mean={mean:.3f}ms  p95={p95:.3f}ms")
        parts.append(f"  {'TOTAL':<16s} 100.0%  mean={total:.3f}ms  budget={self._dt * 1000:.1f}ms  rtf={self._dt * 1000 / total:.2f}" if total > 0 else "")
        self._logger.info("\n".join(parts))
        self._phase_accum.clear()

    def tick(self):
        self._last_spawned_ids = []
        self._last_despawned_ids = []
        self._tick_phases = {}

        t0 = time.perf_counter()
        despawn_requests = self._despawn_monitor.tick(
            agents=self._agents,
            interaction_check=self._interaction_manager.is_in_interaction,
            tick_count=self._tick_count,
            dt=self._dt,
        )
        for req in despawn_requests:
            if req.force:
                self._interaction_manager.force_stop(req.agent_id)
            self._remove_agent(req.agent_id)
            self._spawn_scheduler.notify_despawn(req.agent_id)
            self._despawn_monitor.unregister(req.agent_id)
            self._last_despawned_ids.append(req.agent_id)
            if self._sim_logger is not None:
                self._sim_logger.record_agent_despawn(
                    agent_id=req.agent_id,
                    reason=req.reason,
                    tick=self._tick_count,
                )
        self._phase_end("despawn", t0)

        if self._pending_scenario_spawns and self._pending_scenario_spawns[0][0] <= self._tick_count:
            due = SpawnAgents.Request()
            while self._pending_scenario_spawns and self._pending_scenario_spawns[0][0] <= self._tick_count:
                due.agents.append(self._pending_scenario_spawns.popleft()[1])  # pyright: ignore[reportAttributeAccessIssue]
            resp = self._spawn_agents_callback(due, SpawnAgents.Response())
            if not resp.success:
                self._logger.error(f"deferred scenario spawn failed at tick {self._tick_count}: {resp.message}")

        while self._pending_stimuli and self._pending_stimuli[0][0] <= self._tick_count:
            _, agent_id, stimulus, intensity = self._pending_stimuli.popleft()
            agent = self._agents.get(agent_id)
            if agent is None:
                continue
            if agent.needs is not None:
                agent.needs.set(stimulus, 100.0 * intensity)
            if intensity > 0.0:
                self._event_bus.fire(stimulus, agent_id)

        t0 = time.perf_counter()
        for arrival in self._spawn_scheduler.arrive(self._tick_count, self._dt):
            self._stage_arrival(arrival)
        space = self._spawn_space() if self._spawn_scheduler.waiting else None
        for spawn_req in self._spawn_scheduler.release(self._tick_count, self._dt, space):
            aid = spawn_req.agent_id
            agent = self._staged.pop(aid)
            pose = agent.state.pose
            pose.x, pose.y, pose.theta = spawn_req.pose.x, spawn_req.pose.y, spawn_req.pose.theta
            agent.movement = spawn_req.waypoint_movement()
            self._agents[aid] = agent
            idx = self._pool.add_agent(agent)
            self._apply_awareness_overrides(aid, idx, agent)
            self._pool.policy_idx[idx] = self._spawn_policy_idx(aid, agent)
            self._pool_agent_ids.append(aid)
            self._mark_roster_dirty()
            self._compile_behavior_tree(agent)
            spawn_req.lifetime.agent_id = aid
            self._despawn_monitor.register(aid, spawn_req.lifetime)
            self._spawn_scheduler.register_agent(aid, spawn_req.lifetime.source_name)
            self._last_spawned_ids.append(aid)

            mv = agent.movement
            if isinstance(mv, WaypointMovement) and mv.waypoints:
                self._high_level_cmds[aid] = HighLevelCommand(
                    agent_id=aid,
                    type=CommandType.NAVIGATE,
                    target_pose=mv.waypoints[mv.index],
                    desired_velocity=agent.state.desired_velocity,
                )

            if self._sim_logger is not None:
                self._sim_logger.record_agent_spawn(
                    agent_id=aid,
                    params=agent.params,
                    agent_type_name=agent.params.name,
                    tick=self._tick_count,
                    source=spawn_req.lifetime.source_name,
                    arrival_tick=spawn_req.lifetime.arrival_tick,
                )
        if self._spawn_scheduler.backlog_changed:
            self._publish_spawn_backlog()
        self._phase_end("spawn", t0)

        world_state = self._consume_world_state()

        agents = [self._agents[aid] for aid in self._pool_agent_ids]
        pool = self._pool
        is_bt_tick = self._tick_count % self._bt_tick_interval == 0

        t0 = time.perf_counter()
        default_layer = next(iter(self._perception_cache.values()), None)
        if default_layer is not None and default_layer.supports_pool:
            default_layer.compute_pool(pool)
        self._carrier.update(pool, self._interaction_manager.carries(), self._dt)
        self._carrier.exclude(pool)

        any_extra = any(len(a.perception) > 1 for a in agents)
        any_fallback = any(not p.supports_pool for p in self._policies)
        if any_extra or (is_bt_tick and (any_fallback or self._publish_markers >= 2)):
            indptr = pool.neighbor_indptr
            indices = pool.neighbor_indices
            agent_states = {aid: agent.state for aid, agent in self._agents.items()} if any_extra else {}
            for i, agent in enumerate(agents):
                belief = BeliefState(agent_id=agent.state.agent_id)
                nbr_idxs = indices[indptr[i] : indptr[i + 1]].tolist()
                belief.observed_agents = [agents[j].state for j in nbr_idxs]
                if len(agent.perception) > 1:
                    for layer in agent.perception[1:]:
                        belief = layer.compute(agent, agent_states, world_state, belief)
                agent.belief = belief

        self._run_extra_modules(agents, TickPhase.SENSE)
        self._phase_end("sense", t0)

        if is_bt_tick:
            t0 = time.perf_counter()
            pool.sync_back(agents)

            self._process_event_scripts()

            for agent_id in self._pool_agent_ids:
                bt = self._behavior_trees.get(agent_id)
                if bt is not None:
                    bt.tick()

            for agent_id, agent in self._agents.items():
                mv = agent.movement
                if agent.tunes.dirty:
                    agent.tunes.dirty = False
                    if agent_id in pool._id_to_idx:
                        pool.update_agent(agent)
                if isinstance(mv, BehaviorTreeMovement) and mv.command is not None:
                    self._high_level_cmds[agent_id] = mv.command

            self._event_bus.clear()
            self._phase_end("decide", t0)

            t0 = time.perf_counter()
            needs_subgoal_ids: set[int] = set()
            for i in range(pool.n):
                pidx = int(pool.policy_idx[i])
                planner = self._policies[pidx] if 0 <= pidx < len(self._policies) else None
                if planner is None or planner.needs_global_subgoal:
                    needs_subgoal_ids.add(int(pool.agent_ids[i]))
            subgoal_agents = [a for a in agents if a.state.agent_id in needs_subgoal_ids]
            steered = self._zones.steer(subgoal_agents, self._high_level_cmds, now=self._tick_count * self._dt)
            robots = self._robot_bodies(pool)
            for planner, group in _group_by(subgoal_agents, key=lambda a: a.global_planner):
                planner.set_robots(robots)
                planner.compute(group, steered)

            self._cached_intermediate_goals = {}
            passage_commands: dict[int, PassageCommand] = {}
            for planner, _group in _group_by(subgoal_agents, key=lambda a: a.global_planner):
                self._cached_intermediate_goals.update(planner.get_cached_goals())
                passage_commands.update(planner.passage_commands())
            self._cached_intermediate_goals.update(self._zones.through)
            self._locomotion.set_passage(pool, passage_commands)

            for aid in self._high_level_cmds:
                if aid not in needs_subgoal_ids:
                    cmd = self._high_level_cmds[aid]
                    if cmd.type != CommandType.NAVIGATE:
                        continue
                    self._cached_intermediate_goals[aid] = cmd.target_pose

            terminals: dict[int, Pose2D] = {}
            navigating: list[tuple[BaseAgent, Pose2D]] = []
            for aid, cmd in self._high_level_cmds.items():
                if cmd.type != CommandType.NAVIGATE:
                    continue
                agent = self._agents.get(aid)
                if agent is not None:
                    navigating.append((agent, cmd.target_pose))
                else:
                    terminals[aid] = cmd.target_pose
            for planner, group in _group_by(navigating, key=lambda item: item[0].global_planner):
                snapped = planner.snap_terminals([target for _, target in group])
                terminals.update((agent.state.agent_id, pose) for (agent, _), pose in zip(group, snapped, strict=True))
            pool.set_goals(self._cached_intermediate_goals)
            pool.set_terminals(terminals)
            self._apply_arrival_latch(pool)
            self._phase_end("global_plan", t0)

        t0 = time.perf_counter()
        self._locomotion.restore(pool)
        pool.store_prev_vel()
        self._carrier.hold_still(pool)
        n = pool.n
        # set by each local planner for its own rows (`AgentPool.robot_halted`): cleared once, before them all, as with
        # more than one planner each sees the others' rows without a goal
        pool.robot_halted[:n] = False
        active_mask = pool.policy_idx[:n] != -1
        if not np.any(active_mask):
            pool.vel[:n] = 0.0
        elif np.all(active_mask) and len(self._policies) == 1:
            planner = self._policies[0]
            if planner.supports_pool:
                planner.compute_pool(pool, store_forces=self._publish_markers >= 2, dt=self._dt)
            else:
                self._local_plan_fallback(agents, self._cached_intermediate_goals, pool)
        else:
            saved_has_goal = pool.has_goal[:n].copy()
            saved_vel = pool.vel[:n].copy()
            pool.has_goal[:n] = saved_has_goal & active_mask
            accum_vel = np.zeros_like(pool.vel[:n])
            for pidx in np.unique(pool.policy_idx[:n]):
                if pidx < 0:
                    continue
                planner = self._policies[int(pidx)]
                own_mask = pool.policy_idx[:n] == int(pidx)
                if planner.supports_pool:
                    pool.has_goal[:n] = saved_has_goal & active_mask & own_mask
                    pool.vel[:n] = saved_vel
                    planner.compute_pool(pool, store_forces=self._publish_markers >= 2, dt=self._dt)
                    accum_vel[own_mask] = pool.vel[:n][own_mask]
                else:
                    group = [agents[i] for i in range(n) if int(pool.policy_idx[i]) == int(pidx)]
                    vel_dict = planner.compute(group, self._cached_intermediate_goals, dt=self._dt)
                    for i in range(n):
                        if not own_mask[i]:
                            continue
                        v = vel_dict.get(int(pool.agent_ids[i]), (0.0, 0.0))
                        accum_vel[i, 0] = v[0]
                        accum_vel[i, 1] = v[1]
            pool.vel[:n] = accum_vel
            pool.has_goal[:n] = saved_has_goal
            pool.vel[:n][~active_mask] = 0.0

        self._carrier.transmit(pool)
        self._run_extra_modules(agents, TickPhase.PLAN)
        self._phase_end("local_plan", t0)

        t0 = time.perf_counter()
        self._process_interaction_scripts()
        robot_service_cmds = self._robot_service_advertiser.emit(self._agents)
        formation_tick = (self._tick_count + 1) % self._bt_tick_interval == 0
        interactions, formation_targets, departed_agents = self._interaction_manager.update(
            self._high_level_cmds,
            dt=self._dt,
            extra_commands=robot_service_cmds,
            formations=formation_tick,
        )

        for aid, pose in formation_targets.items() if formation_tick else ():
            agent = self._agents.get(aid)
            if agent is None:
                continue
            self._high_level_cmds[aid] = HighLevelCommand(
                agent_id=aid,
                type=CommandType.NAVIGATE,
                target_pose=pose,
                desired_velocity=agent.state.desired_velocity,
            )
        self._apply_desired_speeds(agents, pool)
        moves = self._zones.hold(pool, self._tick_count, self._zone_wait_ticks, self._dt, self._zone_let_out_ticks)
        flying = self._zones.flying
        for aid, x, y, theta in moves:
            idx = pool.idx(aid)
            self._teleport_agent(aid, x, y, theta, float(pool.agent_radius[idx]))
            if aid not in flying:
                self._zones.forget(aid)
        heading_goals = dict(self._interaction_manager.formation_headings())
        for aid, agent in self._agents.items():
            if aid in heading_goals:
                continue
            mv = agent.movement
            if isinstance(mv, BehaviorTreeMovement) and mv.heading_goal is not None:
                heading_goals[aid] = mv.heading_goal
        pool.set_heading_goals(heading_goals)

        for aid in departed_agents:
            agent = self._agents.get(aid)
            if agent is None:
                continue
            mv = agent.movement
            if isinstance(mv, WaypointMovement) and mv.waypoints:
                self._high_level_cmds[aid] = HighLevelCommand(
                    agent_id=aid,
                    type=CommandType.NAVIGATE,
                    target_pose=mv.waypoints[mv.index],
                    desired_velocity=agent.state.desired_velocity,
                )
            else:
                self._high_level_cmds.pop(aid, None)

        queue_lengths: dict[str, int] = {}
        participants_counts: dict[str, int] = {}
        for interaction in interactions.values():
            if interaction.outcome != InteractionOutcome.ACTIVE:
                for pid in (*interaction.participants, *interaction.contract.queue):
                    agent = self._agents.get(pid)
                    if agent is not None and isinstance(agent.movement, BehaviorTreeMovement):
                        agent.movement.last_outcome = interaction.outcome
            if interaction.object_id:
                queue_lengths[interaction.object_id] = queue_lengths.get(interaction.object_id, 0) + interaction.contract.queue_length
                participants_counts[interaction.object_id] = participants_counts.get(interaction.object_id, 0) + len(interaction.participants)
        self._world_knowledge.set_counts(queue_lengths, participants_counts)
        self._phase_end("interactions", t0)

        t0 = time.perf_counter()
        self._apply_arrival_damp(pool)
        self._apply_kinematic_constraints_vectorized(pool)
        self._locomotion.constrain(pool, self._dt, self._provides_heading_mask(pool))
        self._apply_external_velocity_pins()
        self._zones.carry(pool)
        self._carrier.steer(pool, self._dt)
        self._phase_end("kinematics", t0)

        t0 = time.perf_counter()
        for anim, _ in _group_by(agents, key=lambda a: a.animation):
            anim.compute_batch_pool(pool, interactions, self._dt)

        self._run_extra_modules(agents, TickPhase.ACT)
        self._phase_end("animation", t0)

        t0 = time.perf_counter()
        pool.begin_step()
        self._integrate_state_vectorized(pool)
        self._phase_end("integrate", t0)

        t0 = time.perf_counter()
        self._carrier.before_collision(pool)
        pre_collision_vel = pool.vel[: pool.n].copy()
        self._collision.resolve(pool)
        self._damp_post_collision_flips(pool, pre_collision_vel)
        self._carrier.place(pool)
        self._park_seated(pool)
        self._phase_end("collision", t0)

        t0 = time.perf_counter()
        self._advance_waypoints(agents, pool)
        self._apply_postures(agents, pool)
        self._update_animation_states()
        frame = self._build_agent_frame()
        self._agent_states_pub.publish(frame)
        self._last_frame = frame
        if self._meta_dirty:
            self._publish_agent_meta(frame.header)
        if self._gestures_dirty or is_bt_tick:
            self._publish_agent_gestures(frame.header)
        edges = self._interaction_manager.drain_edges()
        table = self._interaction_manager.membership_table()
        if edges or self._interactions_had_edges or table != self._interactions_published:
            self._interactions_published = table
            self._interactions_had_edges = bool(edges)
            self._interactions_pub.publish(_interaction_frame(frame.header, table, edges))

        if self._marker_pub is not None and self._publish_markers > 0:
            pool.sync_back(agents)
            mlvl = self._publish_markers
            if self._viz_state_pub.get_subscription_count() > 0:
                self._viz_state_pub.publish(self._build_agent_viz(agents, interactions))
            publish_infrastructure(
                self._marker_pub,
                self._spawn_scheduler._sources,
                self._despawn_monitor._sinks,
                self._walls,
                self._world_knowledge._objects,
                self._obstacles,
                walls_rev=self._walls_rev,
            )
            if mlvl >= 2 and self._marker_pub.watched:
                modules: list[Perception | GlobalPlanner | LocalPlanner] = list(self._perception_cache.values())
                modules.append(self._global_planner)
                modules.append(self._local_planner)
                publish_module_markers(self._marker_pub, modules)
            self._marker_pub.flush()
        self._phase_end("publish", t0)

        if self._publish_markers == 0:
            pool.sync_back(agents)

        if self._sim_logger is not None:
            self._sim_logger.record_tick(
                tick=self._tick_count,
                timestamp=self._tick_count * self._dt,
                agents={aid: agent.state for aid, agent in self._agents.items()},
                interactions=interactions,
                commands=self._high_level_cmds,
            )

        self._tick_count += 1

        if self._profile_phases:
            for name, ms in self._tick_phases.items():
                self._phase_accum.setdefault(name, []).append(ms)
            if self._profile_interval > 0 and self._tick_count % self._profile_interval == 0:
                self._flush_profile()

    def _apply_arrival_latch(self, pool: AgentPool) -> None:
        arrival_latch_step(
            pool,
            r_enter=self._arrival_r_enter,
            r_exit=self._arrival_r_exit,
        )

    def _apply_desired_speeds(self, agents: list[BaseAgent], pool: AgentPool) -> None:
        pool.desired_vel[: pool.n] = [a.state.desired_velocity for a in agents]
        for aid, speed in self._interaction_manager.formation_speeds().items():
            idx = pool._id_to_idx.get(aid)
            if idx is not None:
                pool.desired_vel[idx] = speed

    def _damp_post_collision_flips(self, pool: AgentPool, pre_collision_vel: np.ndarray | None = None) -> None:
        """Rate-limit post-collision low-speed velocity deflections with C0-continuous speed and excess tapers so contact
        separation never kicks a shuffling walker's velocity vector by > 45 deg or introduces a threshold boundary cliff."""
        n = pool.n
        if n == 0:
            return
        vel = pool.vel[:n]
        prev = pool.prev_vel[:n]
        speed = np.hypot(vel[:, 0], vel[:, 1])
        prev_speed = np.hypot(prev[:, 0], prev[:, 1])
        auto = (pool.policy_idx[:n] >= 0) & (~pool.latched[:n])
        speed_taper = np.clip((0.30 - speed) / 0.10, 0.0, 1.0) * np.clip((0.35 - prev_speed) / 0.10, 0.0, 1.0) * np.clip((prev_speed - 0.01) / 0.02, 0.0, 1.0)
        cand = auto & (speed > 0.0) & (speed_taper > 0.0)
        if pre_collision_vel is not None:
            cand = cand & (np.hypot(vel[:, 0] - pre_collision_vel[:, 0], vel[:, 1] - pre_collision_vel[:, 1]) > 1e-7)
        if not np.any(cand):
            return
        ref_ang = np.arctan2(prev[:, 1], prev[:, 0])
        vel_ang = np.arctan2(vel[:, 1], vel[:, 0])
        delta = np.arctan2(np.sin(vel_ang - ref_ang), np.cos(vel_ang - ref_ang))
        max_turn = np.maximum(pool.pivot_angular_velocity[:n], 1.5) * self._dt
        excess = np.abs(delta) - max_turn
        over = cand & (excess > 0.0)
        if not np.any(over):
            return
        # C0-continuous across excess == 0, delta == +-pi, speed == 0.30, and prev_speed in {0.01, 0.35}.
        new_sp = speed * np.maximum(0.0, np.cos(np.minimum(excess, 0.5 * np.pi)))
        clamped_ang = ref_ang + np.clip(delta, -max_turn, max_turn)
        damped_x = new_sp[over] * np.cos(clamped_ang[over])
        damped_y = new_sp[over] * np.sin(clamped_ang[over])
        w = speed_taper[over]
        vel[over, 0] = vel[over, 0] + w * (damped_x - vel[over, 0])
        vel[over, 1] = vel[over, 1] + w * (damped_y - vel[over, 1])

    def _apply_arrival_damp(self, pool: AgentPool) -> None:
        arrival_damp_step(pool, dt=self._dt, tau_brake=self._arrival_tau_brake)

    def _apply_kinematic_constraints_vectorized(self, pool: AgentPool) -> None:
        n = pool.n
        if n == 0:
            return
        dt = self._dt

        bypass = np.zeros(n, dtype=np.bool_)
        for pidx, planner in enumerate(self._policies):
            if getattr(planner, "bypasses_kinematic_constraints", False):
                bypass |= pool.policy_idx[:n] == pidx

        original_vel = pool.vel[:n].copy()
        new_vel = pool.vel[:n].copy()
        cur_vel = pool.prev_vel[:n]
        r_min = pool.min_turning_radius[:n]
        w_pivot = pool.pivot_angular_velocity[:n]
        max_acc = pool.max_acceleration[:n]
        max_dec = pool.max_deceleration[:n]
        max_v = pool.max_velocity[:n]

        cur_speed = np.linalg.norm(cur_vel, axis=1)
        desired_speed = np.linalg.norm(new_vel, axis=1)
        moving = cur_speed > self._min_speed_for_heading

        max_ang = np.maximum(w_pivot, cur_speed / np.maximum(r_min, 1e-9))

        desired_angle = np.arctan2(new_vel[:, 1], new_vel[:, 0])
        current_angle = np.arctan2(cur_vel[:, 1], cur_vel[:, 0])
        # Keep angular rate-limiting active down to 0.02 m/s (well below the 0.05 m/s shuffle band) instead of dropping
        # angular clamping below min_speed_for_heading (0.10 m/s), while leaving launches from rest (<= 0.02 m/s) free to
        # step in any direction (e.g. backing around a parked wheelchair or turning toward a newly acquired goal).
        low_moving = (~pool.latched[:n]) & (cur_speed > 0.02)
        ref_delta = np.arctan2(
            np.sin(desired_angle - current_angle),
            np.cos(desired_angle - current_angle),
        )
        # C0-continuous speed attenuation on obtuse low-speed reversals (factor = 1.0 at cos == 0 and speed == 0.25)
        speed_gate = np.clip((0.25 - np.maximum(cur_speed, desired_speed)) / 0.15, 0.0, 1.0)
        obtuse_gate = np.maximum(0.0, -np.cos(ref_delta))
        damped_speed = np.where(
            low_moving,
            desired_speed * (1.0 - 0.55 * speed_gate * obtuse_gate),
            desired_speed,
        )
        max_angle = max_ang * dt
        angle_delta = np.clip(ref_delta, -max_angle, max_angle)
        clamped_angle = current_angle + angle_delta
        damped_speed = np.minimum(damped_speed, self._turn_speed(pool, clamped_angle))
        clamped_vel = np.column_stack(
            [
                damped_speed * np.cos(clamped_angle),
                damped_speed * np.sin(clamped_angle),
            ]
        )
        use_clamped = moving | low_moving
        new_vel = np.where(use_clamped[:, None], clamped_vel, new_vel)

        # acceleration clamping
        accel = new_vel - cur_vel
        accel_mag = np.linalg.norm(accel, axis=1)

        dot_new_cur = np.sum(new_vel * cur_vel, axis=1)
        dot_cur_cur = np.sum(cur_vel * cur_vel, axis=1)
        is_decel = dot_new_cur < dot_cur_cur
        limit = np.where(is_decel, max_dec, max_acc)
        max_dv = limit * dt

        needs_clamp = (accel_mag > 1e-9) & (accel_mag > max_dv)
        scale = np.where(needs_clamp, max_dv / np.maximum(accel_mag, 1e-9), 1.0)
        new_vel = np.where(
            needs_clamp[:, None],
            cur_vel + accel * scale[:, None],
            new_vel,
        )

        # speed clamping
        speed = np.linalg.norm(new_vel, axis=1)
        too_fast = speed > max_v
        new_vel = np.where(
            too_fast[:, None],
            new_vel * (max_v / np.maximum(speed, 1e-9))[:, None],
            new_vel,
        )

        if bypass.any():
            new_vel[bypass] = original_vel[bypass]

        pool.vel[:n] = new_vel

    def _turn_speed(self, pool: AgentPool, heading: np.ndarray) -> np.ndarray:
        """Per row the most speed at which a walker that moves along `heading` can still turn onto its terminal, inf
        where any will do. Below `min_turning_radius` a walker turns at `pivot_angular_velocity`, so the arc to a terminal
        beside it needs its speed down to their product; faster, it would circle the terminal and never arrive."""
        n = pool.n
        to = pool.terminal_pos[:n] - pool.pos[:n]
        aside = np.abs(np.cos(heading) * to[:, 1] - np.sin(heading) * to[:, 0])
        arc = np.sum(to * to, axis=1) / np.maximum(2.0 * aside, 1e-9)
        last_leg = np.hypot(*(pool.goal_pos[:n] - pool.terminal_pos[:n]).T) < self._arrival_r_enter
        outside = np.hypot(to[:, 0], to[:, 1]) >= self._arrival_r_enter
        tight = pool.has_goal[:n] & pool.has_terminal[:n] & last_leg & outside & (arc < pool.min_turning_radius[:n])
        return np.where(tight, pool.pivot_angular_velocity[:n] * arc, np.inf)

    def _local_plan_fallback(
        self,
        agents: Iterable[BaseAgent],
        intermediate_goals: dict[int, Pose2D],
        pool: AgentPool,
    ) -> None:
        moving = []
        for agent in agents:
            aid = agent.state.agent_id
            goal = intermediate_goals.get(aid)
            if goal is None:
                continue
            dx = agent.state.pose.x - goal.x
            dy = agent.state.pose.y - goal.y
            if dx * dx + dy * dy < self._waypoint_threshold**2:
                continue
            moving.append(agent)
        vel_dict: dict[int, tuple[float, float]] = {}
        for planner, group in _group_by(moving, key=lambda a: a.local_planner):
            vel_dict.update(planner.compute(group, intermediate_goals, dt=self._dt))
        for i in range(pool.n):
            aid = int(pool.agent_ids[i])
            v = vel_dict.get(aid, (0.0, 0.0))
            pool.vel[i, 0] = v[0]
            pool.vel[i, 1] = v[1]

    def _provides_heading_mask(self, pool: AgentPool) -> np.ndarray:
        n = pool.n
        provides_heading = np.zeros(n, dtype=np.bool_)
        for pidx, planner in enumerate(self._policies):
            if planner.provides_heading:
                provides_heading |= pool.policy_idx[:n] == pidx
        return provides_heading

    def _integrate_state_vectorized(self, pool: AgentPool) -> None:
        n = pool.n
        if n == 0:
            return
        dt = self._dt
        vel = pool.vel[:n]
        pos = pool.pos[:n]
        theta = pool.theta[:n]

        speed = np.linalg.norm(vel, axis=1)
        moving = speed > self._min_speed_for_heading
        vel_theta = np.arctan2(vel[:, 1], vel[:, 0])

        self._locomotion.overlay(pool, dt, self._zones.standing(pool))
        pos += vel * dt

        provides_heading = self._provides_heading_mask(pool)
        heading_owned = self._locomotion.heading_owned_mask(n)

        goal_theta = pool.goal_theta[:n]
        has_goal_theta = pool.has_goal_theta[:n]
        # an explicit heading goal wins over velocity heading, formation speeds rarely settle below min_speed_for_heading
        target_theta = np.where(has_goal_theta, goal_theta, body_heading_target(pool, np.arange(n), vel_theta))
        rotating = (moving & ~provides_heading & ~heading_owned & ~has_goal_theta) | has_goal_theta
        delta = np.arctan2(
            np.sin(target_theta - theta),
            np.cos(target_theta - theta),
        )
        r_min = pool.min_turning_radius[:n]
        w_pivot = pool.pivot_angular_velocity[:n]
        max_d = np.maximum(w_pivot, speed / np.maximum(r_min, 1e-9)) * dt
        delta = np.clip(delta, -max_d, max_d)
        theta += np.where(rotating, delta, 0.0)

    def _advance_waypoints(self, agents: Iterable[BaseAgent], pool: AgentPool) -> None:
        for i, agent in enumerate(agents):
            mv = agent.movement
            if not isinstance(mv, WaypointMovement):
                continue
            wps = mv.waypoints
            if len(wps) < 2:
                continue
            goal = wps[mv.index]
            r = mv.radii[mv.index] if mv.radii else 0.0
            if r <= 0.0:
                r = self._waypoint_threshold
            dx = float(pool.pos[i, 0]) - goal.x
            dy = float(pool.pos[i, 1]) - goal.y
            dist_sq = dx * dx + dy * dy
            if dist_sq > r * r and not bool(pool.latched[i]):
                continue

            idx = mv.index
            n = len(wps)

            if mv.mode == WaypointMode.REPEAT:
                idx = (idx + 1) % n
            elif mv.mode == WaypointMode.REVERSE:
                if mv.forward:
                    if idx >= n - 1:
                        mv.forward = False
                        idx = max(idx - 1, 0)
                    else:
                        idx += 1
                else:
                    if idx <= 0:
                        mv.forward = True
                        idx = min(idx + 1, n - 1)
                    else:
                        idx -= 1
            elif mv.mode == WaypointMode.ONCE:
                if idx >= n - 1:
                    continue
                idx += 1
            elif mv.mode == WaypointMode.RANDOM:
                others = [j for j in range(n) if j != idx]
                idx = int(self._rng.get_agent_substream(agent.state.agent_id, "waypoints").choice(others))

            mv.index = idx
            pool.latched[i] = False
            aid = agent.state.agent_id
            self._high_level_cmds[aid] = HighLevelCommand(
                agent_id=aid,
                type=CommandType.NAVIGATE,
                target_pose=wps[idx],
                desired_velocity=float(pool.desired_vel[i]),
            )

    def _run_extra_modules(self, agents: Iterable[BaseAgent], phase: TickPhase):
        from arena_humansim.core.agents.base import VectorizedModule

        modules_agents: dict[Any, list[BaseAgent]] = {}
        for agent in agents:
            for mod in agent.modules.values():
                if mod.phase() == phase:
                    modules_agents.setdefault(mod, []).append(agent)
        for mod, group in modules_agents.items():
            if isinstance(mod, VectorizedModule):
                mod.step_pool(self._pool, self._pool.n, self._dt)
            else:
                mod.step_batch(group, self._dt)

    def _process_event_scripts(self) -> None:
        for script in self._event_scripts_by_tick.get(self._tick_count, ()):
            if script.target_agent == -1:
                self._event_bus.fire_broadcast(script.event)
            else:
                self._event_bus.fire(script.event, script.target_agent)

    def _process_interaction_scripts(self) -> None:
        """Force-create scripted interactions directly on the InteractionManager.

        Scripted interactions are scenario-authoring primitives, not runtime intent.
        They bypass the matcher and call `_create_interaction` / `accept` directly so
        every participant is seated atomically on the script's fire tick.
        """
        for script in self._interaction_scripts_by_tick.get(self._tick_count, ()):
            if not script.participants:
                continue
            itype = InteractionType[script.interaction_type]
            duration_s = script.duration_ticks * self._dt if script.duration_ticks > 0 else None
            object_id = script.metadata.get("object_id") if script.metadata else None
            creator = script.participants[0]
            if self._agents.get(creator) is None:
                continue
            spec = SeekSpec(
                interaction_type=itype,
                target=object_id,
                duration=duration_s,
            )
            interaction = self._interaction_manager._create_interaction(creator_id=creator, spec=spec)
            if duration_s is not None and duration_s > 0:
                interaction.member_durations[creator] = duration_s
            for pid in script.participants[1:]:
                if self._agents.get(pid) is None:
                    continue
                self._interaction_manager.accept(pid, interaction.id)
                if duration_s is not None and duration_s > 0:
                    interaction.member_durations[pid] = duration_s

    def run_replay(self) -> ReplayResult | None:
        if self._replay is None:
            return None
        result = self._replay.replay(self, logger=self._logger)
        if result.success:
            self._logger.info(f"Replay verification passed: {result.total_ticks} ticks")
        else:
            div = result.first_divergence
            assert div is not None
            self._logger.warn(f"Replay DIVERGED at tick {div.tick}, agent {div.agent_id}: {div.detail}")
        return result

    def _setup_master_mode(self):
        clock_qos = QoSProfile(
            depth=10,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._clock_pub = self.create_publisher(Clock, "/clock", clock_qos)
        period = self._dt / self._rtf if self._rtf > 0.0 else 0.0
        self._timer = self.create_timer(period, self._master_timer_callback, clock=RclClock(clock_type=ClockType.STEADY_TIME))

    def _setup_subsystem_mode(self):
        # Subsystem mode: external orchestrator owns /clock. If tick wall-cost
        # exceeds clock cadence our state lags the clock downstream consumers see.
        # Policies:
        #   lag          - keep ticking every period the clock has covered; stamp
        #                  header with scheduled sim-time; emit overrun warnings.
        #                  Correct physics, possibly stale realtime. (only one implemented)
        #   skip         - drop ticks to stay current with /clock. Not implemented.
        #   backpressure - signal orchestrator to throttle /clock. Not implemented.
        clock_sub_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._clock_sub = self.create_subscription(Clock, "/clock", self._subsystem_timer_callback, clock_sub_qos)
        # Accumulated spawn/despawn IDs returned to callers via feedback
        self._accumulated_spawned: list[int] = []
        self._accumulated_despawned: list[int] = []
        # Service receives feedback (robot poses) from orchestrator
        self._feedback_srv = self.create_service(
            Feedback,
            "feedback",
            self._feedback_callback,
        )
        self._barrier_timer = self.create_timer(0.25, self._barrier_watchdog, clock=RclClock(clock_type=ClockType.STEADY_TIME))
        # how often the input barrier ran ticks without their acknowledgement since the crowd's tick 0 (latched): an
        # orchestrator records a nonzero count against the episode, whose crowd is then not input-deterministic
        self._barrier_timeouts_pub = self.create_publisher(UInt32, "input_barrier_timeouts", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._publish_barrier_timeouts()

    def _forget_agents(self) -> None:
        """Clear what every global planner keeps per agent id, for a crowd that numbers its agents from 1 again."""
        for planner in self._module_pool["global_planner"].values():
            planner.forget_agents()

    def _reseed(self) -> None:
        """Re-root every stream on the `seed` param, and note it where the recordings keep their provenance."""
        seed = self._int_param("seed")
        self._rng.reset(seed)
        if self._sim_logger is not None:
            self._sim_logger.record_seed(seed)
        if self._recorder is not None:
            self._recorder.record_seed(seed)

    def _check_overrun(self, elapsed: float):
        if elapsed <= self._dt:
            return
        self._overrun_count += 1
        now = time.perf_counter()
        if now - self._last_overrun_log < 5.0:
            return
        self._last_overrun_log = now
        phases = self._tick_phases
        breakdown = ", ".join(f"{name}={ms:.1f}ms" for name, ms in phases.items() if ms > 0.5)
        self._logger.warn(f"sim cannot keep up: tick took {elapsed * 1000:.1f}ms (budget {self._dt * 1000:.1f}ms), {self._overrun_count} overrun(s) since last report, {self._pool.n} agents" + (f" [{breakdown}]" if breakdown else ""))
        self._overrun_count = 0

    @staticmethod
    def _robot_bodies(pool: AgentPool) -> dict[int, tuple[float, float, float]]:
        """Where each robot-kind agent stands and its body radius (id: x, y, radius), for the global planners: a robot
        standing still is on the routes of the walkers it blocks."""
        n = pool.n
        rows = np.flatnonzero(pool.kind[:n] == KIND_ROBOT)
        return {int(pool.agent_ids[i]): (float(pool.pos[i, 0]), float(pool.pos[i, 1]), float(pool.agent_radius[i])) for i in rows}

    def _robots_done(self) -> bool:
        pool = self._pool
        n = pool.n
        if n == 0:
            return False
        is_robot = pool.kind[:n] == KIND_ROBOT
        if not bool(np.any(is_robot)):
            return False
        ready = is_robot & pool.has_terminal[:n] & pool.latched[:n]
        if not bool(np.array_equal(ready, is_robot)):
            return False
        for i in np.flatnonzero(is_robot):
            agent = self._agents.get(int(pool.agent_ids[i]))
            if agent is None:
                return False
            mv = agent.movement
            if isinstance(mv, WaypointMovement):
                if mv.mode != WaypointMode.ONCE or mv.index != len(mv.waypoints) - 1:
                    return False
        return True

    def _master_timer_callback(self):
        if self._tick_count == 0:
            self._publish_world_geometry()
            self._tick_wall_start = time.perf_counter()
        t0 = time.perf_counter()
        self.tick()
        self._total_tick_compute_s += time.perf_counter() - t0
        self._sim_time_ns += int(self._dt * 1e9)
        clock_msg = Clock()
        clock_msg.clock.sec = int(self._sim_time_ns // int(1e9))
        clock_msg.clock.nanosec = int(self._sim_time_ns % int(1e9))
        self._clock_pub.publish(clock_msg)
        if self._ticks_limit > 0 and self._tick_count >= self._ticks_limit:
            if self._timer is not None:
                self._timer.cancel()
            self._logger.info(f"reached ticks={self._ticks_limit}, shutting down")
            rclpy.try_shutdown()
            return
        if self._robot_shutdown and self._robots_done():
            if self._timer is not None:
                self._timer.cancel()
            self._logger.info(f"all robots reached their goal at tick={self._tick_count}, shutting down")
            rclpy.try_shutdown()

    def _subsystem_timer_callback(self, msg: Clock):
        now_ns = msg.clock.sec * 1_000_000_000 + msg.clock.nanosec
        dt_ns = self._dt_ns
        if self._tick_count == 0:
            if self._start_epoch_ns is None and not self._clock_held:
                self._start_epoch_ns = -(-now_ns // dt_ns) * dt_ns
            epoch_ns = self._start_epoch_ns
            if epoch_ns is None or now_ns < epoch_ns:
                self._last_clock_ns = now_ns
                self._publish_unticked_frame(msg)
                return
            self._publish_world_geometry()
            self._subsystem_epoch_ns = epoch_ns
        covered = (now_ns - self._subsystem_epoch_ns) // dt_ns + 1
        owed = covered - self._tick_count
        if owed <= 0:
            if now_ns <= self._last_clock_ns and self._last_frame is not None:
                self._agent_states_pub.publish(self._last_frame)
            self._last_clock_ns = max(self._last_clock_ns, now_ns)
            return
        self._last_clock_ns = now_ns
        # a /clock that waited behind a catch-up slice may cover fewer ticks than one already seen: catch up to the newest
        self._newest_covered = covered if self._tick_count == 0 else max(self._newest_covered, covered)
        self._run_owed(self._newest_covered)

    @property
    def _dt_ns(self) -> int:
        return int(self._dt * 1e9)

    def _barrier_allows(self) -> int | None:
        """How many ticks the input barrier lets the clock have run, None without a barrier.

        Tick 0 takes the inputs given before the clock started; tick k + 1 runs once a world_state stamped with tick k's
        stamp has come in. An orchestrator sends that world_state after the frame of tick k, once every input it decided
        for tick k is in, so each input lands between the same two ticks however the messages race.
        """
        if self._mode != MODE_SUBSYSTEM or not bool(self.get_parameter("input_barrier").value):
            return None
        if self._barrier_ns < self._subsystem_epoch_ns:
            return 1
        dt_ns = self._dt_ns
        return (self._barrier_ns - self._subsystem_epoch_ns + dt_ns // 2) // dt_ns + 2

    def _run_owed(self, covered: int, force: bool = False) -> None:
        """Run the ticks the clock has covered up to `covered` ticks in all, as far as the input barrier lets them."""
        target = covered
        allowed = None if force else self._barrier_allows()
        if allowed is not None and allowed < covered:
            target = allowed
            if self._barrier_covered is None or self._barrier_wait_since is None or target > self._tick_count:
                self._barrier_wait_since = time.perf_counter()
            self._barrier_covered = covered
        elif not force or self._barrier_covered is None or self._barrier_covered <= covered:
            # a forced slice resolves the hold it was forced for, not one a later clock set up between its slices
            self._barrier_covered = None
            self._barrier_wait_since = None
        owed = target - self._tick_count
        if owed <= 0:
            self._note_slice_left(covered, force, left=False)
            return
        dt_ns = self._dt_ns
        t0 = time.perf_counter()
        done = 0
        while done < owed:
            self._sim_time_ns = self._tick_count * dt_ns
            self.tick()
            self._accumulated_spawned.extend(self._last_spawned_ids)
            self._accumulated_despawned.extend(self._last_despawned_ids)
            done += 1
            if done < owed and time.perf_counter() - t0 >= CATCH_UP_SLICE_S:
                break
        elapsed = time.perf_counter() - t0
        self._check_overrun(elapsed)
        self._note_catch_up(owed, done, elapsed)
        self._note_slice_left(covered, force, left=done < owed)
        if done == owed:
            return
        # the rest of a long catch-up runs from the catch-up timer, once the executor has served what came in meanwhile
        if self._catch_up_timer is None:
            self._catch_up_timer = self.create_timer(0.0, self._catch_up_callback, clock=RclClock(clock_type=ClockType.STEADY_TIME))
        elif self._catch_up_timer.is_canceled():
            self._catch_up_timer.reset()

    def _note_slice_left(self, covered: int, force: bool, left: bool) -> None:
        """What a catch-up left for the catch-up timer. A run forced past the input barrier (its watchdog) keeps its own
        end: the ticks it was forced to, not those of clocks that came in between its slices, which the barrier holds as
        it would have after one forced batch; a call the barrier holds meanwhile leaves the forced rest pending."""
        if force:
            self._forced_covered = covered if left else None
        else:
            self._catch_up_left = left
        if self._forced_covered is None and not self._catch_up_left:
            self._stop_catch_up()

    def _owed(self) -> int:
        """Ticks the newest /clock of this clock covers that have not run (the input barrier aside)."""
        return max(self._newest_covered - self._tick_count, 0) if self._tick_count > 0 and not self._clock_held else 0

    def _catch_up_callback(self) -> None:
        if self._forced_covered is not None:
            self._run_owed(self._forced_covered, force=True)
        elif self._catch_up_left:
            self._run_owed(self._newest_covered)
        else:
            self._stop_catch_up()

    def _stop_catch_up(self) -> None:
        if self._catch_up_timer is not None and not self._catch_up_timer.is_canceled():
            self._catch_up_timer.cancel()

    def _note_catch_up(self, owed: int, done: int, elapsed: float) -> None:
        """Keep the peaks of the catch-up and send its state on `catch_up` (a JSON string, latched): while ticks are owed
        at most every `CATCH_UP_REPORT_S`, at a new peak, and once it caught up again. A crowd that lags its clock is
        visible in the run's data, never silent."""
        left = owed - done
        peaks = self._catch_up_peaks
        new_peak = owed > 1 and (owed > peaks.get("owed", 0) or elapsed > peaks.get("batch_s", 0.0))
        if owed > 1:
            peaks["owed"] = max(peaks.get("owed", 0), owed)
            peaks["batch_s"] = max(peaks.get("batch_s", 0.0), elapsed)
            peaks["lag_s"] = max(peaks.get("lag_s", 0.0), (owed - 1) * self._dt)
            peaks["batches"] = peaks.get("batches", 0) + 1
        behind = owed > 1
        now = time.perf_counter()
        caught_up = self._catch_up_behind and not behind
        self._catch_up_behind = behind
        if not caught_up and not (behind and (new_peak or now - self._catch_up_sent >= CATCH_UP_REPORT_S)):
            return
        self._catch_up_sent = now
        clock_ns = self._subsystem_epoch_ns + (self._newest_covered - 1) * self._dt_ns
        state = {"sim_s": round(self._tick_count * self._dt, 3), "clock_s": round(clock_ns / 1e9, 3), "owed": owed, "ran": done, "left": left, "lag_s": round(left * self._dt, 3), "batch_s": round(elapsed, 3)}
        state.update({f"peak_{key}": round(value, 3) if isinstance(value, float) else value for key, value in peaks.items()})
        self._catch_up_pub.publish(StringMsg(data=json.dumps(state)))

    def _publish_barrier_timeouts(self) -> None:
        pub = getattr(self, "_barrier_timeouts_pub", None)
        if pub is not None:
            pub.publish(UInt32(data=self._barrier_timeouts))

    def _barrier_watchdog(self) -> None:
        """Run ticks the input barrier has held back longer than `input_barrier_timeout` wall seconds without it."""
        if self._barrier_covered is None or self._barrier_wait_since is None:
            return
        timeout = float(self._float_param("input_barrier_timeout"))
        waited = time.perf_counter() - self._barrier_wait_since
        if timeout <= 0.0 or waited < timeout:
            return
        self._barrier_timeouts += 1
        self._publish_barrier_timeouts()
        self._logger.error(f"input barrier: no world_state for tick {self._tick_count - 1} in {waited:.1f} s, running ticks {self._tick_count}..{self._barrier_covered - 1} without it ({self._barrier_timeouts} time(s) since tick 0): from here inputs can land a tick early or late, the run is not input-deterministic")
        self._run_owed(self._barrier_covered, force=True)

    def _hold_clock(self) -> None:
        """Startup, a reset or a remove-all just set the tick count back: with `start_on_request` no tick runs until start_clock."""
        self._world_state_queue.clear()
        self._start_epoch_ns = None
        self._clock_held = self._mode == MODE_SUBSYSTEM and bool(self.get_parameter("start_on_request").value)
        self._barrier_ns = -1
        self._barrier_covered = None
        self._barrier_wait_since = None
        self._newest_covered = 0
        self._catch_up_peaks = {}
        self._catch_up_behind = False
        self._catch_up_left = False
        self._forced_covered = None
        self._stop_catch_up()
        if self._barrier_timeouts:
            self._barrier_timeouts = 0
            self._publish_barrier_timeouts()

    def _start_clock_callback(
        self,
        request: StartClock.Request,
        response: StartClock.Response,
    ) -> StartClock.Response:
        """Release a clock held since startup or the last reset or remove-all: the first tick is stamped `epoch`, tick k
        `epoch + k * dt`. World states stamped before the epoch belong to the hold and are dropped.

        A crowd started at the same epoch is the same crowd at the same stamps, however far the clock moved while it was held.
        """
        if self._tick_count > 0:
            response.success = False
            response.message = f"ticking since {self._subsystem_epoch_ns} ns ({self._tick_count} ticks), a reset or remove-all starts a new clock"
            return response
        if not self._clock_held:
            response.success = False
            response.message = "no clock is held: start_on_request is off, the mode is master, or start_clock already started this one"
            return response
        epoch_ns = request.epoch.sec * 1_000_000_000 + request.epoch.nanosec
        max_lag_ns = _START_CLOCK_MAX_LAG_TICKS * self._dt_ns
        if epoch_ns < self._last_clock_ns - max_lag_ns:
            response.success = False
            response.message = f"epoch {epoch_ns} ns is more than {_START_CLOCK_MAX_LAG_TICKS} ticks behind the clock at {self._last_clock_ns} ns"
            return response
        self._start_epoch_ns = epoch_ns
        if self._start_epoch_ns > 0 and self._world_state_queue:
            self._world_state_queue = deque(item for item in self._world_state_queue if item[0] == 0 or item[0] >= self._start_epoch_ns)
        self._clock_held = False
        response.success = True
        response.message = f"first tick at {self._start_epoch_ns} ns"
        self._logger.info(response.message)
        return response

    def _publish_unticked_frame(self, msg: Clock) -> None:
        """Publish the crowd as it stands, stamped with the incoming clock."""
        frame = self._build_agent_frame()
        frame.header.stamp = msg.clock
        self._agent_states_pub.publish(frame)

    def _feedback_callback(
        self,
        request: Feedback.Request,
        response: Feedback.Response,
    ) -> Feedback.Response:
        for robot in request.robots:
            name = robot.name or "robot"
            radius = robot.radius if robot.radius > 0 else 0.3
            self._teleport_robot(name, robot.pose.x, robot.pose.y, robot.pose.theta, radius)

        response.success = True
        response.spawned_ids = self._accumulated_spawned
        response.despawned_ids = self._accumulated_despawned
        self._accumulated_spawned = []
        self._accumulated_despawned = []
        self._logger.debug(f"feedback: {len(request.robots)} robots, spawned={len(response.spawned_ids)}, despawned={len(response.despawned_ids)}")
        return response

    def _teleport_robot(self, name: str, x: float, y: float, theta: float, radius: float) -> None:
        aid = self._agent_name_to_id.get(name)
        if aid is None:
            self._logger.debug(f"feedback: unknown robot name '{name}', skipping")
            return
        self._teleport_agent(aid, x, y, theta, radius)

    def _teleport_agent(self, aid: int, x: float, y: float, theta: float, radius: float) -> None:
        idx = self._pool._id_to_idx.get(aid)
        if idx is None:
            self._logger.debug(f"teleport: agent id={aid} not in pool, skipping")
            return
        self._pool.pos[idx, 0] = x
        self._pool.pos[idx, 1] = y
        self._pool.theta[idx] = theta
        self._pool.agent_radius[idx] = radius
        self._pool.vel[idx] = 0.0
        self._pool.prev_vel[idx] = 0.0

    @property
    def _latest_world_state(self) -> AgentStatesMsg | None:
        return self._world_state_queue[-1][2] if self._world_state_queue else None

    @_latest_world_state.setter
    def _latest_world_state(self, msg: AgentStatesMsg | None) -> None:
        self._world_state_queue.clear()
        if msg is not None:
            self._enqueue_world_state(msg)

    def _enqueue_world_state(self, msg: AgentStatesMsg) -> int:
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if self._mode == MODE_SUBSYSTEM:
            epoch_ns = self._subsystem_epoch_ns if self._tick_count > 0 else self._start_epoch_ns
            if epoch_ns is not None and epoch_ns > 0 and 0 < stamp_ns < epoch_ns:
                return stamp_ns
        self._world_state_seq += 1
        entry = (stamp_ns, self._world_state_seq, msg)
        if not self._world_state_queue or stamp_ns == 0 or self._world_state_queue[-1][0] <= stamp_ns:
            self._world_state_queue.append(entry)
        else:
            items = [*self._world_state_queue, entry]
            items.sort(key=lambda it: (it[0], it[1]))
            self._world_state_queue = deque(items)
        while len(self._world_state_queue) > 256:
            self._world_state_queue.popleft()
        return stamp_ns

    def _world_state_callback(self, msg: AgentStatesMsg):
        if self._clock_held and self._tick_count == 0 and self._start_epoch_ns is None:
            self._enqueue_world_state(msg)
            return
        stamp_ns = self._enqueue_world_state(msg)
        if self._mode != MODE_SUBSYSTEM or self._tick_count == 0:
            return
        # an acknowledgement names a tick that has run: a world_state stamped later (a pose sent ahead) releases nothing
        last_tick_ns = self._subsystem_epoch_ns + (self._tick_count - 1) * self._dt_ns
        if self._barrier_ns < stamp_ns <= last_tick_ns:
            self._barrier_ns = stamp_ns
        if self._barrier_covered is not None:
            self._run_owed(self._barrier_covered)

    def _consume_world_state(self) -> WorldState:
        world: WorldState = {}
        epoch_locked = self._mode == MODE_SUBSYSTEM and (self._tick_count > 0 or self._start_epoch_ns is not None)
        epoch_ns = self._subsystem_epoch_ns if self._tick_count > 0 else (self._start_epoch_ns or 0)
        tick_ns = epoch_ns + self._tick_count * self._dt_ns
        ready: list[tuple[int, AgentStatesMsg]] = []
        while self._world_state_queue:
            stamp_ns, _, msg = self._world_state_queue[0]
            if epoch_locked and epoch_ns > 0 and 0 < stamp_ns < epoch_ns:
                self._world_state_queue.popleft()
                continue
            if epoch_locked and stamp_ns > tick_ns:
                break
            self._world_state_queue.popleft()
            ready.append((stamp_ns, msg))
        for now_ns, msg in ready:
            if _INPUT_TRACE:
                agents = msg.agents
                self._trace_input("world_state", serialize_message(msg), stamp_ns=now_ns, n=len(agents), poses=[(a.name, a.pose.x, a.pose.y, a.velocity.x, a.velocity.y) for a in agents])
            for agent_msg in msg.agents:
                world[agent_msg.agent_id] = WorldAgentState(
                    pose=Pose2D(
                        x=agent_msg.pose.x,
                        y=agent_msg.pose.y,
                        theta=agent_msg.pose.theta,
                    ),
                    velocity=(agent_msg.velocity.x, agent_msg.velocity.y),
                )
                self._ingest_external_agent(agent_msg, now_ns)
        self._expire_external_entities()
        self._apply_external_velocity_pins()
        return world

    def _ingest_external_agent(self, agent_msg: AgentStateMsg, stamp_ns: int) -> None:
        """Teleport the pool entity bound to this world_state id, binding or spawning it on first sight."""
        entity = self._external_entities.get(agent_msg.agent_id)
        if entity is None:
            claimed = {e.agent_id for e in self._external_entities.values()}
            if agent_msg.agent_id in self._agents and agent_msg.agent_id not in claimed:
                entity = self._bind_internal_agent(agent_msg.agent_id)
            else:
                adopted = self._match_registered_robot(agent_msg)
                if adopted is not None:
                    entity = _ExternalEntity(agent_id=adopted, owned=False)
                else:
                    entity = _ExternalEntity(agent_id=self._spawn_external_agent(agent_msg))
            self._external_entities[agent_msg.agent_id] = entity
            self._mark_roster_dirty()
        if agent_msg.name and self._agent_name_to_id.get(agent_msg.name) != entity.agent_id:
            self._agent_name_to_id[agent_msg.name] = entity.agent_id
            self._meta_dirty = True
        entity.last_seen = self._tick_count
        radius = agent_msg.radius if agent_msg.radius > 0 else 0.3
        self._teleport_agent(entity.agent_id, agent_msg.pose.x, agent_msg.pose.y, agent_msg.pose.theta, radius)
        fed = (agent_msg.velocity.x, agent_msg.velocity.y)
        entity.vel = fed if entity.saved_policy_idx is not None or any(fed) else self._velocity_between(entity, agent_msg.pose, stamp_ns)
        entity.pose = (agent_msg.pose.x, agent_msg.pose.y)
        entity.stamp_ns = stamp_ns

    def _velocity_between(self, entity: _ExternalEntity, pose: Pose2DMsg, stamp_ns: int) -> tuple[float, float]:
        """Velocity from the entity's previous fed pose to this one, zero across a stale gap or a jump."""
        elapsed = (stamp_ns - entity.stamp_ns) / 1e9
        if entity.pose is None or not 0.0 < elapsed <= _EXTERNAL_VELOCITY_WINDOW_S:
            return (0.0, 0.0)
        vx = (pose.x - entity.pose[0]) / elapsed
        vy = (pose.y - entity.pose[1]) / elapsed
        return (vx, vy) if math.hypot(vx, vy) <= _EXTERNAL_MAX_SPEED else (0.0, 0.0)

    def _match_registered_robot(self, agent_msg: AgentStateMsg) -> int | None:
        """Nearest unbound robot-kind agent within _EXTERNAL_ADOPT_RADIUS, None if no match."""
        pool = self._pool
        bound = {e.agent_id for e in self._external_entities.values()}
        best_aid: int | None = None
        best_d2 = _EXTERNAL_ADOPT_RADIUS**2
        for i in range(pool.n):
            if int(pool.kind[i]) != KIND_ROBOT:
                continue
            aid = int(pool.agent_ids[i])
            if aid in bound:
                continue
            dx = float(pool.pos[i, 0]) - agent_msg.pose.x
            dy = float(pool.pos[i, 1]) - agent_msg.pose.y
            d2 = dx * dx + dy * dy
            if d2 <= best_d2:
                best_d2 = d2
                best_aid = aid
        return best_aid

    def _bind_internal_agent(self, aid: int) -> _ExternalEntity:
        """Pin an engine-spawned agent to external control, saving its autonomy for restore on lease expiry."""
        idx = self._pool.idx(aid)
        saved = int(self._pool.policy_idx[idx])
        self._pool.policy_idx[idx] = -1
        return _ExternalEntity(agent_id=aid, owned=False, saved_policy_idx=saved)

    def _spawn_external_agent(self, agent_msg: AgentStateMsg) -> int:
        """Add a non-autonomous robot-kind pool entity mirroring an externally simulated body."""
        aid = self._allocate_robot_id()
        agent = self._build_base_agent(aid, agent_msg, [])
        agent.state.kind = KIND_ROBOT
        self._agents[aid] = agent
        idx = self._pool.add_agent(agent)
        self._pool.kind[idx] = KIND_ROBOT
        self._pool.interaction_class[idx] = interaction_classes.ROBOT
        self._pool_agent_ids.append(aid)
        self._mark_roster_dirty()
        self._behavior_trees[aid] = None
        return aid

    def _expire_external_entities(self) -> None:
        """Drop bindings not refreshed within _EXTERNAL_TIMEOUT_S, removing owned mirrors and releasing bound agents."""
        for ext_id, entity in list(self._external_entities.items()):
            if self._tick_count - entity.last_seen <= self._external_timeout_ticks:
                continue
            del self._external_entities[ext_id]
            self._mark_roster_dirty()
            if entity.owned:
                if entity.agent_id in self._agents:
                    self._remove_agent(entity.agent_id)
            elif entity.saved_policy_idx is not None:
                idx = self._pool._id_to_idx.get(entity.agent_id)
                if idx is not None:
                    self._pool.policy_idx[idx] = entity.saved_policy_idx

    def _apply_external_velocity_pins(self) -> None:
        """Reassert external velocities after planning, zeroing a mirror's once its feed is older than _EXTERNAL_VELOCITY_WINDOW_S."""
        pool = self._pool
        for entity in self._external_entities.values():
            if entity.saved_policy_idx is None and self._tick_count - entity.last_seen > self._external_velocity_ticks:
                entity.vel = (0.0, 0.0)
            idx = pool._id_to_idx.get(entity.agent_id)
            if idx is None:
                continue
            pool.vel[idx, 0] = entity.vel[0]
            pool.vel[idx, 1] = entity.vel[1]
            pool.prev_vel[idx] = pool.vel[idx]

    def _park_seated(self, pool: AgentPool) -> None:
        """Seated agents stay on their seat, furniture geometry and planning forces do not move them, and a released one stays where it stood for SEAT_RISE_S."""
        parked = self._interaction_manager.parked()
        for aid, seat in parked.items():
            idx = pool._id_to_idx.get(aid)
            if idx is None:
                continue
            # the pose it stopped at is outside the furniture by construction, collision put it there
            self._parked_from.setdefault(aid, (float(pool.pos[idx, 0]), float(pool.pos[idx, 1]), float(pool.theta[idx])))
            pool.pos[idx, 0] = seat.x
            pool.pos[idx, 1] = seat.y
            pool.theta[idx] = seat.theta
            pool.vel[idx] = 0.0
            pool.prev_vel[idx] = 0.0

        for aid in [aid for aid in self._parked_from if aid not in parked]:
            x, y, theta = self._parked_from.pop(aid)
            self._rising[aid] = (x, y, theta, self._tick_count + round(SEAT_RISE_S / self._dt))

        for aid, (x, y, theta, until) in list(self._rising.items()):
            idx = pool._id_to_idx.get(aid)
            if idx is None or aid in parked or self._tick_count > until:
                del self._rising[aid]
                continue
            # released: the seat sits inside the object's collision box, which the resolver cannot push out of
            pool.pos[idx, 0] = x
            pool.pos[idx, 1] = y
            pool.theta[idx] = theta
            pool.vel[idx] = 0.0
            pool.prev_vel[idx] = 0.0

    def _apply_postures(self, agents: list[BaseAgent], pool: AgentPool) -> None:
        """A prone agent (lying on something, or collapsed by an authored posture) occupies a body-length disc."""
        imposed = self._interaction_manager.postures()
        for idx, agent in enumerate(agents):
            mv = agent.movement
            aid = agent.state.agent_id
            posture = mv.posture if isinstance(mv, BehaviorTreeMovement) and mv.posture else imposed.get(aid, "standing")
            if posture == "prone":
                self._prone.add(aid)
                pool.agent_radius[idx] = PRONE_RADIUS
            elif aid in self._prone:
                self._prone.discard(aid)
                pool.agent_radius[idx] = agent.params.agent_radius

    def _update_animation_states(self) -> None:
        pool = self._pool
        n = pool.n
        pool.animation_state[:n] = locomotion_states(pool.vel[:n], pool.has_goal[:n], pool.desired_vel[:n], pool.robot_halted[:n])
        pool.animation_state[:n][self._zones.standing(pool)] = AnimationType.IDLE

    def _mark_roster_dirty(self) -> None:
        self._meta_dirty = True
        self._gestures_dirty = True

    def _force_agent_meta(self) -> None:
        """Republish AgentMeta at the next tick even if its content is unchanged."""
        self._meta_published = None
        self._meta_dirty = True

    def _own_rows(self) -> np.ndarray:
        """Pool rows of the engine's own agents, external mirrors excluded."""
        n = self._pool.n
        external = [e.agent_id for e in self._external_entities.values() if e.saved_policy_idx is None]
        if not external:
            return np.arange(n)
        return np.flatnonzero(~np.isin(self._pool.agent_ids[:n], external))

    def _header(self) -> Header:
        if self._mode == MODE_SUBSYSTEM:
            # covered time on the clock epoch: the stamp advances only as ticks
            # actually complete, so consumers (and lockstep gates) see true
            # coverage instead of a fresh-looking stamp masking engine lag
            ns = self._subsystem_epoch_ns + self._sim_time_ns
        else:
            ns = self._sim_time_ns
        header = Header(frame_id=self._frame_id)
        header.stamp.sec = int(ns // int(1e9))
        header.stamp.nanosec = int(ns % int(1e9))
        return header

    def _build_agent_frame(self) -> AgentFrameMsg:
        pool = self._pool
        rows = self._own_rows()
        pos = pool.pos[rows]
        vel = pool.vel[rows]
        pidx = pool.policy_idx[rows]
        msg = AgentFrameMsg(header=self._header())
        msg.agent_id = _flat("i", pool.agent_ids[rows])
        msg.x = _flat("d", pos[:, 0])
        msg.y = _flat("d", pos[:, 1])
        msg.theta = _flat("d", pool.theta[rows])
        msg.vx = _flat("d", vel[:, 0])
        msg.vy = _flat("d", vel[:, 1])
        msg.desired_velocity = _flat("d", pool.desired_vel[rows])
        msg.radius = _flat("d", pool.agent_radius[rows])
        msg.kind = _flat("B", pool.kind[rows])
        msg.animation_state = _flat("B", pool.animation_state[rows])
        msg.policy_idx = _flat("h", np.where((pidx >= 0) & (pidx < len(self._policy_names)), pidx, -1))
        gait_phase, gait_cadence = self._locomotion.frame_arrays(rows)
        msg.gait_phase = _flat("d", gait_phase)
        msg.gait_cadence = _flat("d", gait_cadence)
        im = self._interaction_manager
        active = [im.active_interaction(aid) for aid in pool.agent_ids[rows].tolist()]
        if self._gesture_mode != GESTURE_ENABLED:  # a push stays on the wire, the pair's poses depend on it
            active = [a if a is not None and a[1] == InteractionType.PUSH_WHEELCHAIR else None for a in active]
        msg.interaction_id = array.array("i", [a[0] if a is not None else -1 for a in active])
        msg.interaction_type = array.array("B", [int(a[1]) if a is not None else 0 for a in active])
        return msg

    def _publish_agent_meta(self, header: Header) -> None:
        self._meta_dirty = False
        rows = self._own_rows()
        ids = self._pool.agent_ids[rows].tolist()
        names: dict[int, str] = {}
        for name, aid in self._agent_name_to_id.items():
            names.setdefault(aid, name)
        agents = [self._agents.get(aid) for aid in ids]
        lifetimes = [self._despawn_monitor.lifetime(aid) for aid in ids]
        content = (
            tuple(self._policy_names),
            tuple(ids),
            tuple(names.get(aid, "") for aid in ids),
            tuple(agent.params.handedness if agent is not None else "" for agent in agents),
            tuple(agent.params.name if agent is not None else "" for agent in agents),
            tuple(lifetime.source_name if lifetime is not None else "" for lifetime in lifetimes),
            tuple(lifetime.source_seq if lifetime is not None else 0 for lifetime in lifetimes),
            (
                tuple(self._pool.robot_range_offset[rows].tolist()),
                tuple(self._pool.robot_fov_offset[rows].tolist()),
                tuple(self._pool.robot_repulsion_gain[rows].tolist()),
                tuple(self._pool.robot_reaction_gain[rows].tolist()),
                tuple(self._pool.robot_blind[rows].tolist()),
            ),
        )
        if content == self._meta_published:
            return
        self._meta_published = content
        policies, _, agent_names, handedness, agent_types, source_names, source_seqs, awareness = content
        range_offsets, fov_offsets, repulsion_gains, reaction_gains, blind = awareness
        msg = AgentMetaMsg(header=header)
        msg.policies = list(policies)
        msg.agent_id = array.array("i", ids)
        msg.name = list(agent_names)
        msg.handedness = list(handedness)
        msg.agent_type = list(agent_types)
        msg.source_name = list(source_names)
        msg.source_seq = array.array("i", source_seqs)
        msg.robot_range_offset = array.array("f", range_offsets)
        msg.robot_fov_offset = array.array("f", fov_offsets)
        msg.robot_repulsion_gain = array.array("f", repulsion_gains)
        msg.robot_reaction_gain = array.array("f", reaction_gains)
        msg.robot_blind = list(blind)
        self._agent_meta_pub.publish(msg)

    def _publish_agent_gestures(self, header: Header) -> None:
        self._gestures_dirty = False
        owned: list[tuple[int, GestureIntent]] = []
        for aid in self._pool.agent_ids[self._own_rows()].tolist():
            agent = self._agents.get(aid)
            mv = agent.movement if agent is not None else None
            if isinstance(mv, BehaviorTreeMovement) and self._gesture_mode == GESTURE_ENABLED:
                owned.extend((aid, g) for g in mv.gestures)
        if owned == self._gestures_published:
            return
        self._gestures_published = owned
        msg = AgentGesturesMsg(header=header)
        msg.agent_id = array.array("i", [aid for aid, _ in owned])
        msg.gestures = [_gesture_msg(g) for _, g in owned]
        self._agent_gestures_pub.publish(msg)

    def _build_agent_viz(self, agents: list[BaseAgent], interactions: dict[int, InteractionState]) -> AgentVizMsg:
        """Marker inputs for every pool agent, reads agent states synced back from the pool."""
        pool = self._pool
        n = pool.n
        full = self._publish_markers >= 2
        cmds = self._high_level_cmds
        msg = AgentVizMsg(header=self._header(), level=self._publish_markers)
        msg.agent_id = _flat("i", pool.agent_ids[:n])
        msg.x = _flat("d", pool.pos[:n, 0])
        msg.y = _flat("d", pool.pos[:n, 1])
        msg.theta = _flat("d", pool.theta[:n])
        msg.vx = _flat("d", pool.vel[:n, 0])
        msg.vy = _flat("d", pool.vel[:n, 1])
        msg.radius = array.array("d", [agent.params.agent_radius for agent in agents])
        msg.kind = _flat("B", pool.kind[:n])

        in_interaction = {pid for inter in interactions.values() for pid in inter.participants}
        cmd_ids: list[int] = []
        cmd_idx: list[int] = []
        need_names: dict[str, int] = {}
        need_ids: list[int] = []
        need_name_idx: list[int] = []
        need_slot: list[int] = []
        need_value: list[float] = []
        obs_ids: list[int] = []
        obs_slot: list[int] = []
        obs_x: list[float] = []
        obs_y: list[float] = []
        path_ids: list[int] = []
        path_offset = [0]
        path_x: list[float] = []
        path_y: list[float] = []
        igoal_ids: list[int] = []
        igoal_x: list[float] = []
        igoal_y: list[float] = []
        goal_ids: list[int] = []
        goal_x: list[float] = []
        goal_y: list[float] = []
        goal_theta: list[float] = []
        wp_ids: list[int] = []
        wp_offset = [0]
        wp_x: list[float] = []
        wp_y: list[float] = []
        wp_active: list[int] = []
        wp_active_radius: list[float] = []

        cached_paths: dict[int, list[Pose2D]] = {}
        if full:
            seen: set[int] = set()
            for agent in agents:
                pid = id(agent.global_planner)
                if pid not in seen:
                    seen.add(pid)
                    cached_paths.update(agent.global_planner.get_cached_paths())

        for agent in agents:
            aid = agent.state.agent_id
            cmd = cmds.get(aid)
            if cmd is not None:
                cmd_ids.append(aid)
                cmd_idx.append(_INTR_LABEL_IDX if aid in in_interaction and cmd.type == CommandType.NAVIGATE else _CMD_LABEL_IDX[CommandType(cmd.type)])
            if agent.needs is not None:
                for i, (name, need) in enumerate(agent.needs.needs.items()):
                    need_ids.append(aid)
                    need_name_idx.append(need_names.setdefault(name, len(need_names)))
                    need_slot.append(i)
                    need_value.append(need.value)
            if not full:
                continue
            if agent.belief is not None:
                for i, obs in enumerate(agent.belief.observed_agents):
                    obs_ids.append(aid)
                    obs_slot.append(i)
                    obs_x.append(obs.pose.x)
                    obs_y.append(obs.pose.y)
            path = cached_paths.get(aid)
            if path and len(path) > 1:
                path_ids.append(aid)
                path_x.extend(wp.x for wp in path)
                path_y.extend(wp.y for wp in path)
                path_offset.append(len(path_x))
            ig = self._cached_intermediate_goals.get(aid)
            if ig is not None:
                igoal_ids.append(aid)
                igoal_x.append(ig.x)
                igoal_y.append(ig.y)
            if cmd is not None:
                goal_ids.append(aid)
                goal_x.append(cmd.target_pose.x)
                goal_y.append(cmd.target_pose.y)
                goal_theta.append(cmd.target_pose.theta)
            mv = agent.movement
            if isinstance(mv, WaypointMovement) and mv.waypoints:
                wp_ids.append(aid)
                wp_x.extend(wp.x for wp in mv.waypoints)
                wp_y.extend(wp.y for wp in mv.waypoints)
                wp_offset.append(len(wp_x))
                wp_active.append(mv.index)
                r = mv.radii[mv.index] if mv.radii and mv.index < len(mv.radii) else 0.3
                wp_active_radius.append(max(r, 0.0))

        msg.cmd_labels = list(_CMD_LABELS)
        msg.cmd_agent_id = array.array("i", cmd_ids)
        msg.cmd_label_idx = array.array("B", cmd_idx)
        msg.need_names = list(need_names)
        msg.need_agent_id = array.array("i", need_ids)
        msg.need_name_idx = array.array("B", need_name_idx)
        msg.need_slot = array.array("B", need_slot)
        msg.need_value = array.array("f", need_value)

        inter_ids: list[int] = []
        inter_labels: list[str] = []
        inter_offset = [0]
        inter_parts: list[int] = []
        for iid, inter in interactions.items():
            parts = inter.participants
            lbl = f"{InteractionType(inter.type).kind.label} [{len(parts)}p"
            if inter.contract.queue:
                lbl += f" +{len(inter.contract.queue)}q"
            lbl += "]"
            inter_ids.append(iid)
            inter_labels.append(lbl)
            inter_parts.extend(parts)
            inter_offset.append(len(inter_parts))
        msg.interaction_id = array.array("i", inter_ids)
        msg.interaction_label = inter_labels
        msg.interaction_offset = array.array("I", inter_offset)
        msg.interaction_participants = array.array("i", inter_parts)

        if not full:
            return msg
        msg.vision_range = _flat("d", pool.vision_range[:n])
        msg.vision_fov = _flat("d", pool.vision_fov[:n])
        msg.proximity_sense = _flat("d", pool.proximity_sense[:n])
        msg.observed_agent_id = array.array("i", obs_ids)
        msg.observed_slot = array.array("H", obs_slot)
        msg.observed_x = array.array("d", obs_x)
        msg.observed_y = array.array("d", obs_y)
        msg.path_agent_id = array.array("i", path_ids)
        msg.path_offset = array.array("I", path_offset)
        msg.path_x = array.array("d", path_x)
        msg.path_y = array.array("d", path_y)
        msg.igoal_agent_id = array.array("i", igoal_ids)
        msg.igoal_x = array.array("d", igoal_x)
        msg.igoal_y = array.array("d", igoal_y)
        msg.goal_agent_id = array.array("i", goal_ids)
        msg.goal_x = array.array("d", goal_x)
        msg.goal_y = array.array("d", goal_y)
        msg.goal_theta = array.array("d", goal_theta)
        msg.wp_agent_id = array.array("i", wp_ids)
        msg.wp_offset = array.array("I", wp_offset)
        msg.wp_x = array.array("d", wp_x)
        msg.wp_y = array.array("d", wp_y)
        msg.wp_active = array.array("I", wp_active)
        msg.wp_active_radius = array.array("d", wp_active_radius)
        return msg

    def _on_contact_params(self, params: list[Parameter]) -> SetParametersResult:
        """Validate and apply contact_mode / locomotion_standing_distance / gesture_mode, other params pass through."""
        mode = self._interaction_manager.contact_mode
        distance: float | None = None
        gesture_mode = self._gesture_mode
        for p in params:
            if p.name == "contact_mode":
                mode = str(p.value)
            elif p.name == "locomotion_standing_distance":
                if not isinstance(p.value, (int, float)):
                    return SetParametersResult(successful=False, reason=f"locomotion_standing_distance must be a number, got {p.value!r}")
                distance = float(p.value)
            elif p.name == "gesture_mode":
                gesture_mode = str(p.value)
        try:
            check_gesture_mode(gesture_mode)
            self._interaction_manager.set_contact_mode(mode, distance)
        except ValueError as e:
            return SetParametersResult(successful=False, reason=str(e))
        if gesture_mode != self._gesture_mode:
            self._gesture_mode = gesture_mode
            self._gestures_dirty = True
        return SetParametersResult(successful=True)

    def _spawn_agents_callback(
        self,
        request: SpawnAgents.Request,
        response: SpawnAgents.Response,
    ) -> SpawnAgents.Response:
        spawned_ids = []
        reserved = [m.name for m in request.agents if m.name in ATTENTION_KEYWORDS]
        bad_hands = [m.handedness for m in request.agents if m.handedness not in ("", "l", "r")]
        if reserved or bad_hands:
            response.success = False
            response.message = f"agent names {reserved} are reserved attention keywords {list(ATTENTION_KEYWORDS)}" if reserved else f"handedness must be 'l' or 'r', got {bad_hands}"
            self._logger.error(response.message)
            return response
        for agent_msg in request.agents:
            kind = int(agent_msg.kind)
            aid = agent_msg.agent_id
            if aid == 0:
                aid = self._allocate_robot_id() if kind == KIND_ROBOT else self._allocate_agent_id()
            if agent_msg.name:
                # key the agent's draws on its name without the namespace, as flow agents are keyed on source and
                # release index: the same person then draws the same values whatever its id, spawn order or env
                self._rng.bind_agent(aid, agent_msg.name.rsplit("/", 1)[-1])

            waypoints = [Pose2D(x=pt.pose.x, y=pt.pose.y, theta=pt.pose.theta) for pt in agent_msg.waypoints.points]
            radii = [pt.radius for pt in agent_msg.waypoints.points]

            policy_name = agent_msg.policy
            policy_params = agent_msg.policy_params
            if self._force_local_planner:
                policy_idx = self._default_policy_idx
            elif policy_name:
                policy_idx = self._resolve_policy_idx(policy_name)
            else:
                policy_idx = self._default_policy_idx if kind == 0 else -1
            if policy_params and 0 <= policy_idx < len(self._policies):
                try:
                    self._policies[policy_idx].apply_policy_params(policy_params)
                except ValueError as exc:
                    self._logger.error(f"agent {aid}: policy_params not applied: {exc}")

            if kind != KIND_ROBOT:
                self._prepare_for(agent_msg.agent_type, agent_msg.radius)
            agent = self._build_base_agent(aid, agent_msg, waypoints)
            if policy_name and not self._force_local_planner:
                self._pinned[aid] = attrs.evolve(self._pinned[aid], policy=True)
            elif kind == 0:
                policy_idx = self._spawn_policy_idx(aid, agent)
            agent.state.kind = kind
            agent.movement = WaypointMovement(
                waypoints=waypoints,
                radii=radii,
                mode=WaypointMode(agent_msg.waypoints.mode),
            )
            self._agents[aid] = agent
            idx = self._pool.add_agent(agent)
            self._pool.kind[idx] = kind
            if kind == KIND_ROBOT:
                self._pool.interaction_class[idx] = interaction_classes.ROBOT
            self._pool.policy_idx[idx] = policy_idx
            self._apply_awareness_overrides(aid, idx, agent)
            self._pool_agent_ids.append(aid)
            self._mark_roster_dirty()

            if agent_msg.name:
                self._agent_name_to_id[agent_msg.name] = aid
            if kind != 0:
                self._agent_name_to_id.setdefault(agent.params.name or f"robot_{aid}", aid)
            if kind == 0:
                self._compile_behavior_tree(agent)
            else:
                self._behavior_trees[aid] = None

            mv = agent.movement
            if isinstance(mv, WaypointMovement) and mv.waypoints:
                self._high_level_cmds[aid] = HighLevelCommand(
                    agent_id=aid,
                    type=CommandType.NAVIGATE,
                    target_pose=mv.waypoints[mv.index],
                    desired_velocity=agent.state.desired_velocity,
                )

            if self._sim_logger is not None:
                self._sim_logger.record_agent_spawn(
                    agent_id=aid,
                    params=agent.params,
                    agent_type_name=agent.params.name,
                )

            spawned_ids.append(aid)
            if aid >= self._next_agent_id:
                self._next_agent_id = aid + 1
            if aid <= self._next_robot_id:
                self._next_robot_id = aid - 1
        response.success = True
        response.message = f"Spawned {len(spawned_ids)} agent(s)"
        response.spawned_ids = spawned_ids
        self._logger.info(response.message)
        return response

    def _remove_agents_callback(
        self,
        request: RemoveAgents.Request,
        response: RemoveAgents.Response,
    ) -> RemoveAgents.Response:
        if not request.agent_ids:
            count = len(self._agents)
            self._agents.clear()
            self._pool_agent_ids.clear()
            self._pool.reset()
            self._force_agent_meta()
            self._mark_roster_dirty()
            self._high_level_cmds.clear()
            self._zones.clear_transfers()
            self._behavior_trees.clear()
            self._agent_name_to_id.clear()
            self._external_entities.clear()
            self._latest_world_state = None  # robot poses sent for the old crowd would come back as mirrors at tick 0
            self._prone.clear()
            self._parked_from.clear()
            self._rising.clear()
            self._despawn_monitor.clear()
            self._drop_staged(self._spawn_scheduler.drop_backlog())
            self._spawn_scheduler.reset_counts()
            self._interaction_manager.reset()
            self._event_bus.clear()
            self._pending_stimuli.clear()
            # a fresh crowd draws from fresh streams: without this, the next agent 4 or the next release of a source
            # continues the old one's stream, and every episode after the first draws other needs, speeds and timings
            self._reseed()
            self._forget_agents()  # the next agent 1 must not walk on the old agent 1's cached path
            self._next_agent_id = 1
            self._next_robot_id = -1
            self._tick_count = 0
            self._hold_clock()
            response.success = True
            response.message = f"Removed all {count} agent(s)"
        else:
            removed = 0
            for aid in request.agent_ids:
                if aid in self._agents:
                    self._remove_agent(aid)
                    self._despawn_monitor.unregister(aid)
                    self._spawn_scheduler.notify_despawn(aid)
                    removed += 1
            response.success = True
            response.message = f"Removed {removed} agent(s)"
        self._logger.info(response.message)
        return response

    def _reset_callback(
        self,
        request: ResetSimulation.Request,
        response: ResetSimulation.Response,
    ) -> ResetSimulation.Response:
        if not request.soft:
            self._wipe()
        self._apply_parameters()
        self._force_agent_meta()
        response.success = True
        response.message = "Parameters applied" if request.soft else "Simulation reset"
        self._logger.info(response.message)
        return response

    def _wipe(self) -> None:
        self._agents.clear()
        self._scenario_awareness_overrides.clear()
        self._pool_agent_ids.clear()
        self._pool.reset()
        self._mark_roster_dirty()
        self._high_level_cmds.clear()
        self._behavior_trees.clear()
        self._agent_name_to_id.clear()
        self._external_entities.clear()
        self._prone.clear()
        self._parked_from.clear()
        self._rising.clear()
        self._despawn_monitor.clear()
        self._drop_staged(self._spawn_scheduler.clear_sources())
        self._spawn_scheduler.reset_counts()
        self._despawn_monitor.clear_sinks()
        self._interaction_manager.reset()
        self._event_bus.clear()
        self._pending_stimuli.clear()
        self._stimulus_levels.clear()
        self._event_scripts.clear()
        self._event_scripts_by_tick.clear()
        self._interaction_scripts.clear()
        self._interaction_scripts_by_tick.clear()
        self._walls.clear()
        self._walls_rev += 1
        self._spawn_walls_stale = True
        self._obstacles.clear()
        self._lane_sources.clear()
        self._zones.clear_transfers()
        self._zones.set_zones([], [])
        self._prepared_types.clear()
        self._tactile_segments = np.zeros((0, 4), dtype=np.float64)
        for subsystem in self._wall_aware:
            subsystem.set_walls([])
            if isinstance(subsystem, GlobalPlanner):
                subsystem.set_tactile_paths(self._tactile_segments)
                subsystem.forget_prepared()
        for planner in self._module_pool["global_planner"].values():
            planner.set_tactile_paths(self._tactile_segments)
        self._world_knowledge.clear()
        self._reseed()
        self._forget_agents()
        self._next_agent_id = 1
        self._next_robot_id = -1
        self._tick_count = 0
        self._sim_time_ns = 0
        self._hold_clock()
        self._last_spawned_ids = []
        self._last_despawned_ids = []
        self._pinned.clear()
        self._carrier.reset()
        self._publish_world_geometry()

    def _update_robot_callback(
        self,
        request: UpdateRobot.Request,
        response: UpdateRobot.Response,
    ) -> UpdateRobot.Response:
        name = request.name or "robot"
        radius = request.radius if request.radius > 0 else 0.3
        self._teleport_robot(name, request.pose.x, request.pose.y, request.pose.theta, radius)
        response.success = True
        self._logger.debug(f"update_robot: {name} at ({request.pose.x:.2f}, {request.pose.y:.2f}), r={radius:.2f}")
        return response

    def _set_waypoints_callback(
        self,
        request: SetWaypoints.Request,
        response: SetWaypoints.Response,
    ) -> SetWaypoints.Response:
        aid = int(request.agent_id) if request.agent_id != 0 else 0
        if aid == 0:
            aid = self._agent_name_to_id.get(request.name, 0)
        agent = self._agents.get(aid) if aid else None
        if agent is None:
            response.success = False
            response.message = f"unknown agent (id={request.agent_id}, name='{request.name}')"
            return response

        waypoints = [Pose2D(x=pt.pose.x, y=pt.pose.y, theta=pt.pose.theta) for pt in request.waypoints.points]
        radii = [pt.radius for pt in request.waypoints.points]
        mode = WaypointMode(request.waypoints.mode)

        mv = agent.movement
        if isinstance(mv, WaypointMovement):
            mv.waypoints = waypoints
            mv.radii = radii
            mv.mode = mode
            mv.index = 0
            mv.forward = True
        else:
            bt = self._behavior_trees.get(aid)
            if bt is not None:
                bt.root.stop(Status.INVALID)
                self._behavior_trees[aid] = None
            mv = WaypointMovement(waypoints=waypoints, radii=radii, mode=mode)
            agent.movement = mv
            self._gestures_dirty = True

        idx = self._pool._id_to_idx.get(aid)
        if waypoints:
            self._high_level_cmds[aid] = HighLevelCommand(
                agent_id=aid,
                type=CommandType.NAVIGATE,
                target_pose=mv.waypoints[mv.index],
                desired_velocity=float(self._pool.desired_vel[idx]) if idx is not None else agent.state.desired_velocity,
            )
            if idx is not None:
                self._pool.goal_pos[idx, 0] = mv.waypoints[mv.index].x
                self._pool.goal_pos[idx, 1] = mv.waypoints[mv.index].y
                self._pool.has_goal[idx] = True
        else:
            self._high_level_cmds.pop(aid, None)
            if idx is not None:
                self._pool.has_goal[idx] = False

        response.success = True
        response.message = f"set {len(waypoints)} waypoint(s) for agent {aid}"
        return response

    @staticmethod
    def _shape_msg_to_shape(shape_msg: ShapeMsg) -> Shape:
        from arena_humansim.utils.types import ShapeType

        _RECT = 0
        _shape_type_map = {1: ShapeType.CIRCLE, 2: ShapeType.POLYGON}
        stype = _shape_type_map.get(shape_msg.type, ShapeType.POLYGON)
        vertices = [Pose2D(x=v.x, y=v.y) for v in shape_msg.vertices]
        if shape_msg.type == _RECT and shape_msg.width > 0 and shape_msg.height > 0:
            hw, hh = shape_msg.width / 2.0, shape_msg.height / 2.0
            vertices = [
                Pose2D(x=-hw, y=-hh),
                Pose2D(x=hw, y=-hh),
                Pose2D(x=hw, y=hh),
                Pose2D(x=-hw, y=hh),
            ]
        return Shape(type=stype, radius=shape_msg.radius, vertices=vertices)

    @staticmethod
    def _source_type_from_msg(src_msg: SourceConfigMsg) -> SourceType:
        types = {SourceConfigMsg.POISSON: SourceType.POISSON, SourceConfigMsg.MAX: SourceType.MAX}
        if src_msg.type not in types:
            raise ValueError(f"source {src_msg.name!r}: unknown type {src_msg.type}")
        return types[src_msg.type]

    @staticmethod
    def _source_msg_to_config(src_msg: SourceConfigMsg) -> SourceConfig:
        from arena_humansim.utils.types import AgentTemplate, RateKeyframe, SinkAffinity

        return SourceConfig(
            name=src_msg.name,
            pose=Pose2D(x=src_msg.pose.x, y=src_msg.pose.y, theta=src_msg.pose.theta),
            shape=AgentManager._shape_msg_to_shape(src_msg.shape),
            type=AgentManager._source_type_from_msg(src_msg),
            rate_profile=[RateKeyframe(t=kf.t, rate=kf.rate) for kf in src_msg.rate_profile],
            max_concurrent=src_msg.max_concurrent,
            max_total=src_msg.max_total,
            agent=AgentTemplate(
                desired_velocity_min=src_msg.agent.desired_velocity_min,
                desired_velocity_max=src_msg.agent.desired_velocity_max,
                agent_radius=src_msg.agent.agent_radius,
                agent_type=src_msg.agent.agent_type,
                sink_affinity=[SinkAffinity(sink_name=sa.sink_name, weight=sa.weight) for sa in src_msg.agent.sink_affinity],
                robot_awareness=awareness_from_text(src_msg.agent.robot_awareness),
            ),
            lane_config=AgentManager._lane_config_from_msg(src_msg),
        )

    @staticmethod
    def _lane_config_from_msg(src_msg: SourceConfigMsg) -> LaneConfig | None:
        lane = src_msg.lane
        if not lane.segments:
            return None
        if not lane.side:
            raise ValueError(f"source {src_msg.name!r}: a lane needs a side (right, left or center)")
        try:
            side = LaneSide(lane.side)
        except ValueError:
            raise ValueError(f"source {src_msg.name!r}: unknown lane side {lane.side!r}") from None
        defaults = LaneConfig(centerlines=[], side=side)
        return LaneConfig(
            centerlines=[[Pose2D(x=point.x, y=point.y, theta=0.0) for point in segment.centerline] for segment in lane.segments],
            side=side,
            two_way=lane.two_way,
            offset=lane.offset if lane.has_offset else None,
            sigma_q=lane.sigma_q or defaults.sigma_q,
            chord_tolerance=lane.chord_tolerance or defaults.chord_tolerance,
            track_spacing=_positive_or_none(lane.track_spacing),
            arrival_radius=_positive_or_none(lane.arrival_radius),
            merge_length=_positive_or_none(lane.merge_length),
            spawn_length=_positive_or_none(lane.spawn_length),
            sweep_length=_positive_or_none(lane.sweep_length),
        )

    @staticmethod
    def _sink_msg_to_config(sink_msg: SinkConfigMsg) -> SinkConfig:
        return SinkConfig(
            name=sink_msg.name,
            pose=Pose2D(x=sink_msg.pose.x, y=sink_msg.pose.y, theta=sink_msg.pose.theta),
            shape=AgentManager._shape_msg_to_shape(sink_msg.shape),
            absorption_radius=sink_msg.absorption_radius,
            capacity=sink_msg.capacity,
        )

    def _set_flow_callback(self, request: SetFlow.Request, response: SetFlow.Response) -> SetFlow.Response:
        sinks = {sink.name: sink for sink in (self._sink_msg_to_config(sink_msg) for sink_msg in request.flow.sinks)}
        try:
            sources = [self._source_msg_to_config(src_msg) for src_msg in request.flow.sources]
            for src in sources:
                self._attach_lane(src, sinks)
                self._spawn_scheduler.validate(src)
        except ValueError as e:
            response.success = False
            response.message = str(e)
            self._logger.error(response.message)
            return response

        self._drop_staged(self._spawn_scheduler.clear_sources())
        self._despawn_monitor.clear_sinks()
        self._lane_sources.clear()

        for src in sources:
            self._spawn_scheduler.add_source(src)
            if src.lane_config is not None:
                self._lane_sources[src.name] = src
        self._narrow_goal_corners()

        for sink in sinks.values():
            self._despawn_monitor.add_sink(sink)

        self._spawn_scheduler.set_sinks(sinks)

        response.success = True
        response.message = f"Set {len(sources)} source(s), {len(sinks)} sink(s)"
        self._logger.info(response.message)
        return response

    def _notify_stimulus_callback(self, request: NotifyStimulus.Request, response: NotifyStimulus.Response) -> NotifyStimulus.Response:
        if request.agent_id == -1:
            targets = list(self._agents.keys())
        elif request.agent_id in self._agents:
            targets = [request.agent_id]
        else:
            response.success = False
            response.message = f"unknown agent id {request.agent_id}"
            return response

        if request.agent_id == -1:
            self._stimulus_levels[request.stimulus] = float(request.intensity)
        for aid in targets:
            agent = self._agents[aid]
            due_tick = self._tick_count + int(round(agent.params.reaction_time / self._dt))
            self._pending_stimuli.append((due_tick, aid, request.stimulus, float(request.intensity)))
        self._pending_stimuli = deque(sorted(self._pending_stimuli, key=lambda entry: entry[0]))

        response.success = True
        response.message = f"queued {request.stimulus} for {len(targets)} agent(s)"
        self._logger.debug(response.message)
        return response

    def _add_source_callback(self, request: AddSource.Request, response: AddSource.Response) -> AddSource.Response:
        try:
            src = self._source_msg_to_config(request.source)
            self._attach_lane(src, self._despawn_monitor.sinks)
            self._spawn_scheduler.add_source(src)
        except ValueError as e:
            response.success = False
            response.message = str(e)
            self._logger.error(response.message)
            return response
        if src.lane_config is not None:
            self._lane_sources[src.name] = src
        self._narrow_goal_corners()
        self._prepare_for(src.agent.agent_type, src.agent.agent_radius)
        if src.lane is not None:
            response.track_spacing = src.lane.settings.track_spacing
            response.arrival_radius = src.lane.settings.arrival_radius
            response.spawn_length = src.lane.settings.spawn_length
            response.sigma_m = sigma_meters(src.lane)
        response.success = True
        response.message = f"Added source {src.name}"
        response.name = src.name
        self._logger.debug(response.message)
        return response

    def _remove_source_callback(self, request: RemoveSource.Request, response: RemoveSource.Response) -> RemoveSource.Response:
        if not request.name:
            self._drop_staged(self._spawn_scheduler.clear_sources())
            self._lane_sources.clear()
            response.message = "Removed all sources"
        else:
            self._drop_staged(self._spawn_scheduler.remove_source(request.name))
            self._lane_sources.pop(request.name, None)
            response.message = f"Removed source {request.name}"
        self._narrow_goal_corners()
        response.success = True
        self._logger.debug(response.message)
        return response

    def _add_sink_callback(self, request: AddSink.Request, response: AddSink.Response) -> AddSink.Response:
        sink = self._sink_msg_to_config(request.sink)
        self._despawn_monitor.add_sink(sink)
        self._spawn_scheduler.set_sinks(self._despawn_monitor.sinks)
        self._rebuild_lanes(sink=sink.name)
        response.success = True
        response.message = f"Added sink {sink.name}"
        response.name = sink.name
        self._logger.debug(response.message)
        return response

    def _remove_sink_callback(self, request: RemoveSink.Request, response: RemoveSink.Response) -> RemoveSink.Response:
        if not request.name:
            self._despawn_monitor.clear_sinks()
            self._spawn_scheduler.set_sinks({})
            self._rebuild_lanes()
            response.message = "Removed all sinks"
        else:
            self._despawn_monitor.remove_sink(request.name)
            self._spawn_scheduler.set_sinks(self._despawn_monitor.sinks)
            self._rebuild_lanes(sink=request.name)
            response.message = f"Removed sink {request.name}"
        response.success = True
        self._logger.debug(response.message)
        return response

    def _attach_lane(self, src: SourceConfig, sinks: Mapping[str, SinkConfig]) -> None:
        if src.lane_config is not None:
            src.lane = self._build_source_lane(src, self._all_wall_segments(), sinks)

    def _build_source_lane(self, src: SourceConfig, walls: Segments, sinks: Mapping[str, SinkConfig]) -> Lane:
        clearance = resolve_clearance(self._float_param("global_planner.inflation_radius"), self._float_param("global_planner.resolution"))
        return resolve_lane(src, walls, sinks, clearance)

    def _rebuild_lanes(self, changed: Segments | None = None, sink: str | None = None) -> None:
        """Rebuild the lanes the changed segments can affect or that end in the sink (all when both are None) and suspend the sources whose lane no longer builds."""
        walls = self._all_wall_segments()
        sinks = self._despawn_monitor.sinks
        moved = None if changed is None else segments_array(changed)
        for src in self._lane_sources.values():
            if sink is not None and src.agent.sink_affinity[0].sink_name != sink:
                continue
            if src.lane is not None and moved is not None and not lane_affected(src.lane, moved):
                continue
            try:
                lane = self._build_source_lane(src, walls, sinks)
            except ValueError as e:
                if src.lane is not None:
                    self._logger.warning(f"source {src.name!r} suspended: {e}")
                src.lane = None
                continue
            if src.lane is None:
                self._logger.info(f"source {src.name!r} resumed")
            src.lane = lane
        self._narrow_goal_corners()

    def _narrow_goal_corners(self) -> None:
        """Limit each built lane's goal corners to the corners where another built lane is inside the turn."""
        built = {name: src.lane for name, src in self._lane_sources.items() if src.lane is not None}
        for name, lane in built.items():
            others = [other for other_name, other in built.items() if other_name != name]
            self._lane_sources[name].lane = with_goal_corners(lane, others)

    def _all_wall_segments(self) -> Segments:
        """Collect wall segments from both explicit walls and obstacle bounding boxes."""
        segments = list(self._walls.values())
        for obs in self._obstacles.values():
            segments.extend(obs.wall_segments)
        return segments

    def _walls_of(self, subsystem: WallAware, segments: Segments) -> Segments:
        """The walls a subsystem takes, for a global planner with the seams of the stairs joined in place."""
        return [*segments, *self._zones.gates] if isinstance(subsystem, GlobalPlanner) else segments

    def _refresh_planners(self):
        """Push current wall segments to local planner, global planner, and collision."""
        self._spawn_walls_stale = True
        segments = self._all_wall_segments()
        for subsystem in self._wall_aware:
            subsystem.set_walls(self._walls_of(subsystem, segments))
        # the meshes, routers and grids just built, and everything older, live as long as these walls: kept out of the
        # cyclic garbage collector's full collections, which otherwise walk them all in some tick of the run (0.1-0.2 s
        # with a few hundred walkers); a later refresh lets go of the old ones first
        gc.unfreeze()
        gc.collect()
        gc.freeze()

    def _publish_world_geometry(self) -> None:
        msg = WorldGeometryMsg()
        msg.header = self._header()

        for name, ((sx, sy), (ex, ey)) in self._walls.items():
            msg.wall_names.append(name)  # pyright: ignore[reportAttributeAccessIssue]
            msg.wall_starts.append(Point32(x=float(sx), y=float(sy), z=0.0))  # pyright: ignore[reportAttributeAccessIssue]
            msg.wall_ends.append(Point32(x=float(ex), y=float(ey), z=0.0))  # pyright: ignore[reportAttributeAccessIssue]

        for obs in self._obstacles.values():
            obs_msg = ObstacleConfigMsg()
            obs_msg.name = obs.name
            obs_msg.pose.x = obs.pose.x
            obs_msg.pose.y = obs.pose.y
            obs_msg.pose.theta = obs.pose.theta
            obs_msg.bb_x_min, obs_msg.bb_x_max, obs_msg.bb_y_min, obs_msg.bb_y_max, obs_msg.bb_z_min, obs_msg.bb_z_max = obs.bb
            obs_msg.interaction_types = list(obs.interaction_types)
            obs_msg.obstacle_type = obs.obstacle_type
            msg.obstacles.append(obs_msg)  # pyright: ignore[reportAttributeAccessIssue]

        for obj in self._world_knowledge._objects.values():
            info = WorldObjectInfoMsg()
            info.object_id = obj.object_id
            info.type = obj.type
            info.pose.x = obj.pose.x
            info.pose.y = obj.pose.y
            info.pose.theta = obj.pose.theta
            info.capacity = int(obj.capacity)
            info.satisfies_keys = list(obj.satisfies.keys())
            info.satisfies_values = [float(v) for v in obj.satisfies.values()]
            info.interaction_radius = float(obj.interaction_radius) if obj.interaction_radius is not None else 0.0
            if obj.formation is not None:
                info.formation_type = obj.formation.type
                info.formation_param_keys = list(obj.formation.params.keys())
                info.formation_param_values = [float(v) for v in obj.formation.params.values()]
            msg.world_objects.append(info)  # pyright: ignore[reportAttributeAccessIssue]

        self._world_geometry_pub.publish(msg)

    def _add_walls_callback(self, request: AddWalls.Request, response: AddWalls.Response) -> AddWalls.Response:
        changed: Segments = []
        for name, start, end in zip(request.names, request.starts, request.ends, strict=True):
            if name in self._walls:
                changed.append(self._walls[name])
            self._walls[name] = ((start.x, start.y), (end.x, end.y))
            changed.append(self._walls[name])
        self._walls_rev += 1
        self._rebuild_lanes(changed)
        self._refresh_planners()
        self._publish_world_geometry()
        response.success = True
        response.message = f"Added {len(request.names)} wall(s), total {len(self._walls)}"
        self._logger.debug(response.message)
        return response

    def _remove_walls_callback(self, request: RemoveWalls.Request, response: RemoveWalls.Response) -> RemoveWalls.Response:
        changed: Segments | None = None
        if not request.names:
            self._walls.clear()
            response.message = "Removed all walls"
        else:
            changed = [wall for name in request.names if (wall := self._walls.pop(name, None)) is not None]
            response.message = f"Removed {len(request.names)} wall(s), remaining {len(self._walls)}"
        self._walls_rev += 1
        self._rebuild_lanes(changed)
        self._refresh_planners()
        self._publish_world_geometry()
        response.success = True
        self._logger.debug(response.message)
        return response

    def _set_tactile_paths_callback(self, request: SetTactilePaths.Request, response: SetTactilePaths.Response) -> SetTactilePaths.Response:
        if len(request.starts) != len(request.ends) or len(request.names) not in (0, len(request.starts)):
            response.success = False
            response.message = f"Rejected tactile paths: mismatched lengths names={len(request.names)}, starts={len(request.starts)}, ends={len(request.ends)}"
            self._logger.error(response.message)
            return response
        self._tactile_segments = np.array([[float(s.x), float(s.y), float(e.x), float(e.y)] for s, e in zip(request.starts, request.ends, strict=True)], dtype=np.float64) if request.starts else np.zeros((0, 4), dtype=np.float64)
        planners = {*self._module_pool["global_planner"].values(), *(s for s in self._wall_aware if isinstance(s, GlobalPlanner))}
        for planner in planners:
            planner.set_tactile_paths(self._tactile_segments)
        response.success = True
        response.message = f"Set {len(self._tactile_segments)} tactile path segment(s)"
        self._logger.debug(response.message)
        return response

    def _set_teleport_zones_callback(self, request: SetTeleportZones.Request, response: SetTeleportZones.Response) -> SetTeleportZones.Response:
        names = [z.name for z in request.zones]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        missing = sorted({d for z in request.zones for d in z.destinations if d not in names})
        kinds = sorted({z.kind for z in request.zones if z.kind and z.kind not in STAIRS_KINDS})
        bare = sorted({z.name for z in request.zones if z.kind and len(z.footprint) < 3})
        if duplicates or missing or kinds or bare:
            response.success = False
            response.message = f"Rejected teleport zones: duplicate name(s) {duplicates}, unknown destination(s) {missing}, unknown kind(s) {kinds}, stair(s) without a footprint {bare}"
            self._logger.error(response.message)
            return response
        zones = [
            Zone(
                name=z.name,
                destinations=tuple(z.destinations),
                entry=Pose2D(x=z.entry.x, y=z.entry.y, theta=z.entry.theta),
                wait=Pose2D(x=z.wait.x, y=z.wait.y, theta=z.wait.theta),
                hold=Pose2D(x=z.hold.x, y=z.hold.y, theta=z.hold.theta),
                footprint=tuple((float(p.x), float(p.y)) for p in z.footprint),
                delay=float(z.delay),
                kind=z.kind,
                belt=float(z.belt),
            )
            for z in request.zones
        ]
        walls = self._all_wall_segments()
        unreachable = self._zones.unreachable(zones, walls)
        if unreachable:
            response.success = False
            response.message = f"Rejected teleport zones: stair half hold(s) {unreachable} outside the footprint or closer than {HOLD_CLEARANCE} m to a wall, so no one ever crosses (put the hold inside the half, before the seam wall)"
            self._logger.error(response.message)
            return response
        if not walls and any(z.kind for z in zones):
            self._logger.warning("teleport zones set before any wall: stair half holds are not checked against the walls")
        gates = self._zones.gates
        self._zones.set_zones(zones, [z.open for z in request.zones])
        if self._zones.gates != gates:
            self._refresh_planners()
        self._give_areas()
        response.success = True
        response.message = f"Set {len(zones)} teleport zone(s)"
        self._logger.debug(response.message)
        return response

    def _set_zone_access_callback(self, request: SetZoneAccess.Request, response: SetZoneAccess.Response) -> SetZoneAccess.Response:
        unknown = sorted({n for n in request.name if n not in self._zones.zones})
        if len(request.name) != len(request.open) or unknown:
            response.success = False
            response.message = f"Rejected zone access: {len(request.name)} name(s) for {len(request.open)} state(s), unknown zone(s) {unknown}"
            self._logger.error(response.message)
            return response
        self._zones.open.update(zip(request.name, (bool(o) for o in request.open), strict=True))
        response.success = True
        response.message = f"Set access of {len(request.name)} teleport zone(s)"
        self._logger.debug(response.message)
        return response

    def _teleport_agents_callback(self, request: TeleportAgents.Request, response: TeleportAgents.Response) -> TeleportAgents.Response:
        ids = [int(aid) for aid in request.agent_id]
        unknown = sorted({aid for aid in ids if aid not in self._pool._id_to_idx})
        if len(ids) != len(request.pose) or unknown:
            response.success = False
            response.message = f"Rejected teleport: {len(ids)} id(s) for {len(request.pose)} pose(s), unknown agent id(s) {unknown}"
            self._logger.error(response.message)
            return response
        for aid, pose in zip(ids, request.pose, strict=True):
            self._teleport_agent(aid, pose.x, pose.y, pose.theta, float(self._pool.agent_radius[self._pool.idx(aid)]))
            self._zones.forget(aid)
        response.success = True
        response.message = f"Teleported {len(ids)} agent(s)"
        self._logger.debug(response.message)
        return response

    def _add_obstacles_callback(self, request: AddObstacles.Request, response: AddObstacles.Response) -> AddObstacles.Response:
        added = 0
        changed: Segments = []
        for obs_msg in request.obstacles:
            if obs_msg.name in self._obstacles:
                continue  # noop if already exists
            pose = Pose2D(x=obs_msg.pose.x, y=obs_msg.pose.y, theta=obs_msg.pose.theta)
            wall_segments = box_wall_segments(
                pose,
                obs_msg.bb_x_min,
                obs_msg.bb_x_max,
                obs_msg.bb_y_min,
                obs_msg.bb_y_max,
            )
            self._obstacles[obs_msg.name] = ObstacleData(
                name=obs_msg.name,
                pose=pose,
                bb=(
                    obs_msg.bb_x_min,
                    obs_msg.bb_x_max,
                    obs_msg.bb_y_min,
                    obs_msg.bb_y_max,
                    obs_msg.bb_z_min,
                    obs_msg.bb_z_max,
                ),
                interaction_types=tuple(obs_msg.interaction_types),
                obstacle_type=obs_msg.obstacle_type,
                wall_segments=tuple(wall_segments),
            )
            added += 1
            changed.extend(wall_segments)
        self._rebuild_lanes(changed)
        if added:
            self._refresh_planners()
            self._publish_world_geometry()
        response.success = True
        response.message = f"Added {added} obstacle(s), total {len(self._obstacles)}"
        self._logger.debug(response.message)
        return response

    def _remove_obstacles_callback(self, request: RemoveObstacles.Request, response: RemoveObstacles.Response) -> RemoveObstacles.Response:
        changed: Segments | None = None
        if not request.names:
            self._obstacles.clear()
            response.message = "Removed all obstacles"
        else:
            changed = [segment for name in request.names if (obs := self._obstacles.pop(name, None)) is not None for segment in obs.wall_segments]
            response.message = f"Removed {len(request.names)} obstacle(s), remaining {len(self._obstacles)}"
        self._rebuild_lanes(changed)
        self._refresh_planners()
        self._publish_world_geometry()
        response.success = True
        self._logger.debug(response.message)
        return response

    def _add_world_objects_callback(self, request: AddWorldObjects.Request, response: AddWorldObjects.Response) -> AddWorldObjects.Response:
        added = 0
        for info in request.objects:
            try:
                seat_conflicts = _seat_conflicts(info)
            except ValueError as e:
                self._logger.warning(f"{e}, keeping its seats without conflicts")
                seat_conflicts = []
            seat_approach = [float(a) for a in info.seat_approach]
            if seat_approach and len(seat_approach) != len(info.seats):
                self._logger.warning(f"world object {info.object_id!r}: seat_approach needs {len(info.seats)} values, got {len(seat_approach)}, its sitters arrive from reach")
                seat_approach = []
            satisfies = {k: float(v) for k, v in zip(info.satisfies_keys, info.satisfies_values, strict=True)}
            interaction_radius = float(info.interaction_radius) if info.interaction_radius > 0.0 else None
            formation: FormationSpec | None = None
            if info.formation_type:
                params = {k: float(v) for k, v in zip(info.formation_param_keys, info.formation_param_values, strict=True)}
                formation = FormationSpec(type=info.formation_type, params=params)
            self._world_knowledge.add_object(
                WorldObject(
                    object_id=info.object_id,
                    type=info.type,
                    pose=Pose2D(x=float(info.pose.x), y=float(info.pose.y), theta=float(info.pose.theta)),
                    capacity=int(info.capacity),
                    satisfies=satisfies,
                    interaction_radius=interaction_radius,
                    formation=formation,
                    seats=[Pose2D(x=float(s.x), y=float(s.y), theta=float(s.theta)) for s in info.seats],
                    seat_approach=seat_approach,
                    seat_conflicts=seat_conflicts,
                )
            )
            added += 1
        self._publish_world_geometry()
        response.success = True
        response.message = f"Added {added} world object(s), total {len(self._world_knowledge)}"
        self._logger.debug(response.message)
        return response

    def _remove_world_objects_callback(self, request: RemoveWorldObjects.Request, response: RemoveWorldObjects.Response) -> RemoveWorldObjects.Response:
        if not request.object_ids:
            removed = len(self._world_knowledge)
            self._world_knowledge.clear()
            self._interaction_manager.stop_object()
            response.message = f"Removed all {removed} world object(s)"
        else:
            removed = 0
            for object_id in request.object_ids:
                if self._world_knowledge.remove_object(object_id) is not None:
                    self._interaction_manager.stop_object(object_id)
                    removed += 1
            response.message = f"Removed {removed} world object(s), remaining {len(self._world_knowledge)}"
        self._publish_world_geometry()
        response.success = True
        self._logger.debug(response.message)
        return response

    def _abort_contaminated(self, counts: dict[str, int]) -> None:
        self._logger.error(f"strict_recording: aborting trial {self._trial_id or '<unnamed>'}, publisher counts {counts}")
        if self._timer is not None:
            self._timer.cancel()
        rclpy.try_shutdown()

    def destroy_node(self):
        if self._timer is not None:
            self._timer.cancel()
        if self._profile_phases:
            self._flush_profile()
        self._log_final_rtf()
        if self._sim_logger is not None:
            self._sim_logger.close()
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None
        super().destroy_node()

    def _log_final_rtf(self):
        if self._mode != MODE_MASTER:
            return
        if self._tick_wall_start is None or self._tick_count == 0:
            return
        wall_elapsed = time.perf_counter() - self._tick_wall_start
        sim_elapsed = self._tick_count * self._dt
        compute_elapsed = self._total_tick_compute_s
        wall_rtf = sim_elapsed / wall_elapsed if wall_elapsed > 0 else float("inf")
        compute_rtf = sim_elapsed / compute_elapsed if compute_elapsed > 0 else float("inf")
        self._logger.info(f"final rtf: wall={wall_rtf:.2f}, compute={compute_rtf:.2f} ({self._tick_count} ticks, sim={sim_elapsed:.1f}s, wall={wall_elapsed:.1f}s, compute={compute_elapsed:.1f}s)")


def main(args: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="arena_humansim node")
    parser.add_argument("--profile", action="store_true", help="Enable per-phase tick profiling")
    parser.add_argument("--profile-interval", type=int, default=0, help="Ticks between profile log dumps (0 = flush at shutdown only)")
    parsed, remaining = parser.parse_known_args(args)

    rclpy.init(args=remaining)
    node = AgentManager()
    if parsed.profile:
        node._profile_phases = True
    if parsed.profile_interval:
        node._profile_interval = parsed.profile_interval
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
