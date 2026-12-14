import bisect
import functools
import itertools
import math
from collections import deque
from collections.abc import Callable, Sequence

import attrs
import numpy as np

from arena_humansim.utils.lanes import build_track, truncated_normal
from arena_humansim.utils.loggable import Loggable
from arena_humansim.utils.mesh import SegIndex
from arena_humansim.utils.rng import RNG, derive_seed
from arena_humansim.utils.types import (
    AgentLifetime,
    Lane,
    Pose2D,
    RateKeyframe,
    Shape,
    ShapeType,
    SinkConfig,
    SourceConfig,
    SourceType,
    SpawnRequest,
    Track,
    WaypointMode,
)

#: Clearance an arrival keeps from every other body and from every wall on top of its own radius [m]
SPAWN_GAP = 0.05
#: Places an arrival at the head of its source's backlog tries per tick: the one drawn at its arrival, then fresh draws
SPAWN_TRIES = 8
#: A head of a backlog that waited this long is logged once, a source whose area never clears is never silent [s]
LONG_WAIT_S = 60.0


class SpawnSpace:
    """The bodies and walls a spawn must keep clear of: its radius plus `gap` from every body (radius to radius) and
    from every wall. Bodies placed this tick are taken into account for the next ones."""

    def __init__(self, centres: np.ndarray, radii: np.ndarray, walls: SegIndex | None, gap: float = SPAWN_GAP) -> None:
        self._centres = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
        self._radii = np.asarray(radii, dtype=np.float64).reshape(-1)
        self._walls = walls
        self._gap = gap

    def first_free(self, xy: np.ndarray, radius: float) -> int:
        """Index of the first free place among `xy` (k, 2) for a body of `radius`, -1 when none is."""
        free = np.ones(len(xy), dtype=bool)
        if len(self._radii):
            d = np.hypot(xy[:, None, 0] - self._centres[None, :, 0], xy[:, None, 1] - self._centres[None, :, 1])
            free &= (d >= radius + self._radii[None, :] + self._gap).all(axis=1)
        if self._walls is not None and free.any():
            reach = radius + self._gap
            free &= self._walls.point_clearance(xy, reach) >= reach
        hits = np.flatnonzero(free)
        return int(hits[0]) if len(hits) else -1

    def take(self, x: float, y: float, radius: float) -> None:
        self._centres = np.vstack([self._centres, [[x, y]]])
        self._radii = np.append(self._radii, radius)


@attrs.define
class _Arrival:
    """An arrival waiting in its source's backlog. `lane_q` is the lane offset it keeps at any place it is moved to."""

    req: SpawnRequest
    tick: int
    lane_q: float | None = None
    place: np.random.Generator | None = None


@attrs.define
class BacklogStats:
    """Per source: arrivals, releases and their waits since the last reset. Waits are in ticks, released counts every
    release, delayed the ones that waited at least one tick."""

    arrived: int = 0
    released: int = 0
    delayed: int = 0
    dropped: int = 0
    wait_ticks_sum: int = 0
    wait_ticks_max: int = 0


class SpawnScheduler(Loggable):
    """Draws each source's arrivals (Poisson or up to max_concurrent) and keeps them in a per-source FIFO backlog
    until there is room to spawn them. An arrival counts as alive from its arrival: it is in the scene, waiting outside
    the source area. The arrival process does not depend on the room, so the demand is the configured one."""

    def __init__(self, rng: RNG | np.random.Generator, allocate_id: Callable[[], int] | None = None):
        self._sources: dict[str, SourceConfig] = {}
        self._sinks: dict[str, SinkConfig] = {}
        self._alive_count: dict[str, int] = {}
        self._total_count: dict[str, int] = {}
        self._agent_source: dict[int, str] = {}
        self._rng = rng
        self._base_seed = int(rng.integers(0, 2**62)) if isinstance(rng, np.random.Generator) else -1
        self._streams: dict[str, np.random.Generator] = {}
        self._local_next_id = 1
        self._allocate_id = allocate_id if allocate_id is not None else self._allocate_local_id
        self._backlog: dict[str, deque[_Arrival]] = {}
        self._stats: dict[str, BacklogStats] = {}
        self._long_wait_logged: set[str] = set()
        #: set when an arrival, release or drop changed the backlog, cleared by `backlog_state`
        self.backlog_changed = False

    def _allocate_local_id(self) -> int:
        aid = self._local_next_id
        self._local_next_id += 1
        return aid

    def _stream(self, name: str) -> np.random.Generator:
        if isinstance(self._rng, RNG):
            return self._rng.get_substream(f"spawn_scheduler/{name}")
        gen = self._streams.get(name)
        if gen is None:
            gen = np.random.default_rng(self._seed(name))
            self._streams[name] = gen
        return gen

    def _seed(self, name: str) -> int:
        base = self._rng.seed if isinstance(self._rng, RNG) else self._base_seed
        return derive_seed(base, f"spawn_scheduler/{name}")

    def _event_stream(self, name: str) -> np.random.Generator:
        return np.random.default_rng(self._seed(name))

    def tick(self, tick_count: int, dt: float, space: SpawnSpace | None = None) -> list[SpawnRequest]:
        """This tick's arrivals and the releases from the backlogs: without a space, every arrival is released at once."""
        self.arrive(tick_count, dt)
        return self.release(tick_count, dt, space)

    def arrive(self, tick_count: int, dt: float) -> list[SpawnRequest]:
        """Draw this tick's arrivals and append them to their sources' backlogs."""
        sim_time_s = tick_count * dt
        requests = []
        for src in self._sources.values():
            if src.lane_config is not None and src.lane is None:
                continue
            alive = self._alive_count.get(src.name, 0)
            total = self._total_count.get(src.name, 0)
            if src.type is SourceType.MAX:
                n = src.max_concurrent - alive
            else:
                rate = self._interpolate_rate(src.rate_profile, sim_time_s)
                if rate <= 0.0:
                    continue
                n = int(self._stream(f"{src.name}/poisson").poisson(rate * dt))
                if src.max_concurrent > 0:
                    n = min(n, src.max_concurrent - alive)
            if src.max_total > 0:
                n = min(n, src.max_total - total)
            queue = self._backlog.setdefault(src.name, deque())
            stats = self._stats.setdefault(src.name, BacklogStats())
            for _ in range(max(0, n)):
                arrival = self._sample_arrival(src, tick_count, total)
                arrival.req.agent_id = self._allocate_id()
                queue.append(arrival)
                requests.append(arrival.req)
                stats.arrived += 1
                alive += 1
                total += 1
            self._alive_count[src.name] = alive
            self._total_count[src.name] = total

        if requests:
            self.backlog_changed = True
            self._logger.debug(f"Tick {tick_count}: {len(requests)} arrival(s)")
        return requests

    def release(self, tick_count: int, dt: float, space: SpawnSpace | None = None) -> list[SpawnRequest]:
        """Release each backlog in arrival order while its head finds a free place in `space` (all of it without one).
        A head that finds none holds its source's later arrivals back. A suspended lane source holds its backlog."""
        out: list[SpawnRequest] = []
        for name, queue in self._backlog.items():
            src = self._sources.get(name)
            if src is None or (src.lane_config is not None and src.lane is None):
                continue
            stats = self._stats[name]
            while queue:
                arrival = queue[0]
                if space is not None and not self._place(src, arrival, space):
                    break
                queue.popleft()
                wait = tick_count - arrival.tick
                arrival.req.lifetime.spawn_tick = tick_count
                stats.released += 1
                stats.delayed += wait > 0
                stats.wait_ticks_sum += wait
                stats.wait_ticks_max = max(stats.wait_ticks_max, wait)
                self.backlog_changed = True
                out.append(arrival.req)
            if queue and (tick_count - queue[0].tick) * dt >= LONG_WAIT_S and name not in self._long_wait_logged:
                self._long_wait_logged.add(name)
                self._logger.warning(f"source {name!r}: {len(queue)} arrival(s) waiting, the first for {(tick_count - queue[0].tick) * dt:.0f} s without room to spawn")
            elif not queue:
                self._long_wait_logged.discard(name)
        if out:
            self._logger.debug(f"Tick {tick_count}: {len(out)} spawn request(s)")
        return out

    def _place(self, src: SourceConfig, arrival: _Arrival, space: SpawnSpace) -> bool:
        """Move the arrival to the first free place among the one drawn at its arrival and fresh draws from its own
        stream, and take that place in `space`. False when none is free."""
        req = arrival.req
        radius = req.agent_radius
        if space.first_free(np.array([[req.pose.x, req.pose.y]]), radius) == 0:
            space.take(req.pose.x, req.pose.y, radius)
            return True
        tries = self._alternatives(src, arrival)
        if not tries:
            return False
        k = space.first_free(np.array([[pose.x, pose.y] for pose, _ in tries]), radius)
        if k < 0:
            return False
        pose, track = tries[k]
        if track is not None:
            req.waypoints, req.waypoint_radii = track.points, track.radii
        req.pose = pose
        space.take(pose.x, pose.y, radius)
        return True

    def _alternatives(self, src: SourceConfig, arrival: _Arrival) -> list[tuple[Pose2D, Track | None]]:
        """SPAWN_TRIES - 1 fresh places in the source area: in a lane, the arrival keeps its lane offset and moves along
        the spawn length. None for an area without extent."""
        if arrival.place is None:
            arrival.place = self._event_stream(f"{src.name}/event/{arrival.req.lifetime.source_seq}/place")
        rng = arrival.place
        out: list[tuple[Pose2D, Track | None]] = []
        if src.lane is not None and arrival.lane_q is not None:
            if src.lane.settings.spawn_length <= 0.0:
                return out
            for _ in range(SPAWN_TRIES - 1):
                track = build_track(src.lane, arrival.lane_q, float(rng.uniform(0.0, src.lane.settings.spawn_length)))
                out.append((_track_pose(track), track))
            return out
        if not _has_extent(src.shape):
            return out
        goal = arrival.req.waypoints[0] if arrival.req.waypoints else None
        for _ in range(SPAWN_TRIES - 1):
            pose = self._sample_pose_in_shape(src.pose, src.shape, rng)
            if goal is not None:
                pose.theta = math.atan2(goal.y - pose.y, goal.x - pose.x)
            out.append((pose, None))
        return out

    def drop_backlog(self, name: str | None = None) -> list[int]:
        """Drop the waiting arrivals of one source (all when None); they leave the alive count. Their agent ids."""
        names = list(self._backlog) if name is None else [name]
        dropped: list[int] = []
        for key in names:
            queue = self._backlog.get(key)
            if not queue:
                continue
            dropped.extend(arrival.req.agent_id for arrival in queue)
            if key in self._alive_count:
                self._alive_count[key] = max(0, self._alive_count[key] - len(queue))
            self._stats[key].dropped += len(queue)
            queue.clear()
            self._long_wait_logged.discard(key)
            self.backlog_changed = True
        return dropped

    @property
    def waiting(self) -> int:
        return sum(len(queue) for queue in self._backlog.values())

    def backlog_state(self, tick_count: int, dt: float) -> dict[str, dict[str, float | int]]:
        """Per source: arrivals waiting outside now and the wait of the first of them, and the counters since the reset
        (waits in seconds). Clears `backlog_changed`."""
        self.backlog_changed = False
        state: dict[str, dict[str, float | int]] = {}
        for name, stats in self._stats.items():
            queue = self._backlog.get(name) or ()
            state[name] = {
                "waiting": len(queue),
                "head_wait_s": round((tick_count - queue[0].tick) * dt, 3) if queue else 0.0,
                "arrived": stats.arrived,
                "released": stats.released,
                "delayed": stats.delayed,
                "dropped": stats.dropped,
                "wait_s_sum": round(stats.wait_ticks_sum * dt, 3),
                "wait_s_max": round(stats.wait_ticks_max * dt, 3),
            }
        return state

    def register_agent(self, agent_id: int, source_name: str) -> None:
        self._agent_source[agent_id] = source_name

    def notify_despawn(self, agent_id: int) -> None:
        source_name = self._agent_source.pop(agent_id, None)
        if source_name is not None and source_name in self._alive_count:
            self._alive_count[source_name] = max(0, self._alive_count[source_name] - 1)

    @staticmethod
    def validate(config: SourceConfig) -> None:
        if config.type is SourceType.MAX:
            if config.max_concurrent <= 0:
                raise ValueError(f"source {config.name!r}: type max needs max_concurrent > 0")
            if config.rate_profile:
                raise ValueError(f"source {config.name!r}: type max takes no rate_profile")
        if config.lane_config is not None:
            if len(config.agent.sink_affinity) != 1:
                raise ValueError(f"source {config.name!r}: a lane flow needs exactly one sink affinity")
            if config.lane is None:
                raise ValueError(f"source {config.name!r}: the lane is not resolved")

    def add_source(self, config: SourceConfig) -> str:
        self.validate(config)
        self._sources[config.name] = config
        self._alive_count.setdefault(config.name, 0)
        self._total_count.setdefault(config.name, 0)
        self._logger.info(f"Source added: {config.name}")
        return config.name

    def remove_source(self, name: str) -> list[int]:
        """Remove a source and drop its backlog: the agent ids of the dropped arrivals."""
        self._sources.pop(name, None)
        self._logger.info(f"Source removed: {name}")
        return self.drop_backlog(name)

    def clear_sources(self) -> list[int]:
        """Remove every source and drop the backlogs: the agent ids of the dropped arrivals."""
        self._sources.clear()
        return self.drop_backlog()

    def set_sinks(self, sinks: dict[str, SinkConfig]) -> None:
        self._sinks = sinks

    def reset_counts(self) -> None:
        self._alive_count.clear()
        self._total_count.clear()
        self._agent_source.clear()
        self._streams.clear()
        self._local_next_id = 1
        self._backlog.clear()
        self._stats.clear()
        self._long_wait_logged.clear()
        self.backlog_changed = True

    @staticmethod
    def _interpolate_rate(profile: Sequence[RateKeyframe], t: float) -> float:
        if not profile:
            return 0.0
        if len(profile) == 1:
            return profile[0].rate
        if t <= profile[0].t:
            return profile[0].rate
        if t >= profile[-1].t:
            return profile[-1].rate

        for i in range(len(profile) - 1):
            if profile[i].t <= t <= profile[i + 1].t:
                dt = profile[i + 1].t - profile[i].t
                if dt <= 0:
                    return profile[i + 1].rate
                alpha = (t - profile[i].t) / dt
                return profile[i].rate + alpha * (profile[i + 1].rate - profile[i].rate)

        return profile[-1].rate

    def _sample_arrival(self, src: SourceConfig, tick_count: int, seq: int) -> _Arrival:
        if src.lane is not None:
            req, q = self._sample_lane_spawn_request(src, src.lane, tick_count, seq)
            return _Arrival(req=req, tick=tick_count, lane_q=q)
        return _Arrival(req=self._sample_spawn_request(src, tick_count, seq), tick=tick_count)

    def _sample_lane_spawn_request(self, src: SourceConfig, lane: Lane, tick_count: int, seq: int) -> tuple[SpawnRequest, float]:
        tmpl = src.agent
        rng = self._event_stream(f"{src.name}/event/{seq}")
        desired_velocity = rng.uniform(tmpl.desired_velocity_min, tmpl.desired_velocity_max)
        q = truncated_normal(lane.settings.sigma_q, rng)
        s0 = float(rng.uniform(0.0, lane.settings.spawn_length))
        track = build_track(lane, q, s0)
        pose = _track_pose(track)
        lifetime = AgentLifetime(
            source_name=src.name,
            source_seq=seq,
            spawn_tick=tick_count,
            arrival_tick=tick_count,
            target_sink_name=tmpl.sink_affinity[0].sink_name,
        )
        robot_awareness = tmpl.robot_awareness if tmpl.robot_awareness is not None else tmpl.robot_aware
        req = SpawnRequest(
            pose=pose,
            desired_velocity=desired_velocity,
            agent_radius=tmpl.agent_radius,
            agent_type=tmpl.agent_type,
            waypoints=track.points,
            lifetime=lifetime,
            robot_awareness=robot_awareness,
            waypoint_radii=track.radii,
            waypoint_mode=WaypointMode.ONCE,
        )
        return req, q

    def _sample_spawn_request(self, src: SourceConfig, tick_count: int, seq: int) -> SpawnRequest:
        if src.lane is not None:
            return self._sample_lane_spawn_request(src, src.lane, tick_count, seq)[0]
        tmpl = src.agent
        rng = self._event_stream(f"{src.name}/event/{seq}")

        pose = self._sample_pose_in_shape(src.pose, src.shape, rng)

        desired_velocity = rng.uniform(tmpl.desired_velocity_min, tmpl.desired_velocity_max)

        target_sink_name = ""
        waypoints: list[Pose2D] = []
        if tmpl.sink_affinity:
            weights = np.array([sa.weight for sa in tmpl.sink_affinity])
            weights = weights / weights.sum()
            chosen = int(rng.choice(len(tmpl.sink_affinity), p=weights))
            target_sink_name = tmpl.sink_affinity[chosen].sink_name

            if target_sink_name and target_sink_name in self._sinks:
                sink_pose = self._sinks[target_sink_name].pose
                waypoints = [Pose2D(x=sink_pose.x, y=sink_pose.y, theta=sink_pose.theta)]
                pose.theta = math.atan2(sink_pose.y - pose.y, sink_pose.x - pose.x)

        lifetime = AgentLifetime(
            source_name=src.name,
            source_seq=seq,
            spawn_tick=tick_count,
            arrival_tick=tick_count,
            target_sink_name=target_sink_name,
        )

        robot_awareness = tmpl.robot_awareness if tmpl.robot_awareness is not None else tmpl.robot_aware
        return SpawnRequest(
            pose=pose,
            desired_velocity=desired_velocity,
            agent_radius=tmpl.agent_radius,
            agent_type=tmpl.agent_type,
            waypoints=waypoints,
            lifetime=lifetime,
            robot_awareness=robot_awareness,
        )

    def _sample_pose_in_shape(self, center: Pose2D, shape: Shape, rng: np.random.Generator | None = None) -> Pose2D:
        if rng is None:
            rng = self._stream("pose")
        if shape.type == ShapeType.CIRCLE and shape.radius > 0:
            r = shape.radius * math.sqrt(float(rng.random()))
            angle = float(rng.uniform(0, 2 * math.pi))
            return Pose2D(
                x=center.x + r * math.cos(angle),
                y=center.y + r * math.sin(angle),
                theta=0.0,
            )
        if shape.vertices:
            return self._sample_pose_in_polygon(shape.vertices, center, rng)
        return Pose2D(x=center.x, y=center.y, theta=0.0)

    def _sample_pose_in_polygon(self, vertices: Sequence[Pose2D], center: Pose2D, rng: np.random.Generator | None = None) -> Pose2D:
        if rng is None:
            rng = self._stream("pose")
        n = len(vertices)
        if n < 3:
            if vertices:
                return Pose2D(x=center.x + vertices[0].x, y=center.y + vertices[0].y)
            return Pose2D(x=center.x, y=center.y)

        v0 = vertices[0]
        triangles, cumulative, total_area = _area_table(tuple((v.x, v.y) for v in vertices))
        if total_area <= 0:
            return Pose2D(x=center.x + v0.x, y=center.y + v0.y)

        r = float(rng.random()) * total_area
        tri = triangles[min(bisect.bisect_left(cumulative, r), len(triangles) - 1)]

        u = float(rng.random())
        v = float(rng.random())
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        w = 1.0 - u - v

        a, b, c = tri
        x = center.x + w * a.x + u * b.x + v * c.x
        y = center.y + w * a.y + u * b.y + v * c.y
        return Pose2D(x=x, y=y, theta=0.0)


def _track_pose(track: Track) -> Pose2D:
    first, second = track.points[0], track.points[1]
    return Pose2D(x=first.x, y=first.y, theta=math.atan2(second.y - first.y, second.x - first.x))


def _has_extent(shape: Shape) -> bool:
    if shape.type == ShapeType.CIRCLE:
        return shape.radius > 0
    return len(shape.vertices) >= 3


@functools.lru_cache(maxsize=256)
def _area_table(coords: tuple[tuple[float, float], ...]) -> tuple[tuple[tuple[Pose2D, Pose2D, Pose2D], ...], tuple[float, ...], float]:
    """The polygon's triangles, their running area sums and the total area."""
    triangles = tuple(_triangulate([Pose2D(x=x, y=y) for x, y in coords]))
    areas = [abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2.0 for a, b, c in triangles]
    return triangles, tuple(itertools.accumulate(areas)), sum(areas)


def _cross(o: Pose2D, a: Pose2D, b: Pose2D) -> float:
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)


def _reverses(a: Pose2D, b: Pose2D, c: Pose2D) -> bool:
    return (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y) < 0.0


def _triangulate(vertices: Sequence[Pose2D]) -> list[tuple[Pose2D, Pose2D, Pose2D]]:
    """Triangles that cover a simple polygon exactly: the fan from the first vertex for a convex polygon (as before), ear
    clipping for a concave one, whose fan would reach outside it and count some of its area twice. Turns within float32
    noise of straight count as convex, unless one doubles back (a zero-width slit). A polygon ear clipping cannot reduce
    keeps the fan; a self-intersecting polygon is not covered exactly either way."""
    n = len(vertices)
    fan = [(vertices[0], vertices[i], vertices[i + 1]) for i in range(1, n - 1)]
    turns = [_cross(vertices[i - 1], vertices[i], vertices[(i + 1) % n]) for i in range(n)]
    extent = max(max(v.x for v in vertices) - min(v.x for v in vertices), max(v.y for v in vertices) - min(v.y for v in vertices))
    scale = max(max(abs(v.x), abs(v.y)) for v in vertices)
    tol = 1e-6 * extent * scale
    spike = any(abs(t) <= tol and _reverses(vertices[i - 1], vertices[i], vertices[(i + 1) % n]) for i, t in enumerate(turns))
    if not spike and (all(t >= -tol for t in turns) or all(t <= tol for t in turns)):
        return fan
    signed = sum(vertices[i].x * vertices[(i + 1) % n].y - vertices[(i + 1) % n].x * vertices[i].y for i in range(n))
    idx = list(range(n)) if signed > 0.0 else list(range(n - 1, -1, -1))
    eps = 1e-12
    triangles: list[tuple[Pose2D, Pose2D, Pose2D]] = []
    while len(idx) > 3:
        for k in range(len(idx)):
            a, b, c = vertices[idx[k - 1]], vertices[idx[k]], vertices[idx[(k + 1) % len(idx)]]
            turn = _cross(a, b, c)
            if abs(turn) <= eps:
                idx.pop(k)  # a collinear vertex adds no area
                break
            if turn < 0.0:
                continue  # reflex
            corners = {(a.x, a.y), (b.x, b.y), (c.x, c.y)}
            # a vertex at the same point as a corner (a self-touching ring) does not block the ear
            others = (vertices[j] for j in idx if j not in (idx[k - 1], idx[k], idx[(k + 1) % len(idx)]) and (vertices[j].x, vertices[j].y) not in corners)
            if any(_cross(a, b, q) >= -eps and _cross(b, c, q) >= -eps and _cross(c, a, q) >= -eps for q in others):
                continue
            triangles.append((a, b, c))
            idx.pop(k)
            break
        else:
            return fan
    a, b, c = (vertices[j] for j in idx)
    if abs(_cross(a, b, c)) > eps:
        triangles.append((a, b, c))
    return triangles or fan
