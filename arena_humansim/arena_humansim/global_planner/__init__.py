from __future__ import annotations

import heapq
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import attrs
import numpy as np

from arena_humansim.core.agents import BaseAgent
from arena_humansim.core.pool import KIND_ROBOT, AgentPool, PoolAware
from arena_humansim.params import LANE_SIDES, LANE_WEIGHT  # noqa: F401 - the node parameters' defaults, re-exported
from arena_humansim.utils import ModuleRegistry
from arena_humansim.utils.loggable import Loggable
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D, Segment, Segments, WallAware
from arena_humansim.utils.wall_grid import WallGrid, cast_rays

from ._grid import min_distances_to_paths, next_waypoint

if TYPE_CHECKING:
    from arena_humansim.core.viz import MarkerPublisher

_registry: ModuleRegistry[GlobalPlanner] = ModuleRegistry()

PlanRequest = tuple[int, Pose2D, Pose2D]

DIRECT_RANGE = 3.0
#: An agent whose own progress along its route (`route_progress`) stays under this for `stall_time` seconds has stalled
#: [m]. Progress is the arc length it advanced along the route it followed: being pushed sideways, jostled back and
#: forth or slipped past by others is none, and reaching the next waypoint or a new route is no reset either.
STALL_M = 0.3
#: A stalled agent plans anew with the passage it is stuck in priced up, for it alone: the stretch of its route this far
#: ahead of it [m] (its own body length and about one body of a walker it faces), priced at the slowdown it met there
#: (its desired speed over `STALL_M` per `stall_time`, at least `STUCK_FACTOR_MIN`). It remembers every passage it stalled
#: in until it advances `STALL_M` along its route again (`_stuck`), so a later stall cannot send it back into one it left;
#: a long-cane user until it has got past it (`_forget_passed`).
STUCK_AHEAD, STUCK_FACTOR_MIN = 1.5, 2.0
#: Legs of a route around its last passed waypoint that an agent's position is projected onto (`route_progress`)
PROGRESS_LEGS = 5
#: A walker that comes within this of its next waypoint has reached it and heads for the one after [m]. The social-force
#: wall push keeps a body's middle about 0.07 m (one wall) to 0.14 m (two walls meeting) further from the walls than its
#: radius (strength 3.0, range 0.1 against a pull of 1.5 m/s2), so a waypoint laid closer than that, as at a corner, can
#: not be reached; only passing it along the next leg counted before, and such a walker stood until its stall re-plan.
#: About twice the two-wall gap, so the crowd's own sway does not hold a walker short of it. No source, our choice.
ARRIVE_M = 0.3
#: A robot that moves less than `ROBOT_STILL_M` [m] in `ROBOT_STILL_S` [s] stands still (parked, docked, waiting, jammed):
#: a walker it blocks may plan round it. A moving robot is never on a walker's map; local forces handle it.
ROBOT_STILL_S, ROBOT_STILL_M = 3.0, 0.15
#: A walker blocked by a robot that stands still: its body within `BLOCK_NEAR` [m] of the robot's body, and it advanced
#: less than `STALL_M` along its route in the last `BLOCK_WAIT_S` [s] (it waited that long before it goes round)
BLOCK_NEAR, BLOCK_WAIT_S = 0.6, 2.0

Robots = dict[int, tuple[float, float, float]]


def simplify_path(
    waypoints: Sequence[Pose2D],
    min_area: float = 0.01,
) -> list[Pose2D]:
    n = len(waypoints)
    if n <= 2:
        return list(waypoints)

    xs = [w.x for w in waypoints]
    ys = [w.y for w in waypoints]
    prev_idx = list(range(-1, n - 1))
    next_idx = list(range(1, n + 1))

    _inf = math.inf
    _heappush = heapq.heappush
    _heappop = heapq.heappop

    def _area(i: int) -> float:
        p, nx = prev_idx[i], next_idx[i]
        return 0.5 * abs((xs[i] - xs[p]) * (ys[nx] - ys[p]) - (xs[nx] - xs[p]) * (ys[i] - ys[p]))

    areas = [_inf] + [_area(i) for i in range(1, n - 1)] + [_inf]
    heap = [(areas[i], i) for i in range(1, n - 1)]
    heapq.heapify(heap)
    removed = bytearray(n)

    while heap:
        area, i = _heappop(heap)
        if removed[i] or areas[i] != area:
            continue
        if area >= min_area:
            break

        removed[i] = 1
        p, nx = prev_idx[i], next_idx[i]
        next_idx[p] = nx
        prev_idx[nx] = p

        if p > 0:
            a = max(_area(p), area)
            areas[p] = a
            _heappush(heap, (a, p))
        if nx < n - 1:
            a = max(_area(nx), area)
            areas[nx] = a
            _heappush(heap, (a, nx))

    return [waypoints[i] for i in range(n) if not removed[i]]


def _project(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row the leg of legs a -> b (`(k, L, 2)`, NaN pads) nearest to p[k], the share along it and its length."""
    d = b - a
    ln = np.hypot(d[..., 0], d[..., 1])
    r = p[:, None, :] - a
    span = np.where(ln > 0.0, ln * ln, 1.0)
    t = np.clip(np.where(ln > 0.0, (r[..., 0] * d[..., 0] + r[..., 1] * d[..., 1]) / span, 0.0), 0.0, 1.0)
    dist = np.hypot(r[..., 0] - t * d[..., 0], r[..., 1] - t * d[..., 1])
    j = np.argmin(np.where(np.isnan(dist), np.inf, dist), axis=1)
    rows = np.arange(len(p))
    return j, t[rows, j], ln


def _legs(routes: Sequence[np.ndarray], idxs: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """The `PROGRESS_LEGS` legs of each route from the waypoint before its last passed one (`idxs`) on, NaN-padded."""
    a = np.full((len(routes), PROGRESS_LEGS, 2), np.nan)
    b = np.full_like(a, np.nan)
    for k, (points, idx) in enumerate(zip(routes, idxs, strict=True)):
        window = points[max(idx - 1, 0) : max(idx - 1, 0) + PROGRESS_LEGS + 1]
        m = len(window) - 1
        if m > 0:
            a[k, :m], b[k, :m] = window[:-1], window[1:]
    return a, b


def route_progress(routes: Sequence[np.ndarray], idxs: Sequence[int], before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """How far each agent advanced along its route [m] from `before` to `after` (`(k, 2)`): the arc length between the
    points of the route nearest to the two positions, both taken on the same `PROGRESS_LEGS` legs around its last passed
    waypoint (`idxs`), so a route folding back on itself further on does not catch them. Negative where it was pushed
    back, zero where it only moved sideways."""
    if not len(routes):
        return np.zeros(0)
    a, b = _legs(routes, idxs)
    rows = np.arange(len(routes))
    arcs = []
    for p in (before, after):
        j, t, ln = _project(a, b, np.asarray(p, dtype=np.float64))
        start = np.nancumsum(ln, axis=1) - np.nan_to_num(ln)
        arcs.append(start[rows, j] + t * ln[rows, j])
    return np.nan_to_num(arcs[1] - arcs[0])


def route_ahead(points: np.ndarray, idx: int, pos: np.ndarray, ahead: float) -> np.ndarray:
    """The stretch of a route from the point nearest to `pos` (as `route_progress` finds it) to `ahead` further along."""
    a, b = _legs([points], [idx])
    j, t, ln = _project(a, b, np.asarray(pos, dtype=np.float64)[None])
    lo = max(idx - 1, 0) + int(j[0])
    here = points[lo] + float(t[0]) * (points[lo + 1] - points[lo]) if lo + 1 < len(points) else points[-1]
    out, left = [here], ahead
    for q in points[lo + 1 :]:
        step = float(np.hypot(*(q - out[-1])))
        if step >= left:
            out.append(out[-1] + (q - out[-1]) * (left / step) if step > 0.0 else q)
            break
        out.append(q)
        left -= step
    return np.array(out, dtype=np.float64).reshape(-1, 2)


@attrs.frozen
class PassageCommand:
    """What a planner asks of a walker's locomotion until its next `compute`: steer along the route (`lane`), stop at
    `hold` (a point and the route's unit direction there: x, y, ux, uy) and, with `back`, roll back behind it first."""

    lane: bool = False
    hold: tuple[float, float, float, float] | None = None
    back: bool = False


#: A walker with no route to its target that can get no nearer to it than this from where it stands is said to stand [m],
#: and it is warned about once it still stands within that of the same spot with no route to the same target this long
#: later [s] (one that has no route for a moment walks on before then)
UNROUTABLE_STAND, UNROUTABLE_STAND_S = 0.5, 2.0


class GlobalPlanner(PoolAware, WallAware, Loggable, ABC):
    def __init__(self, replan_distance: float = 1.0) -> None:
        self._replan_distance = replan_distance
        #: the pool the agent manager attached: whom the local planner held still for a robot (`_halted_for_robot`)
        self._agent_pool: AgentPool | None = None
        self._path_cache: dict[int, tuple[tuple[float, float], list[Pose2D], np.ndarray, int]] = {}
        self._cached_results: dict[int, Pose2D] = {}
        self._wall_segments: list[Segment] = []
        self._wall_grid: tuple[list[Segment], WallGrid] | None = None
        self._tactile_segments: np.ndarray = np.zeros((0, 4), dtype=np.float64)
        self._radii: dict[int, float] = {}
        self._dt = 0.05
        self._tick = 0
        self._stall_time = 0.0
        #: per walker its progress along its route (`_stalled`): where it was at the last `compute`, its odometer, and the
        #: odometer and tick it last advanced `STALL_M` from
        self._progress: dict[int, tuple[float, float, float, float, int]] = {}
        #: per walker that stalled and has not advanced `STALL_M` along its route since (a long-cane user: not got past where it
        #: stalled, `_forget_passed`): every stretch of route ahead it
        #: stalled in, each with the factor its plans price that passage up by (`_plan` of a planner that can price it),
        #: and its desired speed [m/s]
        self._stuck: dict[int, tuple[list[tuple[np.ndarray, float]], float]] = {}
        #: per walker how many plans its stalls asked for, for the record
        self.stall_replans: dict[int, int] = {}
        #: the robots of the next `compute` (id: x, y, radius), where each stands since (x, y, tick), and per walker the
        #: robots standing still that blocked it (id: x, y, radius where it stands); a walker's progress over `BLOCK_WAIT_S`
        self._robots: Robots = {}
        self._robot_since: dict[int, tuple[float, float, int]] = {}
        self._blockers: dict[int, Robots] = {}
        #: per walker where it was, its route odometer then (`_progress`, nan without one) and the tick, since it last moved on
        self._waited: dict[int, tuple[float, float, float, int]] = {}
        #: the legs with no route of the last `compute` (walker, its target rounded to mm, where it stood), and per walker
        #: the target it was last warned about (one warning per walker and target)
        self._unroutable: list[tuple[int, tuple[float, float], tuple[float, float]]] = []
        self._unroutable_told: dict[int, tuple[float, float]] = {}
        #: per walker, its last leg with no route where it would stand: target, tick and where it stood
        self._unroutable_first: dict[int, tuple[tuple[float, float], int, float, float]] = {}
        #: the warnings given (walker, target rounded to mm), for the record
        self.stood: list[tuple[int, tuple[float, float]]] = []
        self._warmup()

    def _warmup(self) -> None:
        cast_rays(WallGrid([((0.0, 1.0), (1.0, 1.0))]), np.zeros((1, 2)), np.ones((1, 2)), 1.0)

    @abstractmethod
    def _has_map(self) -> bool: ...

    @abstractmethod
    def _plan(self, requests: list[PlanRequest]) -> dict[int, list[Pose2D] | None]: ...

    def compute(
        self,
        agents: Iterable[BaseAgent],
        high_level_commands: dict[int, HighLevelCommand],
    ) -> dict[int, Pose2D]:
        agents = list(agents)
        agent_positions: dict[int, Pose2D] = {agent.state.agent_id: agent.state.pose for agent in agents}
        self._unroutable = []
        self._radii = {agent.state.agent_id: float(getattr(getattr(agent, "params", None), "agent_radius", 0.0) or 0.0) for agent in agents}
        goals: dict[int, Pose2D] = {}
        requests: dict[int, tuple[Pose2D, Pose2D]] = {}
        navigate = {agent_id: cmd.target_pose for agent_id, cmd in high_level_commands.items() if isinstance(cmd, HighLevelCommand) and cmd.type == CommandType.NAVIGATE}
        has_map = self._has_map()

        deviations: dict[int, float] = {}
        if has_map:
            tracked = [(agent_id, agent_positions[agent_id], entry[2]) for agent_id, target in navigate.items() if agent_id in agent_positions and (entry := self._path_cache.get(agent_id)) is not None and math.hypot(entry[0][0] - target.x, entry[0][1] - target.y) <= self._replan_distance and entry[1]]
            if tracked:
                positions = np.array([(pos.x, pos.y) for _, pos, _ in tracked], dtype=np.float64)
                distances = min_distances_to_paths(positions, [points for _, _, points in tracked])
                deviations = dict(zip([agent_id for agent_id, _, _ in tracked], distances.tolist(), strict=True))
        unchanged = {aid for aid, d in deviations.items() if d <= self._replan_distance and self._path_cache[aid][0] == (round(navigate[aid].x, 3), round(navigate[aid].y, 3))}
        self._note_blockers(agents, agent_positions)
        stalled = self._stalled(agent_positions, navigate, high_level_commands)
        blind = self._blind(unchanged - stalled, agent_positions) | stalled
        congested = self._congested(unchanged - blind)
        unchanged -= blind | congested
        straight = [
            aid
            for aid, target in navigate.items()
            if has_map and aid not in unchanged and aid not in congested and aid not in stalled and (pos := agent_positions.get(aid)) is not None and (math.hypot(target.x - pos.x, target.y - pos.y) <= DIRECT_RANGE or (aid in deviations and self._path_cache[aid][3] >= len(self._path_cache[aid][1]) - 2))
        ]
        if straight:
            straight = [aid for aid in straight if self._takes_straight_legs(aid)]
        direct = set(straight)
        moved = [aid for aid, d in deviations.items() if d <= self._replan_distance and aid not in unchanged and aid not in direct and aid not in blind and aid not in congested]
        legs = straight + moved
        ends = dict(zip(legs, self.snap_terminals([navigate[aid] for aid in legs]), strict=True))
        starts = [agent_positions[aid] for aid in straight] + [waypoints[-2] if len(waypoints := self._path_cache[aid][1]) > 1 else agent_positions[aid] for aid in moved]
        lines = np.array([((a.x, a.y), (ends[aid].x, ends[aid].y)) for aid, a in zip(legs, starts, strict=True)], dtype=np.float64).reshape(-1, 2, 2)
        clear = dict(zip(legs, self._sees_legs(legs, lines[:, 0], lines[:, 1]).tolist() if legs else [], strict=True))
        line_of = dict(zip(straight, lines, strict=False))

        for agent_id, target in navigate.items():
            agent_pos = agent_positions.get(agent_id)

            if agent_pos is None or not has_map:
                goals[agent_id] = target
                continue

            if clear.get(agent_id):
                end = ends[agent_id]
                if agent_id in direct:
                    waypoints, idx, points = [Pose2D(x=agent_pos.x, y=agent_pos.y), end], 0, line_of[agent_id]
                else:
                    cached_goal, waypoints, points, idx = self._path_cache[agent_id]
                    waypoints = [*waypoints[:-1], end]
                    points = np.vstack([points[:-1], (end.x, end.y)])
                idx = self.advance_along_path(agent_pos, waypoints, idx, self._arrive(agent_id))
                self._path_cache[agent_id] = ((round(target.x, 3), round(target.y, 3)), waypoints, points, idx)
                self._note_routed(agent_id, target)
                goals[agent_id] = next_waypoint(waypoints, idx)
                continue

            if agent_id in unchanged:
                cached_goal, waypoints, points, idx = self._path_cache[agent_id]
                idx = self.advance_along_path(agent_pos, waypoints, idx, self._arrive(agent_id))
                self._path_cache[agent_id] = (cached_goal, waypoints, points, idx)
                goals[agent_id] = next_waypoint(waypoints, idx)
                continue

            requests[agent_id] = (agent_pos, target)

        if requests:
            for aid in requests:
                if aid in stalled:
                    self.stall_replans[aid] = self.stall_replans.get(aid, 0) + 1
            plans = self._plan([(agent_id, agent_pos, target) for agent_id, (agent_pos, target) in requests.items()])
            detours = [(agent_id, agent_pos, reachable) for agent_id, (agent_pos, target) in requests.items() if plans[agent_id] is None and (reachable := self._nearest_reachable(agent_pos, target, agent_id)) is not None]
            reach = {agent_id: reachable for agent_id, _, reachable in detours}
            for agent_id, (agent_pos, target) in requests.items():
                if plans[agent_id] is None:
                    self._note_unroutable(agent_id, agent_pos, target, reach.get(agent_id))
            if detours:
                plans.update(self._plan(detours))

            for agent_id, (agent_pos, target) in requests.items():
                waypoints = plans[agent_id]

                if waypoints is None:
                    self._logger.debug(f"No path for agent {agent_id} ({agent_pos} -> {target}), using direct goal")
                    goals[agent_id] = self.snap_terminal(target)
                    self._path_cache.pop(agent_id, None)
                    continue

                if agent_id not in reach:
                    self._note_routed(agent_id, target)
                goal_key = (round(target.x, 3), round(target.y, 3))
                cached = self._path_cache.get(agent_id)
                if cached is not None and waypoints is cached[1]:
                    # the planner kept the route the walker follows (`_plan` of a planner that weighs a switch)
                    idx = self.advance_along_path(agent_pos, waypoints, cached[3], self._arrive(agent_id))
                    self._path_cache[agent_id] = (cached[0], waypoints, cached[2], idx)
                    goals[agent_id] = next_waypoint(waypoints, idx)
                    continue
                idx = self.advance_along_path(agent_pos, waypoints, 0, self._arrive(agent_id))
                self._path_cache[agent_id] = (goal_key, waypoints, np.array([(w.x, w.y) for w in waypoints], dtype=np.float64).reshape(-1, 2), idx)
                goals[agent_id] = next_waypoint(waypoints, idx)

        if self._unroutable_first:
            self._check_standing(agent_positions, navigate)
        self._cached_results = goals
        return goals

    def _takes_straight_legs(self, agent_id: int) -> bool:
        """Whether the agent may walk the last stretch to its target on a straight line instead of a planned route."""
        return True

    def _congested(self, kept: set[int]) -> set[int]:
        """The agents among `kept` whose active route cost grew enough since planning to trigger replanning."""
        del kept
        return set()

    def _blind(self, kept: set[int], positions: dict[int, Pose2D]) -> set[int]:
        """The agents among `kept` (on their path, within the replan distance) that a wall hides their next waypoint
        from. Pushed off the path round a corner or a pillar (by the crowd), they would steer into the wall and stay
        there, as the deviation never reaches the replan distance; they plan anew from where they stand."""
        if not kept:
            return set()
        ids = sorted(kept)
        starts = np.array([(positions[aid].x, positions[aid].y) for aid in ids], dtype=np.float64)
        ends = np.empty_like(starts)
        for k, aid in enumerate(ids):
            _, waypoints, _, idx = self._path_cache[aid]
            wp = next_waypoint(waypoints, self.advance_along_path(positions[aid], waypoints, idx, self._arrive(aid)))
            ends[k] = (wp.x, wp.y)
        seen = (cast_rays(self._rays(), starts, ends - starts, 1.0) >= 1.0) | (np.hypot(*(ends - starts).T) < 1e-6)
        return {aid for aid, ok in zip(ids, seen.tolist(), strict=True) if not ok}

    def _stalled(self, positions: dict[int, Pose2D], navigate: dict[int, Pose2D], commands: dict[int, HighLevelCommand]) -> set[int]:
        """The walkers whose own progress along their routes (`route_progress`, on the route each followed since the last
        `compute`) stayed under `STALL_M` for `stall_time` seconds (0: never): stuck in a jam, head-on with others or
        against a wall. Each plans anew with the passage it is stuck in priced up for it alone (`_stuck`): the stretch of
        its route `STUCK_AHEAD` ahead, at the slowdown it met there. The passages a walker stalled in add up, and all of
        them stay priced in its plans until it advances `STALL_M` along its route again (a long-cane user: until it has got
        past them, `_forget_passed`): a replan cannot send it back
        into the passage it just left. A walker held for its turn at a narrow passage (`_waiting`), one the local planner
        holds still for a robot in its path (`_halted_for_robot`) and one at its target start counting afresh (one at its
        target forgets its passages; one held keeps them); one with no route counts
        its progress towards its target. Passing a waypoint, a new route and a new target are no reset: the progress is
        measured on the route the walker followed, so a walker following a moving target stalls as any other. Counts
        this `compute` as one tick."""
        self._tick += 1
        if self._stall_time <= 0.0:
            self._progress.clear()
            self._stuck.clear()
            return set()
        for aid in [a for a in self._progress if a not in navigate or a not in positions]:
            del self._progress[aid]
        for aid in [a for a in self._stuck if a not in self._progress]:
            del self._stuck[aid]
        ids = [aid for aid in navigate if aid in positions]
        routed = [aid for aid in ids if aid in self._progress and (entry := self._path_cache.get(aid)) is not None and len(entry[2]) >= 2]
        advance: dict[int, float] = {}
        if routed:
            before = np.array([self._progress[aid][:2] for aid in routed], dtype=np.float64)
            after = np.array([(positions[aid].x, positions[aid].y) for aid in routed], dtype=np.float64)
            moved = route_progress([self._path_cache[aid][2] for aid in routed], [self._path_cache[aid][3] for aid in routed], before, after)
            advance = dict(zip(routed, moved.tolist(), strict=True))
        window = max(1, round(self._stall_time / self._dt))
        out: set[int] = set()
        for aid in ids:
            pos, target = positions[aid], navigate[aid]
            entry = self._progress.get(aid)
            left = math.hypot(target.x - pos.x, target.y - pos.y)
            if entry is None or left <= STALL_M or self._waiting(aid) or self._halted_for_robot(aid):
                self._progress[aid] = (pos.x, pos.y, 0.0, 0.0, self._tick)
                if entry is None or left <= STALL_M:
                    self._stuck.pop(aid, None)
                continue
            step = advance.get(aid)
            if step is None:
                step = math.hypot(target.x - entry[0], target.y - entry[1]) - left
            odometer, anchor, since = entry[2] + step, entry[3], entry[4]
            if odometer - anchor >= STALL_M:
                anchor, since = odometer, self._tick
                self._forget_passed(aid, pos, target)
            elif self._tick - since >= window:
                anchor, since = odometer, self._tick
                out.add(aid)
            self._progress[aid] = (pos.x, pos.y, odometer, anchor, since)
        for aid in sorted(out):
            pos, target = positions[aid], navigate[aid]
            here = np.array([pos.x, pos.y], dtype=np.float64)
            cached = self._path_cache.get(aid)
            if cached is not None and len(cached[2]) >= 2:
                stretch = route_ahead(cached[2], cached[3], here, STUCK_AHEAD)
            else:
                way = np.array([target.x, target.y], dtype=np.float64) - here
                stretch = np.vstack([here, here + way * min(1.0, STUCK_AHEAD / max(float(np.hypot(*way)), 1e-9))])
            cmd = commands.get(aid)
            speed = float(cmd.desired_velocity) if isinstance(cmd, HighLevelCommand) and cmd.desired_velocity > 0.0 else 1.3
            passages = self._stuck[aid][0] if aid in self._stuck else []
            self._stuck[aid] = ([*passages, (stretch, max(STUCK_FACTOR_MIN, speed * self._stall_time / STALL_M))], speed)
        return out

    def _forget_passed(self, agent_id: int, pos: Pose2D, target: Pose2D) -> None:
        """A walker that advanced along its route again forgets the passages it stalled in. A long-cane user (no sight: it
        knows of the way round the other side of a pillar only what it met there) forgets only those it has got past: it
        is nearer its target than the far end of the stretch it stalled in. The way round the other side is progress
        along its new route too, and forgetting the side it stalled on there, then stalling on the other side, it priced
        only that one and went back to the first: it swung from one side to the other at each stall, with nothing new
        learnt about either. Remembering both, its next plan keeps the side it is on until it learns more there."""
        entry = self._stuck.get(agent_id)
        if entry is None:
            return
        if not self._touch_only(agent_id):
            del self._stuck[agent_id]
            return
        left = math.hypot(target.x - pos.x, target.y - pos.y)
        kept = [(stretch, factor) for stretch, factor in entry[0] if math.hypot(target.x - float(stretch[-1, 0]), target.y - float(stretch[-1, 1])) <= left]
        if kept:
            self._stuck[agent_id] = (kept, entry[1])
        else:
            del self._stuck[agent_id]

    def _touch_only(self, agent_id: int) -> bool:
        """Whether the agent is a long-cane user: no sight, it knows of others and of the way ahead only by its cane."""
        pool = self._agent_pool
        if pool is None:
            return False
        try:
            i = pool.idx(agent_id)
        except KeyError:
            return False
        return bool(pool.vision_range[i] <= 0.0 and pool.cane_reach[i] > 0.0)

    def _waiting(self, agent_id: int) -> bool:
        """Whether the agent waits on purpose (held for its turn at a narrow passage): no stall. None does here."""
        return False

    def attach(self, pool: AgentPool) -> None:
        self._agent_pool = pool

    def _halted_for_robot(self, agent_id: int) -> bool:
        """Whether the local planner holds the agent still for a robot in its path (`AgentPool.robot_halted`, set on the
        last tick, e.g. a long-cane user with `robot_response: halt`): it waits for the robot to pass, it has not stalled."""
        pool = self._agent_pool
        if pool is None:
            return False
        try:
            return bool(pool.robot_halted[pool.idx(agent_id)])
        except KeyError:
            return False

    def paths(self, legs: Sequence[tuple[Pose2D, Pose2D]]) -> list[list[Pose2D] | None]:
        """The planned path of each (start, goal) leg between snapped terminals, None where none reaches the goal."""
        if not legs:
            return []
        if not self._has_map():
            return [[start, goal] for start, goal in legs]
        ends = self.snap_terminals([pose for leg in legs for pose in leg])
        plans = self._plan([(k, ends[2 * k], ends[2 * k + 1]) for k in range(len(legs))])
        return [plans.get(k) for k in range(len(legs))]

    def path_cost(self, path: Sequence[Pose2D]) -> float:
        """Walking cost of a planned path [m]: its length, weighted by congestion where the planner weighs it."""
        return float(sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(path, path[1:], strict=False)))

    def path_costs(self, paths: Sequence[Sequence[Pose2D]]) -> list[float]:
        """`path_cost` of each path."""
        return [self.path_cost(path) for path in paths]

    def leg_floors(self, legs: Sequence[tuple[Pose2D, Pose2D]]) -> list[float]:
        """A floor under the `path_cost` of the path `paths` plans for each leg, 0 where the planner knows none."""
        return [0.0] * len(legs)

    def set_robots(self, robots: Robots) -> None:
        """The robots the walkers of the next `compute` share the floor with (id: x, y, body radius). Only a robot that
        stands still for `ROBOT_STILL_S` counts for routes, and only for the walkers it blocks (`_note_blockers`)."""
        self._robots = dict(robots)

    def still_robots(self) -> Robots:
        """The robots standing still for `ROBOT_STILL_S` at the last `compute`: id, where they stand and their radius."""
        window = max(1, round(ROBOT_STILL_S / self._dt))
        return {rid: (anchor[0], anchor[1], self._robots[rid][2]) for rid, anchor in self._robot_since.items() if rid in self._robots and self._tick - anchor[2] >= window}

    def blockers(self) -> dict[int, Robots]:
        """Per walker the robots standing still that blocked it and that its routes go round."""
        return {aid: dict(robots) for aid, robots in self._blockers.items() if robots}

    def _note_blockers(self, agents: list[BaseAgent], positions: dict[int, Pose2D]) -> None:
        """Track which robots stand still and which walkers they block. A walker is blocked by a robot standing still for
        `ROBOT_STILL_S` where its body is within `BLOCK_NEAR` of the robot's body and it advanced less than `STALL_M` along
        its route in the last `BLOCK_WAIT_S` (the progress `_stalled` keeps; without it, its displacement): from then on its
        routes go round that robot (`_reroute`) until the robot moves again. A walker the robot's push slides sideways round
        it makes no progress along its route either: it is blocked as one that stands, and so goes round on the arc that
        brings it back onto its route behind the robot, not on the diagonal to its next waypoint the push left it on. Runs
        at the start of each `compute`, before its tick is counted."""
        for rid, (x, y, _) in self._robots.items():
            anchor = self._robot_since.get(rid)
            if anchor is None or math.hypot(x - anchor[0], y - anchor[1]) > ROBOT_STILL_M:
                self._robot_since[rid] = (x, y, self._tick)
        for rid in [r for r in self._robot_since if r not in self._robots]:
            del self._robot_since[rid]
        still = self.still_robots()
        walkers = {a.state.agent_id for a in agents if int(getattr(a.state, "kind", 0)) != KIND_ROBOT}
        for aid in [a for a in self._blockers if a not in walkers]:
            del self._blockers[aid]
        for aid in [a for a in self._waited if a not in walkers]:
            del self._waited[aid]
        for robots in self._blockers.values():
            for rid in [r for r, (x, y, _) in robots.items() if r not in still or math.hypot(still[r][0] - x, still[r][1] - y) > 1e-9]:
                del robots[rid]
        window = max(1, round(BLOCK_WAIT_S / self._dt))
        for aid in walkers:
            pos = positions.get(aid)
            if pos is None:
                continue
            entry = self._progress.get(aid)
            odometer = math.nan if entry is None else entry[2]
            anchor = self._waited.get(aid)
            if anchor is None or self._moved_on(anchor, pos, odometer) > STALL_M:
                self._waited[aid] = (pos.x, pos.y, odometer, self._tick)
                continue
            if not still or self._tick - anchor[3] < window:
                continue
            radius = self._radius_of(aid)
            for rid, (x, y, r) in still.items():
                if math.hypot(pos.x - x, pos.y - y) - r - radius <= BLOCK_NEAR:
                    self._blockers.setdefault(aid, {})[rid] = (x, y, r)

    @staticmethod
    def _moved_on(anchor: tuple[float, float, float, float], pos: Pose2D, odometer: float) -> float:
        """How far a walker got since `anchor` (x, y, route odometer, tick): along its route by the odometer, without one
        by its displacement; infinite where one of the two has an odometer and the other not, or the odometer started
        afresh (`_stalled`), so the walker counts from here."""
        if math.isnan(odometer) != math.isnan(anchor[2]):
            return math.inf
        if math.isnan(odometer):
            return math.hypot(pos.x - anchor[0], pos.y - anchor[1])
        return odometer - anchor[2] if odometer >= anchor[2] else math.inf

    def _sees_legs(self, agent_ids: list[int], starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Whether each agent's straight leg from its start to its end is clear (`_sees`, the same walls for all)."""
        return self._sees(starts, ends)

    def _sees(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Whether each straight leg is walkable as a whole path."""
        return cast_rays(self._rays(), starts, ends - starts, 1.0) >= 1.0

    def _rays(self) -> WallGrid:
        """The grid sight lines are cast on, for the current walls."""
        if self._wall_grid is None or self._wall_grid[0] is not self._wall_segments:
            self._wall_grid = (self._wall_segments, WallGrid(self._wall_segments))
        return self._wall_grid[1]

    def get_cached_goals(self) -> dict[int, Pose2D]:
        return dict(self._cached_results)

    def _note_routed(self, agent_id: int, target: Pose2D) -> None:
        """Called with each walker that has a route to its target, not one to the nearest point it can reach."""

    def _note_unroutable(self, agent_id: int, pos: Pose2D, target: Pose2D, reachable: Pose2D | None) -> None:
        """Keep a leg with no route for `unroutable`, at debug level in the log. Where the walker can get no nearer to its
        target than `UNROUTABLE_STAND` from where it is (it would stand there), `_check_standing` warns once it still
        stands there `UNROUTABLE_STAND_S` later with the same target."""
        key = (round(target.x, 3), round(target.y, 3))
        self._unroutable.append((agent_id, key, (pos.x, pos.y)))
        self._logger.debug(f"unroutable leg: agent {agent_id} at ({pos.x:.2f}, {pos.y:.2f}) has no route to ({target.x:.2f}, {target.y:.2f})")
        stands = reachable is None or math.hypot(reachable.x - pos.x, reachable.y - pos.y) < UNROUTABLE_STAND
        first = self._unroutable_first.get(agent_id)
        if stands and (first is None or first[0] != key or math.hypot(first[2] - pos.x, first[3] - pos.y) >= UNROUTABLE_STAND):
            self._unroutable_first[agent_id] = (key, self._tick, pos.x, pos.y)

    def _check_standing(self, positions: dict[int, Pose2D], navigate: dict[int, Pose2D]) -> None:
        """Warn, once per walker and target, about a walker with no route to its target that still stands within
        `UNROUTABLE_STAND` of where that was found, with the same target, `UNROUTABLE_STAND_S` later (one that has no
        route for a moment walks on before then): no walker stands for good without a reason on record. A walker that
        moved on or has another target is forgotten."""
        for agent_id, (key, tick, x, y) in list(self._unroutable_first.items()):
            pos, target = positions.get(agent_id), navigate.get(agent_id)
            if pos is None or target is None or (round(target.x, 3), round(target.y, 3)) != key or math.hypot(pos.x - x, pos.y - y) >= UNROUTABLE_STAND:
                del self._unroutable_first[agent_id]
            elif (self._tick - tick) * self._dt >= UNROUTABLE_STAND_S:
                del self._unroutable_first[agent_id]
                if self._unroutable_told.get(agent_id) != key:
                    self._unroutable_told[agent_id] = key
                    self.stood.append((agent_id, key))
                    self._logger.warning(f"unroutable leg: agent {agent_id} at ({pos.x:.2f}, {pos.y:.2f}) has no route to ({target.x:.2f}, {target.y:.2f}) and stands")

    def unroutable(self) -> list[tuple[int, tuple[float, float], tuple[float, float]]]:
        """The legs the last `compute` found no route for: walker, its target rounded to mm, where it stood."""
        return list(self._unroutable)

    def get_cached_paths(self) -> dict[int, list[Pose2D]]:
        return {aid: wps for aid, (_, wps, _, _) in self._path_cache.items()}

    def passage_commands(self) -> dict[int, PassageCommand]:
        """Per agent what the last `compute` asks of its locomotion (lane steering, holding before a narrow passage);
        empty for a planner without such rules."""
        return {}

    def set_tactile_paths(self, segments: Segments | np.ndarray) -> None:
        """Replace walkable floor tactile guide segments (`(M, 4)` `[x0, y0, x1, y1]`) without adding collision walls."""
        arr = np.asarray(segments, dtype=np.float64)
        segs = np.ascontiguousarray(arr.reshape(-1, 4)) if arr.size else np.zeros((0, 4), dtype=np.float64)
        if len(segs):
            segs = np.ascontiguousarray(segs[np.hypot(*(segs[:, 2:] - segs[:, :2]).T) > 1e-9])
        self._tactile_segments = segs
        self._forget_paths()
        self._cached_results = {}

    def _forget_paths(self) -> None:
        self._path_cache.clear()

    def forget_agents(self) -> None:
        """Forget the crowd: the planner is as it was before the first walker, with its map and settings. The next crowd
        reuses the ids from 1, and an entry left behind would hand a new agent the path and progress of the agent that had
        its id before; a count left behind would let the new crowd's routes depend on how long the planner ran before it."""
        self._path_cache.clear()
        self._cached_results = {}
        self._radii = {}
        self._tick = 0
        self._progress.clear()
        self._stuck.clear()
        self.stall_replans.clear()
        self._robots = {}
        self._blockers.clear()
        self._waited.clear()
        self._robot_since.clear()
        self._unroutable = []
        self._unroutable_told.clear()
        self._unroutable_first.clear()
        self.stood.clear()

    def prepare(self, climbs: Sequence[str] | None, radii: Sequence[float]) -> None:
        """Build now what agents that climb the stair kinds `climbs` (None: every kind) with body radii `radii` will plan
        on, so their first routes find it built; kept for the walls that come later. A planner that builds nothing
        lazily has nothing to do."""
        del climbs, radii

    def forget_prepared(self) -> None:
        """Drop what `prepare` asked for (a new world brings its own agent classes)."""

    def configure(self, *, inflation_radius: float, resolution: float, comfort_radius: float, **_: Any) -> None:  # noqa: ANN401
        """Planner settings; a planner ignores the ones it has no use for (the grid planners: clearance margin, lanes)."""

    def set_timing(self, dt: float, stall_time: float) -> None:
        """The sim time between two `compute` calls (the behaviour-tree tick, dt x bt_tick_interval), and how long an agent
        may make no progress before it plans anew (0: never); the stall and congestion windows hold in sim seconds."""
        self._dt = float(dt)
        self._stall_time = float(stall_time)

    def _radius_of(self, agent_id: int) -> float:
        """The radius of an agent the last `compute` saw, 0 for one it did not."""
        return self._radii.get(agent_id, 0.0)

    def snap_terminal(self, pose: Pose2D) -> Pose2D:
        return pose

    def snap_terminals(self, poses: Sequence[Pose2D]) -> list[Pose2D]:
        return [self.snap_terminal(p) for p in poses]

    def _nearest_reachable(self, start: Pose2D, target: Pose2D, agent_id: int | None = None) -> Pose2D | None:
        """Point closest to an unreachable target that start can still reach, None to walk straight at the target."""
        return None

    def components(self, poses: Sequence[Pose2D]) -> list[frozenset[int]]:
        """Free-space components each pose can walk into, empty where the planner cannot tell."""
        return [frozenset() for _ in poses]

    def publish_markers(self, pub: MarkerPublisher) -> None:
        pass

    @staticmethod
    def advance_along_path(
        agent_pos: Pose2D,
        waypoints: Sequence[Pose2D],
        current_idx: int,
        arrive: float = 0.0,
    ) -> int:
        """The index of the waypoint the agent last passed: it passed the next one once it is beyond it along the leg
        that leads there, or, with `arrive`, once it is within `arrive` of it (never the route's last point, the target)."""
        idx = current_idx
        while idx < len(waypoints) - 1:
            wp = waypoints[idx]
            nxt = waypoints[idx + 1]
            dx, dy = nxt.x - wp.x, nxt.y - wp.y
            tx, ty = agent_pos.x - wp.x, agent_pos.y - wp.y
            if dx * tx + dy * ty >= dx * dx + dy * dy or (arrive > 0.0 and idx + 1 < len(waypoints) - 1 and math.hypot(agent_pos.x - nxt.x, agent_pos.y - nxt.y) <= arrive):
                idx += 1
            else:
                break
        return idx

    def _arrive(self, agent_id: int) -> float:
        """Within how far of its next waypoint an agent has reached it (`advance_along_path`): `ARRIVE_M` for every
        walker. Routes round corners and door jambs lie as close to the walls as the body allows, where the wall push may
        hold a walker short of the point."""
        return ARRIVE_M

    @classmethod
    def register(cls, name: str, label: str | None = None) -> Callable[[Callable[[], type[GlobalPlanner]]], Callable[[], type[GlobalPlanner]]]:
        return _registry.register(name, label)

    @classmethod
    def create(cls, name: str, *args: Any, **kwargs: Any) -> GlobalPlanner:
        return _registry.get(name)(*args, **kwargs)

    @classmethod
    def list_available(cls) -> list[str]:
        return _registry.list_available()

    @classmethod
    def labels(cls) -> dict[str, str]:
        return _registry.labels()


def _load_dijkstra() -> type[GlobalPlanner]:
    from .dijkstra import DijkstraPlanner

    return DijkstraPlanner


def _load_astar() -> type[GlobalPlanner]:
    from .astar import AStarPlanner

    return AStarPlanner


def _load_navmesh() -> type[GlobalPlanner]:
    from .navmesh import NavMeshPlanner

    return NavMeshPlanner


_registry.register("navmesh", "NavMesh")(_load_navmesh)
_registry.register("astar", "A*")(_load_astar)
_registry.register("dijkstra", "Dijkstra")(_load_dijkstra)
