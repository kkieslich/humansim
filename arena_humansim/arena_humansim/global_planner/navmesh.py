from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any, TypedDict

import attrs
import numpy as np
from numba import njit

from arena_humansim.core.agents.types import KINEMATICS, Passage, WallTrailing
from arena_humansim.utils.const import DISTANCE_TOLERANCE
from arena_humansim.utils.directional_lanes import LANE_ACROSS, LaneField
from arena_humansim.utils.mesh import TOL, Mesh, SegIndex, _pt_seg, _seg_seg
from arena_humansim.utils.router import VERIFY_EPS, Router, Steps, run_steps, together
from arena_humansim.utils.types import CommandType, HighLevelCommand, Pose2D, Segments
from arena_humansim.utils.wall_grid import WallGrid, cast_rays

from . import BLOCK_NEAR, DIRECT_RANGE, LANE_SIDES, STALL_M, GlobalPlanner, PassageCommand, PlanRequest, Robots
from ._grid import next_waypoint
from .wall_following import MIN_RUN, PASSING_GAP, RAMP, STEP, Shaped, _along, approach, follow_walls, leave, sample, thin, unspike

SNAP_CACHE = 4096
#: Priced legs kept between changes of the map, blocked edges, congestion or lanes (`NavMeshPlanner.paths`)
PRICED_LEGS = 20000
FRAME_INSET = 0.01
#: Planning clearances round up to this step, so agents of similar size share a router
CLEARANCE_STEP = 0.05
#: A lane's corners keep walkers' bodies this far from the walls
LANE_WALL_GAP = 0.05
#: Weidmann's speed-density relation, v = v0 (1 - exp(-GAMMA (1/rho - 1/RHO_MAX))) (Weidmann 1993): its constants
WEIDMANN_GAMMA = 1.913
WEIDMANN_RHO_MAX = 5.4
#: The density around a mesh edge counts the agents within this distance of its middle [m]
CONGESTION_RADIUS = 1.5
#: The most a step through a jam costs, as a multiple of its length
CONGESTION_CAP = 20.0
#: `path_cost` weighs a path by the congestion at points this far apart along it [m]
PATH_COST_STEP = 0.5
#: Spacing of the points along a route that tell which of it lies in a passage a stalled walker got stuck in [m]
#: (`_priced_costs`): a tenth of `STALL_M`
STUCK_STEP = STALL_M / 10.0
#: The smallest body radius a lane assumes
MIN_BODY_RADIUS = 0.15
#: A walker pushed off its route's floor gets back along the route its body fits within this distance [m], checked every
#: `ESCAPE_STEP` [m]
ESCAPE_M, ESCAPE_STEP = 3.0, 0.1
#: A walker trailing a wall nears and leaves it by this much sideways per metre along its route (45 degrees)
TRAIL_RAMP = 1.0
#: Maximum side span [m] of a detached closed wall loop (pillar ring, structural column, freestanding kiosk/dock island)
#: excluded from shoreline guide walls (`_guide_rays`); open wall segments with free ends are always kept regardless of length
GUIDE_ISLAND_MAX_SPAN = 3.5
#: Maximum side span [m], total length [m], and collinear thickness [m] of a detached open interior fixture
#: (3-wall elevator U-cabin, freestanding L/U barrier, or sub-`MIN_RUN` sign) excluded from `_guide_rays`
GUIDE_OPEN_ISLAND_MAX_SPAN = 2.5
GUIDE_OPEN_ISLAND_MAX_LEN = 6.5
GUIDE_COLLINEAR_TOL = 0.15
#: A walker with a lane steers at the point furthest ahead on its route, up to `LOOK_AHEAD` [m], that it can head for
#: without leaving the route by more than `LOOK_CUT` [m], and at one at least `LOOK_MIN` [m] away from itself
LOOK_AHEAD, LOOK_STEP, LOOK_CUT, LOOK_MIN = 1.5, 0.25, 0.1, 0.5
#: A lane lies between walls that both run along the route within this much sideways per metre (20 degrees)
LANE_ALONG = 0.36
#: A walker with a lane or turns to take is in line with the corridor over this length before it enters and after it
#: leaves [m], so that the two directions' ways in and out run side by side; within it it claims a narrow stretch
LINE_UP = 4.5
#: A walker that takes turns is past its hold line, and goes on, once it is this far beyond it [m]
HOLD_SLACK = 0.5
#: The narrow stretch a route starts in is measured back from the start this far at most [m]
BACK_REACH = 30.0
#: A walker that queues looks this far ahead along its route for another in its way [m], at points this far apart
QUEUE_LOOK, QUEUE_STEP = 6.0, 0.25
#: Another is in a queueing walker's way where its body comes within this of the walker's body as it passes [m]
QUEUE_MARGIN = 0.1
#: Two walkers in each other's way are level where neither is this much further ahead of the other [m]
QUEUE_LEVEL = 0.1
#: Every walker without a `passage` block takes a stretch of its route too narrow to pass an oncoming walker by turns:
#: two pass each other where the stretch is at least their two body widths and `PASS_GAP` wider [m]. The value is what
#: the social-force walkers need: adults (0.5 m bodies) jam head-on in a 1.0 m passage and pass in 1.1 m and 1.15 m ones
#: (verify/passage minimal world); no source beyond that.
PASS_GAP = 0.1
#: A route is measured for stretches where its walker may have to wait for an oncoming walker as wide as this [m]: the
#: widest body the shipped types allow (adult radius clip_high 0.40 m; a manual wheelchair is 0.65 m wide)
WIDEST_BODY = 0.8
#: A walker that cannot step aside (a wheelchair user: `along_heading` kinematics) keeps to its lane side through a
#: stretch narrower than `SIDE_WIDTH` [m] but wide enough for it and an adult side by side (its body, `SIDE_ADULT` and
#: `PASS_GAP`): its body passes `SIDE_GAP` [m] from the jamb on that side, so one coming the other way has the rest. Its
#: route moves over by `SIDE_RAMP` sideways per metre at most and is on the side `SIDE_LEAD` [m] before and after the
#: stretch, so it comes in and leaves straight. 1.8 m: "will allow two wheelchair users to pass each other" (Singapore BCA
#: Code on Accessibility 2019, 4.2.1.2); wider the bodies pass anywhere. The rest are our choices.
SIDE_WIDTH, SIDE_WIDTH_HI, SIDE_LO_RAMP, SIDE_ADULT, SIDE_GAP, SIDE_RAMP, SIDE_LEAD = 1.8, 2.0, 0.25, 0.5, 0.1, 0.5, 1.5
#: Relative path slowdown increase since planning that triggers route replanning on the congestion tick, sampled every `CONGESTION_SAMPLE_STEP` [m]
CONGESTION_REPLAN_DELTA, CONGESTION_SAMPLE_STEP = 0.30, 3.0
#: A walker waiting for its turn stops with its body middle this far before the narrow stretch [m]
TURN_HOLD = 1.0
#: Routes are measured for narrow stretches at points this far apart [m]; a stretch's width at a point is its narrowest
#: chord through the point within `TURN_TILT` of square to the route, measured up to `TURN_FAR` from it
TURN_STEP, TURN_FAR = 0.25, 2.0
#: Where a narrow stretch ends between two spots is found to `TURN_STEP` halved this often (8 mm)
TURN_REFINE = 5
TURN_TILT = (0.0, math.pi / 6, -math.pi / 6, math.pi / 3, -math.pi / 3)
#: A walker that has moved less than `STALL_M` in this long while not held for its turn no longer keeps those at the
#: other end of its narrow stretch waiting (one that stands in or before the stretch for another reason) [s]
TURN_STUCK_S = 20.0
#: The end of a narrow passage that has it keeps it while those at the other end have waited less than this [s] (counted
#: from when it got the passage): two crowds take it in platoons, and no end waits much longer than this plus the time
#: the walkers inside need to come out. No source, our choice
TURN_YIELD_S = 10.0
#: A walker keeps its place in the order of a passage (its claim) while its route leads through the stretch whose mouth
#: lies within this of the one it claimed [m], also where the crowd pushed it back beyond `LINE_UP`; a passage is the
#: same between two calls where its walkers' stretches lie within this of where it was
TURN_SAME = 1.5
#: A walker blocked by a robot standing still goes round it this far from the robot's body [m], on points of a circle
#: round the robot at most `ROUND_STEP` [rad] apart, its route checked against the robot every `ROUND_SAMPLE` [m]
ROUND_GAP, ROUND_STEP, ROUND_SAMPLE = 0.2, math.pi / 6.0, 0.1
#: A route runs into a robot where it comes within the two bodies plus this of the robot's middle [m]
ROUND_HIT = 0.05
#: Robot-aware routers kept (keyed by clearance, walker radius and the robots standing still they keep off), and how much
#: a step across a mesh edge that passes through a robot's body (plus the walker's) costs on them, per metre
ROUND_ROUTERS, ROUND_PENALTY = 8, 1000.0


class _Fit(TypedDict):
    """How a walker's body fits a shaped route (`wall_following`'s `body`, `axial` and `ends`)."""

    body: float
    axial: float
    ends: float


@attrs.frozen
class Narrow:
    """A stretch of a route narrower than its walker's two-way width: its start and end along the route [m], where the
    walker holds before it (`line`, along the route), points every `STEP` along it with the route's direction at each, and
    whether a walker in it can step back to that line (`_steps_back`)."""

    start: float
    end: float
    line: float
    points: np.ndarray
    tangents: np.ndarray
    retreat: bool = True


@attrs.define
class Way:
    """What a walker with a lane or turns to take needs of its route: the cached waypoint list it belongs to, its points,
    their distance along it, where it keeps a lane, and its narrow stretches in order."""

    waypoints: list[Pose2D]
    points: np.ndarray
    at: np.ndarray
    lane: np.ndarray
    narrows: list[Narrow]

    def point(self, s: float) -> tuple[float, float]:
        """The route's point `s` metres along it, on its first leg's line before the start."""
        if s < 0.0:
            u = self.direction(0.0)
            return float(self.points[0, 0] + s * u[0]), float(self.points[0, 1] + s * u[1])
        return float(np.interp(s, self.at, self.points[:, 0])), float(np.interp(s, self.at, self.points[:, 1]))

    def look(self, s: float, x: float, y: float) -> tuple[float, float]:
        """The point to steer at from `s` metres along the route, standing at (x, y): the furthest one up to `LOOK_AHEAD`
        on whose straight line from the route's point at `s` stays within `LOOK_CUT` of the route (so corners are not
        cut), but one at least `LOOK_MIN` away where the route goes on that far."""
        end = float(self.at[-1])
        sx, sy = self.point(s)
        best = None
        for k in range(1, int(round(LOOK_AHEAD / LOOK_STEP)) + 1):
            e = min(s + k * LOOK_STEP, end)
            ex, ey = self.point(e)
            inner = self.points[(self.at > s) & (self.at < e)]
            if len(inner):
                chord = math.hypot(ex - sx, ey - sy)
                off = np.abs((inner[:, 0] - sx) * (ey - sy) - (inner[:, 1] - sy) * (ex - sx)) / max(chord, 1e-9)
                if float(off.max()) > LOOK_CUT and best is not None and math.hypot(best[0] - x, best[1] - y) >= LOOK_MIN:
                    break
            best = (ex, ey)
            if e >= end:
                break
        assert best is not None
        return best

    def direction(self, s: float) -> tuple[float, float]:
        """The route's unit direction `s` metres along it."""
        i = int(np.clip(np.searchsorted(self.at, s, side="right") - 1, 0, len(self.points) - 2))
        while i < len(self.points) - 2 and self.at[i + 1] - self.at[i] <= 1e-9:
            i += 1
        leg = self.points[i + 1] - self.points[i]
        length = max(float(np.hypot(leg[0], leg[1])), 1e-9)
        return float(leg[0] / length), float(leg[1] / length)


def _inside_polygon(points: tuple[tuple[float, float], ...], x: float, y: float) -> bool:
    """Whether (x, y) lies inside the polygon `points` (even-odd rule)."""
    inside = False
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1], strict=True):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


@attrs.define
class NoGo:
    """The walls an agent class plans with where stair or escalator halves it does not climb are walled off
    (`NavMeshPlanner.set_areas`): their mesh, its inflation router, the walls it was meshed on (those of the main mesh)
    and the mesh edges of the walls added since (blocked, as on the main mesh), the routers that keep wider clearances
    and the body routers."""

    mesh: Mesh
    router: Router
    meshed: set[tuple[float, ...]] = attrs.field(factory=set)
    blocked: np.ndarray = attrs.field(factory=lambda: np.zeros(0, np.int64))
    routers: dict[tuple[float, bool], Router] = attrs.field(factory=dict)
    body: dict[float, Router] = attrs.field(factory=dict)
    #: the slowdown per mesh edge of the crowd at the last congestion update (`_nogo_congestion`), and the paces walkers
    #: kept on its edges (`Paces`)
    slowdown: np.ndarray | None = None
    paces: Paces = attrs.field(factory=lambda: Paces())


@attrs.define
class Paces:
    """How fast the walkers of each body class (`NavMeshPlanner._pace_class`: planning clearance, and whether it can
    step aside) moved where they walked on one mesh, since the crowd began: per class and mesh edge the sum of the speeds
    they wanted (their `desired_velocity`) and the sum of the speeds they made good over the congestion interval before
    (`NavMeshPlanner._note_paces`), over the congestion updates that found them walking (`NAVIGATE`) in a triangle the
    edge bounds. Their ratio is how much longer than at free flow that
    class takes there (`NavMeshPlanner._class_slowdown`): in a 1.07 m aisle between office chairs a wheelchair keeps
    0.6 of its speed where an adult keeps nearly all of it, which the density of the crowd does not show."""

    wanted: dict[tuple[float, bool], np.ndarray] = attrs.field(factory=dict)
    kept: dict[tuple[float, bool], np.ndarray] = attrs.field(factory=dict)
    #: per edge the widest way through it (`Mesh.arc_w`, exact up to the mesh's reach), what tells floor narrower than a
    #: class plans for, with the mesh it was measured on
    width: tuple[Mesh, np.ndarray] | None = None

    def widths(self, mesh: Mesh) -> np.ndarray:
        """Per edge of `mesh` the width of the widest way through it, through either triangle it bounds."""
        if self.width is None or self.width[0] is not mesh:
            width = np.zeros(len(mesh.ea))
            np.maximum.at(width, mesh.arc_a, mesh.arc_w)
            np.maximum.at(width, mesh.arc_b, mesh.arc_w)
            self.width = (mesh, width)
        return self.width[1]

    def note(self, mesh: Mesh, xy: np.ndarray, classes: Sequence[tuple[float, bool]], wanted: np.ndarray, kept: np.ndarray) -> None:
        """Add the walkers at `xy` of the body classes `classes`, wanting the speeds `wanted` and keeping `kept`, to the
        edges of the triangles they stand in."""
        tri = np.asarray(mesh.tri.find_simplex(xy), dtype=np.int64)
        for klass in sorted(set(classes)):
            on = (tri >= 0) & np.array([c == klass for c in classes], dtype=bool)
            if not on.any():
                continue
            if klass not in self.wanted:
                self.wanted[klass] = np.zeros(len(mesh.ea))
                self.kept[klass] = np.zeros(len(mesh.ea))
            edges = mesh.he[tri[on]]
            np.add.at(self.wanted[klass], edges.ravel(), np.repeat(wanted[on], 3))
            np.add.at(self.kept[klass], edges.ravel(), np.repeat(kept[on], 3))


@attrs.define
class TurnPassage:
    """One narrow passage that walkers take by turns (`_take_turns`): where it is, a direction along it that says which
    end is which (+1 along, -1 against), the end that has it (0 none) and since when [tick], the last call that saw it
    [tick], and the walker that came first at that end when it got the passage (-1 none): the end keeps the passage
    until this walker went in."""

    x: float
    y: float
    ux: float
    uy: float
    serving: int = 0
    since: int = 0
    seen: int = 0
    first: int = -1


@attrs.define
class TurnWay:
    """A route measured for stretches narrower than its walker needs to pass an oncoming walker (`_turn_way`): the
    cached waypoint list it belongs to, its points, their distance along it, and each narrow stretch with its least
    width."""

    waypoints: list[Pose2D]
    points: np.ndarray
    at: np.ndarray
    narrows: list[tuple[Narrow, float]]


@njit(cache=True)
def _path_samples(P: np.ndarray, ptr: np.ndarray, seg: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every `step` along each path `P[ptr[k]:ptr[k + 1]]` (legs `seg` long), from `step / 2` on, its middle
    where it is shorter: as `path_costs` took them one path at a time, to the bit (numpy's cumulative sum, `arange`
    filled as `start + i * ((start + step) - start)`, and `interp` with its rightmost knot at or before each point).
    Returns all points and how many each path has."""
    K = len(ptr) - 1
    start = step / 2.0
    count = np.empty(K, np.int64)
    ends = np.empty(K)
    for k in range(K):
        acc = 0.0
        for i in range(ptr[k], ptr[k + 1] - 1):
            acc = acc + seg[i]
        ends[k] = acc
        n = int(math.ceil((acc - start) / step))
        count[k] = n if n > 0 else 0
    out = np.empty((max(int(np.maximum(count, 1).sum()), 0), 2))
    o = 0
    for k in range(K):
        a, b = ptr[k], ptr[k + 1]
        m = b - a
        along = np.empty(m)
        along[0] = 0.0
        for i in range(1, m):
            along[i] = along[i - 1] + seg[a + i - 1]
        n = count[k]
        delta = (start + step) - start
        for i in range(max(n, 1)):
            if n == 0:
                x = ends[k] / 2.0
            elif i == 0:
                x = start
            elif i == 1:
                x = start + step
            else:
                x = start + i * delta
            for c in range(2):
                # np.interp(x, along, P[a:b, c])
                if x > along[m - 1]:
                    v = P[b - 1, c]
                elif x < along[0]:
                    v = P[a, c]
                else:
                    j = np.searchsorted(along, x, side="right") - 1
                    if j == m - 1 or along[j] == x:
                        v = P[a + j, c]
                    else:
                        slope = (P[a + j + 1, c] - P[a + j, c]) / (along[j + 1] - along[j])
                        v = slope * (x - along[j]) + P[a + j, c]
                        if math.isnan(v):
                            v = slope * (x - along[j + 1]) + P[a + j + 1, c]
                            if math.isnan(v) and P[a + j, c] == P[a + j + 1, c]:
                                v = P[a + j, c]
                out[o, c] = v
            o += 1
        count[k] = max(n, 1)
    return out, count


def _passage_legs(passages: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The legs (starts, ends) of the stretches of route a walker got stuck in (`GlobalPlanner._stuck`), each with its
    stretch's factor; a stretch of one point is one leg of no length."""
    starts, ends, factors = [], [], []
    for stretch, factor in passages:
        a, b = (stretch[:-1], stretch[1:]) if len(stretch) >= 2 else (stretch[:1], stretch[:1])
        starts.append(a)
        ends.append(b)
        factors.append(np.full(len(a), factor))
    return np.concatenate(starts), np.concatenate(ends), np.concatenate(factors)


def _turn_to(route: np.ndarray, here: np.ndarray, heading: float) -> float:
    """How far a body at `here` facing `heading` turns to face the first leg of `route` that leads away from it [rad]."""
    away = np.flatnonzero(np.hypot(*(route - here).T) > TOL)
    if not len(away):
        return 0.0
    d = route[away[0]] - here
    return abs(math.remainder(math.atan2(float(d[1]), float(d[0])) - heading, math.tau))


@attrs.frozen
class Gate:
    """A corner a route goes round, as the gate its walkers go through: from the corner outwards. `points` are the
    route's points round it, the last one of index `last` in it, and `out` the unit outwards at each; `into` and `half`
    are the route's unit directions into the corner and halfway round it, `side` is 1 where it turns left, -1 right.
    `before` and `on` are the route's points before and after the corner, `far` is the length of the leg out of it."""

    points: np.ndarray
    out: np.ndarray
    last: int
    into: np.ndarray
    half: np.ndarray
    side: float
    before: np.ndarray
    on: np.ndarray
    far: float


def _bend(route: np.ndarray, k: int) -> float:
    """How `route` turns at its point `k`: > 0 to the left, < 0 to the right (the cross product of its two legs there)."""
    (ax, ay), (bx, by), (cx, cy) = route[k - 1 : k + 2].tolist()
    return (bx - ax) * (cy - by) - (by - ay) * (cx - bx)


def _gate(route: np.ndarray, k: int) -> Gate | None:
    """The gate of the corner `route` goes round at its point `k`; None where it goes straight on or back. The points
    that turn the same way, less than a straight leg (`DIRECT_RANGE`) apart, go round one corner."""
    turn = _bend(route, k)
    if turn == 0.0:
        return None
    first = last = k
    while first > 1 and _bend(route, first - 1) * turn > 0.0 and math.dist(route[first - 1], route[first]) < DIRECT_RANGE:
        first -= 1
    while last + 2 < len(route) and _bend(route, last + 1) * turn > 0.0 and math.dist(route[last], route[last + 1]) < DIRECT_RANGE:
        last += 1
    legs = np.diff(route[first - 1 : last + 2], axis=0)
    length = np.hypot(legs[:, 0], legs[:, 1])
    if length.min() <= TOL:
        return None
    legs /= length[:, None]
    # halfway round the corner, and the way each point's normal is square to: along both its legs, the last one's way out
    ways = np.vstack([legs[0] + legs[-1], legs[:-2] + legs[1:-1], legs[-1]])
    size = np.hypot(ways[:, 0], ways[:, 1])
    if size.min() <= TOL:
        return None
    ways /= size[:, None]
    side = math.copysign(1.0, turn)
    out = side * np.column_stack([ways[1:, 1], -ways[1:, 0]])
    return Gate(route[first : last + 1], out, last, legs[0], ways[0], side, route[first - 1], route[last + 1], float(length[-1]))


def _keys(segs: np.ndarray) -> set[tuple[float, ...]]:
    flip = (segs[:, 0] > segs[:, 2]) | ((segs[:, 0] == segs[:, 2]) & (segs[:, 1] > segs[:, 3]))
    return set(map(tuple, np.where(flip[:, None], segs[:, [2, 3, 0, 1]], segs).tolist()))


class NavMeshPlanner(GlobalPlanner):
    def __init__(
        self,
        replan_distance: float = 1.0,
        inflation_radius: float = 0.38,
        comfort_radius: float = 0.6,
        clearance_margin: float = 0.0,
        lane_side: str = "none",
        lane_weight: float = 0.0,
        congestion_interval: float = 0.0,
    ) -> None:
        super().__init__(replan_distance)
        self._congestion_interval = congestion_interval
        self._slowdown: np.ndarray | None = None
        self._congestion_tick = 0
        self._congestion_updated = False
        self._route_slow: dict[int, float] = {}
        self._inflation_radius = inflation_radius
        self._comfort_radius = comfort_radius
        self._margin = clearance_margin
        self._lane_side = self._side(lane_side)
        self._lane_weight = lane_weight
        #: the lanes of the walls' guide walls, for the walls they were built on (`_lanes`)
        self._lane_field: tuple[list, LaneField] | None = None

        self._mesh: Mesh | None = None
        self._router: Router | None = None
        self._routers: dict[tuple[float, bool], Router] = {}
        self._body_routers: dict[float, Router] = {}
        #: per agent the last target it had a route to (`_escape`)
        self._routed: dict[int, tuple[float, float]] = {}
        #: per agent the gate of its route's next corner (`_gate_of`), with the route and the place in it it was found for
        self._gates: dict[int, tuple[list[Pose2D], int, Gate | None]] = {}
        #: per agent the route whose next corner it takes at its own place already (`_take_gates`), and that corner's last
        #: point in it
        self._filed: dict[int, tuple[list[Pose2D], int]] = {}
        #: the walkers whose last plan at their clearance found no route: their plans run the searches of the inflation
        #: router's fallback ahead, side by side with their own (`Router.speculate_steps`)
        self._lost: set[int] = set()
        self._blocked_edges = np.zeros(0, np.int64)
        self._meshed: set[tuple[float, ...]] = set()
        self._snapped: dict[tuple[float, float], tuple[float, float] | None] = {}
        #: set while `paths` plans legs for the stair ride timing: their request ids are leg numbers, not agents
        self._pricing = False
        #: priced legs (start x, y, goal x, y: path) and the planner state they were priced on (`paths`)
        self._priced: dict[tuple[float, float, float, float], list[Pose2D] | None] = {}
        self._priced_state: tuple | None = None
        #: the walkers' positions at the last congestion update, a KD-tree
        self._crowd = None
        #: per agent of the last `compute`: its wall trailing and passage settings, and half its body length
        self._manners: dict[int, tuple[WallTrailing, Passage, float]] = {}
        #: the agents of the last `compute` that cannot step aside and keep their lane side through narrow stretches
        self._sides: set[int] = set()
        #: of those, how fast each turns on the spot [rad/s] (`pivot_angular_velocity`): what a switch of route costs it
        self._pivots: dict[int, float] = {}
        self._ways: dict[int, Way] = {}
        self._shapes: dict[int, tuple[int, Shaped]] = {}
        self._claims: dict[int, tuple[float, float, int]] = {}
        self._commands: dict[int, PassageCommand] = {}
        self._gives_way: set[tuple[int, int]] = set()
        self._guide_grid: tuple[list, WallGrid] | None = None
        self._tactile_grid: tuple[np.ndarray, WallGrid] | None = None
        #: the wall ends no other wall meets (`_free_ends`), for the walls they were found on
        self._free: tuple[list, np.ndarray] | None = None
        #: narrow-passage turns of walkers without a `passage` block: measured routes, claims (mouth x, y, tick), and
        #: where each walker last moved (x, y, tick) and whether the last `compute` held it
        self._turn_ways: dict[int, TurnWay] = {}
        self._turn_claims: dict[int, tuple[float, float, int]] = {}
        self._turn_moved: dict[int, tuple[float, float, int]] = {}
        self._turn_held: set[int] = set()
        #: per walker the last narrow stretch of its route it came out of (`_take_turns`)
        self._turn_out: dict[int, Narrow | None] = {}
        #: the walkers inside a passage sent back behind their hold line for keeping the end that has it waiting (`_take_turns`)
        self._turn_rolled: set[int] = set()
        self._turn_queue_depth: dict[tuple[int, int], int] = {}
        self._turn_passages: list[TurnPassage] = []
        #: the stair and escalator halves (name: kind, footprint), per set of halves an agent class does not climb its
        #: walled-off mesh (`NoGo`), and per agent of the last `compute` that set (empty: it climbs every half)
        self._areas: dict[str, tuple[str, tuple[tuple[float, float], ...]]] = {}
        self._nogo: dict[frozenset[str], NoGo] = {}
        #: how long each walled-off mesh took to build [ms], for the record
        self.nogo_builds: list[float] = []
        #: what `prepare` asked for: per stair kinds an agent class climbs (None: every kind), its agents' body radii
        self._prepared: dict[tuple[str, ...] | None, set[float]] = {}
        #: the walls the main mesh was meshed on (every walled-off mesh is meshed on them too) and the current walls' keys
        self._mesh_segs = np.zeros((0, 4), dtype=np.float64)
        self._keys_now: set[tuple[float, ...]] = set()
        self._class_of: dict[int, frozenset[str]] = {}
        #: the paces walkers kept on the main mesh's edges (`Paces`), and per router a planning group used and body class
        #: (`_pace_class`) the router's twin that weighs its steps by that class's paces (`_paced_router`)
        self._paces = Paces()
        self._twins: dict[tuple[int, tuple[float, bool]], tuple[Router, Router, frozenset[str]]] = {}
        #: per walker walking at the last congestion update: where it was and the target it walked to (`_note_paces`)
        self._walked: dict[int, tuple[float, float, float, float]] = {}
        #: per blocked walker: the route `_reroute` last saw or made for it with the robots it goes round, and the side it
        #: goes round each robot by (+1 counter-clockwise, -1 clockwise); routers that also keep off robots standing still
        self._rounded: dict[int, tuple[list[Pose2D], tuple]] = {}
        self._round_side: dict[tuple[int, int], float] = {}
        self._robot_routers: dict[tuple, tuple[Router, np.ndarray]] = {}

    @staticmethod
    def _side(lane_side: str) -> str:
        if lane_side not in LANE_SIDES:
            raise ValueError(f"lane_side must be one of {', '.join(LANE_SIDES)}, not {lane_side!r}")
        return lane_side

    def configure(
        self,
        *,
        inflation_radius: float,
        resolution: float,
        comfort_radius: float,
        clearance_margin: float | None = None,
        lane_side: str | None = None,
        lane_weight: float | None = None,
        congestion_interval: float | None = None,
        **_: Any,  # noqa: ANN401 - as GlobalPlanner.configure
    ) -> None:
        if congestion_interval is not None and congestion_interval != self._congestion_interval:
            self._congestion_interval = congestion_interval
            self._set_slowdown(None)
        margin = self._margin if clearance_margin is None else clearance_margin
        side = self._lane_side if lane_side is None else self._side(lane_side)
        weight = self._lane_weight if lane_weight is None else lane_weight
        if (margin, side, weight) != (self._margin, self._lane_side, self._lane_weight):
            lanes_changed = (side, weight) != (self._lane_side, self._lane_weight)
            self._margin, self._lane_side, self._lane_weight = margin, side, weight
            if lanes_changed and self._router is not None:
                self._router.set_lanes(*self._lanes())
                for nogo in self._nogo.values():
                    nogo.router.set_lanes(*self._lanes())
                    nogo.routers.clear()
            self._routers.clear()
            self._body_routers.clear()
            self._robot_routers.clear()
            self._routed.clear()
            self._forget_paths()
        if (inflation_radius, comfort_radius) == (self._inflation_radius, self._comfort_radius):
            self._warm()
            return
        self._inflation_radius = inflation_radius
        self._comfort_radius = comfort_radius
        self._router = None
        self.set_walls(self._wall_segments)

    def set_tactile_paths(self, segments: Segments | np.ndarray) -> None:
        arr = np.asarray(segments, dtype=np.float64)
        segs = np.ascontiguousarray(arr.reshape(-1, 4)) if arr.size else np.zeros((0, 4), dtype=np.float64)
        if len(segs):
            segs = np.ascontiguousarray(segs[np.hypot(*(segs[:, 2:] - segs[:, :2]).T) > TOL])
        self._tactile_segments = segs
        self._tactile_grid = None
        self._shapes.clear()
        self._rounded.clear()
        self._forget_paths()
        self._cached_results = {}

    def set_walls(self, segments: Segments) -> None:
        self._forget_paths()
        self._snapped.clear()
        self._wall_segments = list(segments)
        segs = np.array(segments, dtype=np.float64).reshape(-1, 4)
        segs = segs[np.hypot(*(segs[:, 2:] - segs[:, :2]).T) > TOL]
        keys = _keys(segs)
        self._keys_now = keys
        if self._block(keys):
            self._block_nogo(keys)
            return
        self._nogo.clear()
        self._mesh = None
        self._router = None
        self._paces = Paces()
        self._twins = {}
        self._routers = {}
        self._body_routers = {}
        self._robot_routers = {}
        self._routed = {}
        self._blocked_edges = np.zeros(0, np.int64)
        self._slowdown = None
        self._mesh_segs = segs
        if not len(segs):
            return

        began = time.perf_counter()
        reach = 2 * max(self._comfort_radius, self._inflation_radius * 1.05)
        self._mesh = Mesh.build(segs, reach)
        self._router = Router(self._mesh, self._inflation_radius, self._comfort_radius, *self._lanes())
        self._meshed = keys
        build_ms = (time.perf_counter() - began) * 1e3
        self._logger.info(f"Walls meshed: {len(self._mesh.V)} triangles, {len(self._mesh.P)} vertices, {len(segments)} segment(s), inflation={self._inflation_radius}m, comfort={self._comfort_radius}m, {build_ms:.0f} ms")
        self._warm()

    def _block(self, keys: set[tuple[float, ...]]) -> bool:
        """Block the added walls on the mesh. False when the change needs a new mesh."""
        if self._mesh is None or self._router is None or not self._meshed <= keys:
            return False
        began = time.perf_counter()
        added = np.array(sorted(keys - self._meshed), dtype=np.float64).reshape(-1, 4)
        edges = self._mesh.free_edges(added[:, :2], added[:, 2:])
        if (edges < 0).any():
            return False
        self._router.set_blocked(edges)
        for router in (*self._routers.values(), *self._body_routers.values()):
            router.set_blocked(edges)
        self._robot_routers.clear()
        self._blocked_edges = edges
        self._logger.info(f"Walls blocked on the mesh: {len(edges)} edge(s), {(time.perf_counter() - began) * 1e3:.0f} ms")
        return True

    def clearance_for(self, agent_radius: float) -> float:
        """The clearance an agent of `agent_radius` plans with: its radius plus the clearance margin, at least the
        inflation radius, rounded up to `CLEARANCE_STEP` and at most half the mesh's width cap."""
        wanted = agent_radius + self._margin
        if self._margin <= 0.0 or wanted <= self._inflation_radius + 1e-9:  # margin 0: every agent at the inflation radius, as before
            return self._inflation_radius
        r = math.ceil(wanted / CLEARANCE_STEP - 1e-9) * CLEARANCE_STEP
        if self._mesh is not None:
            r = min(r, self._mesh.reach / 2.0)
        return round(max(r, self._inflation_radius), 6)

    def set_areas(self, areas: dict[str, tuple[str, Sequence[tuple[float, float]]]]) -> None:
        """The stair and escalator halves (name: kind, footprint). An agent plans on walls where the halves of the kinds
        it does not climb (its `climbs`) are walled off, so no route, straight leg or nearest reachable point of a
        wheelchair user leads into a stair or escalator half. Without them it walked into a half where its goal lay
        beyond it (the nearest point it could reach was up to the seam) or its route cut a half's corner."""
        kept: dict[str, tuple[str, tuple[tuple[float, float], ...]]] = {name: (kind, tuple((float(x), float(y)) for x, y in fp)) for name, (kind, fp) in areas.items() if kind and len(fp) >= 3}
        if kept != self._areas:
            self._areas = kept
            self._nogo.clear()
            self._forget_paths()
            self._warm()

    def prepare(self, climbs: Sequence[str] | None, radii: Sequence[float]) -> None:
        """Build now the walled-off mesh of the agents that climb the stair kinds `climbs` and the routers their radii
        plan with (`clearance_for`, `body_clearance`), on the open walls (where they stand on a half) and the walled-off
        ones. Kept: whenever the walls are meshed again, the halves or the clearances change, all that is built again
        at once, so no route of an agent finds its mesh or router missing and builds it within a tick (a walled-off
        mesh took 2.6 s on the walkway world, the crowd behind its clock all that time). Radii, not clearances: a
        clearance follows the planner's settings, which `configure` may change later."""
        key = None if climbs is None else tuple(sorted(set(climbs)))
        self._prepared.setdefault(key, set()).update(round(float(r), 6) for r in radii)
        self._warm()

    def forget_prepared(self) -> None:
        self._prepared.clear()

    def _warm(self) -> None:
        """Build what `prepare` asked for that is not built (nothing without a mesh: the walls bring it), and what every
        first route of the walls measures on: the ray grid and the free wall ends (25 ms on the walkway world)."""
        if self._router is None or self._mesh is None:
            return
        self._rays()
        self._guide_rays()
        self._free_ends()
        p0 = np.zeros((2, 2), dtype=np.float64)
        self._guide_cast(p0, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64), 1.0)
        self._router.clearance(p0)
        self._router._seg_clear(p0, np.array([[0.1, 0.0], [0.0, 0.1]], dtype=np.float64), np.arange(2, dtype=np.int64), 2, self._inflation_radius)
        _path_samples(np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([0, 2], np.int64), np.ones(1), PATH_COST_STEP)
        for climbs, radii in self._prepared.items():
            closed = self._closed_for(climbs)
            if closed:
                self._nogo_for(closed)
            for clearance in dict.fromkeys(self.clearance_for(r) for r in sorted(radii)):
                self._router_for(clearance)
                if closed:
                    self._router_for(clearance, closed)
            for body in dict.fromkeys(self.body_clearance(r) for r in sorted(radii)):
                if body is not None:
                    self._body_router(body)
                    if closed:
                        self._body_router(body, closed)

    def _block_nogo(self, keys: set[tuple[float, ...]]) -> None:
        """The walled-off meshes through a change of walls the main mesh took by blocking (doors and other mechanisms
        that add walls and take them away again). Each is meshed on the walls of the main mesh, so it takes every such
        change as the main mesh does: the walls added since are blocked on it, in milliseconds, between the same two
        ticks as on the main mesh. One that cannot block a wall (a half's outline cut the wall's mesh edge) is built
        again on the current walls at once, with a warning."""
        for closed, nogo in list(self._nogo.items()):
            if not (nogo.meshed <= keys and self._block_on(nogo, keys)):
                del self._nogo[closed]
                self._logger.warning(f"the walled-off mesh of {len(closed)} stair or escalator half(s) cannot block the changed walls: built again")
        self._warm()

    @staticmethod
    def _block_on(nogo: NoGo, keys: set[tuple[float, ...]]) -> bool:
        """Block the walls of `keys` it was not meshed on on a walled-off mesh. False where one has no mesh edge."""
        added = np.array(sorted(keys - nogo.meshed), dtype=np.float64).reshape(-1, 4)
        edges = nogo.mesh.free_edges(added[:, :2], added[:, 2:])
        if (edges < 0).any():
            return False
        nogo.blocked = edges
        for router in (nogo.router, *nogo.routers.values(), *nogo.body.values()):
            router.set_blocked(edges)
        return True

    def _closed_for(self, climbs: Sequence[str] | None) -> frozenset[str]:
        """The halves of kinds not among `climbs` (none for None)."""
        if climbs is None or not self._areas:
            return frozenset()
        return frozenset(name for name, (kind, _) in self._areas.items() if kind not in climbs)

    def _closed_to(self, agent: object) -> frozenset[str]:
        """The halves an agent does not climb: those whose kind is not among its `climbs` (none without the attribute).
        One that stands on such a half (the crowd pushed it there) plans on the open walls, its way off; so a class has
        one walled-off mesh, not one per half its agents stand on."""
        closed = self._closed_for(getattr(getattr(agent, "params", None), "climbs", None))
        if not closed:
            return closed
        pose = agent.state.pose  # pyright: ignore[reportAttributeAccessIssue]  # every planned agent has a state
        if any(_inside_polygon(self._areas[name][1], pose.x, pose.y) for name in closed):
            return frozenset()
        return closed

    def _nogo_for(self, closed: frozenset[str]) -> NoGo:
        """The walled-off mesh for the halves `closed`, built on first use (`prepare` builds it before): the walls of
        the main mesh and the halves' outlines, the walls added since blocked on it as on the main mesh. Where one of
        those has no mesh edge, it is meshed on the current walls instead."""
        hit = self._nogo.get(closed)
        if hit is None:
            began = time.perf_counter()
            outlines = np.array([(*a, *b) for name in sorted(closed) for fp in [self._areas[name][1]] for a, b in zip(fp, fp[1:] + fp[:1], strict=True)], dtype=np.float64).reshape(-1, 4)
            hit = self._nogo_mesh(self._mesh_segs, outlines, set(self._meshed))
            if not self._block_on(hit, self._keys_now):
                walls = np.array(self._wall_segments, dtype=np.float64).reshape(-1, 4)
                walls = walls[np.hypot(*(walls[:, 2:] - walls[:, :2]).T) > TOL]
                hit = self._nogo_mesh(walls, outlines, _keys(walls))
            self._nogo[closed] = hit
            self.nogo_builds.append((time.perf_counter() - began) * 1e3)
            self._logger.info(f"Walls meshed with {len(closed)} stair or escalator half(s) walled off: {len(hit.mesh.V)} triangles, {self.nogo_builds[-1]:.0f} ms")
            if self._crowd is not None:
                self._nogo_congestion(hit)
        return hit

    def _nogo_mesh(self, walls: np.ndarray, outlines: np.ndarray, meshed: set[tuple[float, ...]]) -> NoGo:
        segs = np.vstack([walls, outlines])
        segs = segs[np.hypot(*(segs[:, 2:] - segs[:, :2]).T) > TOL]
        mesh = Mesh.build(segs, 2 * max(self._comfort_radius, self._inflation_radius * 1.05))
        return NoGo(mesh, Router(mesh, self._inflation_radius, self._comfort_radius, *self._lanes()), meshed=meshed)

    def _nogo_congestion(self, nogo: NoGo) -> None:
        """Weigh a walled-off mesh's routers by the crowd of the last congestion update (`_slowdown_at`)."""
        slowdown = None if self._crowd is None else self._weidmann(self._crowd.query_ball_point(nogo.mesh.e_mid, CONGESTION_RADIUS, return_length=True))
        nogo.slowdown = slowdown
        for router in (nogo.router, *nogo.routers.values()):
            router.set_congestion(slowdown)

    def _base(self, closed: frozenset[str], lanes: bool = True) -> Router:
        """The inflation router of agents that do not climb the halves `closed` (`lanes`: as `_router_for`)."""
        assert self._router is not None
        if not lanes:
            return self._router_for(self._inflation_radius, closed, lanes)
        return self._router if not closed else self._nogo_for(closed).router

    def _keeps_lanes(self, agent_id: int) -> bool:
        """Whether an agent's routes keep the lanes: not one that trails walls (`wall_trailing`), which keeps to the
        crowd's side by the wall it trails (`follow_walls`), not by a lane line across open floor."""
        manner = self._manners.get(agent_id)
        return manner is None or not manner[0].active

    def _router_for(self, clearance: float, closed: frozenset[str] = frozenset(), lanes: bool = True) -> Router:
        """The router that keeps `clearance` from the walls, built on first use; with `lanes` False one without lane
        costs (`_keeps_lanes`), the same where the lanes have no weight."""
        assert self._router is not None and self._mesh is not None
        field, weight = self._lanes()
        lanes = lanes or weight == 0.0
        key = (max(clearance, self._inflation_radius), lanes)
        if closed:
            nogo = self._nogo_for(closed)
            if clearance <= self._inflation_radius + 1e-9 and lanes:
                return nogo.router
            if key not in nogo.routers:
                nogo.routers[key] = Router(nogo.mesh, key[0], self._comfort_radius, field, weight if lanes else 0.0)
                if len(nogo.blocked):
                    nogo.routers[key].set_blocked(nogo.blocked)
                if self._crowd is not None:
                    self._nogo_congestion(nogo)
            return nogo.routers[key]
        if clearance <= self._inflation_radius + 1e-9 and lanes:
            return self._router
        if key not in self._routers:
            router = Router(self._mesh, key[0], self._comfort_radius, field, weight if lanes else 0.0)
            if len(self._blocked_edges):
                router.set_blocked(self._blocked_edges)
            if self._slowdown is not None:
                router.set_congestion(self._slowdown)
            self._routers[key] = router
        return self._routers[key]

    def body_clearance(self, agent_radius: float) -> float | None:
        """The clearance of an agent's last resort route: its body radius (at least `MIN_BODY_RADIUS`) rounded down to
        `CLEARANCE_STEP`, so it leads out of any gap the body got into; None where that is no narrower than the inflation
        radius, which the agent tries before."""
        r = round(math.floor(max(agent_radius, MIN_BODY_RADIUS) / CLEARANCE_STEP + 1e-9) * CLEARANCE_STEP, 6)
        return r if r < self._inflation_radius - 1e-9 else None

    def _body_router(self, clearance: float, closed: frozenset[str] = frozenset()) -> Router:
        """The router that keeps only `clearance`, below the inflation radius, from the walls, built on first use. Its
        routes take plain lengths: they only get a walker back to where its own route starts (`_escape`)."""
        assert self._mesh is not None
        if closed:
            nogo = self._nogo_for(closed)
            if clearance not in nogo.body:
                nogo.body[clearance] = Router(nogo.mesh, clearance, self._comfort_radius)
                if len(nogo.blocked):
                    nogo.body[clearance].set_blocked(nogo.blocked)
            return nogo.body[clearance]
        if clearance not in self._body_routers:
            router = Router(self._mesh, clearance, self._comfort_radius)
            if len(self._blocked_edges):
                router.set_blocked(self._blocked_edges)
            self._body_routers[clearance] = router
        return self._body_routers[clearance]

    def compute(self, agents, high_level_commands):  # noqa: ANN001, ANN201 - as GlobalPlanner.compute
        agents = list(agents)
        present = {a.state.agent_id for a in agents}
        if self._routed:
            self._routed = {aid: key for aid, key in self._routed.items() if aid in present}
        if self._lost:
            self._lost &= present
        if self._route_slow:
            self._route_slow = {aid: slow for aid, slow in self._route_slow.items() if aid in present}
        self._congestion_updated = False
        if self._router is not None and self._congestion_interval > 0.0:
            self._congestion_tick += 1
            if self._congestion_tick >= max(1, round(self._congestion_interval / self._dt)):
                self._congestion_tick = 0
                self._congestion_updated = True
                self._set_slowdown(self._slowdown_at(np.array([(a.state.pose.x, a.state.pose.y) for a in agents], dtype=np.float64).reshape(-1, 2)))
                for nogo in self._nogo.values():
                    self._nogo_congestion(nogo)
                self._note_paces(agents, high_level_commands)
        self._class_of = {}
        if self._areas:
            for agent in agents:
                closed = self._closed_to(agent)
                if closed:
                    self._class_of[agent.state.agent_id] = closed
        self._manners = {}
        for agent in agents:
            params = getattr(agent, "params", None)
            if params is None:
                continue
            trailing: WallTrailing | None = getattr(params, "wall_trailing", None)
            passage: Passage | None = getattr(params, "passage", None)
            if (trailing is not None and trailing.active) or (passage is not None and passage.active):
                length = float(getattr(getattr(params, "locomotion", None), "footprint_length", 0.0) or 0.0)
                self._manners[agent.state.agent_id] = (trailing if trailing is not None else WallTrailing(), passage if passage is not None else Passage(), max(length / 2.0, float(params.agent_radius)))
        self._sides = {agent.state.agent_id for agent in agents if self._cannot_sidestep(agent)}
        self._pivots = {agent.state.agent_id: float(agent.params.pivot_angular_velocity) for agent in agents if agent.state.agent_id in self._sides}
        prev_paths = {aid: entry[1] for aid, entry in self._path_cache.items()}
        try:
            goals = super().compute(agents, high_level_commands)
        finally:
            self._congestion_updated = False
        if self._has_map():
            self._take_gates({a.state.agent_id: a.state.pose for a in agents}, goals)
        if self._congestion_interval > 0.0 and self._router is not None:
            fresh = [(aid, entry[1]) for aid, entry in self._path_cache.items() if len(entry[1]) >= 2 and prev_paths.get(aid) is not entry[1]]
            if fresh:
                if self._slowdown is None:
                    for aid, _ in fresh:
                        self._route_slow[aid] = 1.0
                else:
                    fresh_paths = [wp for _, wp in fresh]
                    for (aid, wp), cost in zip(fresh, self.path_costs(fresh_paths), strict=True):
                        length = GlobalPlanner.path_cost(self, wp)
                        if length > 1e-6:
                            self._route_slow[aid] = cost / length
        if self._blockers or self._rounded:
            self._reroute(agents, goals, high_level_commands)
        self._commands = {}
        if self._manners or self._ways:
            self._drive(agents, goals)
        self._take_turns(agents, high_level_commands, goals)
        return goals

    def _gate_of(self, agent_id: int) -> Gate | None:
        """The gate of the next corner of an agent's route, found once per route and place in it. A bend is a corner only
        where a corridor's wall (`_guide_rays`) stands between the route's points before and after it. Not one along a
        lane's edge or to the side of a door (`_keep_side`), which the route is laid with, nor one round a pillar."""
        _, waypoints, route, idx = self._path_cache[agent_id]
        known = self._gates.get(agent_id)
        if known is None or known[0] is not waypoints or known[1] != idx:
            gate = _gate(route, idx + 1)
            if gate is not None and self._guide_cast(gate.before[None], (gate.on - gate.before)[None], 1.0)[0] >= 1.0:
                gate = None
            known = self._gates[agent_id] = (waypoints, idx, gate)
        return known[2]

    def _take_gates(self, positions: dict[int, Pose2D], goals: dict[int, Pose2D]) -> None:
        """Walkers take the corners of their routes as gates, not as points. A route bends at points that lie as close to a
        corner as its clearance allows; walkers who all steer at them walk in one file where their lane is wide, and one
        the crowd held off the corner turns back to touch it. Instead:

        - A walker in a corridor (a full lane, not where it opens into a room or a junction and the two streams mix) takes
          the next corner at its own lateral place: as far out from the route's points as it walks from the line along
          the corridor through the first of them. Its route goes there instead, so a stream turns in as many files as it
          came in. One nearer the inner wall than the route's points goes by those.
        - A walker beyond the gate has passed the corner once it sees the way on: the route's next point after it. One
          before the gate has not: if it turned as soon as it saw the way on, the stream would turn close by the corner.

        Both only where the way is in sight as a route may go there (`_sees_legs`: the walls' comfort radius, its own side
        of the lanes): at the own place round the corner and from there towards the route's next point, as far as a
        straight leg reaches (`DIRECT_RANGE`). And that goes on along the way out of the corner rather than back across it:
        not where the next corner is close, or a wide corridor leads into a door.

        Not for walkers that find their way along the route itself: those that trail a wall or a tactile strip (the
        wall, met by the cane, is what leads them round the corner; a place further out is out of its reach, and a way
        in sight is nothing to them), those with a `passage` block (`_drive`) and those going round a robot, which the
        walls' sight test does not see."""
        self._gates = {aid: known for aid, known in self._gates.items() if aid in positions}
        self._filed = {aid: filed for aid, filed in self._filed.items() if (entry := self._path_cache.get(aid)) is not None and entry[1] is filed[0] and entry[3] < filed[1]}
        ids: list[int] = []
        gates: list[Gate] = []
        for aid in goals:
            entry = self._path_cache.get(aid)
            if entry is None or entry[3] + 2 >= len(entry[1]) or aid not in positions or not self._takes_straight_legs(aid) or not self._keeps_lanes(aid):
                continue
            gate = self._gate_of(aid)
            if gate is not None:
                ids.append(aid)
                gates.append(gate)
        if not ids:
            return
        here = np.array([(positions[aid].x, positions[aid].y) for aid in ids], dtype=np.float64)
        first, middle, into, half = (np.array(part) for part in zip(*((gate.points[0], gate.points[len(gate.points) // 2], gate.into, gate.half) for gate in gates), strict=True))
        beyond = ((here - middle) * half).sum(axis=1) >= 0.0
        own = np.flatnonzero(~beyond & np.array([aid not in self._filed for aid in ids]))
        # the way along the corridor, and the place out from the line along it through the corner's first point
        _, axis, weight = self._lanes()[0].offsets(here[own])
        along = (axis * into[own]).sum(axis=1)
        axis = np.where(along < 0.0, -1.0, 1.0)[:, None] * axis
        out = np.array([gates[row].side for row in own])[:, None] * np.column_stack([axis[:, 1], -axis[:, 0]])
        place = ((here[own] - first[own]) * out).sum(axis=1)
        keep = (weight >= 1.0) & (np.abs(along) >= np.cos(LANE_ACROSS)) & (((first[own] - here[own]) * axis).sum(axis=1) > 0.0) & (place > 0.0) & (place <= np.array([gates[row].far for row in own]) * math.tan(LANE_ACROSS))
        own, out, place = own[keep], out[keep], place[keep]
        # the ways from here round the corner at one's own place and on, and those from beyond the gate on
        ways: list[tuple[int, np.ndarray]] = []
        for k, row in enumerate(own):
            at = gates[row].points + place[k] * np.vstack([out[k], gates[row].out[1:]])
            on = gates[row].on - at[-1]
            ways.append((ids[row], np.vstack([here[row], at, at[-1] + on * min(1.0, DIRECT_RANGE / math.hypot(*on))])))
        ways += [(ids[row], np.vstack([here[row], gates[row].on])) for row in np.flatnonzero(beyond)]
        gate_of = dict(zip(ids, gates, strict=True))
        for aid, way in self._in_sight(ways):
            at, rest = way[1:-1], gate_of[aid].last + 1
            key, waypoints, route, idx = self._path_cache[aid]
            if len(at):
                turns, planned = self._turn_ways.get(aid), waypoints
                waypoints = [*waypoints[: idx + 1], *(Pose2D(x=x, y=y) for x, y in at.tolist()), *waypoints[rest:]]
                if turns is not None and turns.waypoints is planned:
                    # its places have room: the narrow stretches stay those of the route as planned (`_take_turns`)
                    self._turn_ways[aid] = attrs.evolve(turns, waypoints=waypoints)
                route = np.vstack([route[: idx + 1], at, route[rest:]])
                self._filed[aid] = (waypoints, idx + len(at))
            else:
                idx = rest - 1
            self._path_cache[aid] = (key, waypoints, route, idx)
            goals[aid] = waypoints[idx + 1]

    def _in_sight(self, ways: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
        """Those of `ways` (an agent and the points of its way) whose every leg the agent sees the end of (`_sees_legs`)."""
        if not ways:
            return []
        seen = self._sees_legs([aid for aid, way in ways for _ in way[1:]], np.vstack([way[:-1] for _, way in ways]), np.vstack([way[1:] for _, way in ways]))
        clear = np.logical_and.reduceat(seen, np.cumsum([0, *(len(way) - 1 for _, way in ways[:-1])]))
        return [way for way, ok in zip(ways, clear.tolist(), strict=True) if ok]

    def _takes_straight_legs(self, agent_id: int) -> bool:
        if self._blockers.get(agent_id):
            return False
        manner = self._manners.get(agent_id)
        return manner is None or not manner[1].active

    def passage_commands(self) -> dict[int, PassageCommand]:
        """What the last `compute` asks of the locomotion of walkers that keep a lane or take turns in narrow passages."""
        return self._commands

    def _waiting(self, agent_id: int) -> bool:
        """A walker the last `compute` held for its turn at a narrow passage waits there on purpose: it has not stalled."""
        command = self._commands.get(agent_id)
        return command is not None and command.hold is not None

    def _stuck_edges(self, router: Router, passages: list[tuple[np.ndarray, float]]) -> dict[int, float]:
        """The passages a stalled walker got stuck in as the free mesh edges its body (`router`'s radius) overlaps along
        each stretch of route it stalled in (`_stuck`), each priced up by the largest factor of a stretch it overlaps, for
        its plans alone (`Router.plan`'s `avoid`)."""
        mesh = router.mesh
        a, b, factor = _passage_legs(passages)
        lo, hi = np.minimum(a, b).min(axis=0) - router.r, np.maximum(a, b).max(axis=0) + router.r
        pa, pb = mesh.P[mesh.ea], mesh.P[mesh.eb]
        box = ~mesh.e_con & (np.minimum(pa, pb) <= hi).all(axis=1) & (np.maximum(pa, pb) >= lo).all(axis=1)
        edges = np.flatnonzero(box)
        if not len(edges):
            return {}
        near = _seg_seg(a[:, None], b[:, None], pa[edges][None], pb[edges][None]) <= router.r
        hit = near.any(axis=0)
        price = np.where(near, factor[:, None], 0.0).max(axis=0)
        return dict(zip(edges[hit].tolist(), price[hit].tolist(), strict=True))

    def _priced_costs(self, router: Router, agent_id: int, routes: list[np.ndarray]) -> list[float]:
        """What each route costs a walker that stalled [m]: its `path_cost`, and the stretches of it within `router`'s
        radius of a passage it got stuck in (`_stuck`) at that passage's factor: walked at the stalled pace there, as
        its plans price them (`_stuck_edges`)."""
        costs = self.path_costs([[Pose2D(x=float(x), y=float(y)) for x, y in route] for route in routes])
        a, b, factor = _passage_legs(self._stuck[agent_id][0])
        for k, route in enumerate(routes):
            along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(route, axis=0).T))])
            if along[-1] <= 0.0:
                continue
            at = np.arange(STUCK_STEP / 2.0, along[-1], STUCK_STEP)
            pts = np.column_stack([np.interp(at, along, route[:, 0]), np.interp(at, along, route[:, 1])])
            near = _pt_seg(pts[:, None], a[None], b[None])[0] <= router.r
            costs[k] += STUCK_STEP * float(np.where(near, factor[None] - 1.0, 0.0).max(axis=1, initial=0.0).sum())
        return costs

    def _keeps_route(self, router: Router, agent_id: int, pose: Pose2D, target: Pose2D, route: np.ndarray) -> bool:
        """Whether a walker that stalled and cannot step aside keeps the route it follows rather than switch to `route`
        (a plan with the passages it got stuck in priced up, `_stuck`): it switches only where the new route costs it
        less (`_priced_costs`) by more than the switch itself. Its body moves along its heading only and turns on the
        spot at `pivot_angular_velocity` while it stands, so the switch costs the time it turns to face the new route's
        first leg beyond what facing the current one takes, at its desired speed. Without this, a walker stalled where
        two ways round are both jammed swings from one to the other at each stall and turns on the spot inside the
        stream at every swing. A walker that steps any way at once (holonomic) loses nothing by a switch."""
        pivot = self._pivots.get(agent_id)
        cached = self._path_cache.get(agent_id)
        if pivot is None or pivot <= 0.0 or cached is None or cached[0] != (round(target.x, 3), round(target.y, 3)) or len(cached[2]) < 2:
            return False
        here = np.array([pose.x, pose.y], dtype=np.float64)
        current = np.vstack([here, cached[2][min(cached[3], len(cached[2]) - 2) + 1 :]])
        cost_now, cost_new = self._priced_costs(router, agent_id, [current, route])
        turn_now, turn_new = (_turn_to(r, here, pose.theta) for r in (current, route))
        switch = self._stuck[agent_id][1] * (turn_new - turn_now) / pivot
        return cost_new + switch >= cost_now

    def _cast(self, origins: np.ndarray, directions: np.ndarray, far: float | np.ndarray) -> np.ndarray:
        """The distance to the first wall along each ray, `far` where there is none within it."""
        return cast_rays(self._rays(), origins, directions, far)

    def _guide_cast(self, origins: np.ndarray, directions: np.ndarray, far: float | np.ndarray) -> np.ndarray:
        """The distance to the first shoreline guide wall along each ray (excluding free-standing pillar rings and small islands)."""
        return cast_rays(self._guide_rays(), origins, directions, far)

    def _lanes(self) -> tuple[LaneField, float]:
        """The corridors of the guide walls routers sample their crossing points on and keep lanes in
        (`Router.set_lanes`): lanes on the walls' `lane_side`, weighted by `lane_weight` (0 with `lane_side` none). Built
        on the walls of the last full mesh: walls a mechanism adds and takes away again (doors, `_block`) close passages
        but leave the corridors."""
        side = -1.0 if self._lane_side == "right" else 1.0
        if self._lane_field is None or self._lane_field[0] is not self._wall_segments or self._lane_field[1].side != side:
            self._lane_field = (self._wall_segments, LaneField(self._guide_rays().segments, side))
        return self._lane_field[1], 0.0 if self._lane_side == "none" else self._lane_weight

    def _tactile_cast(self, origins: np.ndarray, directions: np.ndarray, far: float | np.ndarray) -> np.ndarray:
        """The distance to the first walkable floor tactile guide segment along each ray."""
        return cast_rays(self._tactile_rays(), origins, directions, far)

    def _tactile_rays(self) -> WallGrid:
        if self._tactile_grid is None or self._tactile_grid[0] is not self._tactile_segments:
            self._tactile_grid = (self._tactile_segments, WallGrid(self._tactile_segments))
        return self._tactile_grid[1]

    def _guide_rays(self) -> WallGrid:
        """WallGrid of shoreline guide walls, excluding only topologically closed detached interior obstacle islands
        (connected components with zero free open ends, bounding span <= `GUIDE_ISLAND_MAX_SPAN`, and not enclosing other
        walls). Open partition walls between doorways remain shoreline guide walls regardless of segment length."""
        if self._guide_grid is None or self._guide_grid[0] is not self._wall_segments:
            segs = np.array(self._wall_segments, dtype=np.float64).reshape(-1, 4)
            segs = segs[np.hypot(*(segs[:, 2:] - segs[:, :2]).T) > TOL]
            m = len(segs)
            if m == 0:
                self._guide_grid = (self._wall_segments, WallGrid([]))
            else:
                # Merge endpoints within exact 2 cm Euclidean distance (9-cell bucket union-find avoids grid split seams).
                scale = 0.02
                scale_sq = scale * scale
                pts = np.vstack([segs[:, :2], segs[:, 2:]])
                v_parent = list(range(2 * m))

                def v_find(x: int) -> int:
                    while v_parent[x] != x:
                        v_parent[x] = v_parent[v_parent[x]]
                        x = v_parent[x]
                    return x

                buckets: dict[tuple[int, int], list[int]] = {}
                cells = np.floor(pts / scale).astype(np.int64)
                for idx in range(2 * m):
                    cx, cy = int(cells[idx, 0]), int(cells[idx, 1])
                    px, py = float(pts[idx, 0]), float(pts[idx, 1])
                    for dx_c in (-1, 0, 1):
                        for dy_c in (-1, 0, 1):
                            for other in buckets.get((cx + dx_c, cy + dy_c), ()):
                                ox, oy = float(pts[other, 0]), float(pts[other, 1])
                                if (px - ox) ** 2 + (py - oy) ** 2 <= scale_sq:
                                    v_parent[v_find(idx)] = v_find(other)
                    buckets.setdefault((cx, cy), []).append(idx)

                v_ids = [v_find(k) for k in range(2 * m)]
                c_parent = list(range(m))

                def c_find(x: int) -> int:
                    while c_parent[x] != x:
                        c_parent[x] = c_parent[c_parent[x]]
                        x = c_parent[x]
                    return x

                first_by_v: dict[int, int] = {}
                for i in range(m):
                    for v in (v_ids[i], v_ids[m + i]):
                        j = first_by_v.get(v)
                        if j is None:
                            first_by_v[v] = i
                        else:
                            c_parent[c_find(i)] = c_find(j)

                # Detect T-junctions where a vertex lies within 2 cm of another non-incident segment interior.
                tjunc_vertices: set[int] = set()
                unique_v_idx: dict[int, int] = {}
                for k, vid in enumerate(v_ids):
                    unique_v_idx.setdefault(vid, k)
                uv_list = list(unique_v_idx.items())
                uv_pts = pts[[k for _, k in uv_list]]
                # the segments within `scale` of each vertex, in order of vertex and then segment
                q, h_all = SegIndex(segs[:, :2], segs[:, 2:]).pairs(uv_pts - scale, uv_pts + scale)
                near = _pt_seg(uv_pts[q], segs[h_all, :2], segs[h_all, 2:])[0] <= scale
                for key in np.unique(q[near] * m + h_all[near]).tolist():
                    vid, k_rep = uv_list[key // m]
                    h = key % m
                    seg_rep = k_rep if k_rep < m else k_rep - m
                    if v_ids[h] == vid or v_ids[m + h] == vid:
                        continue
                    tjunc_vertices.add(vid)
                    c_parent[c_find(seg_rep)] = c_find(h)

                # Build deduplicated undirected vertex adjacency and bounding boxes per connected component.
                comp_segs: dict[int, list[int]] = {}
                comp_adj: dict[int, dict[int, set[int]]] = {}
                for i in range(m):
                    r = c_find(i)
                    comp_segs.setdefault(r, []).append(i)
                    u, v = v_ids[i], v_ids[m + i]
                    adj = comp_adj.setdefault(r, {})
                    adj.setdefault(u, set())
                    adj.setdefault(v, set())
                    if u != v:
                        adj[u].add(v)
                        adj[v].add(u)

                comp_bbox: dict[int, tuple[float, float, float, float]] = {}
                for r, idxs in comp_segs.items():
                    arr = segs[idxs]
                    xs = np.concatenate([arr[:, 0], arr[:, 2]])
                    ys = np.concatenate([arr[:, 1], arr[:, 3]])
                    comp_bbox[r] = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

                closed_islands: set[int] = set()
                comp_is_closed: dict[int, bool] = {}
                for r, adj in comp_adj.items():
                    free_ends = sum(1 for v, nbrs in adj.items() if len(nbrs) <= 1 and v not in tjunc_vertices)
                    is_closed = len(adj) >= 3 and free_ends == 0
                    comp_is_closed[r] = is_closed
                    x0, y0, x1, y1 = comp_bbox[r]
                    span = max(x1 - x0, y1 - y0)
                    # Only treat `r` as an outer room boundary when its span exceeds GUIDE_ISLAND_MAX_SPAN (so a <= 3.5 m
                    # closed kiosk box containing an internal divider segment remains a detached interior island).
                    is_outer_room = span > GUIDE_ISLAND_MAX_SPAN and any(o != r and x0 < ox0 and y0 < oy0 and ox1 < x1 and oy1 < y1 for o, (ox0, oy0, ox1, oy1) in comp_bbox.items())
                    if is_closed and span <= GUIDE_ISLAND_MAX_SPAN and not is_outer_room:
                        closed_islands.add(r)

                keep_roots: set[int] = set()
                for r in comp_adj:
                    if r in closed_islands:
                        continue
                    x0, y0, x1, y1 = comp_bbox[r]
                    if any(o != r and comp_bbox[o][0] - scale <= x0 and comp_bbox[o][1] - scale <= y0 and x1 <= comp_bbox[o][2] + scale and y1 <= comp_bbox[o][3] + scale for o in closed_islands):
                        continue
                    span = max(x1 - x0, y1 - y0)
                    arr = segs[comp_segs[r]]
                    vecs = arr[:, 2:] - arr[:, :2]
                    lens = np.hypot(vecs[:, 0], vecs[:, 1])
                    total_len = float(lens.sum())
                    if not comp_is_closed[r]:
                        if total_len < MIN_RUN:
                            continue
                        if span <= GUIDE_OPEN_ISLAND_MAX_SPAN and total_len <= GUIDE_OPEN_ISLAND_MAX_LEN:
                            longest = int(np.argmax(lens))
                            ux, uy = float(vecs[longest, 0] / lens[longest]), float(vecs[longest, 1] / lens[longest])
                            comp_pts = np.vstack([arr[:, :2], arr[:, 2:]]) - arr[0, :2]
                            perp = -comp_pts[:, 0] * uy + comp_pts[:, 1] * ux
                            if float(perp.max() - perp.min()) > GUIDE_COLLINEAR_TOL:
                                continue
                    keep_roots.add(r)

                kept = np.array([segs[i] for i in range(m) if c_find(i) in keep_roots], dtype=np.float64).reshape(-1, 4)
                self._guide_grid = (self._wall_segments, WallGrid(kept))
        return self._guide_grid[1]

    def _shape(self, agent_id: int, router: Router, polyline: np.ndarray) -> np.ndarray:
        """The route of an agent that trails walls (`wall_trailing`) or keeps a lane in corridors (`passage`): laid
        `offset` from the wall it follows, on the lane side where it has the choice. A lane is entered and left in line
        with it (`approach`, `leave`), and a stretch narrower than the agent's `two_way_width` gets an approach beside
        its mouth where the agent waits. Any other agent's route as it is."""
        self._shapes.pop(agent_id, None)
        manner = self._manners.get(agent_id)
        if manner is None or len(polyline) < 2 or router.r < self._inflation_radius - 1e-9:
            return polyline
        trailing, passage, half = manner
        radius = self._radius_of(agent_id)
        body = max(radius, MIN_BODY_RADIUS) + LANE_WALL_GAP
        prefer = {"right": -1.0, "left": 1.0}.get(self._lane_side, 0.0)
        if trailing.active:
            tactile_cast = self._tactile_cast if len(self._tactile_segments) else None
            shaped = follow_walls(polyline, self._cast, router.clearance, body=body, offset=trailing.offset, reach=trailing.reach, prefer=prefer, either=True, ramp=TRAIL_RAMP, bridge=trailing.reach, guide_cast=self._guide_cast, tactile_cast=tactile_cast)
            narrow = 0.0
        else:
            lanes = passage.lanes and prefer != 0.0
            fit: _Fit = {"body": body, "axial": max(half - radius, 0.0), "ends": radius}
            lane = passage.lane_width / 2.0 if lanes else 0.0
            shaped = follow_walls(polyline, self._cast, router.clearance, offset=lane, reach=passage.corridor_width, prefer=prefer, either=False, corridor=passage.corridor_width, span=passage.two_way_width, early=False, along=LANE_ALONG, bridge=passage.corridor_width, **fit)
            narrow = passage.two_way_width if passage.takes_turns else 0.0
            if lanes:
                shaped = leave(shaped, shaped.follows, router.clearance, length=LINE_UP, **fit)
                wide = shaped.follows.copy()
                edges = np.flatnonzero(np.diff(np.concatenate([[False], wide, [False]]).astype(np.int8)))
                for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
                    if (shaped.width[a : min(a + 2, b)] < narrow).any():
                        wide[a:b] = False
                shaped = approach(shaped, wide, router.clearance, length=LINE_UP, prefer=prefer, **fit)
            if passage.takes_turns:
                beside = lane + radius + PASSING_GAP if lanes else 0.0
                shaped = approach(shaped, shaped.width < narrow, router.clearance, length=LINE_UP, lateral=beside, prefer=prefer, waits=True, **fit)
        unfit = {"axial": 0.0, "ends": 0.0} if trailing.active else {"axial": max(half - radius, 0.0), "ends": radius}
        shaped = thin(unspike(shaped, router.clearance, body=body, **unfit), narrow)
        self._shapes[agent_id] = (len(shaped.points), shaped)
        return shaped.points

    @staticmethod
    def _half_length(agent: Any, radius: float) -> float:  # noqa: ANN401 - a BaseAgent
        """How far the agent's body reaches ahead of and behind its middle: half its footprint (a wheelchair's 1.1 m), its
        `radius` where that is more (as `LocomotionExtension` lays the body out along its heading, `axial_offset`)."""
        locomotion = getattr(getattr(agent, "params", None), "locomotion", None)
        return max(radius, float(getattr(locomotion, "footprint_length", 0.0) or 0.0) / 2.0)

    @staticmethod
    def _cannot_sidestep(agent: Any) -> bool:  # noqa: ANN401 - a BaseAgent
        """Whether the agent moves along its heading only (`along_heading` kinematics): it cannot step aside or back off."""
        locomotion = getattr(getattr(agent, "params", None), "locomotion", None)
        return bool(getattr(locomotion, "active", False)) and getattr(locomotion, "kinematics", 0) == KINEMATICS.index("along_heading")

    @staticmethod
    def _shift_verified_many(router: Router, items: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], body: float) -> list[np.ndarray | None]:
        """Batched `_shift_verified`: move each `(points, dirs, shift)` keeping `body` clearance via `router._seg_clear`."""
        n_items = len(items)
        out: list[np.ndarray | None] = [None] * n_items
        active: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for idx, (pts, dirs, shift) in enumerate(items):
            s = shift.copy()
            s[0] = s[-1] = 0.0
            if len(pts) < 2 or not s.any():
                continue
            gap = np.diff(_along(pts))
            orig = np.diff(pts, axis=0)
            active.append((idx, pts, dirs, s, gap, orig, orig[:, 0] ** 2 + orig[:, 1] ** 2))
        for _ in range(4):
            if not active:
                break
            all_moved = [pts + s[:, None] * dirs for _, pts, dirs, s, _, _, _ in active]
            n_pts = sum(len(m) for m in all_moved)
            pt_stack = np.vstack(all_moved)
            s_stack = np.concatenate([s for _, _, _, s, _, _, _ in active])
            pt_tight = np.zeros(n_pts, dtype=bool)
            nz = s_stack > 0.0
            if nz.any():
                pt_tight[nz] = router.clearance(pt_stack[nz]) < body - VERIFY_EPS
            nz_segs = [(s[:-1] > 0.0) | (s[1:] > 0.0) for _, _, _, s, _, _, _ in active]
            a_list = [m[:-1][nz_s] for m, nz_s in zip(all_moved, nz_segs, strict=True) if nz_s.any()]
            b_list = [m[1:][nz_s] for m, nz_s in zip(all_moved, nz_segs, strict=True) if nz_s.any()]
            if a_list:
                A = np.vstack(a_list)
                B = np.vstack(b_list)
                nz_seg_d, _ = router._seg_clear(A, B, np.arange(len(A), dtype=np.int64), len(A), body)
            else:
                nz_seg_d = np.empty(0, dtype=np.float64)
            pt_b = 0
            seg_b = 0
            next_active = []
            for item_pos, item in enumerate(active):
                idx, pts, dirs, s, gap, orig, orig_sq = item
                np_i = len(pts)
                nz_s = nz_segs[item_pos]
                k_nz = int(nz_s.sum())
                m = all_moved[item_pos]
                seg = np.diff(m, axis=0)
                cut = np.zeros(np_i - 1, dtype=bool)
                if k_nz:
                    cut[nz_s] = nz_seg_d[seg_b : seg_b + k_nz] < body - VERIFY_EPS
                    seg_b += k_nz
                fold = (seg[:, 0] * orig[:, 0] + seg[:, 1] * orig[:, 1]) <= 0.1 * orig_sq
                bad = cut | fold
                tight = pt_tight[pt_b : pt_b + np_i].copy()
                tight[:-1] |= bad
                tight[1:] |= bad
                tight &= s > 0.0
                pt_b += np_i
                if not tight.any():
                    if s.any():
                        keep = np.ones(np_i, dtype=bool)
                        if np_i >= 3:
                            a, b = m[1:-1] - m[:-2], m[2:] - m[1:-1]
                            keep[1:-1] = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-6 * np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-12)
                        out[idx] = m[keep]
                    continue
                s = np.where(tight, 0.5 * s, s)
                s[s < 0.02] = 0.0
                for i in range(1, np_i):
                    s[i] = min(s[i], s[i - 1] + RAMP * gap[i - 1])
                for i in range(np_i - 2, -1, -1):
                    s[i] = min(s[i], s[i + 1] + RAMP * gap[i])
                if s.any():
                    next_active.append((idx, pts, dirs, s, gap, orig, orig_sq))
            active = next_active
        return out

    @classmethod
    def _shift_verified(cls, router: Router, points: np.ndarray, dirs: np.ndarray, shift: np.ndarray, body: float) -> np.ndarray | None:
        """Move `points` along `dirs` by `shift` keeping `body` clearance."""
        return cls._shift_verified_many(router, [(points, dirs, shift)], body)[0]

    def _keep_side(self, agent_id: int, router: Router, polyline: np.ndarray) -> np.ndarray:
        """Keep an agent that cannot step aside (`along_heading`) on its lane side through narrow stretches (`<= SIDE_WIDTH_HI`),
        tapering continuously at both the lower fit limit (`2 * radius + SIDE_ADULT + PASS_GAP`) and the upper width limit
        (`SIDE_WIDTH .. SIDE_WIDTH_HI`), without overshooting `radius + SIDE_GAP` from the wall on that side."""
        prefer = {"right": -1.0, "left": 1.0}.get(self._lane_side, 0.0)
        if prefer == 0.0 or len(polyline) < 2:
            return polyline
        radius = max(self._radius_of(agent_id), MIN_BODY_RADIUS)
        w_min = 2.0 * radius + SIDE_ADULT + PASS_GAP
        way = self._turn_way([Pose2D(x=float(x), y=float(y)) for x, y in polyline], SIDE_WIDTH_HI)
        stretches = [(narrow, width) for narrow, width in way.narrows if width > w_min and width < SIDE_WIDTH_HI]
        if not stretches:
            return polyline
        points, tangents = sample(polyline, TURN_STEP)
        at = _along(points)
        shift = np.zeros(len(points))
        for narrow, width in stretches:
            lo = min(max((width - w_min) / SIDE_LO_RAMP, 0.0), 1.0)
            hi = min(max((SIDE_WIDTH_HI - width) / (SIDE_WIDTH_HI - SIDE_WIDTH), 0.0), 1.0)
            full = max(width / 2.0 - radius - SIDE_GAP, 0.0) * min(lo, hi)
            if full <= 0.0:
                continue
            reach = np.maximum(np.maximum(narrow.start - SIDE_LEAD - at, at - narrow.end - SIDE_LEAD), 0.0)
            shift = np.maximum(shift, np.maximum(full - SIDE_RAMP * reach, 0.0))
        shift[0] = shift[-1] = 0.0
        if not shift.any():
            return polyline
        dirs = prefer * np.column_stack([-tangents[:, 1], tangents[:, 0]])
        d_side = self._cast(points, dirs, SIDE_WIDTH_HI)
        shift = np.minimum(shift, np.maximum(d_side - (radius + SIDE_GAP), 0.0))
        # the body keeps `SIDE_GAP` from every wall wherever the route moved, not only along the cast square to it (a route
        # that comes to the door at a slant would otherwise pass the jamb closer)
        moved = self._shift_verified(router, points, dirs, shift, radius + SIDE_GAP)
        return polyline if moved is None else moved

    def _from_here(self, router: Router, agent_id: int, agent_pos: Pose2D, polyline: np.ndarray) -> np.ndarray:
        """`polyline` starting where the agent stands instead of where the router moved its start off a wall: a walker in
        a lane stands closer to the wall than its route's clearance, and its new route must not begin with a step
        sideways. Kept as it is where the straight leg from the agent to the route's second point is not clear."""
        here = np.array([agent_pos.x, agent_pos.y], dtype=np.float64)
        if len(polyline) < 2 or (polyline[0] == here).all():
            return polyline
        body = max(self._radius_of(agent_id), MIN_BODY_RADIUS)
        direct = np.vstack([here, polyline[1:]])
        return direct if router._clear_many([direct[:2]])[0] >= body - VERIFY_EPS else polyline

    def _keep_way(self, agent_id: int, waypoints: list[Pose2D], extra: int) -> None:
        """Note the lane stretches and narrow stretches of a route just planned for an agent that takes passages by rule;
        `extra` is how many waypoints the plan put before the shaped route's own."""
        self._ways.pop(agent_id, None)
        manner = self._manners.get(agent_id)
        hit = self._shapes.pop(agent_id, None)
        if manner is None or hit is None or not manner[1].active:
            return
        passage, shaped = manner[1], hit[1]
        if hit[0] + extra != len(waypoints):
            return
        points = np.array([(w.x, w.y) for w in waypoints], dtype=np.float64)
        lane = np.concatenate([np.zeros(extra, dtype=bool), shaped.follows])
        width = np.concatenate([np.full(extra, np.inf), shaped.width])
        waits = np.concatenate([np.zeros(extra, dtype=bool), shaped.waits])
        at = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        narrows: list[Narrow] = []
        if passage.takes_turns:
            tight = width < passage.two_way_width
            edges = np.flatnonzero(np.diff(np.concatenate([[False], tight, [False]]).astype(np.int8)))
            done = 0
            for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
                start = float(at[a]) if a else -self._narrow_behind(points, passage.two_way_width)
                line = start - passage.hold_back
                stand = np.flatnonzero(waits[done:a])
                if len(stand):
                    line = min(line, float(at[done + stand[-1]]))
                done = b
                if b - a < 2:
                    pts, tangents = points[a : a + 1], np.array([[1.0, 0.0]])
                    if a + 1 < len(points):
                        leg = points[a + 1] - points[a]
                        tangents = (leg / max(float(np.hypot(*leg)), 1e-9))[None]
                else:
                    pts, tangents = sample(points[a:b])
                narrows.append(Narrow(start, float(at[b - 1]), line, pts, tangents))
        self._ways[agent_id] = Way(waypoints, points, at, lane, narrows)

    def _narrow_behind(self, points: np.ndarray, narrow: float) -> float:
        """How far the stretch narrower than `narrow` that a route starts in reaches back behind the route's start,
        along its first leg (`BACK_REACH` at most): where a walker that has to roll back out of it finds its mouth."""
        leg = points[1] - points[0]
        length = float(np.hypot(leg[0], leg[1]))
        if length <= 1e-9:
            return 0.0
        u = leg / length
        left = np.array([-u[1], u[0]])
        xs = np.arange(STEP, BACK_REACH + 1e-9, STEP)
        spots = points[0] - xs[:, None] * u
        width = self._cast(spots, np.repeat(left[None], len(xs), 0), narrow) + self._cast(spots, np.repeat(-left[None], len(xs), 0), narrow)
        blocked = self._cast(points[:1], -u[None], BACK_REACH)[0]
        wide = np.flatnonzero((width >= narrow) | (xs >= blocked))
        return float(xs[wide[0]] - STEP) if len(wide) else BACK_REACH

    def _drive(self, agents: list, goals: dict[int, Pose2D]) -> None:
        """Steer the walkers that keep lanes or take turns (`passage`) along their routes, and say which of them wait.

        Each steers at a point up to `LOOK_AHEAD` on along its route (`Way.look`). Where its route keeps a lane, its heading follows that point (`PassageCommand.lane`). Before a
        stretch narrower than its `two_way_width` it claims the stretch once within `LINE_UP` of it,
        and holds `hold_back` before it (beside the mouth where its approach leads there) while a walker of this kind is in the stretch the other way, or one waiting at the other
        end claimed it before any of those waiting at its own end. Two that met inside: the one that came less far rolls
        back behind its hold line. Behind another of its kind it queues (`_queue`)."""
        present = {a.state.agent_id: a for a in agents}
        seen: dict[int, tuple[Way, float, Narrow | None, str, float]] = {}
        for aid in list(self._ways):
            way, manner, entry = self._ways[aid], self._manners.get(aid), self._path_cache.get(aid)
            if aid not in present or manner is None or entry is None or entry[1] is not way.waypoints:
                del self._ways[aid]
                continue
            passage, half = manner[1], manner[2]
            idx = min(entry[3], len(way.points) - 2)
            pose = present[aid].state.pose
            leg = way.points[idx + 1] - way.points[idx]
            length = float(np.hypot(leg[0], leg[1]))
            along = 0.0 if length <= 1e-9 else min(max(((pose.x - way.points[idx, 0]) * leg[0] + (pose.y - way.points[idx, 1]) * leg[1]) / length, 0.0), length)
            s = float(way.at[idx]) + along
            if aid in goals:
                x, y = way.look(s, pose.x, pose.y)
                goals[aid] = Pose2D(x=x, y=y, theta=goals[aid].theta)
            narrow = next((n for n in way.narrows if n.end + half > s), None) if passage.takes_turns else None
            phase, line = "far", 0.0
            if narrow is not None:
                line = narrow.line
                phase = "inside" if s > line + HOLD_SLACK else "near" if s >= narrow.start - LINE_UP else "far"
            if phase == "far":
                self._claims.pop(aid, None)
            else:
                assert narrow is not None
                ex, ey = way.point(narrow.start)
                claim = self._claims.get(aid)
                if claim is None or math.hypot(claim[0] - ex, claim[1] - ey) > 1.0:
                    self._claims[aid] = (ex, ey, self._tick)
            seen[aid] = (way, s, narrow, phase, line)
            self._commands[aid] = PassageCommand(lane=bool(way.lane[idx] and way.lane[idx + 1]))
        self._claims = {aid: claim for aid, claim in self._claims.items() if aid in seen}

        busy = [aid for aid, (_, _, _, phase, _) in seen.items() if phase != "far"]
        against: dict[int, list[int]] = {aid: [] for aid in busy}
        beside: dict[int, list[int]] = {aid: [aid] for aid in busy}
        for i, a in enumerate(busy):
            for b in busy[i + 1 :]:
                reach = max(self._manners[a][1].two_way_width, self._manners[b][1].two_way_width)
                met = self._meet(seen[a][2], seen[b][2], reach)
                for one, other in ((a, b), (b, a)):
                    if met < 0:
                        against[one].append(other)
                    elif met > 0:
                        beside[one].append(other)
        back = set()
        for aid in busy:
            _, s, _, phase, line = seen[aid]
            if phase != "inside":
                continue
            for other in against[aid]:
                if seen[other][3] == "inside" and (s - line, -aid) < (seen[other][1] - seen[other][4], -other):
                    back.add(aid)
        limits: dict[int, float] = {}
        for aid in busy:
            _, _, _, phase, line = seen[aid]
            hold = aid in back
            if phase == "near":
                ours = min((self._claims[o][2], o) for o in beside[aid] if seen[o][3] == "near")
                hold = any((seen[o][3] == "inside" and o not in back) or (seen[o][3] == "near" and (self._claims[o][2], o) < ours) for o in against[aid])
            if hold:
                limits[aid] = line
        for aid, arc in self._queue(present, seen).items():
            limits[aid] = min(limits.get(aid, math.inf), arc)
        for aid, arc in limits.items():
            way = seen[aid][0]
            x, y = way.point(arc)
            ux, uy = way.direction(max(arc - 1e-6, 0.0))
            self._commands[aid] = PassageCommand(lane=self._commands[aid].lane, hold=(x, y, ux, uy), back=aid in back)

    def _turn_way(self, waypoints: list[Pose2D], limit: float, half: float = 0.0) -> TurnWay:
        """`waypoints` measured for stretches narrower than `limit`: at points `TURN_STEP` apart, the narrowest chord
        through each within `TURN_TILT` of square to the route (a door crossed at a slant is no wider than its width).
        `half` is how far its walker's body reaches behind its middle along the route (half its length; its radius where
        that is more, as it is where `half` is not given)."""
        points = np.array([(w.x, w.y) for w in waypoints], dtype=np.float64).reshape(-1, 2)
        at = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        if len(points) < 2 or at[-1] <= 1e-9:
            return TurnWay(waypoints, points, at, [])
        spots, tangents = sample(points, TURN_STEP)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(spots, axis=0).T))])
        normal = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        width = self._chords(spots, normal, limit)
        tight = width < limit
        edges = np.flatnonzero(np.diff(np.concatenate([[False], tight, [False]]).astype(np.int8)))
        # two with no room between them to wait for the second are one: its hold line lies in the first, where the walker
        # is no longer held, so it would step back and forth between the two for good. A wheelchair at that line still
        # has its back in the first: it waits there in the way out of the first and into the second. The room is
        # measured between where the two end, not between the spots: those lie up to `TURN_STEP` within them, where
        # along the route they fall, so two the same distance apart were one stretch or two by where the walker stood
        body = max((limit - WIDEST_BODY - PASS_GAP) / 2.0, MIN_BODY_RADIUS)
        room = TURN_HOLD + max(body, half)
        heads, tails = edges[::2], edges[1::2]
        gaps = self._tight_from(spots, normal, s, heads[1:] - 1, limit, False) - self._tight_from(spots, normal, s, tails[:-1] - 1, limit, True) if len(heads) > 1 else np.zeros(0)
        spans: list[tuple[int, int]] = []
        for k, (a, b) in enumerate(zip(heads.tolist(), tails.tolist(), strict=True)):
            if spans and float(gaps[k - 1]) < room:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
        narrows = []
        for a, b in spans:
            start = float(s[a]) if a else -self._narrow_behind(points, limit)
            line = start - TURN_HOLD
            narrows.append((Narrow(start, float(s[b - 1]), line, spots[a:b], tangents[a:b], self._steps_back(points, line, body)), float(width[a:b].min())))
        return TurnWay(waypoints, points, at, narrows)

    def _chords(self, spots: np.ndarray, normal: np.ndarray, limit: float) -> np.ndarray:
        """Per spot the narrowest chord through it within `TURN_TILT` of `normal` (square to the route), and at most its
        width between free wall ends (`_jamb_width`), as `_turn_way` measures a route."""
        width = self._cast(spots, normal, TURN_FAR) + self._cast(spots, -normal, TURN_FAR)
        slant = np.flatnonzero(width < 2.0 * limit)
        for tilt in TURN_TILT[1:]:
            if not len(slant):
                break
            c, si = math.cos(tilt), math.sin(tilt)
            d = np.column_stack([c * normal[slant, 0] - si * normal[slant, 1], si * normal[slant, 0] + c * normal[slant, 1]])
            width[slant] = np.minimum(width[slant], self._cast(spots[slant], d, TURN_FAR) + self._cast(spots[slant], -d, TURN_FAR))
        ends = self._free_ends()
        if len(ends):
            width = np.minimum(width, self._jamb_width(spots, normal, ends, limit))
        return width

    def _tight_from(self, spots: np.ndarray, normal: np.ndarray, s: np.ndarray, i: np.ndarray, limit: float, inside: bool) -> np.ndarray:
        """Where along the route a stretch narrower than `limit` ends between spots `i` and `i + 1` (`inside`: spot `i`
        is in it and `i + 1` is not; else the other way round): halved `TURN_REFINE` times along the leg between them,
        measured as `_chords` does at the spots (the normal of spot `i`, whose leg that is)."""
        lo, hi = np.zeros(len(i)), np.ones(len(i))
        if not len(i):
            return lo
        step = spots[i + 1] - spots[i]
        for _ in range(TURN_REFINE):
            mid = (lo + hi) / 2.0
            narrow = self._chords(spots[i] + mid[:, None] * step, normal[i], limit) < limit
            within = narrow if inside else ~narrow
            lo, hi = np.where(within, mid, lo), np.where(within, hi, mid)
        return s[i] + (lo + hi) / 2.0 * (s[i + 1] - s[i])

    def _steps_back(self, points: np.ndarray, line: float, body: float) -> bool:
        """Whether a walker of radius `body` can step back to the hold line `line` metres along the route `points`. One
        behind the route's start is where no route leads: it may lie beyond a wall, or in one."""
        if line >= 0.0:
            return True
        assert self._router is not None
        leg = points[1] - points[0]
        u = leg / max(float(np.hypot(leg[0], leg[1])), 1e-9)
        spot = points[0] + line * u
        return bool(self._cast(points[:1], -u[None], -line)[0] >= -line and self._router.clearance(spot[None])[0] >= body)

    def _backs_out(self, way: TurnWay, narrow: Narrow, x: float, y: float, radius: float) -> bool:
        """Whether a walker that moves along its heading only, standing at (x, y) inside `narrow`, can roll back to its hold
        line: it reverses straight to the line's point on its route (`LocomotionExtension._reverse_heading`), so that way
        must be clear of the walls and furniture by its body, `radius`, or by what it has where it stands if that is
        less (a body pressed against a wall backs away from it). Where it is not, it cannot step back (`Narrow.retreat`)."""
        assert self._router is not None
        here = np.array([[x, y]], dtype=np.float64)
        hx, hy, _, _ = self._way_at(way, narrow.line)
        need = min(radius, float(self._router.clearance(here)[0]))
        clear = float(self._router._seg_clear(here, np.array([[hx, hy]]), np.zeros(1, dtype=np.int64), 1, need)[0][0])
        return clear >= need - VERIFY_EPS

    def _free_ends(self) -> np.ndarray:
        """The wall ends no other wall meets, at least `2 * MIN_BODY_RADIUS` from any other wall (the jambs of doors and
        openings in walls without thickness; a break in a wall too small for anyone to pass is none), (n, 2)."""
        if self._free is not None and self._free[0] is self._wall_segments:
            return self._free[1]
        segs = np.array(self._wall_segments, dtype=np.float64).reshape(-1, 4)
        segs = segs[np.hypot(*(segs[:, 2:] - segs[:, :2]).T) > TOL]
        ends = np.concatenate([segs[:, :2], segs[:, 2:]])
        owner = np.concatenate([np.arange(len(segs)), np.arange(len(segs))])
        _, at, count = np.unique(np.round(ends / TOL).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        free = []
        for k in np.flatnonzero(count[at.reshape(-1)] == 1).tolist():
            d, _ = _pt_seg(ends[k][None], segs[:, :2], segs[:, 2:])
            d[owner[k]] = np.inf
            if not (d < 2.0 * MIN_BODY_RADIUS).any():
                free.append(ends[k])
        self._free = (self._wall_segments, np.array(free, dtype=np.float64).reshape(-1, 2))
        return self._free[1]

    def _jamb_width(self, spots: np.ndarray, normal: np.ndarray, ends: np.ndarray, limit: float) -> np.ndarray:
        """How narrow the route is at each of `spots` beside a free wall end within `limit` of it: on each side of the
        route, the way to the nearest such end in sight within the widest `TURN_TILT` of the side's normal, or on a side
        without one to the nearest wall along the `TURN_TILT` rays; inf where neither side has such an end.

        A door in a wall without thickness (the arena-world walls are lines) has no chord through a point beside it that
        ends on walls at both ends, so the rays of `_turn_way` find it no narrower than the rooms it joins."""
        width = np.full(len(spots), np.inf)
        reach = np.hypot(spots[:, None, 0] - ends[None, :, 0], spots[:, None, 1] - ends[None, :, 1])
        si, ei = np.nonzero(reach < limit)
        if not len(si):
            return width
        dist = reach[si, ei]
        u = (ends[ei] - spots[si]) / dist[:, None]
        seen = self._cast(spots[si], u, dist - 1e-3) >= dist - 1e-3 - 1e-9
        along = (u * normal[si]).sum(axis=1)
        cone = math.cos(max(abs(t) for t in TURN_TILT)) - 1e-9
        side = np.full((len(spots), 2), np.inf)
        for k, sign in enumerate((1.0, -1.0)):
            mine = seen & (sign * along >= cone)
            np.minimum.at(side[:, k], si[mine], dist[mine])
        has = np.isfinite(side)
        one = np.logical_or(has[:, 0], has[:, 1])
        rows, k = np.nonzero(one[:, None] & ~has)
        if len(rows):
            n = normal[rows] * np.where(k == 0, 1.0, -1.0)[:, None]
            c, s = np.cos(TURN_TILT), np.sin(TURN_TILT)
            dirs = np.stack([c[:, None] * n[None, :, 0] - s[:, None] * n[None, :, 1], s[:, None] * n[None, :, 0] + c[:, None] * n[None, :, 1]], axis=-1)
            hits = self._cast(np.tile(spots[rows], (len(TURN_TILT), 1)), dirs.reshape(-1, 2), TURN_FAR).reshape(len(TURN_TILT), -1)
            side[rows, k] = hits.min(axis=0)
        width[one] = side[one].sum(axis=1)
        return width

    @staticmethod
    def _same_tail(old: list[Pose2D], new: list[Pose2D]) -> bool:
        """Whether `new` runs on along `old` from its second point to the end, as the straight legs a walker takes to its
        target are rebuilt from where it stands at every `compute`."""
        k = len(new) - 1
        if k < 1 or len(old) < k:
            return False
        return all(a.x == b.x and a.y == b.y for a, b in zip(old[len(old) - k :], new[1:], strict=True))

    @staticmethod
    def _along_way(way: TurnWay, x: float, y: float) -> float:
        """How far along `way` the point closest to (x, y) lies [m]."""
        a, b = way.points[:-1], way.points[1:]
        leg = b - a
        length2 = np.maximum((leg**2).sum(axis=1), 1e-12)
        u = np.clip(((x - a[:, 0]) * leg[:, 0] + (y - a[:, 1]) * leg[:, 1]) / length2, 0.0, 1.0)
        d = np.hypot(a[:, 0] + u * leg[:, 0] - x, a[:, 1] + u * leg[:, 1] - y)
        k = int(np.argmin(d))
        return float(way.at[k] + u[k] * math.sqrt(length2[k]))

    def _take_turns(self, agents: list, high_level_commands: dict, goals: dict[int, Pose2D]) -> None:
        """Narrow passages one direction at a time for every navigating walker without a `passage` block.

        A stretch of a walker's route narrower than its body, `WIDEST_BODY` and `PASS_GAP` is one it may have to take by
        turns. Two walkers whose such stretches are one passage taken in opposite directions (`_meet`), and
        narrower there than their two bodies and `PASS_GAP`, do not both go in. The walkers whose stretches meet form one
        passage (`_turn_passage`), and one end of it has it at a time (`_serve`): within `LINE_UP` of the stretch a walker
        of the other end, or one while someone coming the other way is inside, holds `TURN_HOLD` before it, in line
        beside the mouth with the others of its end in the order they came. A walker's place in that order (its claim)
        dates from when it first came within `LINE_UP` and lasts while its route leads through the stretch, also where the
        crowd pushed it back. Two that met inside: the one that came less far rolls back behind its hold line, or the
        other where that one has its back to a wall (`Narrow.retreat`). One whose route starts in the stretch with its back
        to a wall, and that still stands at its start out of the way of those coming the other way, has not gone in: it
        waits its turn where it stands. A walker that stood `TURN_STUCK_S` without being held keeps no one waiting.
        Without this rule two streams that meet in a passage narrower than two bodies press against each other, and the
        walkers behind keep pressing in from both ends, so neither front can give way."""
        navigating = {aid for aid, cmd in high_level_commands.items() if isinstance(cmd, HighLevelCommand) and cmd.type == CommandType.NAVIGATE}
        present = {a.state.agent_id: a for a in agents}
        for aid in [a for a in self._turn_ways if a not in present]:
            del self._turn_ways[aid]
        self._turn_out = {aid: narrow for aid, narrow in self._turn_out.items() if aid in present}
        seen: dict[int, tuple[float, float, Narrow, float, str]] = {}
        ahead: dict[int, np.ndarray] = {}
        for aid, agent in present.items():
            manner = self._manners.get(aid)
            entry = self._path_cache.get(aid)
            if aid not in navigating or entry is None or (manner is not None and manner[1] is not None and manner[1].takes_turns):
                self._turn_ways.pop(aid, None)
                self._turn_out.pop(aid, None)
                continue
            radius = max(self._radius_of(aid), MIN_BODY_RADIUS)
            half = self._half_length(agent, radius)
            way = self._turn_ways.get(aid)
            if way is None or (way.waypoints is not entry[1] and not self._same_tail(way.waypoints, entry[1])):
                way = self._turn_way(entry[1], 2.0 * radius + WIDEST_BODY + PASS_GAP, half)
            self._turn_ways[aid] = way
            if not way.narrows:
                continue
            pose = agent.state.pose
            s = self._along_way(way, pose.x, pose.y)
            # it is out of a stretch once its whole body is (the back of a wheelchair too), and in it again only once it is
            # `HOLD_SLACK` further back: one held at the hold line of the next stretch, which may lie just beyond the
            # first, is not taken into the first and out of it by turns as those around it jostle it, released in the
            # one and held in the other for good
            out = self._turn_out.get(aid)
            last = next((i for i, (n, _) in enumerate(way.narrows) if n is out), -1)
            k = next((i for i, (n, _) in enumerate(way.narrows) if n.end + half - (HOLD_SLACK if i <= last else 0.0) > s), len(way.narrows))
            self._turn_out[aid] = way.narrows[k - 1][0] if k else None
            if k == len(way.narrows):
                continue
            narrow, width = way.narrows[k]
            ahead[aid] = narrow.points[0]
            mouth_key = (round(float(narrow.points[0, 0])), round(float(narrow.points[0, 1])))
            q_depth = self._turn_queue_depth.get(mouth_key, 0)
            reach = min(LINE_UP + max(0, q_depth - 3) * (2.0 * radius + PASS_GAP + 0.15), 18.0)
            if s > narrow.line + HOLD_SLACK:
                phase = "inside"
            elif s >= narrow.start - reach:
                phase = "near"
            else:
                continue
            if phase == "inside" and narrow.retreat and self._cannot_sidestep(agent) and not self._backs_out(way, narrow, pose.x, pose.y, radius):
                narrow = attrs.evolve(narrow, retreat=False)
            seen[aid] = (s, radius, narrow, width, phase)
        tick = self._tick
        for aid in [a for a in self._turn_moved if a not in present]:
            del self._turn_moved[aid]
        raw_stalled: set[int] = set()
        for aid in seen:
            pose = present[aid].state.pose
            moved = self._turn_moved.get(aid)
            if moved is None or math.hypot(pose.x - moved[0], pose.y - moved[1]) > STALL_M or aid in self._turn_held:
                self._turn_moved[aid] = (pose.x, pose.y, tick)
            elif (tick - moved[2]) * self._dt >= TURN_STUCK_S:
                raw_stalled.add(aid)
        # a walker's place in the order of its passage: from when it first came within `LINE_UP`, for as long as its route
        # leads through the same stretch (a crowd that pushes it back does not cost it its place)
        claims: dict[int, tuple[float, float, int]] = {}
        for aid, mouth in ahead.items():
            claim = self._turn_claims.get(aid)
            if claim is not None and math.hypot(claim[0] - mouth[0], claim[1] - mouth[1]) <= TURN_SAME:
                claims[aid] = claim
            elif aid in seen:
                claims[aid] = (float(mouth[0]), float(mouth[1]), tick)
        self._turn_claims = claims
        busy = list(seen)
        against: dict[int, list[int]] = {aid: [] for aid in busy}
        group = {aid: aid for aid in busy}

        def root(a: int) -> int:
            while group[a] != a:
                group[a] = group[group[a]]
                a = group[a]
            return a

        for i, a in enumerate(busy):
            for b in busy[i + 1 :]:
                sa, sb = seen[a], seen[b]
                width = min(sa[3], sb[3])
                met = self._meet(sa[2], sb[2], max(width, 2.0 * (sa[1] + sb[1])))
                if met != 0:
                    group[root(a)] = root(b)
                if met < 0 and width < 2.0 * (sa[1] + sb[1]) + PASS_GAP:
                    against[a].append(b)
                    against[b].append(a)
        ways_out: dict[int, tuple[np.ndarray, float, np.ndarray]] = {}

        def way_out(o: int) -> tuple[np.ndarray, float, np.ndarray]:
            if o not in ways_out:
                tw = self._turn_ways[o]
                ways_out[o] = (self._way_out(tw, seen[o][0], seen[o][2]), seen[o][1], tw.points[-1])
            return ways_out[o]

        # A walker whose route starts in the stretch (it got up at a desk beside an aisle, or planned anew in it) did not
        # come in at either end, and where it cannot step back behind its hold line (`Narrow.retreat`) it counted as
        # inside with its back to a wall: everyone coming the other way rolled back out for it, however far in. While it
        # still stands where its route starts (within `HOLD_SLACK`) and leaves those coming the other way room to pass it
        # (`_leaves_room`), it has not taken the passage: it waits its turn there, as one of its end at the mouth does.
        # Where it stands in their way (at the counter they come to, across the aisle) it is inside, and they wait for it.
        aside: set[int] = set()
        for aid in busy:
            s, radius, narrow, width, phase = seen[aid]
            if phase != "inside" or narrow.retreat or narrow.start > 0.0 or s > HOLD_SLACK or not against[aid]:
                continue
            here = self._turn_ways[aid].points[0]
            if all(self._leaves_room(here, radius, *way_out(o)) for o in against[aid]):
                aside.add(aid)
                seen[aid] = (s, radius, narrow, width, "near")
        # Distinguish a walker standing alone inside for another reason (`stuck`) from one jammed face-to-face (< 2.0 m)
        # against an opposing contender at a narrow doorway mouth: releasing both ends at once on a mouth jam plugs the door.
        stuck: set[int] = set()
        mouth_jammed: set[int] = set()
        for aid in raw_stalled:
            pa = present[aid].state.pose
            if any(math.hypot(pa.x - present[o].state.pose.x, pa.y - present[o].state.pose.y) < 2.0 for o in against[aid]):
                mouth_jammed.add(aid)
            else:
                stuck.add(aid)
        passages: dict[int, list[int]] = {}
        for aid in busy:
            passages.setdefault(root(aid), []).append(aid)
        way_of: dict[int, int] = {}
        passage_of: dict[int, TurnPassage] = {}
        for r_id, members in passages.items():
            passage = self._turn_passage(members, seen, tick)
            passage_of[r_id] = passage
            ref = np.array([passage.ux, passage.uy])
            for aid in members:
                narrow = seen[aid][2]
                way_of[aid] = 1 if float(narrow.tangents[len(narrow.tangents) // 2] @ ref) >= 0.0 else -1
        back: set[int] = set()
        for r_id, members in passages.items():
            prev_serving = passage_of[r_id].serving
            for aid in members:
                s, _, narrow, _, phase = seen[aid]
                if phase != "inside":
                    continue
                span = max(narrow.end - narrow.start, 0.8)
                for other in against[aid]:
                    so = seen[other]
                    if so[4] != "inside" or other in stuck:
                        continue
                    if not narrow.retreat or not so[2].retreat:
                        if narrow.retreat:
                            back.add(aid)
                        continue
                    if prev_serving != 0 and way_of[aid] != way_of[other]:
                        if way_of[aid] != prev_serving and s < narrow.start + 0.75 * span:
                            back.add(aid)
                            continue
                        if way_of[other] != prev_serving and so[0] < so[2].start + 0.75 * max(so[2].end - so[2].start, 0.8):
                            continue
                    if (s - narrow.line, -aid) < (so[0] - so[2].line, -other):
                        back.add(aid)
        serving: dict[int, int] = {}
        active_turn: dict[int, bool] = {}
        rolled: set[int] = set()
        for r_id, members in passages.items():
            passage = passage_of[r_id]
            contested = [a for a in members if against[a]]
            # If the serving end is face-to-face jammed at the mouth for TURN_STUCK_S while the opposing end has contenders,
            # hand the turn cleanly to the opposing end and roll the jammed threshold walker back behind its hold line.
            if passage.serving != 0 and any(a in mouth_jammed and way_of[a] == passage.serving for a in contested) and any(way_of[a] == -passage.serving and a not in stuck for a in contested):
                for a in contested:
                    if a in mouth_jammed and way_of[a] == passage.serving:
                        pose = present[a].state.pose
                        self._turn_moved[a] = (pose.x, pose.y, tick)
                        if seen[a][4] == "inside" and seen[a][2].retreat:
                            back.add(a)
                passage.serving = -passage.serving
                passage.since = tick
                opp = [(claims[a][2], a) for a in contested if way_of[a] == passage.serving and a not in stuck and a not in back]
                passage.first = min(opp)[1] if opp else -1
            else:
                self._serve(passage, contested, seen, claims, way_of, back, stuck, tick)
            # One of the other end inside, face to face for TURN_STUCK_S with one of the end that has the passage (which
            # waits for it to come out, so neither moves): it rolls back behind its hold line, as the jammed walker of the
            # serving end does above, and keeps rolling back until it is out (or its end has the passage again), so that
            # the end that has the passage goes. One that cannot step back (`Narrow.retreat`) keeps no one waiting, as
            # one stuck for another reason.
            for a in contested:
                if (a in mouth_jammed or a in self._turn_rolled) and passage.serving not in (0, way_of[a]) and seen[a][4] == "inside":
                    if not seen[a][2].retreat:
                        stuck.add(a)
                        continue
                    if a in mouth_jammed:
                        pose = present[a].state.pose
                        self._turn_moved[a] = (pose.x, pose.y, tick)
                    back.add(a)
                    rolled.add(a)
            has_active = passage.serving != 0 and any(a not in stuck for a in contested)
            for aid in members:
                serving[aid] = passage.serving
                active_turn[aid] = has_active
        # one of the end that does not have the passage whom the crowd behind pushed past its hold line, into the mouth
        # threshold, rolls back behind the line: it neither keeps the other end waiting nor stands in its way out
        for aid in busy:
            s, _, narrow, _, phase = seen[aid]
            thresh = min(narrow.start + 0.35, narrow.end) if narrow.end > narrow.start else narrow.start + 0.25
            if phase == "inside" and narrow.retreat and s < thresh and serving[aid] not in (0, way_of[aid]) and (any(o not in stuck for o in against[aid]) or active_turn.get(aid, False)):
                back.add(aid)
        held: set[int] = set()
        for aid in busy:
            phase = seen[aid][4]
            hold = aid in back
            if phase == "near":
                if against[aid]:
                    # the end that does not have the passage waits, as does one while someone of the other end is inside
                    hold = way_of[aid] != serving[aid] or any(o not in stuck and seen[o][4] == "inside" and o not in back for o in against[aid])
                elif active_turn.get(aid, False) and way_of[aid] != serving[aid]:
                    # Same-end adults behind/beside a held wheelchair at a 1.2 m door also wait their end's turn
                    hold = True
            if hold:
                held.add(aid)
        # the waiting walkers of one end stand in line beside the mouth in the order they came, so that those coming out pass
        order = sorted((a for a in held if a not in back and a not in aside), key=lambda a: (round(claims[a][0], 0), round(claims[a][1], 0), claims[a][2], a))
        place: dict[int, int] = {}
        new_depths: dict[tuple[int, int], int] = {}
        for a in order:
            mouth = (int(round(claims[a][0], 0)), int(round(claims[a][1], 0)))
            place[a] = new_depths.get(mouth, 0)
            new_depths[mouth] = place[a] + 1
        self._turn_queue_depth = new_depths
        for aid in held:
            s, radius, narrow, width, _ = seen[aid]
            way = self._turn_ways[aid]
            if aid in back:
                x, y, ux, uy = self._way_at(way, narrow.line)
            elif aid in aside:
                x, y, ux, uy = self._way_at(way, 0.0)
            else:
                # the ones it waits for: those coming the other way that it cannot pass in the stretch, or (one held for
                # its end's turn behind one of its end that cannot) all coming the other way in the passage
                awaited = against[aid] or [o for o in passages[root(aid)] if way_of[o] != way_of[aid]]
                x, y, ux, uy = self._wait_spot(way, narrow, width, radius, place[aid], [way_out(o)[:2] for o in awaited])
                if aid in goals:
                    goals[aid] = Pose2D(x=x, y=y, theta=goals[aid].theta)
            self._commands[aid] = PassageCommand(hold=(x, y, ux, uy), back=aid in back)
        self._turn_held = held
        self._turn_rolled = rolled

    def _turn_passage(self, members: list[int], seen: dict, tick: int) -> TurnPassage:
        """The passage the narrow stretches of `members` belong to: the one of the last call within `TURN_SAME` of them, or
        a new one where none is. Passages no call saw for a second are forgotten."""
        self._turn_passages = [p for p in self._turn_passages if (tick - p.seen) * self._dt <= 1.0]
        mids = np.array([seen[a][2].points[len(seen[a][2].points) // 2] for a in members])
        best, gap = None, TURN_SAME
        for passage in self._turn_passages:
            d = float(np.hypot(mids[:, 0] - passage.x, mids[:, 1] - passage.y).min())
            if d <= gap:
                best, gap = passage, d
        if best is None:
            narrow = seen[members[0]][2]
            t = narrow.tangents[len(narrow.tangents) // 2]
            best = TurnPassage(float(mids[0, 0]), float(mids[0, 1]), float(t[0]), float(t[1]), seen=tick)
            self._turn_passages.append(best)
        best.seen = tick
        return best

    def _serve(self, passage: TurnPassage, contested: list[int], seen: dict, claims: dict, way_of: dict[int, int], back: set[int], stuck: set[int], tick: int) -> None:
        """Which end of `passage` has it, from the walkers that cannot pass someone coming the other way (`contested`).

        The end whose first walker came first gets it, and keeps it while its walkers come; the other end gets it once
        this end has none left before or in the passage, or once its first walker has waited `TURN_YIELD_S` (counted from
        when this end got the passage) and the walker this end got it for went in (or stood `TURN_STUCK_S`). Those of
        this end already inside come out first. Without the last condition a slow walker (a wheelchair user waiting
        beside the mouth while faster walkers of its end go first) can miss every turn of its end."""
        first: dict[int, tuple[int, int]] = {}
        inside: set[int] = set()
        for aid in contested:
            if aid in stuck or aid in back:
                continue
            if seen[aid][4] == "inside" and seen[aid][0] >= seen[aid][2].start:
                inside.add(way_of[aid])
            else:
                first[way_of[aid]] = min(first.get(way_of[aid], (tick, aid)), (claims[aid][2], aid))
        if passage.serving not in first and passage.serving not in inside:
            passage.serving = next(iter(inside)) if len(inside) == 1 else min(first, key=lambda d: (first[d], d)) if first else 0
            passage.since = tick
            passage.first = first[passage.serving][1] if passage.serving in first else -1
        elif -passage.serving in first and (tick - max(first[-passage.serving][0], passage.since)) * self._dt >= TURN_YIELD_S and not any(aid == passage.first and seen[aid][4] == "near" for aid in contested if aid not in stuck and aid not in back):
            passage.serving = -passage.serving
            passage.since = tick
            passage.first = first[passage.serving][1]

    @staticmethod
    def _way_at(way: TurnWay, arc: float) -> tuple[float, float, float, float]:
        """The point `arc` metres along `way` (on its first leg's line behind the start where `arc` < 0) and the route's
        unit direction there."""
        k = int(np.clip(np.searchsorted(way.at, max(arc, 0.0), side="right") - 1, 0, len(way.points) - 2))
        leg = way.points[k + 1] - way.points[k]
        length = max(float(np.hypot(leg[0], leg[1])), 1e-9)
        ux, uy = float(leg[0] / length), float(leg[1] / length)
        if arc < 0.0:
            return float(way.points[0, 0] + arc * ux), float(way.points[0, 1] + arc * uy), ux, uy
        return float(np.interp(arc, way.at, way.points[:, 0])), float(np.interp(arc, way.at, way.points[:, 1])), ux, uy

    @staticmethod
    def _way_out(way: TurnWay, s: float, narrow: Narrow) -> np.ndarray:
        """The route of a walker `s` metres along `way`, from there through the rest of `narrow` and `LINE_UP` beyond it
        (where those waiting for it to come out stand, `_wait_spot`), (n, 2)."""
        end = min(narrow.end + LINE_UP, float(way.at[-1]))
        lo = min(max(s, 0.0), end)
        at = np.concatenate([[lo], way.at[(way.at > lo) & (way.at < end)], [end]])
        return np.column_stack([np.interp(at, way.at, way.points[:, 0]), np.interp(at, way.at, way.points[:, 1])])

    def _leaves_room(self, here: np.ndarray, radius: float, out: np.ndarray, other: float, target: np.ndarray) -> bool:
        """Whether a walker of `radius` standing at `here` leaves room for one of radius `other` on its way `out`
        (`_way_out`) to `target`: that way does not end where it stands (within their two bodies), and passes it by
        their two bodies and `PASS_GAP`, or the floor beside its body towards the way is the other's body and `PASS_GAP`
        wide (as two pass each other where a stretch is their two bodies and `PASS_GAP` wide)."""
        if math.hypot(target[0] - here[0], target[1] - here[1]) < radius + other:
            return False
        need = 2.0 * other + PASS_GAP
        d, t = _pt_seg(here[None], out[:-1], out[1:])
        k = int(np.argmin(d))
        if float(d[k]) >= radius + other + PASS_GAP:
            return True
        near = out[k] + float(t[k]) * (out[k + 1] - out[k])
        if float(d[k]) > 1e-6:
            across = ((near - here) / float(d[k]))[None]
        else:
            leg = out[k + 1] - out[k]
            n = np.array([-leg[1], leg[0]]) / max(float(np.hypot(leg[0], leg[1])), 1e-9)
            across = np.array([n, -n])
        room = self._cast(np.repeat(here[None], len(across), 0), across, radius + need) - radius
        return bool(room.max() >= need - VERIFY_EPS)

    def _wait_spot(self, way: TurnWay, narrow: Narrow, width: float, radius: float, place: int, ways: Sequence[tuple[np.ndarray, float]] = ()) -> tuple[float, float, float, float]:
        """Where a walker waits for its turn, `place` walkers from the mouth: `TURN_HOLD` and one body plus `PASS_GAP`
        per walker ahead of it before the stretch, beside the line through the mouth on the lane side (the other side, or
        clamped inside the room walls when the queue exceeds the room depth), and the route's direction there.

        Beside the line, so that the walker it waits for passes it on its way out: a spot its body fits in and gets to
        from the line, and that keeps its body clear of the way out of each walker it waits for (`ways`: each one's route
        out of the stretch and on, `_way_out`, and its radius) by `PASS_GAP`. Beside its own line is not enough: one that
        comes out and turns (a wheelchair turning south-east out of a door onto the spot beside the line of one that
        waits to go west) runs into it, and both stand. Where neither side has such a spot (a doorway, a pinch between
        furniture) it waits further back along its route, one place at a time up to `LINE_UP` before the stretch, at the
        first spot beside the line; where there is none within that, at the first spot beside the line its body fits in
        though in a way out, and only where there is none of those either does it wait on the line."""
        assert self._router is not None
        step = 2.0 * radius + PASS_GAP
        raw_arc = narrow.start - TURN_HOLD - place * step
        side = 1.0 if self._lane_side == "left" else -1.0
        lateral = width / 2.0 + radius + PASSING_GAP
        need = radius + LANE_WALL_GAP

        # Always try raw_arc first (preserves exact queue ordering in open halls even when raw_arc < 0), then further back
        # where the floor beside the line does not reach, falling back to clamped in-room arcs only when raw_arc projects
        # past a room wall.
        arcs = [(raw_arc, False)]
        back = raw_arc - step
        while back >= narrow.start - LINE_UP - 1e-9:
            arcs.append((back, False))
            back -= step
        clamped = max(0.0, min(narrow.start - TURN_HOLD, float(way.at[-1])))
        if abs(clamped - raw_arc) > 1e-6:
            arcs.append((clamped, True))

        fallback: tuple[float, float, float, float] | None = None
        for arc, folded in arcs:
            x, y, ux, uy = self._way_at(way, arc)
            here = np.array([x, y])
            extra = (place // 3) * (2.0 * radius + 0.1) if folded else 0.0
            lat = lateral + extra
            cands = [(x - side * lat * uy, y + side * lat * ux), (x + side * lat * uy, y - side * lat * ux)]
            if extra > 0.0:
                cands += [(x - side * lateral * uy, y + side * lateral * ux), (x + side * lateral * uy, y - side * lateral * ux)]
            spots = np.array(cands, dtype=np.float64)
            in_room = arc >= 0.0 or bool(self._router.line_of_sight(way.points[:1], here[None])[0])
            if not in_room:
                continue
            clear_here = bool(self._router.clearance(here[None])[0] >= need)
            # the body gets there from the line: `need` clear of the walls all the way (not the comfort radius, which no
            # spot within it of a wall keeps: beside an aisle the walker would stand on the line, in the way out)
            n = len(spots)
            reach = self._router._seg_clear(np.repeat(here[None], n, 0), spots, np.arange(n), n, need)[0] >= need - VERIFY_EPS if clear_here else np.zeros(n, dtype=bool)
            fits = (self._router.clearance(spots) >= need) & reach
            if not fits.any():
                continue
            clear = fits.copy()
            for out, other in ways:
                clear &= _pt_seg(spots[:, None], out[None, :-1], out[None, 1:])[0].min(axis=1) >= radius + other + PASS_GAP
            if clear.any():
                spot = spots[int(np.argmax(clear))]
                return float(spot[0]), float(spot[1]), ux, uy
            if fallback is None:
                spot = spots[int(np.argmax(fits))]
                fallback = (float(spot[0]), float(spot[1]), ux, uy)

        if fallback is not None:
            return fallback
        x, y, ux, uy = self._way_at(way, max(raw_arc, 0.0))
        return x, y, ux, uy

    def _queue(self, present: dict, seen: dict[int, tuple[Way, float, Narrow | None, str, float]]) -> dict[int, float]:
        """How far along its route each walker with a `queue_space` may go behind another of this kind in its way.

        One is in a walker's way where its body lies on the walker's route within `QUEUE_LOOK` ahead and it faces along
        that route rather than against it (one coming the other way is steered round, or met by turns in a narrow
        stretch). The walker stays behind it by its `queue_space` (measured from the middle of each body, less for a body
        that stands across). Two in each other's way, as where two routes join: the one that has the other further ahead
        gives way (the higher id where they are level) and keeps giving way until they are apart, so they go one after
        the other instead of side by side."""
        ids = [aid for aid, manner in self._manners.items() if manner[1].active and aid in present]
        if len(ids) < 2:
            return {}
        pos = np.array([(present[aid].state.pose.x, present[aid].state.pose.y) for aid in ids], dtype=np.float64)
        theta = np.array([present[aid].state.pose.theta for aid in ids], dtype=np.float64)
        radius = np.array([self._radius_of(aid) for aid in ids], dtype=np.float64)
        half = np.array([self._manners[aid][2] for aid in ids], dtype=np.float64)
        row = {aid: i for i, aid in enumerate(ids)}
        steps = np.arange(0.0, QUEUE_LOOK + 1e-9, QUEUE_STEP)
        ahead: dict[tuple[int, int], tuple[float, float]] = {}
        for aid, (way, s, _, _, _) in seen.items():
            space = self._manners[aid][1].queue_space
            if space <= 0.0 or aid not in row:
                continue
            i = row[aid]
            at = np.minimum(s + steps, float(way.at[-1]))
            line = np.column_stack([np.interp(at, way.at, way.points[:, 0]), np.interp(at, way.at, way.points[:, 1])])
            near = np.hypot(pos[:, 0] - pos[i, 0], pos[:, 1] - pos[i, 1]) <= QUEUE_LOOK + 2.0
            near[i] = False
            if not near.any():
                continue
            others = np.flatnonzero(near)
            d = np.hypot(line[:, None, 0] - pos[None, others, 0], line[:, None, 1] - pos[None, others, 1])
            k = np.argmin(d, axis=0)
            across = d[k, np.arange(len(others))]
            tangent = np.array([way.direction(float(a)) for a in at[k]])
            angle = theta[others] - np.arctan2(tangent[:, 1], tangent[:, 0])
            turned = np.abs(np.sin(angle))
            wide = radius[others] + (half[others] - radius[others]) * turned
            long = half[others] - (half[others] - radius[others]) * turned
            front = (((pos[others] - pos[i]) * np.array(way.direction(s))).sum(axis=1) > 0.0) & (np.cos(angle) > 0.0)
            for j in np.flatnonzero(front & (across <= radius[i] + wide + QUEUE_MARGIN)):
                ahead[(aid, ids[others[j]])] = (float(at[k[j]] - s), max(space - half[i], half[i]) + float(long[j]))
        limits: dict[int, float] = {}
        gives_way: set[tuple[int, int]] = set()
        for (aid, other), (gap, room) in ahead.items():
            back = ahead.get((other, aid))
            if back is not None:
                if (other, aid) in self._gives_way:
                    continue
                if (aid, other) not in self._gives_way and (back[0] > gap + QUEUE_LEVEL or (abs(back[0] - gap) <= QUEUE_LEVEL and other > aid)):
                    continue
                gives_way.add((aid, other))
            limits[aid] = min(limits.get(aid, math.inf), seen[aid][1] + gap - room)
        self._gives_way = gives_way
        return limits

    def _meet(self, a: Narrow | None, b: Narrow | None, reach: float) -> int:
        """How two routes' narrow stretches meet: -1 where they are one passage taken in opposite directions, 1 in the
        same direction, 0 where they are not one passage. One passage: they come within `reach` of each other with no
        wall between."""
        if a is None or b is None:
            return 0
        d = np.hypot(a.points[:, None, 0] - b.points[None, :, 0], a.points[:, None, 1] - b.points[None, :, 1])
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        gap = float(d[i, j])
        if gap > reach:
            return 0
        if gap > 1e-6 and self._cast(a.points[i][None], ((b.points[j] - a.points[i]) / gap)[None], gap)[0] < gap - 1e-6:
            return 0
        return -1 if float(a.tangents[i] @ b.tangents[j]) < 0.0 else 1

    def _slowdown_at(self, positions: np.ndarray) -> np.ndarray | None:
        """How much slower than at free flow walkers move through each mesh edge, from the density of `positions` within
        `CONGESTION_RADIUS` of its middle by Weidmann's relation (capped at `CONGESTION_CAP`); None without anyone."""
        assert self._mesh is not None
        self._crowd = None
        if not len(positions):
            return None
        from scipy.spatial import cKDTree  # pyright: ignore[reportAttributeAccessIssue]  # scipy exports it from a compiled module the checker cannot see

        self._crowd = cKDTree(positions)
        return self._weidmann(self._crowd.query_ball_point(self._mesh.e_mid, CONGESTION_RADIUS, return_length=True))

    @staticmethod
    def _weidmann(counts: np.ndarray) -> np.ndarray:
        """The slowdown at points with `counts` walkers within `CONGESTION_RADIUS` (Weidmann, capped at `CONGESTION_CAP`)."""
        rho = np.asarray(counts, dtype=np.float64) / (math.pi * CONGESTION_RADIUS**2)
        slow = np.ones(len(rho))
        busy = rho > 0.0
        inv = 1.0 / rho[busy] - 1.0 / WEIDMANN_RHO_MAX
        share = np.where(inv > 0.0, 1.0 - np.exp(-WEIDMANN_GAMMA * np.maximum(inv, 0.0)), 0.0)
        slow[busy] = np.minimum(1.0 / np.maximum(share, 1.0 / CONGESTION_CAP), CONGESTION_CAP)
        return slow

    def path_cost(self, path: Sequence[Pose2D]) -> float:
        """The path's length weighted by the mean congestion slowdown at points every `PATH_COST_STEP` along it, from the
        crowd the last congestion update saw (`congestion_interval`); its plain length while congestion is off."""
        length = super().path_cost(path)
        if self._slowdown is None or self._crowd is None or len(path) < 2 or length <= 0.0:
            return length
        pts = np.array([(p.x, p.y) for p in path], dtype=np.float64)
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        at = np.arange(PATH_COST_STEP / 2.0, along[-1], PATH_COST_STEP)
        if not len(at):
            at = np.array([along[-1] / 2.0])
        samples = np.column_stack([np.interp(at, along, pts[:, 0]), np.interp(at, along, pts[:, 1])])
        return float(length * np.mean(self._weidmann(self._crowd.query_ball_point(samples, CONGESTION_RADIUS, return_length=True))))

    def path_costs(self, paths: Sequence[Sequence[Pose2D]], step: float = PATH_COST_STEP) -> list[float]:
        """`path_cost` of each path, the crowd around points every `step` along all of them counted in one query."""
        lengths = [GlobalPlanner.path_cost(self, path) for path in paths]
        if self._slowdown is None or self._crowd is None:
            return lengths
        weighed = [k for k, (path, length) in enumerate(zip(paths, lengths, strict=True)) if len(path) >= 2 and length > 0.0]
        if not weighed:
            return lengths
        pts = np.array([(p.x, p.y) for k in weighed for p in paths[k]], dtype=np.float64)
        ptr = np.zeros(len(weighed) + 1, np.int64)
        np.cumsum([len(paths[k]) for k in weighed], out=ptr[1:])
        legs = np.diff(pts, axis=0)
        samples, count = _path_samples(pts, ptr, np.hypot(legs[:, 0], legs[:, 1]), float(step))
        slow = self._weidmann(self._crowd.query_ball_point(samples, CONGESTION_RADIUS, return_length=True))
        bounds = np.concatenate([[0], np.cumsum(count)])
        out = list(lengths)
        for k, a, b in zip(weighed, bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            out[k] = float(lengths[k] * np.mean(slow[a:b]))
        return out

    def leg_floors(self, legs: Sequence[tuple[Pose2D, Pose2D]]) -> list[float]:
        """The straight distance between the two points each leg's priced path (`paths`) runs between: its first point
        is the snapped start, its last the target snapped once more (`_plan_group`). No path is shorter, and the
        congestion weights of `path_cost` are at least 1."""
        if not self._has_map():
            return [math.hypot(b.x - a.x, b.y - a.y) for a, b in legs]
        ends = self.snap_terminals([pose for leg in legs for pose in leg])
        out = []
        for k in range(len(legs)):
            a, b = ends[2 * k], self.snap_terminal(ends[2 * k + 1])
            out.append(math.hypot(b.x - a.x, b.y - a.y))
        return out

    def _set_slowdown(self, slowdown: np.ndarray | None) -> None:
        self._slowdown = slowdown
        for router in (self._router, *self._routers.values()):
            if router is not None:
                router.set_congestion(slowdown)
        for router, penalty in self._robot_routers.values():
            router.set_congestion(penalty if slowdown is None else slowdown * penalty)

    def _note_paces(self, agents: list, high_level_commands: dict[int, HighLevelCommand]) -> None:
        """Add the walkers walking now to the paces of their body class on the main mesh and on every walled-off one
        (`Paces`), then weigh the twins of the routers by them (`_pace_twins`). Walking: told to `NAVIGATE`, and not yet at
        its target as the behaviour tree counts it (`DISTANCE_TOLERANCE`): one standing at a desk or a queue's slot it
        walked to is not slow there.

        A walker's pace is the speed it made good since the last update, the distance from where it was then over the
        update's interval, counted where it is now, and only if it was then walking to the same target: its speed at the
        update's instant made one that stopped for a moment (a turn, another in its way) count as standing for the whole
        interval, and a single such sample priced a door way at `CONGESTION_CAP` for the rest of the run (office_1, seed
        304: one wheelchair stood 3.4 s at the south door, and the next wheelchair from the south-west desks went by the aisle)."""
        assert self._mesh is not None
        walking: dict[int, tuple[float, float, float, float]] = {}
        noted = []
        for agent in agents:
            aid = agent.state.agent_id
            cmd = high_level_commands.get(aid)
            if getattr(agent, "params", None) is None or cmd is None or cmd.type != CommandType.NAVIGATE:
                continue
            x, y, tx, ty = agent.state.pose.x, agent.state.pose.y, cmd.target_pose.x, cmd.target_pose.y
            if math.hypot(x - tx, y - ty) < DISTANCE_TOLERANCE:
                continue
            walking[aid] = (x, y, tx, ty)
            was = self._walked.get(aid)
            if was is not None and was[2:] == (tx, ty):
                noted.append((agent, math.hypot(x - was[0], y - was[1])))
        self._walked = walking
        if noted:
            interval = self._dt * max(1, round(self._congestion_interval / self._dt))
            xy = np.array([(a.state.pose.x, a.state.pose.y) for a, _ in noted], dtype=np.float64)
            classes = [self._pace_class(a) for a, _ in noted]
            wanted = np.array([float(a.params.desired_velocity) for a, _ in noted], dtype=np.float64)
            kept = np.array([moved / interval for _, moved in noted], dtype=np.float64)
            self._paces.note(self._mesh, xy, classes, wanted, kept)
            for nogo in self._nogo.values():
                nogo.paces.note(nogo.mesh, xy, classes, wanted, kept)
        self._pace_twins()

    def _pace_class(self, agent: Any) -> tuple[float, bool]:  # noqa: ANN401 - a BaseAgent
        """An agent's body class: the clearance it plans with, and whether it cannot step aside (`_cannot_sidestep`).
        Walkers of one class take the same passages alike: a wheelchair (along its heading, 1.1 m long) slows down in a
        1 m aisle an adult walks through."""
        return (self.clearance_for(float(agent.params.agent_radius)), self._cannot_sidestep(agent))

    def _class_slowdown(self, closed: frozenset[str], klass: tuple[float, bool]) -> np.ndarray | None:
        """The slowdown per edge of the mesh of the halves `closed` for walkers of the body class `klass`: on the edges
        narrower than the class plans for (free edges with no way through them as wide as twice its planning clearance,
        `klass[0]`; `Paces.widths`) where walkers of the class walked, how much longer they took there than on the floor wide enough for them (the
        ratio of the sums of `Paces` on the edge over that over every such wide edge they walked, at least 1 and at most
        `CONGESTION_CAP`; a class that stood there takes `CONGESTION_CAP`), where that is above the crowd's density
        slowdown (`_slowdown_at`); the density slowdown everywhere else. None where neither exists.

        Only below the planning clearance: there the router that keeps the class's clearance has no way, and the
        inflation router's fallback sees only length, so a wheelchair took a 1 m aisle between office chairs where it
        keeps 0.6 of its speed. On floor wide enough for it a class walks as the crowd lets it, which the density prices;
        its pace there is the crowd's, plus a quarter it makes good less than it wants wherever it walks (it sways, turns
        and gives way, and the distance since the last update is a chord of its path), plus the noise of few walkers per
        edge. Priced too, that put every edge a class had walked above those it had not, and sent its routes onto
        unwalked floor: on the smoke corridors, all of them wider than any class plans for, long-cane users walked 2.8 m
        further and wheelchair users arrived 5.7 to 6.5 s later. Against its pace on wide floor, a narrow edge costs more
        only where the class is slower there than it walks."""
        paces, density = (self._paces, self._slowdown) if not closed else (self._nogo[closed].paces, self._nogo[closed].slowdown)
        wanted, kept = paces.wanted.get(klass), paces.kept.get(klass)
        if wanted is None or kept is None:
            return density
        mesh = self._mesh if not closed else self._nogo[closed].mesh
        assert mesh is not None
        free = ~mesh.e_con
        narrow = free & (paces.widths(mesh) < 2.0 * klass[0] - 1e-9)
        wide = (wanted > 0.0) & free & ~narrow
        usual = float(wanted[wide].sum() / kept[wide].sum()) if kept[wide].sum() > 0.0 else 1.0
        seen = (wanted > 0.0) & narrow
        took = np.full(len(wanted), CONGESTION_CAP)
        moved = seen & (kept > 0.0)
        took[moved] = np.clip(wanted[moved] / kept[moved] / max(usual, 1.0), 1.0, CONGESTION_CAP)
        slow = np.ones(len(wanted)) if density is None else np.array(density, dtype=np.float64)
        slow[seen] = np.maximum(slow[seen], took[seen])
        return slow

    def _paced_router(self, router: Router, klass: tuple[float, bool], closed: frozenset[str]) -> Router:
        """`router`, for walkers of the body class `klass`, weighed by that class's paces (`_class_slowdown`): a twin of
        it (`Router.twin`) once walkers of the class walked on its mesh, while the congestion is weighed at all. Without
        it, every class takes the passage the crowd's density prices lowest, and a wheelchair is sent down an aisle 0.6 m
        shorter where it takes 6 s longer than by the door (office_1)."""
        paces = self._paces if not closed else self._nogo_for(closed).paces
        if self._congestion_interval <= 0.0 or klass not in paces.wanted:
            return router
        hit = self._twins.get((id(router), klass))
        if hit is not None and hit[0] is router and hit[1]._topology is router._topology:
            return hit[1]
        twin = router.twin()
        twin.set_congestion(self._class_slowdown(closed, klass))
        self._twins[(id(router), klass)] = (router, twin, closed)
        return twin

    def _pace_twins(self) -> None:
        """Weigh every router twin by its class's paces as they are now; drop the twins of routers no longer in use."""
        slow: dict[tuple[frozenset[str], tuple[float, bool]], np.ndarray | None] = {}
        for key, (router, twin, closed) in list(self._twins.items()):
            if twin._topology is not router._topology or (closed and closed not in self._nogo):
                del self._twins[key]
                continue
            klass = key[1]
            if (closed, klass) not in slow:
                slow[(closed, klass)] = self._class_slowdown(closed, klass)
            twin.set_congestion(slow[(closed, klass)])

    def forget_agents(self) -> None:
        super().forget_agents()
        # the crowd's weight on the routes, and when it is weighed next
        self._crowd = None
        self._set_slowdown(None)
        for nogo in self._nogo.values():
            self._nogo_congestion(nogo)
            nogo.paces = Paces()
        self._paces = Paces()
        self._twins.clear()
        self._walked.clear()
        self._congestion_tick = 0
        self._congestion_updated = False
        # what is kept per walker
        self._routed.clear()
        self._route_slow.clear()
        self._lost.clear()
        self._gates.clear()
        self._filed.clear()
        self._class_of.clear()
        self._manners.clear()
        self._sides.clear()
        self._pivots.clear()
        self._ways.clear()
        self._shapes.clear()
        self._claims.clear()
        self._commands.clear()
        self._gives_way.clear()
        self._turn_ways.clear()
        self._turn_claims.clear()
        self._turn_moved.clear()
        self._turn_held.clear()
        self._turn_out.clear()
        self._turn_rolled.clear()
        self._turn_queue_depth.clear()
        self._turn_passages.clear()
        self._rounded.clear()
        self._round_side.clear()
        self._robot_routers.clear()

    def _reroute(self, agents: list, goals: dict[int, Pose2D], high_level_commands: dict[int, HighLevelCommand]) -> None:
        """Routes of walkers blocked by a robot standing still (`_note_blockers`) go round it instead of into it.

        Where a walker's route ahead runs into such a robot, the stretch near the robot is replaced by an arc round it,
        `ROUND_GAP` clear of both bodies, on the side its body fits between the robot and the walls (and other robots
        standing still), the shorter one where both do; the route goes on as before behind the robot. A walker trailing a
        wall so steps off the wall line, passes the robot and comes back onto the line. Where neither side fits (the
        robot closes a passage), the walker plans anew on the map with that robot on it (`_plan_round`), and waits as
        before only where there is no way at all. A route once checked is not checked again until it or the robots
        change. Only robots that blocked this walker count: robots that move, and robots standing still elsewhere, are
        left to the local forces."""
        blocked = self.blockers()
        for aid in [a for a in self._rounded if a not in blocked]:
            del self._rounded[aid]
        self._round_side = {k: v for k, v in self._round_side.items() if k[0] in blocked and k[1] in blocked[k[0]]}
        if not blocked or self._router is None:
            return
        still = self.still_robots()
        standing = {(rid, round(x, 2), round(y, 2), round(r, 2)) for rid, (x, y, r) in still.items()}
        for key in [k for k in self._robot_routers if not set(k[2]) <= standing]:
            del self._robot_routers[key]
        present = {a.state.agent_id: a.state.pose for a in agents}
        for aid, robots in blocked.items():
            entry, pos, cmd = self._path_cache.get(aid), present.get(aid), high_level_commands.get(aid)
            if entry is None or pos is None or aid not in goals or not isinstance(cmd, HighLevelCommand) or cmd.type != CommandType.NAVIGATE:
                continue
            key = tuple(sorted(robots.items()))
            seen = self._rounded.get(aid)
            if seen is not None and seen[0] is entry[1] and seen[1] == key:
                continue
            goal_key, waypoints, _, idx = entry
            hit, route = self._round(aid, pos, waypoints, idx, robots, still)
            if hit and route is None:
                route = self._plan_round(aid, pos, cmd.target_pose, robots)
                if route is not None:
                    self._logger.debug(f"agent {aid}: robot(s) {sorted(robots)} close its way, planned anew round them")
            if route is None:
                self._rounded[aid] = (waypoints, key)
                continue
            idx = self.advance_along_path(pos, route, 0, self._arrive(aid))
            self._path_cache[aid] = (goal_key, route, np.array([(w.x, w.y) for w in route], dtype=np.float64).reshape(-1, 2), idx)
            goals[aid] = next_waypoint(route, idx)
            self._rounded[aid] = (route, key)

    def _round(self, agent_id: int, pos: Pose2D, waypoints: list[Pose2D], idx: int, robots: Robots, still: Robots) -> tuple[bool, list[Pose2D] | None]:
        """Whether the route ahead of the walker runs into one of `robots`, and the route going round them by arcs
        (`_round_one`); None where it runs into none, or where one of them it cannot go round."""
        radius = self._radius_of(agent_id)
        tail = np.array([(w.x, w.y) for w in waypoints[idx + 1 :]], dtype=np.float64).reshape(-1, 2)
        if not len(tail):
            return False, None
        poly = np.vstack([[pos.x, pos.y], tail])
        done: set[int] = set()
        while True:
            hit = self._hit(poly, {rid: rob for rid, rob in robots.items() if rid not in done}, radius)
            if hit is None:
                break
            rid, at, pts, d, h = hit
            done.add(rid)
            poly = self._round_one(agent_id, rid, robots[rid], radius, poly, at, pts, d, h, still)
            if poly is None:
                return True, None
        if not done:
            return False, None
        route = [Pose2D(x=pos.x, y=pos.y), *(Pose2D(x=float(x), y=float(y)) for x, y in poly[1:-1]), waypoints[-1]]
        return True, route

    @staticmethod
    def _hit(poly: np.ndarray, robots: Robots, radius: float) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, int] | None:
        """The first of `robots` that the route `poly` runs into (comes within both bodies plus `ROUND_HIT`): its id, the
        route sampled every `ROUND_SAMPLE` (distances along it and points), each sample's distance from the robot's
        middle, and the first sample that runs into it. None where it runs into none, or only into robots it ends next to
        (its target lies by the robot: going round does not get it there)."""
        if not robots or len(poly) < 2:
            return None
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
        at = np.unique(np.concatenate([np.arange(0.0, along[-1], ROUND_SAMPLE), along]))
        pts = np.column_stack([np.interp(at, along, poly[:, 0]), np.interp(at, along, poly[:, 1])])
        best = None
        for rid, (x, y, r) in robots.items():
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            hits = np.flatnonzero(d < r + radius + ROUND_HIT)
            if not len(hits) or not (d[hits[0] :] >= r + radius + ROUND_GAP).any():
                continue
            if best is None or at[hits[0]] < at[best[2]]:
                best = (rid, d, int(hits[0]))
        if best is None:
            return None
        return best[0], at, pts, best[1], best[2]

    def _round_one(self, agent_id: int, rid: int, robot: tuple[float, float, float], radius: float, poly: np.ndarray, at: np.ndarray, pts: np.ndarray, d: np.ndarray, h: int, still: Robots) -> np.ndarray | None:
        """`poly` with its stretch near the robot (round sample `h`, see `_hit`) replaced by an arc round it, on the side
        the walker took round this robot before where that still fits, else on the shorter side that fits. A walker
        standing by the robot (blocked, within `BLOCK_NEAR` of its body) goes round from where it stands, at its own
        distance from the robot (the local forces hold it there), or at both bodies plus `ROUND_GAP` where only that
        fits; the arc of one further away starts where its route comes within `ROUND_GAP`. A side fits where the walker's
        body keeps clear of the walls and of the other robots standing still. None where neither fits."""
        x, y, r = robot
        touch = r + radius
        near = float(d[0]) <= touch + BLOCK_NEAR + ROUND_HIT
        rings = dict.fromkeys((min(max(float(d[0]), touch + ROUND_GAP), touch + BLOCK_NEAR), touch + ROUND_GAP)) if near else {touch + ROUND_GAP: None}
        body = max(radius, MIN_BODY_RADIUS)
        walls = self._body_router(round(math.ceil(body / CLEARANCE_STEP - 1e-9) * CLEARANCE_STEP, 6))
        others = [(ox, oy, orad) for oid, (ox, oy, orad) in still.items() if oid != rid]
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
        for ring in rings:
            after = np.flatnonzero(d[h:] >= ring)
            if not len(after):
                continue
            b = h + int(after[0])
            if near:
                a, p_in = 0, pts[0]
            else:
                before = np.flatnonzero(d[:h] >= ring)
                a = int(before[-1]) + 1 if len(before) else 0
                p_in = pts[a]
            p_out = pts[b]
            head = np.vstack([poly[along < at[a] - 1e-9], p_in[None]])
            rest = np.vstack([p_out[None], poly[along > at[b] + 1e-9]])
            t_in = math.atan2(p_in[1] - y, p_in[0] - x)
            t_out = math.atan2(p_out[1] - y, p_out[0] - x)
            ccw = (t_out - t_in) % (2.0 * math.pi)
            fits: dict[float, tuple[float, np.ndarray]] = {}
            for side, sweep in ((1.0, ccw), (-1.0, ccw - 2.0 * math.pi)):
                n = max(1, math.ceil(abs(sweep) / ROUND_STEP - 1e-9))
                angles = t_in + sweep * np.arange(1, n) / n
                arc = np.column_stack([x + ring * np.cos(angles), y + ring * np.sin(angles)])
                middle = np.vstack([p_in[None], arc, p_out[None]])
                if walls._clear_many([middle])[0] < body - VERIFY_EPS:
                    continue
                if others:
                    legs = np.hypot(*np.diff(middle, axis=0).T)
                    m_at = np.concatenate([[0.0], np.cumsum(legs)])
                    s = np.arange(0.0, m_at[-1] + 1e-9, ROUND_SAMPLE)
                    spots = np.column_stack([np.interp(s, m_at, middle[:, 0]), np.interp(s, m_at, middle[:, 1])])
                    if any(float(np.hypot(spots[:, 0] - ox, spots[:, 1] - oy).min()) < orad + radius for ox, oy, orad in others):
                        continue
                fits[side] = (float(np.hypot(*np.diff(middle, axis=0).T).sum()), middle)
            if not fits:
                continue
            side = self._round_side.get((agent_id, rid))
            if side not in fits:
                side = min(fits, key=lambda k: fits[k][0])
            self._round_side[(agent_id, rid)] = side
            return np.vstack([head[:-1], fits[side][1], rest[1:]])
        return None

    def _plan_round(self, agent_id: int, pos: Pose2D, target: Pose2D, robots: Robots) -> list[Pose2D] | None:
        """A route to `target` that keeps off `robots` (`_robot_router`), at the walker's clearance or else the inflation
        radius; None where every way runs into them."""
        radius = self._radius_of(agent_id)
        for clearance in dict.fromkeys((self.clearance_for(radius), self._inflation_radius)):
            route = self._plan_group(self._robot_router(clearance, robots, radius), [(agent_id, pos, target)]).get(agent_id)
            if route is not None and self._hit(np.array([(w.x, w.y) for w in route], dtype=np.float64), robots, radius) is None:
                return route
        return None

    def _robot_router(self, clearance: float, robots: Robots, radius: float) -> Router:
        """A router keeping `clearance` on which every step across a mesh edge that passes within `radius` of the body of
        one of `robots` costs `ROUND_PENALTY` times its length (on top of the congestion weights), built on first use. A
        route avoids those edges wherever any other way exists; a step through them stays possible, so a walker is never
        walled in by the coarse mesh (a route that still runs into a robot is dropped by `_plan_round`)."""
        assert self._mesh is not None
        key = (clearance, round(radius, 2), tuple(sorted((rid, round(x, 2), round(y, 2), round(r, 2)) for rid, (x, y, r) in robots.items())))
        hit = self._robot_routers.get(key)
        if hit is None:
            mesh = self._mesh
            near = np.zeros(len(mesh.ea), dtype=bool)
            pa, pb = mesh.P[mesh.ea], mesh.P[mesh.eb]
            for x, y, r in robots.values():
                near |= _pt_seg(np.array([x, y], dtype=np.float64), pa, pb)[0] <= r + radius
            penalty = np.where(near, ROUND_PENALTY, 1.0)
            router = Router(mesh, clearance, self._comfort_radius, *self._lanes())
            if len(self._blocked_edges):
                router.set_blocked(self._blocked_edges)
            router.set_congestion(penalty if self._slowdown is None else self._slowdown * penalty)
            if len(self._robot_routers) >= ROUND_ROUTERS:
                self._robot_routers.pop(next(iter(self._robot_routers)))
            hit = self._robot_routers[key] = (router, penalty)
        return hit[0]

    def _has_map(self) -> bool:
        return self._router is not None

    def _note_routed(self, agent_id: int, target: Pose2D) -> None:
        self._routed[agent_id] = (target.x, target.y)

    def snap_terminal(self, pose: Pose2D) -> Pose2D:
        if self._router is None:
            return pose
        key = (pose.x, pose.y)
        if key not in self._snapped:
            if len(self._snapped) >= SNAP_CACHE:
                self._snapped.clear()
            p = np.array(key, dtype=np.float64)
            q = self._router.snap(p)
            self._snapped[key] = None if q is None or q is p else (float(q[0]), float(q[1]))
        hit = self._snapped[key]
        return pose if hit is None else Pose2D(x=hit[0], y=hit[1], theta=pose.theta)

    def snap_terminals(self, poses: Sequence[Pose2D]) -> list[Pose2D]:
        if self._router is not None:
            fresh = [key for key in {(p.x, p.y) for p in poses} if key not in self._snapped]
            if fresh:
                if len(self._snapped) + len(fresh) >= SNAP_CACHE:
                    self._snapped.clear()
                clear = self._router.clearance(np.array(fresh, dtype=np.float64)) >= self._router.r
                self._snapped.update((key, None) for key, ok in zip(fresh, clear.tolist(), strict=True) if ok)
        return [self.snap_terminal(p) for p in poses]

    def _sees(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """A straight leg is the whole path where it keeps the walls' comfort radius and stays on its own side of the
        lanes (`Router._sight`): one across the far side of a corridor's centre is routed instead."""
        assert self._router is not None
        return self._router._sight(starts, ends)

    def _sees_legs(self, agent_ids: list[int], starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """`_sees`, and for an agent that does not climb some halves also on its walled-off walls."""
        clear = self._sees(starts, ends)
        if self._class_of:
            by: dict[frozenset[str], list[int]] = {}
            for k, aid in enumerate(agent_ids):
                if aid in self._class_of:
                    by.setdefault(self._class_of[aid], []).append(k)
            for closed, rows in by.items():
                clear[rows] &= self._base(closed)._sight(starts[rows], ends[rows])
        return clear

    def _nearest_reachable(self, start: Pose2D, target: Pose2D, agent_id: int | None = None) -> Pose2D | None:
        assert self._router is not None
        router = self._router if agent_id is None else self._base(self._class_of.get(agent_id, frozenset()))
        s = router.snap(np.array([start.x, start.y], dtype=np.float64))
        if s is None:
            return None
        q = router.nearest_reachable(s, np.array([target.x, target.y], dtype=np.float64))
        if q is None:
            return None
        return Pose2D(x=float(q[0]), y=float(q[1]), theta=target.theta)

    def components(self, poses: Sequence[Pose2D]) -> list[frozenset[int]]:
        if self._router is None or not poses:
            return super().components(poses)
        return self._router.components(self._inside(np.array([(p.x, p.y) for p in poses], dtype=np.float64)))

    def _inside(self, p: np.ndarray) -> np.ndarray:
        """p moved onto the meshed frame when it lies beyond it."""
        assert self._mesh is not None
        frame = self._mesh.P[-self._mesh.n_frame :]
        return np.clip(p, frame.min(0) + FRAME_INSET, frame.max(0) - FRAME_INSET)

    def _rejoin(self, router: Router, start: np.ndarray, goal: np.ndarray, polyline: np.ndarray) -> np.ndarray:
        """Route between the framed points extended to the real end points."""
        if (polyline[0] != start).any():
            seen = router.line_of_sight(start[None], polyline[1][None])[0]
            polyline = np.vstack([start, polyline[1 if seen else 0 :]])
        if (polyline[-1] != goal).any():
            seen = router.line_of_sight(polyline[-2][None], goal[None])[0]
            polyline = np.vstack([polyline[: -1 if seen else len(polyline)], goal])
        return polyline

    def paths(self, legs: Sequence[tuple[Pose2D, Pose2D]]) -> list[list[Pose2D] | None]:
        """As `GlobalPlanner.paths`, planned at the inflation radius and without any agent's state: the legs are numbered
        from 0, so their ids would read and overwrite the radius, route memory and escape of the agents with those ids.

        A leg's path depends only on its ends, the map, the blocked edges, the congestion weights and the lane settings:
        legs asked again while none of these changed (the route choice of many walkers from a landing to one goal, until
        the next congestion update) are answered from `_priced` (at most `PRICED_LEGS`)."""
        state = (self._router, self._blocked_edges, self._slowdown, self._lane_side, self._lane_weight, self._margin)
        if self._priced_state is None or len(self._priced) >= PRICED_LEGS or any(a is not b and a != b if isinstance(a, (str, float, int)) else a is not b for a, b in zip(state, self._priced_state, strict=True)):
            self._priced, self._priced_state = {}, state
        keys = [(a.x, a.y, b.x, b.y) for a, b in legs]
        todo = {key: leg for key, leg in zip(keys, legs, strict=True) if key not in self._priced}
        if todo:
            self._pricing = True
            try:
                self._priced.update(zip(todo, super().paths(list(todo.values())), strict=True))
            finally:
                self._pricing = False
        return [self._priced[key] for key in keys]

    def _plan(self, requests: list[PlanRequest]) -> dict[int, list[Pose2D] | None]:
        assert self._router is not None
        plans: dict[int, list[Pose2D] | None] = {agent_id: None for agent_id, _, _ in requests}
        if self._pricing:
            by_target: dict[tuple[float, float], list[tuple[int, Pose2D, Pose2D]]] = {}
            for request in requests:
                by_target.setdefault((request[2].x, request[2].y), []).append(request)
            for group in by_target.values():
                plans.update(self._plan_group(self._router, group))
            return plans
        by_goal: dict[tuple[float, float, float, frozenset[str], bool, bool], list[tuple[int, Pose2D, Pose2D]]] = {}
        for agent_id, agent_pos, target in requests:
            clearance = self.clearance_for(self._radius_of(agent_id))
            by_goal.setdefault((target.x, target.y, clearance, self._class_of.get(agent_id, frozenset()), self._keeps_lanes(agent_id), agent_id in self._sides), []).append((agent_id, agent_pos, target))
        # the groups plan side by side (`together`): the searches their routers hand out run at once
        for found in run_steps(together(*(self._plan_goal_steps(key, group) for key, group in by_goal.items()))):
            plans.update(found)
        for aid, wp in plans.items():
            if wp is not None:
                self._lost.discard(aid)
            if wp is not None and len(wp) >= 2 and ((cached := self._path_cache.get(aid)) is None or wp is not cached[1]):
                self._route_slow.pop(aid, None)
        return plans

    def _plan_goal_steps(self, key: tuple[float, float, float, frozenset[str], bool, bool], group: list[tuple[int, Pose2D, Pose2D]]) -> Steps[dict[int, list[Pose2D] | None]]:
        """The routes of one group of `_plan` (one target, clearance, closed halves, lane keeping and whether its
        walkers cannot step aside): a planning step. Both its routers weigh the steps by the paces of the group's body
        class where walkers of that class walked (`_paced_router`)."""
        _, _, clearance, closed, lanes, side = key
        klass = (clearance, side)
        base = self._paced_router(self._base(closed, lanes), klass, closed)
        router = self._paced_router(self._router_for(clearance, closed, lanes), klass, closed)
        found = yield from self._plan_group_steps(router, group, base)
        if router is not base:
            # no route keeps the margin (a door narrower than the agent's comfort): the bare inflation radius
            missing = [entry for entry in group if found.get(entry[0]) is None]
            self._lost.update(entry[0] for entry in missing)
            if missing:
                found.update((yield from self._plan_group_steps(base, missing, base)))
        # the escapes of the agents left without a route search side by side
        lost = [entry for entry in group if found.get(entry[0]) is None]
        if lost:
            self._lost.update(entry[0] for entry in lost)
            ways = yield from together(*(self._escape_steps(agent_id, agent_pos, target, clearance) for agent_id, agent_pos, target in lost))
            for (agent_id, _, _), way in zip(lost, ways, strict=True):
                if way is not None:
                    found[agent_id] = way
        return found

    def _congested(self, kept: set[int]) -> set[int]:
        if not self._congestion_updated or not kept or self._slowdown is None or self._crowd is None:
            return set()
        check: list[tuple[int, list[Pose2D]]] = []
        for aid in sorted(kept):
            _, waypoints, _, idx = self._path_cache[aid]
            if len(waypoints) < 3:
                continue
            rem = waypoints[min(idx, len(waypoints) - 2) :]
            if len(rem) < 3:
                continue
            check.append((aid, rem))
        if not check:
            return set()
        rem_paths = [rem for _, rem in check]
        costs = self.path_costs(rem_paths, step=CONGESTION_SAMPLE_STEP)
        lengths = [GlobalPlanner.path_cost(self, rem) for rem in rem_paths]
        cand: list[tuple[int, float, float, Pose2D, Pose2D]] = []
        for (aid, rem), cost, length in zip(check, costs, lengths, strict=True):
            if length <= 1e-6:
                continue
            slow_now = cost / length
            base = self._route_slow.get(aid)
            if base is None:
                self._route_slow[aid] = slow_now
                continue
            if slow_now >= base * (1.0 + CONGESTION_REPLAN_DELTA):
                cand.append((aid, cost, slow_now, rem[0], rem[-1]))
            else:
                self._route_slow[aid] = min(base, slow_now)
        if not cand or self._router is None:
            return set()
        alts = self.paths([(start, end) for _, _, _, start, end in cand])
        valid: list[int] = []
        alt_paths: list[list[Pose2D]] = []
        for k, alt in enumerate(alts):
            if alt is not None and len(alt) >= 2:
                valid.append(k)
                alt_paths.append(alt)
        alt_costs = self.path_costs(alt_paths) if valid else []
        alt_map = dict(zip(valid, alt_costs, strict=True))
        replan: set[int] = set()
        for k, (aid, old_cost, slow_now, _, _) in enumerate(cand):
            new_cost = alt_map.get(k)
            if new_cost is not None and new_cost < old_cost * 0.95:
                replan.add(aid)
            else:
                self._route_slow[aid] = slow_now
        return replan

    def _escape(self, agent_id: int, agent_pos: Pose2D, target: Pose2D, clearance: float) -> list[Pose2D] | None:
        """`_escape_steps` run to its end."""
        return run_steps(self._escape_steps(agent_id, agent_pos, target, clearance))

    def _escape_steps(self, agent_id: int, agent_pos: Pose2D, target: Pose2D, clearance: float) -> Steps[list[Pose2D] | None]:
        """The way back for an agent the crowd pushed off the floor its route keeps, into a gap narrower than the
        inflation radius (a niche in a wall, between a pillar and a wall), where no route at its `clearance` or the
        inflation radius starts: along the route its body fits (`body_clearance`) to the first point within `ESCAPE_M`
        that keeps the inflation radius and reaches the target from there, then on by its own route. Without it, the
        agent walks straight at its target into the wall, or stands in the niche, for good. Only back onto the floor the
        agent walked on: the target is reached from the last one it had a route to, so one behind a door narrower than the
        inflation radius stays out of reach. None where there is no such way. A planning step (`Steps`)."""
        assert self._router is not None
        body = self.body_clearance(self._radius_of(agent_id))
        last = self._routed.get(agent_id)
        if body is None or last is None:
            return None
        closed = self._class_of.get(agent_id, frozenset())
        lanes = self._keeps_lanes(agent_id)
        base = self._base(closed, lanes)
        snapped = self.snap_terminal(target)
        goal = np.array([snapped.x, snapped.y], dtype=np.float64)
        reach, walked = base.components(np.array([goal, last]))
        if not reach & walked:
            return None
        router = self._body_router(body, closed)
        start = router.snap(np.array([agent_pos.x, agent_pos.y], dtype=np.float64))
        end = router.snap(goal)
        route = None if start is None or end is None else (yield from router.plan_batch_steps([(start, end, False, None)]))[0]
        if route is None:
            return None
        line = route[0]
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        far = min(ESCAPE_M, float(along[-1]))
        at = np.append(np.arange(ESCAPE_STEP, far, ESCAPE_STEP), far)
        pts = np.column_stack([np.interp(at, along, line[:, 0]), np.interp(at, along, line[:, 1])])
        keeps = base.clearance(pts) >= base.r - VERIFY_EPS
        back = next((i for i, comp in enumerate(base.components(pts)) if keeps[i] and comp & reach), None)
        if back is None:
            return None
        out = Pose2D(x=float(pts[back, 0]), y=float(pts[back, 1]))
        entry = [(agent_id, out, target)]
        rest = (yield from self._plan_group_steps(self._router_for(clearance, closed, lanes), entry, base)).get(agent_id) or (yield from self._plan_group_steps(base, entry, base)).get(agent_id)
        if rest is None:
            return None
        head = [Pose2D(x=float(x), y=float(y)) for x, y in line[1 : int(np.searchsorted(along, at[back]))]]
        return [Pose2D(x=agent_pos.x, y=agent_pos.y), *head, *rest]

    def _fits(self, router: Router, agent_id: int, polyline: np.ndarray) -> bool:
        """Whether an agent's body (its radius, at least `MIN_BODY_RADIUS`) keeps `LANE_WALL_GAP` from every wall along
        `polyline`: so a gap it is routed through is at least its body width plus that, on both sides. A wheelchair
        (0.325 m) needs 0.75 m, an adult of 0.25 m 0.6 m; the inflation radius asks 0.76 m of everyone."""
        need = max(self._radius_of(agent_id), MIN_BODY_RADIUS) + LANE_WALL_GAP
        return bool(router._clear_many([polyline])[0] >= need - 1e-9)

    def _fallback_ahead(self, router: Router, base: Router, entries: list[tuple[int, Pose2D, Pose2D, np.ndarray]], snapped: Pose2D) -> Steps[None] | None:
        """The searches the inflation router's fallback (`_plan_goal_steps`) would run for the agents of `entries` that
        found no route at their clearance last time (`_lost`), as a planning step that runs them ahead
        (`Router.speculate_steps`): they likely find none again, and the fallback then has their answers at once
        instead of searching after the plans at `router`'s clearance. Only the starts and the goal the fallback plans
        from (snapped by `base`, inside the mesh frame)."""
        goal = np.array([snapped.x, snapped.y])
        if (self._inside(goal) != goal).any():
            return None
        starts = []
        for agent_id, agent_pos, _, _ in entries:
            if agent_id not in self._lost:
                continue
            start = base.snap(np.array([agent_pos.x, agent_pos.y], dtype=np.float64))
            if start is not None and not (self._inside(start) != start).any():
                starts.append(start)
        return base.speculate_steps(np.array(starts), goal) if starts else None

    @staticmethod
    def _first[A](steps: Steps[tuple[A, *tuple[object, ...]]]) -> Steps[A]:
        """The result of the first of `together`'s steps."""
        return (yield from steps)[0]

    def _plan_group(self, router: Router, group: list[tuple[int, Pose2D, Pose2D]], base: Router | None = None) -> dict[int, list[Pose2D] | None]:
        """Routes for agents with one target (`_plan_group_steps`)."""
        return run_steps(self._plan_group_steps(router, group, base))

    def _plan_group_steps(self, router: Router, group: list[tuple[int, Pose2D, Pose2D]], base: Router | None = None) -> Steps[dict[int, list[Pose2D] | None]]:
        """Routes for agents with one target, by `router`'s clearance, their inner corners on the lane side; `base` is
        the inflation router of their walls (`self._router` where they climb every half). A planning step (`Steps`):
        the routes of the starts the goal's tree does not serve and the priced routes of stalled walkers are searched
        side by side."""
        base = self._router if base is None else base
        plans: dict[int, list[Pose2D] | None] = {}
        entries = []
        for agent_id, agent_pos, target in group:
            start = router.snap(np.array([agent_pos.x, agent_pos.y], dtype=np.float64))
            if start is not None:
                entries.append((agent_id, agent_pos, target, start))
        if not entries:
            return plans
        snapped = self.snap_terminal(entries[0][2])
        goal = np.array([snapped.x, snapped.y])
        if router is not base:
            # a target closer to a wall than this clearance: route to the nearest point that keeps it, then step on
            near = router.snap(goal)
            goal = goal if near is None else near
        starts = np.array([start for _, _, _, start in entries])
        framed = self._inside(starts)
        beyond = (framed != starts).any(axis=1) | (self._inside(goal) != goal).any()
        # the sight line is looked for only where it is used: a start or the goal outside the mesh frame
        direct = np.zeros(len(starts), dtype=bool)
        if beyond.any():
            direct[beyond] = router.line_of_sight(starts[beyond], np.repeat(goal[None], int(beyond.sum()), 0))
        # priced routes (`paths`) only need their length: their funnels are not checked against the walls or the lanes
        # a walker that stalled plans with the passages it got stuck in priced up, for it alone (where that finds none,
        # without); one that cannot step aside keeps the route it follows unless the new one pays for its turn
        asks = [(k, i) for k, i in enumerate(np.nonzero(~direct)[0].tolist()) if entries[i][0] in self._stuck] if self._stuck and not self._pricing else []
        many = router.plan_many_steps(framed[~direct], self._inside(goal), verify=not self._pricing, walked=not self._pricing)
        ahead = self._fallback_ahead(router, base, entries, snapped) if base is not None and router is not base and self._lost and not self._pricing else None
        if ahead is not None:
            many = self._first(together(many, ahead))
        kept: dict[int, list[Pose2D]] = {}
        if asks:
            routes, priced = yield from together(many, router.plan_avoiding_steps([(framed[i], self._inside(goal), self._stuck_edges(router, self._stuck[entries[i][0]][0])) for _, i in asks]))
            for (k, i), route in zip(asks, priced, strict=True):
                if route is not None:
                    routes[k] = route
                agent_id, agent_pos, target, _ = entries[i]
                if (chosen := routes[k]) is not None and self._keeps_route(router, agent_id, agent_pos, target, chosen[0]):
                    kept[agent_id] = self._path_cache[agent_id][1]
        else:
            routes = yield from many
        if not self._pricing and any(route is None for route in routes):
            # a channel at the radius exists, but its funnel clips a wall corner where the gap is barely wider than two
            # radii (approached at a slant) and no repair or other channel keeps the radius: the agent walks that
            # funnel where its own body keeps `LANE_WALL_GAP` from every wall along it (`_fits`), else it has no route
            lost = [k for k, route in enumerate(routes) if route is None]
            ids = [entries[i][0] for i in np.nonzero(~direct)[0]]
            for k, route in zip(lost, (yield from router.plan_many_steps(framed[~direct][lost], self._inside(goal), verify=False)), strict=True):
                if route is not None and self._fits(router, ids[k], route[0]):
                    routes[k] = route
        polylines: list[np.ndarray | None] = [None] * len(entries)
        found = [(int(i), self._rejoin(router, starts[i], goal, route[0]) if beyond[i] else route[0]) for i, route in zip(np.nonzero(~direct)[0], routes, strict=True) if route is not None]
        for i, polyline in found:
            polylines[i] = polyline
        for i in np.nonzero(direct)[0]:
            polylines[i] = np.array([starts[i], goal])

        for (agent_id, agent_pos, target, _), polyline in zip(entries, polylines, strict=True):
            if agent_id in kept:
                plans[agent_id] = kept[agent_id]
                continue
            if polyline is None:
                continue
            if agent_id in self._manners and not self._pricing:
                polyline = self._shape(agent_id, router, self._from_here(router, agent_id, agent_pos, polyline))
            elif agent_id in self._sides and not self._pricing:
                polyline = self._keep_side(agent_id, router, polyline)
            waypoints = [Pose2D(x=float(x), y=float(y)) for x, y in polyline]
            same = polyline[0, 0] == agent_pos.x and polyline[0, 1] == agent_pos.y
            if same:
                waypoints.pop(0)
            waypoints.insert(0, Pose2D(x=agent_pos.x, y=agent_pos.y))
            waypoints[-1] = Pose2D(x=snapped.x, y=snapped.y, theta=target.theta)
            plans[agent_id] = waypoints
            if self._manners and not self._pricing:
                self._keep_way(agent_id, waypoints, 0 if same else 1)
        return plans
