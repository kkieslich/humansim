from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit, prange

from arena_humansim.core import interaction_classes
from arena_humansim.core.agents import BaseAgent
from arena_humansim.core.agents.types import KINEMATICS, ParamDist
from arena_humansim.core.pool import KIND_ROBOT
from arena_humansim.utils.types import Pose2D, Segments
from arena_humansim.utils.wall_grid import WallGrid, query_walls

from . import LocalPlanner

if TYPE_CHECKING:
    from std_msgs.msg import ColorRGBA

    from arena_humansim.core.pool import AgentPool
    from arena_humansim.core.viz import MarkerPublisher, MarkerView

_EPS = 1e-6

_DEFAULT_WALL_REPULSION_STRENGTH = 3.0
_DEFAULT_WALL_REPULSION_RANGE = 0.1

_DEFAULT_CLASS_GAINS: dict[tuple[str, str], tuple[float, float]] = {
    ("human", "robot"): (1.5, 1.3),
    ("human", "wheelchair"): (1.3, 1.4),
    ("wheelchair", "robot"): (1.5, 1.3),
}

# robot_response "halt" (assumed, not measured): a walker waits for a moving robot in its path, walks at HALT_SLOW_FACTOR
# of its speed while a moving robot is near but out of its path, and steers around a robot that stands still like any obstacle.
HALT_SLOW_FACTOR = 0.5
HALT_PATH_MARGIN = 0.3  # m beyond the two radii: a robot ahead closer than this to the walker's line is in its path
HALT_MOVING_SPEED = 0.05  # m/s: a slower robot is not waited for, it may never move off


def _halt_response(diff: np.ndarray, heading: np.ndarray, clearance: np.ndarray, robot_speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For a halting walker and each robot it perceives (diff = walker - robot): whether the robot is waited for (it moves),
    and the share of the desired speed kept for it: 0 while it is in the walker's path ahead, HALT_SLOW_FACTOR otherwise."""
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    along = -(diff[:, 0] * cos_h + diff[:, 1] * sin_h)
    lateral = np.abs(diff[:, 1] * cos_h - diff[:, 0] * sin_h)
    in_path = (along > 0.0) & (lateral < clearance + HALT_PATH_MARGIN)
    return robot_speed > HALT_MOVING_SPEED, np.where(in_path, 0.0, HALT_SLOW_FACTOR)


_WALL_CUTOFF_RANGES = 28.0
#: neighbours whose body surface is farther than this from one's own get no occlusion test (their push is below
#: 2.1 * exp(-2 / 0.3) ~ 0.003 m/s^2 at the default range)
_OCCLUSION_MAX_GAP = 2.0
_WALL_QUERY_CAPACITY = 64


def _aware_in_touch(pool: AgentPool, n: int, pair_obs: np.ndarray, pair_nbr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The perceived pairs, made mutual where a long-cane user is in touch with someone: whom its cane or body touches
    (it perceives them, `perception.default._cane_pairs`) perceives it in turn, where and how fast it walks, as a seen
    neighbour. Inferred from R10 (plans/CANE_ENCOUNTERS.md): people in touch speak, and a voice at that range is well
    localised (Lessard et al. 1998). It lasts while they are in touch (the cane's reach and the bodies): from there on
    the two avoid each other as any two walkers who see each other, each by its share."""
    cane = (pool.vision_range[:n] <= 0.0) & (pool.cane_reach[:n] > 0.0) & (pool.kind[:n] != KIND_ROBOT)
    touch = cane[pair_obs] & (pool.kind[pair_nbr] != KIND_ROBOT)
    if not np.any(touch):
        return pair_obs, pair_nbr
    seen = np.sort(pair_obs.astype(np.int64) * n + pair_nbr)
    back = pair_nbr[touch].astype(np.int64) * n + pair_obs[touch]
    at = np.minimum(np.searchsorted(seen, back), len(seen) - 1)
    new = seen[at] != back
    if not np.any(new):
        return pair_obs, pair_nbr
    return np.concatenate([pair_obs, pair_nbr[touch][new].astype(pair_obs.dtype)]), np.concatenate([pair_nbr, pair_obs[touch][new].astype(pair_nbr.dtype)])


def _stand_rather_than_back_off(pool: AgentPool, n: int, vel: np.ndarray, at_goal: np.ndarray) -> None:
    """A long-cane user (no sight: it knows of others only once its cane or body touches them) stops on contact and does
    not back off from its way: of the velocity the forces give it (`vel`, its rows of the pool, changed in place) the
    part back against the way to its goal is dropped, so it stands, and keeps any part to the side
    (plans/CANE_ENCOUNTERS.md R2: on contact stop within one step, then stand). Without this the push of someone it
    touches, at that short range stronger than its pull to the goal, walks it backwards, and as a walker turns no faster
    than its turn rate, it turns round on a small loop to do so, walks with the stream, and loops back: it circles in
    place in a stream coming the other way. This is its own response to the push: the crowd may still shove its body
    back, and a hold the route sets (`Locomotion.constrain`) still rolls it back from a narrow passage's mouth when it
    is told to make way there. The velocity it walks with after the turn rate limit (`AgentManager.tick`) is left as it
    is: dropping its backward part there as well keeps a cane user from giving way at all to a wheelchair that presses
    it, which cannot step aside either, and the two lock a junction."""
    touch_only = (pool.vision_range[:n] <= 0.0) & (pool.cane_reach[:n] > 0.0) & (pool.kind[:n] != KIND_ROBOT) & pool.has_goal[:n] & ~at_goal
    if not np.any(touch_only):
        return
    rows = np.flatnonzero(touch_only)
    way = pool.goal_pos[rows] - pool.pos[rows]
    length = np.hypot(way[:, 0], way[:, 1])
    way = way / np.maximum(length, _EPS)[:, None]
    along = np.sum(vel[rows] * way, axis=1)
    back = along < 0.0
    if np.any(back):
        vel[rows[back]] -= along[back, None] * way[back]


def _resize_1d(arr: np.ndarray, new_capacity: int, old_capacity: int) -> np.ndarray:
    out = np.zeros(new_capacity, dtype=arr.dtype)
    out[:old_capacity] = arr[:old_capacity]
    return out


def _grow_gains(mat: np.ndarray, size: int) -> np.ndarray:
    out = np.ones((size, size), dtype=np.float64)
    k = mat.shape[0]
    out[:k, :k] = mat
    return out


@njit(cache=True)
def _wall_force_at(
    x: float,
    y: float,
    r: float,
    p1: np.ndarray,
    d: np.ndarray,
    len_sq: np.ndarray,
    cell_start: np.ndarray,
    cell_walls: np.ndarray,
    wall_cx0: np.ndarray,
    wall_cy0: np.ndarray,
    origin_x: float,
    origin_y: float,
    cell: float,
    nx: int,
    ny: int,
    strength: float,
    rng: float,
) -> tuple[float, float]:
    query_r = r + rng * _WALL_CUTOFF_RANGES
    buf = np.empty(_WALL_QUERY_CAPACITY, dtype=np.int64)
    k = query_walls(cell_start, cell_walls, wall_cx0, wall_cy0, origin_x, origin_y, cell, nx, ny, x, y, query_r, buf)
    if k > buf.shape[0]:
        buf = np.empty(k, dtype=np.int64)
        k = query_walls(cell_start, cell_walls, wall_cx0, wall_cy0, origin_x, origin_y, cell, nx, ny, x, y, query_r, buf)
    fx = 0.0
    fy = 0.0
    for c in range(k):
        w = buf[c]
        dx = d[w, 0]
        dy = d[w, 1]
        t = ((x - p1[w, 0]) * dx + (y - p1[w, 1]) * dy) / max(len_sq[w], _EPS)
        t = min(max(t, 0.0), 1.0)
        ox = x - (p1[w, 0] + t * dx)
        oy = y - (p1[w, 1] + t * dy)
        dist = max(math.hypot(ox, oy), _EPS)
        mag = strength * math.exp((r - dist) / rng)
        fx += mag * (ox / dist)
        fy += mag * (oy / dist)
    return fx, fy


@njit(cache=True, parallel=True)
def _wall_forces_kernel(
    pos: np.ndarray,
    radius: np.ndarray,
    theta: np.ndarray,
    axial_offset: np.ndarray,
    p1: np.ndarray,
    d: np.ndarray,
    len_sq: np.ndarray,
    cell_start: np.ndarray,
    cell_walls: np.ndarray,
    wall_cx0: np.ndarray,
    wall_cy0: np.ndarray,
    origin_x: float,
    origin_y: float,
    cell: float,
    nx: int,
    ny: int,
    strength: float,
    rng: float,
    out: np.ndarray,
) -> None:
    for i in prange(pos.shape[0]):
        x = pos[i, 0]
        y = pos[i, 1]
        r = radius[i]
        off = axial_offset[i]
        if off > 0.0:
            ax = off * math.cos(theta[i])
            ay = off * math.sin(theta[i])
            f1x, f1y = _wall_force_at(x + ax, y + ay, r, p1, d, len_sq, cell_start, cell_walls, wall_cx0, wall_cy0, origin_x, origin_y, cell, nx, ny, strength, rng)
            f2x, f2y = _wall_force_at(x - ax, y - ay, r, p1, d, len_sq, cell_start, cell_walls, wall_cx0, wall_cy0, origin_x, origin_y, cell, nx, ny, strength, rng)
            out[i, 0] = f1x + f2x
            out[i, 1] = f1y + f2y
        else:
            query_r = r + rng * _WALL_CUTOFF_RANGES
            buf = np.empty(_WALL_QUERY_CAPACITY, dtype=np.int64)
            k = query_walls(cell_start, cell_walls, wall_cx0, wall_cy0, origin_x, origin_y, cell, nx, ny, x, y, query_r, buf)
            if k > buf.shape[0]:
                buf = np.empty(k, dtype=np.int64)
                k = query_walls(cell_start, cell_walls, wall_cx0, wall_cy0, origin_x, origin_y, cell, nx, ny, x, y, query_r, buf)
            fx = 0.0
            fy = 0.0
            for c in range(k):
                w = buf[c]
                dx = d[w, 0]
                dy = d[w, 1]
                t = ((x - p1[w, 0]) * dx + (y - p1[w, 1]) * dy) / max(len_sq[w], _EPS)
                t = min(max(t, 0.0), 1.0)
                ox = x - (p1[w, 0] + t * dx)
                oy = y - (p1[w, 1] + t * dy)
                dist = max(math.hypot(ox, oy), _EPS)
                mag = strength * math.exp((r - dist) / rng)
                fx += mag * (ox / dist)
                fy += mag * (oy / dist)
            out[i, 0] = fx
            out[i, 1] = fy


@njit(cache=True)
def _segment_gap(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, dx: float, dy: float) -> float:
    """Distance between the segments a-b and c-d."""
    ux = bx - ax
    uy = by - ay
    vx = dx - cx
    vy = dy - cy
    wx = ax - cx
    wy = ay - cy
    a = ux * ux + uy * uy
    b = ux * vx + uy * vy
    c = vx * vx + vy * vy
    d = ux * wx + uy * wy
    e = vx * wx + vy * wy
    den = a * c - b * b
    s = 0.0
    t = 0.0
    if a <= 1e-12 and c <= 1e-12:
        s = 0.0
        t = 0.0
    elif a <= 1e-12:
        t = min(max(e / c, 0.0), 1.0)
    elif c <= 1e-12:
        s = min(max(-d / a, 0.0), 1.0)
    else:
        s = min(max((b * e - c * d) / den, 0.0), 1.0) if den > 1e-12 else 0.0
        t = (b * s + e) / c
        if t < 0.0:
            t = 0.0
            s = min(max(-d / a, 0.0), 1.0)
        elif t > 1.0:
            t = 1.0
            s = min(max((b - d) / a, 0.0), 1.0)
    px = ax + s * ux - cx - t * vx
    py = ay + s * uy - cy - t * vy
    return math.sqrt(px * px + py * py)


@njit(cache=True, parallel=True)
def _occluded_kernel(pos: np.ndarray, theta: np.ndarray, offsets: np.ndarray, radius: np.ndarray, indptr: np.ndarray, indices: np.ndarray, out: np.ndarray) -> None:
    """out[q] is True when observer i cannot see neighbour j = indices[q] (i's row of the CSR): the sight line from i's
    centre to the nearest point of j's body axis passes through the body of another neighbour k of i that is nearer
    (capsule bodies as their axis segment widened by the radius, round bodies as a disc)."""
    n = indptr.shape[0] - 1
    for i in prange(n):
        lo = indptr[i]
        hi = indptr[i + 1]
        ex = pos[i, 0]
        ey = pos[i, 1]
        for q in range(lo, hi):
            out[q] = False
            j = indices[q]
            ujx = offsets[j] * math.cos(theta[j])
            ujy = offsets[j] * math.sin(theta[j])
            # nearest point of j's axis to i's centre
            ax = pos[j, 0] - ujx
            ay = pos[j, 1] - ujy
            L = 4.0 * offsets[j] * offsets[j]
            t = 0.0
            if L > 1e-12:
                t = min(max(((ex - ax) * 2.0 * ujx + (ey - ay) * 2.0 * ujy) / L, 0.0), 1.0)
            tx = ax + 2.0 * ujx * t
            ty = ay + 2.0 * ujy * t
            sight = math.hypot(tx - ex, ty - ey)
            if sight - radius[j] - radius[i] > _OCCLUSION_MAX_GAP:
                continue
            for p in range(lo, hi):
                if p == q:
                    continue
                k = indices[p]
                ukx = offsets[k] * math.cos(theta[k])
                uky = offsets[k] * math.sin(theta[k])
                # k must be nearer than j along the sight line
                if math.hypot(pos[k, 0] - ex, pos[k, 1] - ey) - offsets[k] >= sight:
                    continue
                if _segment_gap(ex, ey, tx, ty, pos[k, 0] - ukx, pos[k, 1] - uky, pos[k, 0] + ukx, pos[k, 1] + uky) < radius[k]:
                    out[q] = True
                    break


def _closest_disk_diff(pos: np.ndarray, theta: np.ndarray, offsets: np.ndarray, pair_obs: np.ndarray, pair_nbr: np.ndarray) -> np.ndarray:
    axis = offsets[:, None] * np.stack((np.cos(theta), np.sin(theta)), axis=1)
    obs_centers = np.stack((pos[pair_obs] + axis[pair_obs], pos[pair_obs] - axis[pair_obs]), axis=1)
    nbr_centers = np.stack((pos[pair_nbr] + axis[pair_nbr], pos[pair_nbr] - axis[pair_nbr]), axis=1)
    cand = obs_centers[:, :, None, :] - nbr_centers[:, None, :, :]
    cand = cand.reshape(len(pair_obs), 4, 2)
    best = np.argmin(np.hypot(cand[:, :, 0], cand[:, :, 1]), axis=1)
    return cand[np.arange(len(pair_obs)), best]


class SFMPlanner(LocalPlanner):
    supports_pool: bool = True

    PARAM_DEFAULTS: ClassVar[dict[str, ParamDist]] = {
        "relaxation_time": ParamDist(0.5, 0.05),
        "repulsion_strength": ParamDist(2.1, 0.2),
        "repulsion_range": ParamDist(0.3, 0.03),
        "anisotropy": ParamDist(0.5, 0.0),
        # sideways share of the push from a walker coming towards one, to the planner's `side` (the node's
        # global_planner.lane_side): both sidestep the same way and pass, as walkers with a side preference do (Helbing &
        # Molnár 1995; Moussaïd et al. 2009), instead of pushing each other back head-on
        "side_bias": ParamDist(0.5, 0.0),
    }

    def __init__(
        self,
        wall_repulsion_strength: float = _DEFAULT_WALL_REPULSION_STRENGTH,
        wall_repulsion_range: float = _DEFAULT_WALL_REPULSION_RANGE,
        occlusion: bool = True,
    ):
        self.wall_repulsion_strength = wall_repulsion_strength
        self.wall_repulsion_range = wall_repulsion_range
        #: social repulsion only from the neighbours one can see: a neighbour hidden behind a nearer neighbour's body
        #: does not push. Without it a walker in a dense crowd is pushed back by every row ahead within its vision
        #: range (~40 walkers), and a long body (capsule), whose distances count from its front end, by about twice as
        #: much as a round body there: wheelchair users stood still in dense two-way crowds while adults crept on.
        self.occlusion = occlusion
        #: the side walkers sidestep to from an oncoming neighbour: +1 right, -1 left, 0 never (`set_side`)
        self.side = 0.0
        self._wall_segments: Segments = []
        self._wall_segments_np: np.ndarray = np.empty((0, 2, 2), dtype=np.float64)
        self._wall_p1: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._wall_d: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._wall_len_sq: np.ndarray = np.empty(0, dtype=np.float64)
        self._wall_grid = WallGrid(np.empty((0, 4), dtype=np.float64))
        self._last_forces: dict[int, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = {}
        self._last_force_arrays: tuple | None = None
        self._last_agents: Sequence[BaseAgent] | None = None

        self._gain_strength_scale = np.ones((0, 0), dtype=np.float64)
        self._gain_range_scale = np.ones((0, 0), dtype=np.float64)
        self._ensure_gain_classes(interaction_classes.ROBOT + 1)

        self._relaxation_time = np.zeros(0, dtype=np.float64)
        self._repulsion_strength = np.zeros(0, dtype=np.float64)
        self._repulsion_range = np.zeros(0, dtype=np.float64)
        self._anisotropy = np.zeros(0, dtype=np.float64)
        self._side_bias = np.zeros(0, dtype=np.float64)
        #: per row whether it can step sideways (holonomic): one that moves only along its heading (wheelchair, walking
        #: frame, rollator) sidesteps by turning, so it keeps the share of a mutual sidestep
        self._sidesteps = np.zeros(0, dtype=np.bool_)
        self._warmup()

    def _warmup(self) -> None:
        grid = WallGrid(np.array([[0.0, 0.0, 1.0, 0.0]]))
        p1 = np.ascontiguousarray(grid.segments[:, :2])
        d = np.ascontiguousarray(grid.segments[:, 2:] - p1)
        self._run_wall_kernel(np.zeros((2, 2), dtype=np.float64), np.full(2, 0.3), np.zeros(2), np.array([0.0, 0.5]), grid, p1, d, np.sum(d**2, axis=1))
        _occluded_kernel(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), np.zeros(3), np.array([0.0, 0.2, 0.0]), np.full(3, 0.3), np.array([0, 2, 2, 2], dtype=np.int64), np.array([1, 2], dtype=np.int64), np.zeros(2, dtype=np.bool_))

    def _ensure_gain_classes(self, count: int) -> None:
        old = self._gain_strength_scale.shape[0]
        count = max(count, interaction_classes.count())
        if count <= old:
            return
        self._gain_strength_scale = _grow_gains(self._gain_strength_scale, count)
        self._gain_range_scale = _grow_gains(self._gain_range_scale, count)
        names = {interaction_classes.name(i): i for i in range(min(count, interaction_classes.count()))}
        for (a, b), (s, r) in _DEFAULT_CLASS_GAINS.items():
            i = names.get(a)
            j = names.get(b)
            if i is None or j is None or (i < old and j < old):
                continue
            self._gain_strength_scale[i, j] = s
            self._gain_range_scale[i, j] = r

    def _run_wall_kernel(self, pos: np.ndarray, radius: np.ndarray, theta: np.ndarray, axial_offset: np.ndarray, grid: WallGrid, p1: np.ndarray, d: np.ndarray, len_sq: np.ndarray) -> np.ndarray:
        out = np.empty((pos.shape[0], 2), dtype=np.float64)
        _wall_forces_kernel(
            np.ascontiguousarray(pos, dtype=np.float64),
            np.ascontiguousarray(radius, dtype=np.float64),
            np.ascontiguousarray(theta, dtype=np.float64),
            np.ascontiguousarray(axial_offset, dtype=np.float64),
            p1,
            d,
            len_sq,
            grid.cell_start,
            grid.cell_walls,
            grid.wall_cx0,
            grid.wall_cy0,
            grid.origin_x,
            grid.origin_y,
            grid.cell,
            grid.nx,
            grid.ny,
            float(self.wall_repulsion_strength),
            float(self.wall_repulsion_range),
            out,
        )
        return out

    def attach(self, pool: AgentPool) -> None:
        self._allocate_soa(pool.capacity)
        pool.register_extension(self)

    def _allocate_soa(self, cap: int) -> None:
        self._relaxation_time = np.zeros(cap, dtype=np.float64)
        self._repulsion_strength = np.zeros(cap, dtype=np.float64)
        self._repulsion_range = np.zeros(cap, dtype=np.float64)
        self._anisotropy = np.zeros(cap, dtype=np.float64)
        self._side_bias = np.zeros(cap, dtype=np.float64)
        self._sidesteps = np.zeros(cap, dtype=np.bool_)

    def on_pool_grow(self, new_capacity: int, old_capacity: int) -> None:
        self._relaxation_time = _resize_1d(self._relaxation_time, new_capacity, old_capacity)
        self._repulsion_strength = _resize_1d(self._repulsion_strength, new_capacity, old_capacity)
        self._repulsion_range = _resize_1d(self._repulsion_range, new_capacity, old_capacity)
        self._anisotropy = _resize_1d(self._anisotropy, new_capacity, old_capacity)
        self._side_bias = _resize_1d(self._side_bias, new_capacity, old_capacity)
        self._sidesteps = _resize_1d(self._sidesteps, new_capacity, old_capacity)

    def set_side(self, lane_side: str) -> None:
        """The side walkers sidestep to from an oncoming neighbour: right, left or none."""
        self.side = {"right": 1.0, "left": -1.0}.get(lane_side, 0.0)

    def _param(self, lp: dict, key: str) -> float:
        try:
            return float(lp[key])
        except (KeyError, TypeError):
            return float(self.PARAM_DEFAULTS[key].mean)

    def on_pool_add(self, idx: int, agent: BaseAgent) -> None:
        lp = agent.params.local_planner_params
        self._relaxation_time[idx] = self._param(lp, "relaxation_time")
        self._repulsion_strength[idx] = self._param(lp, "repulsion_strength")
        self._repulsion_range[idx] = self._param(lp, "repulsion_range")
        self._anisotropy[idx] = self._param(lp, "anisotropy")
        self._side_bias[idx] = self._param(lp, "side_bias")
        loc = getattr(agent.params, "locomotion", None)
        self._sidesteps[idx] = not (loc is not None and bool(loc.active) and int(loc.kinematics) == KINEMATICS.index("along_heading"))

    def on_pool_update(self, idx: int, agent: BaseAgent) -> None:
        self.on_pool_add(idx, agent)

    def on_pool_swap(self, idx: int, last: int) -> None:
        self._relaxation_time[idx] = self._relaxation_time[last]
        self._repulsion_strength[idx] = self._repulsion_strength[last]
        self._repulsion_range[idx] = self._repulsion_range[last]
        self._anisotropy[idx] = self._anisotropy[last]
        self._side_bias[idx] = self._side_bias[last]
        self._sidesteps[idx] = self._sidesteps[last]

    def on_pool_reset(self) -> None:
        pass

    def apply_policy_params(self, params_json: str) -> None:
        """Set class gain entries from {"kind_gains": {"<observer>_<neighbor>": {"strength_scale": s, "range_scale": r}}}, all or none."""
        if not params_json:
            return
        try:
            blob = json.loads(params_json)
        except ValueError as exc:
            raise ValueError(f"not JSON ({exc}): {params_json}") from None
        if not isinstance(blob, dict) or set(blob) != {"kind_gains"} or not isinstance(blob["kind_gains"], dict):
            raise ValueError(f'expected {{"kind_gains": {{"<observer>_<neighbor>": {{...}}}}}}, got {params_json}')
        updates: list[tuple[str, str, dict[str, float]]] = []
        for key, entry in blob["kind_gains"].items():
            a, _, b = key.partition("_")
            if not a or not b or not isinstance(entry, dict) or not entry or set(entry) - {"strength_scale", "range_scale"}:
                raise ValueError(f'kind_gains.{key}: expected "<observer>_<neighbor>": {{"strength_scale": s, "range_scale": r}}, got {entry!r}')
            for name, value in entry.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"kind_gains.{key}.{name}: expected a non-negative number, got {value!r}")
            updates.append((a.lower(), b.lower(), entry))
        for a, b, entry in updates:
            i = interaction_classes.index(a)
            j = interaction_classes.index(b)
            self._ensure_gain_classes(max(i, j) + 1)
            if "strength_scale" in entry:
                self._gain_strength_scale[i, j] = float(entry["strength_scale"])
            if "range_scale" in entry:
                self._gain_range_scale[i, j] = float(entry["range_scale"])

    def set_walls(self, segments: Segments) -> None:
        self._wall_segments = list(segments)
        if segments:
            self._wall_segments_np = np.array(segments, dtype=np.float64).reshape(-1, 2, 2)
        else:
            self._wall_segments_np = np.empty((0, 2, 2), dtype=np.float64)
        self._wall_p1 = np.ascontiguousarray(self._wall_segments_np[:, 0, :])
        self._wall_d = np.ascontiguousarray(self._wall_segments_np[:, 1, :] - self._wall_p1)
        self._wall_len_sq = np.sum(self._wall_d**2, axis=1)
        self._wall_grid = WallGrid(self._wall_segments_np.reshape(-1, 4))
        self._logger.info(f"Loaded {len(segments)} wall segment(s)")

    def _compute_forces_pool(self, pool: AgentPool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = pool.n
        pos = pool.pos[:n]
        vel = pool.vel[:n]
        goal = pool.goal_pos[:n]
        has_goal = pool.has_goal[:n]

        desired_v = pool.desired_vel[:n]
        relax = self._relaxation_time[:n]
        rep_str = self._repulsion_strength[:n]
        rep_rng = self._repulsion_range[:n]
        radii = pool.agent_radius[:n]

        if relax.shape[0] != n:
            raise RuntimeError(f"{type(self).__name__}: parameter arrays hold {relax.shape[0]} rows for {n} pooled agents, this planner was never attached to the pool (AgentPool.attach_late)")

        d_goal = goal - pos
        dist_goal = np.hypot(d_goal[:, 0], d_goal[:, 1])[:, None]
        dist_goal_safe = np.maximum(dist_goal, _EPS)
        e_goal = d_goal / dist_goal_safe

        speed_scale = np.ones(n, dtype=np.float64)
        f_rep = np.zeros((n, 2), dtype=np.float64)
        indptr = pool.neighbor_indptr
        indices = pool.neighbor_indices

        aniso = self._anisotropy[:n]

        if len(indices) > 0:
            pair_obs = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
            pair_nbr = indices
            pair_obs, pair_nbr = _aware_in_touch(pool, n, pair_obs, pair_nbr)

            offsets = pool.axial_offset[:n]
            if np.any(offsets > 0.0):
                diff = _closest_disk_diff(pos, pool.theta[:n], offsets, pair_obs, pair_nbr)
            else:
                diff = pos[pair_obs] - pos[pair_nbr]
            dists = np.hypot(diff[:, 0], diff[:, 1])
            dists = np.maximum(dists, _EPS)
            normals = diff / dists[:, None]

            cls_arr = pool.interaction_class[:n]
            self._ensure_gain_classes(int(cls_arr.max()) + 1)
            n_cls = self._gain_strength_scale.shape[0]
            obs_cls = np.clip(cls_arr[pair_obs].astype(np.int64), 0, n_cls - 1)
            nbr_cls = np.clip(cls_arr[pair_nbr].astype(np.int64), 0, n_cls - 1)
            s_scale = self._gain_strength_scale[obs_cls, nbr_cls]
            r_scale = self._gain_range_scale[obs_cls, nbr_cls]

            r_ij = radii[pair_obs] + radii[pair_nbr]
            eff_strength = rep_str[pair_obs] * s_scale
            eff_range = rep_rng[pair_obs] * r_scale
            nbr_is_robot = pool.kind[pair_nbr] == KIND_ROBOT
            if np.any(nbr_is_robot):
                eff_strength = eff_strength.copy()
                eff_range = eff_range.copy()
                robot_pairs = pair_obs[nbr_is_robot]
                eff_strength[nbr_is_robot] *= pool.robot_repulsion_gain[robot_pairs]
                eff_range[nbr_is_robot] *= pool.robot_reaction_gain[robot_pairs]
                halting = np.flatnonzero(nbr_is_robot & pool.robot_halt[pair_obs])
                if halting.size > 0:
                    obs = pair_obs[halting]
                    robot_speed = np.hypot(pool.vel[pair_nbr[halting], 0], pool.vel[pair_nbr[halting], 1])
                    waits, scale = _halt_response(diff[halting], pool.theta[obs], r_ij[halting], robot_speed)
                    eff_strength[halting[waits]] = 0.0  # no steering around a robot it waits for
                    np.minimum.at(speed_scale, obs[waits], scale[waits])
            eff_range = np.maximum(eff_range, 1e-4)
            magnitudes = eff_strength * np.exp((r_ij - dists) / eff_range)
            if self.occlusion:
                hidden = np.zeros(len(pair_obs), dtype=np.bool_)
                _occluded_kernel(
                    np.ascontiguousarray(pos, dtype=np.float64),
                    np.ascontiguousarray(pool.theta[:n], dtype=np.float64),
                    np.ascontiguousarray(pool.axial_offset[:n], dtype=np.float64),
                    np.ascontiguousarray(radii, dtype=np.float64),
                    np.ascontiguousarray(indptr[: n + 1], dtype=np.int64),
                    np.ascontiguousarray(indices, dtype=np.int64),
                    hidden,
                )
                magnitudes = np.where(hidden, 0.0, magnitudes)

            lam = aniso[pair_obs]
            cos_phi = np.sum(-normals * e_goal[pair_obs], axis=1)
            w = lam + (1.0 - lam) * 0.5 * (1.0 + cos_phi)
            magnitudes *= w

            pair_forces = magnitudes[:, None] * normals
            bias = self._side_bias[:n][pair_obs] * self.side
            if self.side != 0.0 and np.any(bias != 0.0):
                # a neighbour ahead that walks towards one: a sideways push to one's preferred side. Each of two who see
                # each other steps aside by its share; a long-cane user (no sight: it senses others by its cane alone)
                # that does not sense this walker keeps its line and takes no share, so this walker, who sees it, steps
                # aside for both. Once they touch, they are aware of each other (`_aware_in_touch`) and each takes its
                # share. The push of the bodies stays as it is. One that moves only along its heading steps aside
                # by turning: it keeps its share, as a turn across the stream is no step aside.
                blind_nbr = (pool.vision_range[pair_nbr] <= 0.0) & (pool.vision_range[pair_obs] > 0.0) & ~nbr_is_robot & self._sidesteps[:n][pair_obs]
                if np.any(blind_nbr):
                    seen = np.sort(pair_obs.astype(np.int64) * n + pair_nbr)
                    back = pair_nbr.astype(np.int64) * n + pair_obs
                    at = np.minimum(np.searchsorted(seen, back), len(seen) - 1)
                    bias = np.where(blind_nbr & (seen[at] != back), 2.0 * bias, bias)
                e_i = e_goal[pair_obs]
                nbr_speed_sq = np.sum(vel[pair_nbr] * vel[pair_nbr], axis=1)
                intent_oncoming = (nbr_speed_sq < 0.0625) & has_goal[pair_nbr] & (np.sum(e_goal[pair_nbr] * e_i, axis=1) < -0.3)
                oncoming = (cos_phi > 0.0) & ((np.sum(vel[pair_nbr] * e_i, axis=1) < 0.0) | intent_oncoming) & has_goal[pair_obs]
                side = np.column_stack([e_i[:, 1], -e_i[:, 0]])
                pair_forces = pair_forces + (magnitudes * bias * oncoming)[:, None] * side
            np.add.at(f_rep, pair_obs, pair_forces)

        pool.robot_halted[:n] |= has_goal & (speed_scale == 0.0)  # this planner's rows only: has_goal is theirs alone
        f_att = ((desired_v * speed_scale)[:, None] * e_goal - vel) / relax[:, None]
        at_goal = (dist_goal[:, 0] < _EPS) | ~has_goal
        f_att[at_goal] = 0.0

        f_wall = self._compute_wall_forces_vectorized(pos, radii, pool.theta[:n], pool.axial_offset[:n])

        return f_att, f_rep, f_wall, at_goal

    def _stash_force_arrays(self, pool: AgentPool, n: int, f_att: np.ndarray, f_rep: np.ndarray, f_wall: np.ndarray) -> None:
        self._last_force_arrays = (
            pool.agent_ids[:n].copy(),
            pool.pos[:n].copy(),
            f_att.copy(),
            f_rep.copy(),
            f_wall.copy(),
        )

    def compute_pool(self, pool: AgentPool, store_forces: bool = False, dt: float = 1.0) -> None:
        n = pool.n
        if n == 0:
            self._last_forces = {}
            self._last_force_arrays = None
            return

        f_att, f_rep, f_wall, at_goal = self._compute_forces_pool(pool)
        vel = pool.vel[:n]
        max_v = pool.max_velocity[:n]

        total_f = f_att + f_rep + f_wall
        new_vel = vel + total_f * dt

        speed = np.hypot(new_vel[:, 0], new_vel[:, 1])
        too_fast = speed > max_v
        if np.any(too_fast):
            new_vel[too_fast] *= (max_v[too_fast] / speed[too_fast])[:, None]

        new_vel[at_goal] = 0.0
        _stand_rather_than_back_off(pool, n, new_vel, at_goal)
        pool.vel[:n] = new_vel

        if store_forces:
            self._stash_force_arrays(pool, n, f_att, f_rep, f_wall)
        else:
            self._last_force_arrays = None

    def _compute_wall_forces_vectorized(
        self,
        agent_pos: np.ndarray,
        agent_radius: np.ndarray,
        theta: np.ndarray | None = None,
        axial_offset: np.ndarray | None = None,
    ) -> np.ndarray:
        n: int = agent_pos.shape[0]
        if self._wall_segments_np.shape[0] == 0:
            return np.zeros((n, 2), dtype=np.float64)
        if theta is None:
            theta = np.zeros(n, dtype=np.float64)
        if axial_offset is None:
            axial_offset = np.zeros(n, dtype=np.float64)

        return self._run_wall_kernel(agent_pos, agent_radius, theta, axial_offset, self._wall_grid, self._wall_p1, self._wall_d, self._wall_len_sq)

    def _compute_forces_scalar(
        self,
        agent: BaseAgent,
        goal: Pose2D,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]] | None:
        params = agent.params
        belief = agent.belief

        lp = params.local_planner_params
        agent_radius: float = params.agent_radius

        cur_x, cur_y = agent.state.pose.x, agent.state.pose.y
        cur_vx, cur_vy = agent.state.velocity

        dx_goal = goal.x - cur_x
        dy_goal = goal.y - cur_y
        dist_goal = np.hypot(dx_goal, dy_goal)
        if dist_goal < _EPS:
            return None

        e_goal_x = dx_goal / dist_goal
        e_goal_y = dy_goal / dist_goal

        speed_scale = 1.0
        f_rep_x = 0.0
        f_rep_y = 0.0
        if belief is not None:
            neighbors = [ag for ag in belief.observed_agents if ag.agent_id != agent.state.agent_id]
            if neighbors:
                other_pos = np.empty((len(neighbors), 2), dtype=np.float64)
                nbr_cls = np.empty(len(neighbors), dtype=np.int64)
                for i, ag in enumerate(neighbors):
                    other_pos[i, 0] = ag.pose.x
                    other_pos[i, 1] = ag.pose.y
                    nbr_cls[i] = ag.kind

                diff = np.array([cur_x, cur_y]) - other_pos
                dists = np.maximum(np.linalg.norm(diff, axis=1), _EPS)
                normals = diff / dists[:, np.newaxis]

                obs_cls = int(agent.state.kind)
                self._ensure_gain_classes(max(obs_cls, int(nbr_cls.max())) + 1)
                n_cls = self._gain_strength_scale.shape[0]
                obs_cls = min(max(obs_cls, 0), n_cls - 1)
                nbr_cls = np.clip(nbr_cls, 0, n_cls - 1)
                s_scale = self._gain_strength_scale[obs_cls, nbr_cls]
                r_scale = self._gain_range_scale[obs_cls, nbr_cls]

                r_ij = 2.0 * agent_radius
                eff_s = lp["repulsion_strength"] * s_scale
                eff_r = lp["repulsion_range"] * r_scale
                rep_gain = agent.params.perception.robot_repulsion_gain
                react_gain = agent.params.perception.robot_reaction_gain
                is_robot_nbr = nbr_cls == KIND_ROBOT
                if np.any(is_robot_nbr):
                    eff_s = eff_s.copy()
                    eff_r = eff_r.copy()
                    eff_s[is_robot_nbr] *= rep_gain
                    eff_r[is_robot_nbr] *= react_gain
                    if agent.params.perception.robot_halt:
                        robots = np.flatnonzero(is_robot_nbr)
                        robot_speed = np.array([math.hypot(*neighbors[k].velocity) for k in robots])
                        heading = np.full(robots.size, agent.state.pose.theta)
                        waits, scale = _halt_response(diff[robots], heading, np.full(robots.size, r_ij), robot_speed)
                        eff_s[robots[waits]] = 0.0  # no steering around a robot it waits for
                        speed_scale = float(scale[waits].min(initial=1.0))
                eff_r = np.maximum(eff_r, 1e-4)
                magnitudes = eff_s * np.exp((r_ij - dists) / eff_r)

                cos_phi = -normals[:, 0] * e_goal_x + -normals[:, 1] * e_goal_y
                w = lp["anisotropy"] + (1.0 - lp["anisotropy"]) * 0.5 * (1.0 + cos_phi)
                magnitudes *= w

                forces = magnitudes[:, np.newaxis] * normals
                f_rep_x = float(forces[:, 0].sum())
                f_rep_y = float(forces[:, 1].sum())

        f_att_x = (params.desired_velocity * speed_scale * e_goal_x - cur_vx) / lp["relaxation_time"]
        f_att_y = (params.desired_velocity * speed_scale * e_goal_y - cur_vy) / lp["relaxation_time"]

        f_wall_x = 0.0
        f_wall_y = 0.0
        if self._wall_segments:
            f_wall_x, f_wall_y = self._compute_wall_forces_scalar(cur_x, cur_y, agent_radius)

        return (f_att_x, f_att_y), (f_rep_x, f_rep_y), (f_wall_x, f_wall_y), (e_goal_x, e_goal_y)

    def compute(
        self,
        agents: Sequence[BaseAgent],
        global_goals: dict[int, Pose2D],
        dt: float = 1.0,
    ) -> dict[int, tuple[float, float]]:
        self._last_agents = agents
        if not agents:
            self._last_forces = {}
            return {}

        velocities: dict[int, tuple[float, float]] = {}
        last_forces: dict[int, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = {}

        for agent in agents:
            agent_id = agent.state.agent_id
            goal = global_goals.get(agent_id)
            if goal is None:
                velocities[agent_id] = (0.0, 0.0)
                continue

            forces = self._compute_forces_scalar(agent, goal)
            if forces is None:
                velocities[agent_id] = (0.0, 0.0)
                continue
            (f_att_x, f_att_y), (f_rep_x, f_rep_y), (f_wall_x, f_wall_y), _ = forces

            cur_vx, cur_vy = agent.state.velocity
            total_fx = f_att_x + f_rep_x + f_wall_x
            total_fy = f_att_y + f_rep_y + f_wall_y
            new_vx = cur_vx + total_fx * dt
            new_vy = cur_vy + total_fy * dt

            max_velocity = agent.params.max_velocity
            speed = np.hypot(new_vx, new_vy)
            if speed > max_velocity:
                scale = max_velocity / speed
                new_vx *= scale
                new_vy *= scale

            velocities[agent_id] = (float(new_vx), float(new_vy))
            last_forces[agent_id] = (
                (f_att_x, f_att_y),
                (f_rep_x, f_rep_y),
                (f_wall_x, f_wall_y),
            )

        self._last_forces = last_forces
        return velocities

    def publish_markers(self, pub: MarkerPublisher) -> None:
        from visualization_msgs.msg import Marker

        from arena_humansim.core.viz import rgba

        c_goal = rgba(0.2, 0.9, 0.2, 0.7)
        c_social = rgba(1.0, 0.2, 0.2, 0.7)
        c_obstacle = rgba(1.0, 0.6, 0.0, 0.7)
        scale = 0.3

        goal_view = pub.view("f_goal", Marker.ARROW)
        social_view = pub.view("f_social", Marker.ARROW)
        obstacle_view = pub.view("f_obstacle", Marker.ARROW)

        if self._last_force_arrays is not None:
            ids, pos, f_att, f_rep, f_wall = self._last_force_arrays
            for i in range(len(ids)):
                aid = int(ids[i])
                x, y = float(pos[i, 0]), float(pos[i, 1])
                fg = (float(f_att[i, 0]), float(f_att[i, 1]))
                fs = (float(f_rep[i, 0]), float(f_rep[i, 1]))
                fo = (float(f_wall[i, 0]), float(f_wall[i, 1]))
                self._emit_force(goal_view, aid, x, y, fg, scale, c_goal)
                self._emit_force(social_view, aid, x, y, fs, scale, c_social)
                self._emit_force(obstacle_view, aid, x, y, fo, scale, c_obstacle)
        elif self._last_forces and self._last_agents is not None:
            for agent in self._last_agents:
                aid = agent.state.agent_id
                forces = self._last_forces.get(aid)
                if forces is None:
                    continue
                x, y = agent.state.pose.x, agent.state.pose.y
                fg, fs, fo = forces
                self._emit_force(goal_view, aid, x, y, fg, scale, c_goal)
                self._emit_force(social_view, aid, x, y, fs, scale, c_social)
                self._emit_force(obstacle_view, aid, x, y, fo, scale, c_obstacle)

    @staticmethod
    def _emit_force(view: MarkerView, aid: int, x: float, y: float, f: tuple[float, float], scale: float, color: ColorRGBA) -> None:
        from geometry_msgs.msg import Point

        if abs(f[0]) < 1e-4 and abs(f[1]) < 1e-4:
            return
        m, new = view.get(aid)
        if new:
            m.scale.x, m.scale.y, m.scale.z = 0.02, 0.04, 0.04
            m.color = color
            m.points = [Point(), Point()]
        m.points[0].x, m.points[0].y, m.points[0].z = x, y, 0.15  # pyright: ignore[reportIndexIssue]
        m.points[1].x = x + f[0] * scale  # pyright: ignore[reportIndexIssue]
        m.points[1].y = y + f[1] * scale  # pyright: ignore[reportIndexIssue]
        m.points[1].z = 0.15  # pyright: ignore[reportIndexIssue]

    def _compute_wall_forces_scalar(self, px: float, py: float, agent_radius: float) -> tuple[float, float]:
        f_wall_x = 0.0
        f_wall_y = 0.0

        for seg in self._wall_segments:
            (x1, y1), (x2, y2) = seg
            sx, sy = x2 - x1, y2 - y1
            seg_len_sq = sx * sx + sy * sy
            if seg_len_sq < _EPS:
                cp_x, cp_y = x1, y1
            else:
                t = ((px - x1) * sx + (py - y1) * sy) / seg_len_sq
                t = max(0.0, min(1.0, t))
                cp_x = x1 + t * sx
                cp_y = y1 + t * sy

            dx = px - cp_x
            dy = py - cp_y
            dist = np.hypot(dx, dy)
            if dist < _EPS:
                continue

            nx = dx / dist
            ny = dy / dist

            magnitude = self.wall_repulsion_strength * np.exp((agent_radius - dist) / self.wall_repulsion_range)
            f_wall_x += magnitude * nx
            f_wall_y += magnitude * ny

        return f_wall_x, f_wall_y
