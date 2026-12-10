"""Directional lanes: the half of a corridor a walker keeps, relative to the corridor's centre between its guide walls.

A corridor here is the free space between two shoreline guide walls (free-standing pillars and small islands are not
guide walls, so a colonnade does not split a hall into bays). At a point, its nearest guide wall and the nearest guide
wall across from it bound the local cross-section: the nearest wall whose nearest point lies nearer straight across than
along the corridor (`LANE_ACROSS`), not only the one a ray straight across hits (from the outer half of a bend's apex
that ray passes by the inner corner; from the inner corner it ends in the outer corner, beyond the nearer outer walls).
The centre lies as far from the one as from the other (the corridor's medial axis, which curves round the inner corner
of a bend), the width is the sum of the two distances, and the corridor runs on along the centre's level lines. Where
nothing lies across within `LANE_CAST_FAR` (an open hall), or the walls do not run on along the cross-section's axis for
longer than it is wide, along both its lanes (a room, also one with a door in line with its centre: `LANE_ELONGATION`),
there is no lane.

A lane also needs a wall beside the walker: one of the two walls that bound the cross-section has to run on alongside it,
ahead and behind (`_wall_runs`). Followed along its free face, a wall runs on round corners that turn towards the walker
(the outer wall of a bend wraps round it) and past recesses and bumps shallower than the corridor is wide, and ends where
it recedes from the walker's side by more than the corridor's width (the mouth of a junction, the inner corner of a
bend) or stops. So through a bend the outer wall keeps the lane, at the through side of a T the straight wall does, and
up to a junction's opening the lane holds in full; beyond it, where the walls on both sides have ended, there is none
(the centre axis there runs on into the opposite arm, so the axis condition alone would keep the lane). Walkers keep
their side to the mouth and cross the other stream inside the junction. A wall alongside for no more than the width
makes no corridor, as the axis' run does not (a short pier between two openings, the side of a niche: `_alongside`).

The router prices walking on the far side of the centre (`wrong_side`) and narrows each passage to the walker's own
side where its route crosses it there, so lanes come from the route search itself: around a bend the outer turn keeps
the outer half, at a junction the streams cross where the cross-sections end.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from arena_humansim.utils.mesh import TOL, SegIndex, _expand, split_segments

#: Guide walls further than this across a point leave it without a lane [m]
LANE_CAST_FAR = 16.0
#: A cross-section narrower than `LANE_CORRIDOR_MIN` keeps no lanes (one walker passes another only by stepping aside);
#: lanes reach full weight `LANE_RAMP` above it [m]
LANE_CORRIDOR_MIN, LANE_RAMP = 2.2, 0.8
#: A cross-section has full lanes where the walls run on along its axis for at least this many times its width, none
#: where they run on for no more than its width (a room)
LANE_ELONGATION = 2.0
#: A guide wall lies across a point when its nearest point is within this angle of straight across from the point's nearest
#: wall, i.e. nearer straight across than along the corridor [rad]; a wall meeting the nearest one at a corner lies beside.
LANE_ACROSS = np.pi / 4
#: The nearest guide wall is looked for within these radii in turn, the last one half of `LANE_CAST_FAR` [m]
_SEARCH = (1.0, 2.0, 4.0, LANE_CAST_FAR / 2)
#: Points closer than this to a guide wall take no lane direction from it [m]
_ON_WALL = 1e-6


#: Cell size of the ray grid [m]; each guide wall is listed in every cell its bounding box, grown by `_RAY_PAD`, overlaps,
#: so a ray walking its cells meets every wall it hits despite rounding [m]
_RAY_CELL, _RAY_PAD = 1.0, 1e-6
#: Points per task of the offsets kernel
_BLOCK = 256
#: Corridor widths the walls' runs alongside are measured for (`_wall_runs`), interpolated between: from
#: `LANE_CORRIDOR_MIN` in steps of a factor sqrt(2) to beyond the widest cross-section, 2 * `LANE_CAST_FAR` [m]
_WIDTHS = LANE_CORRIDOR_MIN * np.sqrt(2.0) ** np.arange(int(np.ceil(2.0 * np.log2(2.0 * LANE_CAST_FAR / LANE_CORRIDOR_MIN))) + 1)


@njit(cache=True, inline="always")
def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True)
def _cast(ox: float, oy: float, dx: float, dy: float, cap: float, seg: np.ndarray, start: np.ndarray, items: np.ndarray, gx: float, gy: float, cell: float, nx: int, ny: int) -> tuple[float, int, float]:
    """Ray parameter of the first guide wall hit along (ox, oy) + t * (dx, dy), capped at `cap`: as `wall_grid.cast_one`
    (the same test per wall, the least parameter of all), walking the ray's cells in order and stopping past the hit.
    With it the wall hit and the hit's parameter along that wall (-1 and nan without a hit)."""
    best = cap
    bw, bu = -1, np.nan
    # the part of the ray inside the grid
    t0, t1 = 0.0, cap
    x0, x1, y0, y1 = gx, gx + nx * cell, gy, gy + ny * cell
    if dx == 0.0:
        if ox < x0 or ox > x1:
            return best, bw, bu
    else:
        a, b = (x0 - ox) / dx, (x1 - ox) / dx
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    if dy == 0.0:
        if oy < y0 or oy > y1:
            return best, bw, bu
    else:
        a, b = (y0 - oy) / dy, (y1 - oy) / dy
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    if t0 > t1:
        return best, bw, bu
    cx = min(max(int(math.floor((ox + t0 * dx - gx) / cell)), 0), nx - 1)
    cy = min(max(int(math.floor((oy + t0 * dy - gy) / cell)), 0), ny - 1)
    sx = 1 if dx > 0.0 else -1
    sy = 1 if dy > 0.0 else -1
    tx = (gx + (cx + (1 if dx > 0.0 else 0)) * cell - ox) / dx if dx != 0.0 else np.inf
    ty = (gy + (cy + (1 if dy > 0.0 else 0)) * cell - oy) / dy if dy != 0.0 else np.inf
    ex_ = cell / abs(dx) if dx != 0.0 else np.inf
    ey_ = cell / abs(dy) if dy != 0.0 else np.inf
    slack = 1e-9 * (1.0 + cap)
    while True:
        k = cy * nx + cx
        for s in range(start[k], start[k + 1]):
            w = items[s]
            ax = seg[w, 0]
            ay = seg[w, 1]
            ex = seg[w, 2] - ax
            ey = seg[w, 3] - ay
            wx = ax - ox
            wy = ay - oy
            denom = dx * ey - dy * ex
            if abs(denom) <= 1e-12:
                continue
            t = (wx * ey - wy * ex) / denom
            u = (wx * dy - wy * dx) / denom
            if 0.0 <= t < best and 0.0 <= u <= 1.0:
                best, bw, bu = t, w, u
        # the next cell along the ray, while a hit there could come before the best one
        if min(tx, ty) > min(best, t1) + slack:
            break
        if tx < ty:
            cx += sx
            tx += ex_
            if cx < 0 or cx >= nx:
                break
        else:
            cy += sy
            ty += ey_
            if cy < 0 or cy >= ny:
                break
    return best, bw, bu


@njit(cache=True)
def _nearest(px: float, py: float, r: float, across: bool, ux: float, uy: float, cos: float, A: np.ndarray, B: np.ndarray, lox: float, loy: float, h: float, mx: int, my: int, cells: np.ndarray, items: np.ndarray, out: np.ndarray) -> bool:
    """The nearest wall within `r` of (px, py) as (distance, x, y, wall, parameter along the wall) in `out`; False where
    none. `across`: only walls whose nearest point lies within `cos` of straight along (ux, uy) and further than
    `_ON_WALL`, the last of equal ones (as `SegIndex.nearest_points` and the cross-section search scan the index's cells,
    row by row)."""
    nx_ = mx + 1
    c0x = min(max(int(math.floor((px - r - lox) / h)), 0), mx)
    c0y = min(max(int(math.floor((py - r - loy) / h)), 0), my)
    c1x = min(max(int(math.floor((px + r - lox) / h)), 0), mx)
    c1y = min(max(int(math.floor((py + r - loy) / h)), 0), my)
    best = np.inf
    bx = by = bt = np.nan
    bj = -1
    for cy in range(c0y, c1y + 1):
        for cx in range(c0x, c1x + 1):
            k = cy * nx_ + cx
            for s in range(cells[k], cells[k + 1]):
                j = items[s]
                ax, ay = A[j, 0], A[j, 1]
                dx, dy = B[j, 0] - ax, B[j, 1] - ay
                l2 = max(dx * dx + dy * dy, 1e-300)
                t = min(max(((px - ax) * dx + (py - ay) * dy) / l2, 0.0), 1.0)
                cx_, cy_ = ax + t * dx, ay + t * dy
                d = math.hypot(px - cx_, py - cy_)
                if across:
                    if not ((cx_ - px) * ux + (cy_ - py) * uy >= cos * d and d <= r and d > _ON_WALL):
                        continue
                    if d <= best:
                        best, bx, by, bj, bt = d, ax + t * (B[j, 0] - ax), ay + t * (B[j, 1] - ay), j, t
                elif d < best:
                    best, bx, by, bj, bt = d, ax + t * (B[j, 0] - ax), ay + t * (B[j, 1] - ay), j, t
    out[0], out[1], out[2], out[3], out[4] = best, bx, by, bj, bt
    return best <= r


# compiled on import (a signature, as `_alongside`), not on the first walls: their first load stays about as quick
@njit("float64[:, :, :, ::1](float64[:, :], int64[:, :], float64[:])", cache=True)
def _wall_runs(P: np.ndarray, E: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """How far each guide wall runs on alongside a corridor `widths[l]` wide, beyond each end of each of its sub-edges and
    along either face: (m, 2, 2, len(widths)) for sub-edge k from P[E[k, 0]] to P[E[k, 1]], way 0 beyond its second end
    and 1 beyond its first (walking it backwards), face 0 on the left of the walk and 1 on its right.

    The walk keeps the face on its side: at a vertex it goes on along the wall that turns most towards the face, round
    the end of a wall that stops. It runs on until the wall has receded from the sub-edge's line by more than the width,
    away from the face (an opening on that side: the mouth of a junction, a room deeper than the corridor is wide) or back
    against the walk (round a wall's end), or for twice the width. The run is measured along the sub-edge's line, not
    along the walk: how far the wall reaches on along the line, ahead of the sub-edge's end, while it lies on the line
    or in front of it; once the walk stops on a receding wall, up to where it began to recede (the corner of a wall that
    turns away, square or not, or where a rounded corner begins). Corners towards the face (the outer wall of a bend)
    and recesses or bumps shallower than the width do not end it, but a wall that turns towards the face adds no length
    along the line: round the back of a niche or a dead end shallower than the width the run does not grow. Capped at
    the width."""
    n, m, nw = len(P), len(E), len(widths)
    start = np.zeros(n + 1, np.int64)
    for k in range(m):
        start[E[k, 0] + 1] += 1
        start[E[k, 1] + 1] += 1
    for v in range(n):
        start[v + 1] += start[v]
    fill = start[:-1].copy()
    out = np.empty(2 * m, np.int64)  # half-edges leaving each vertex; half-edge 2k + way leaves E[k, way]
    for k in range(m):
        for way in range(2):
            v = E[k, way]
            out[fill[v]] = 2 * k + way
            fill[v] += 1
    # the half-edge a walk along each half-edge goes on along at its end, keeping the face on its left (0) or right (1)
    nxt = np.empty((2 * m, 2), np.int64)
    for h in range(2 * m):
        a, b = E[h // 2, h % 2], E[h // 2, 1 - h % 2]
        dx, dy = P[b, 0] - P[a, 0], P[b, 1] - P[a, 1]
        for face in range(2):
            sg = 1.0 if face == 0 else -1.0
            best = -np.inf
            nh = h ^ 1
            for i in range(start[b], start[b + 1]):
                o = out[i]
                if o == (h ^ 1):
                    th = -sg * np.pi  # back along the same wall, round its end: away from the face
                else:
                    c = E[o // 2, 1 - o % 2]
                    ex, ey = P[c, 0] - P[b, 0], P[c, 1] - P[b, 1]
                    th = math.atan2(dx * ey - dy * ex, dx * ex + dy * ey)
                if sg * th > best:
                    best, nh = sg * th, o
            nxt[h, face] = nh
    length = np.empty(m)
    for k in range(m):
        length[k] = math.hypot(P[E[k, 1], 0] - P[E[k, 0], 0], P[E[k, 1], 1] - P[E[k, 0], 1])
    R = np.zeros((m, 2, 2, nw))
    reach = np.empty(nw)
    done = np.empty(nw, np.bool_)
    for k in range(m):
        for way in range(2):
            v0 = E[k, 1 - way]
            tx, ty = P[v0, 0] - P[E[k, way], 0], P[v0, 1] - P[E[k, way], 1]
            ln = max(math.hypot(tx, ty), 1e-300)
            tx, ty = tx / ln, ty / ln
            for face in range(2):
                sg = 1.0 if face == 0 else -1.0
                nx_, ny_ = -sg * ty, sg * tx  # towards the face
                h = 2 * k + way
                walked = smax = 0.0
                o0 = s0 = 0.0  # the walk's current point relative to v0: o behind the line (away from the face), s along it
                for li in range(nw):
                    reach[li] = 0.0  # the furthest along the line of the walk's points on or in front of it, before it stops
                    done[li] = False
                left = nw
                for _ in range(4 * m + 4):  # every width stops by twice its length walked
                    nh = nxt[h, face]
                    c = E[nh // 2, 1 - nh % 2]
                    qx, qy = P[c, 0] - P[v0, 0], P[c, 1] - P[v0, 1]
                    o1, s1 = -(qx * nx_ + qy * ny_), qx * tx + qy * ty
                    lam = length[nh // 2]
                    for li in range(nw):
                        if done[li]:
                            continue
                        T = widths[li]
                        # the first point of this sub-edge further than T behind the line, or T back from the furthest along
                        f = 2.0
                        if o1 > T:
                            f = min(f, (T - o0) / (o1 - o0))
                        if smax - s1 > T:
                            f = min(f, (s0 - (smax - T)) / (s0 - s1))
                        # the part of this sub-edge before the stop where the wall lies on the line (within `TOL`) or in
                        # front of it; a sub-edge that leaves the line leaves it at its start
                        lo, hi = 0.0, min(max(f, 0.0), 1.0)
                        if o1 > TOL:
                            hi = -1.0 if o0 > TOL else min(hi, max(-o0, 0.0) / (o1 - o0))
                        elif o0 > TOL:
                            lo = max(lo, o0 / (o0 - o1))
                        if lo <= hi:
                            reach[li] = max(reach[li], s0 + lo * (s1 - s0), s0 + hi * (s1 - s0))
                        if f > 1.0:
                            if walked + lam < 2.0 * T:
                                continue
                            # twice the width walked and not receded by it (a recess, a gentle curve): as far as it went
                            reach[li] = max(reach[li], smax, s1)
                        done[li] = True
                        left -= 1
                    if left == 0:
                        break
                    walked += lam
                    smax = max(smax, s1)
                    o0, s0 = o1, s1
                    h = nh
                for li in range(nw):
                    R[k, way, face, li] = min(reach[li], widths[li])
    return R


@njit("float64(float64, float64, int64, float64, float64, float64[:, :], float64[:, :], float64[:, :, :, ::1], float64[:])", cache=True)
def _alongside(px: float, py: float, j: int, t: float, width: float, A: np.ndarray, B: np.ndarray, runs: np.ndarray, widths: np.ndarray) -> float:
    """The share of a full lane guide wall sub-edge `j`, met at parameter `t`, gives (px, py) in a corridor `width` wide.
    The wall runs on from the point met ahead and behind, along the face (px, py) lies on (`_wall_runs`, interpolated
    between its widths). Beyond its end (met at an end it does not run on from) it gives none; beside it, the share the
    corridor's run gives (`LANE_ELONGATION`) for the wall's run in all, ahead and behind: none for a wall alongside for
    no more than the width (a pier between two openings, the side of a niche), the full lane from `LANE_ELONGATION`
    times the width. The same for every point beside it, so the lane holds in full to the wall's end. A point on the
    sub-edge's line, beyond its end (in line with a junction's side walls, on its mouth), lies on neither face: the
    lesser of the two."""
    if j < 0:
        return 0.0
    ax, ay = A[j, 0], A[j, 1]
    ex, ey = B[j, 0] - ax, B[j, 1] - ay
    ln = math.hypot(ex, ey)
    cr = ex * (py - ay) - ey * (px - ax)  # > 0 left of the sub-edge's way 0: its left face (0)
    nw = len(widths)
    x = min(max(math.log(width / widths[0]) / math.log(widths[1] / widths[0]), 0.0), nw - 1.0)
    l0 = min(int(x), nw - 2)
    f = x - l0
    share = 1.0
    for face in range(2):
        if (cr > TOL * ln and face == 1) or (cr < -TOL * ln and face == 0):
            continue
        ahead = (1.0 - f) * runs[j, 0, face, l0] + f * runs[j, 0, face, l0 + 1]
        behind = (1.0 - f) * runs[j, 1, 1 - face, l0] + f * runs[j, 1, 1 - face, l0 + 1]
        a, b = (1.0 - t) * ln + ahead, t * ln + behind
        share = min(share, 0.0 if min(a, b) <= TOL else _smoothstep(((a + b) / width - 1.0) / (LANE_ELONGATION - 1.0)))
    return share


@njit(cache=True, parallel=True)
def _offsets_kernel(
    pts: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    lox: float,
    loy: float,
    h: float,
    mx: int,
    my: int,
    cells: np.ndarray,
    items: np.ndarray,
    seg: np.ndarray,
    rstart: np.ndarray,
    ritems: np.ndarray,
    gx: float,
    gy: float,
    gcell: float,
    gnx: int,
    gny: int,
    search: np.ndarray,
    cos: float,
    runs: np.ndarray,
    widths: np.ndarray,
    g: np.ndarray,
    tt: np.ndarray,
    w: np.ndarray,
) -> None:
    """`LaneField.offsets` per point; each point on its own, so the result does not depend on the thread count."""
    n = pts.shape[0]
    far_ = LANE_CAST_FAR
    for blk in prange((n + _BLOCK - 1) // _BLOCK):
        hit = np.empty(5)
        for i in range(blk * _BLOCK, min(n, (blk + 1) * _BLOCK)):
            px, py = pts[i, 0], pts[i, 1]
            # the nearest guide wall, within growing radii
            d1 = np.inf
            p1x = p1y = t1 = np.nan
            j1 = -1
            for r in search:
                if _nearest(px, py, r, False, 0.0, 0.0, 0.0, A, B, lox, loy, h, mx, my, cells, items, hit):
                    d1, p1x, p1y, j1, t1 = hit[0], hit[1], hit[2], int(hit[3]), hit[4]
                    break
            if not (d1 < np.inf and d1 > _ON_WALL):
                continue
            ux, uy = (px - p1x) / d1, (py - p1y) / d1
            d2, j2, t2 = _cast(px, py, ux, uy, far_, seg, rstart, ritems, gx, gy, gcell, gnx, gny)
            # a wall across, closer than the one straight across (a corner the ray passes by), bounds the cross-section first
            far = min(d2, far_)
            d3 = np.inf
            p3x = p3y = t3 = np.nan
            j3 = -1
            if far > 0.0:
                for r in (search[0], search[1], search[2], search[3], far_):
                    if _nearest(px, py, min(far, r), True, ux, uy, cos, A, B, lox, loy, h, mx, my, cells, items, hit):
                        d3, p3x, p3y, j3, t3 = hit[0], hit[1], hit[2], int(hit[3]), hit[4]
                        break
                    if not far > r:
                        break
            vx, vy = -ux, -uy  # unit from the far wall's nearest point to the point
            if d3 < d2:
                vx, vy = (px - p3x) / d3, (py - p3y) / d3
                d2, j2, t2 = d3, j3, t3
            if not d2 < far_ - 1e-9:
                continue
            # the offset (d1 - d2) / 2 grows along u - v: the corridor runs on across that
            nx, ny = ux - vx, uy - vy
            nn = max(math.hypot(nx, ny), 1e-12)
            nx, ny = nx / nn, ny / nn
            ax, ay = -ny, nx
            width = d1 + d2
            half = 0.5 * (d1 - d2)
            # a corridor runs on along its axis: walls alongside for less than its width make a room, where there is no lane.
            # It runs on for both its lanes: the lesser free length along the axis through the two lanes' middles, a quarter
            # of the width either side of the centre (through the centre alone, a door in line with it, narrower than the
            # cross-section, would make a room run on through the door)
            run = np.inf
            for sg in (-0.25, 0.25):
                lx, ly = px + (sg * width - half) * nx, py + (sg * width - half) * ny
                run = min(run, _cast(lx, ly, ax, ay, far_, seg, rstart, ritems, gx, gy, gcell, gnx, gny)[0] + _cast(lx, ly, -ax, -ay, far_, seg, rstart, ritems, gx, gy, gcell, gnx, gny)[0])
            # and one of its two walls runs on alongside, ahead and behind: past the walls' ends (a junction's opening) a
            # corridor has ended, whether or not its axis runs on into the opposite arm; up to there the lane holds
            beside = max(_alongside(px, py, j1, t1, width, A, B, runs, widths), _alongside(px, py, j2, t2, width, A, B, runs, widths))
            g[i, 0], g[i, 1] = nx * half, ny * half
            tt[i, 0], tt[i, 1] = ax, ay
            w[i] = _smoothstep((width - LANE_CORRIDOR_MIN) / LANE_RAMP) * _smoothstep((run / width - 1.0) / (LANE_ELONGATION - 1.0)) * beside


#: `_offsets_kernel` on the calling thread alone and without the GIL: for the router's search threads, which check their
#: routes' legs side by side (`Router._lane_repair`); the same values, point by point
_offsets_serial = njit(cache=True, nogil=True)(_offsets_kernel.py_func)


def _ray_grid(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, int, int]:
    """The ray grid of `_cast` over walls `seg` (n, 4): cell (cx, cy) lists walls `items[start[k]:start[k + 1]]`,
    k = cy * nx + cx, the grid's corner at (gx, gy)."""
    lo = np.minimum(seg[:, :2], seg[:, 2:]) - _RAY_PAD
    hi = np.maximum(seg[:, :2], seg[:, 2:]) + _RAY_PAD
    gx, gy = lo.min(0) - _RAY_PAD
    c0 = np.floor((lo - [gx, gy]) / _RAY_CELL).astype(np.int64)
    c1 = np.floor((hi - [gx, gy]) / _RAY_CELL).astype(np.int64)
    nx, ny = int(c1[:, 0].max()) + 1, int(c1[:, 1].max()) + 1
    wx = c1[:, 0] - c0[:, 0] + 1
    cnt = wx * (c1[:, 1] - c0[:, 1] + 1)
    wall = np.repeat(np.arange(len(seg)), cnt)
    loc = _expand(np.zeros(len(seg), np.int64), cnt)
    key = (c0[wall, 1] + loc // wx[wall]) * nx + c0[wall, 0] + loc % wx[wall]
    order = np.argsort(key, kind="stable")
    start = np.zeros(nx * ny + 1, np.int64)
    np.cumsum(np.bincount(key, minlength=nx * ny), out=start[1:])
    return start, wall[order], float(gx), float(gy), nx, ny


class LaneField:
    """Cross-section offsets of points from their corridor's centre, over a fixed set of guide walls."""

    def __init__(self, guide: np.ndarray, side: float) -> None:
        """`guide`: guide wall segments (n, 4) as x0, y0, x1, y1. `side`: +1 keep left, -1 keep right."""
        guide = np.asarray(guide, dtype=np.float64).reshape(-1, 4)
        self.side = float(side)
        #: the walls split where they meet (crossings, T-junctions, overlaps), so walls that meet share their ends
        self._runs = np.zeros((0, 2, 2, len(_WIDTHS)))
        guide = guide[np.hypot(guide[:, 2] - guide[:, 0], guide[:, 3] - guide[:, 1]) > TOL]
        if len(guide):
            P, E = split_segments(guide)
            guide = np.column_stack([P[E[:, 0]], P[E[:, 1]]])
            self._runs = _wall_runs(P, E.astype(np.int64), _WIDTHS)
        self._seg = np.ascontiguousarray(guide)
        self._rays = _ray_grid(self._seg) if len(guide) else None
        self._index = SegIndex(np.ascontiguousarray(guide[:, :2]), np.ascontiguousarray(guide[:, 2:]), h=2.0) if len(guide) else None
        #: the index's cells dense, row by row: cell (cx, cy) holds `items[cells[k]:cells[k + 1]]`, k = cy * NX + cx
        self._cells = np.zeros(1, np.int64)
        if self._index is not None:
            ix = self._index
            ny = int(ix.nmax[1]) + 1
            cnt = np.zeros(ix.NX * ny, np.int64)
            cnt[ix.keys] = ix.end - ix.start
            self._cells = np.zeros(ix.NX * ny + 1, np.int64)
            np.cumsum(cnt, out=self._cells[1:])

    def offsets(self, pts: np.ndarray, serial: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per point its offset from the centre of its cross-section (n, 2), the unit axis of the corridor there (n, 2),
        both zero where it has none, and the lane weight there (n,): 0 without a cross-section or below
        `LANE_CORRIDOR_MIN`, 1 from `LANE_RAMP` above it. `serial`: on the calling thread only, without the GIL (from
        threads that run side by side), the same values."""
        pts = np.ascontiguousarray(np.atleast_2d(np.asarray(pts, dtype=np.float64)))
        n = len(pts)
        g = np.zeros((n, 2))
        t = np.zeros((n, 2))
        w = np.zeros(n)
        if self._index is None or self._rays is None or not n:
            return g, t, w
        ix, (start, items, gx, gy, nx, ny) = self._index, self._rays
        cos = np.cos(LANE_ACROSS) - 1e-9  # on a 90-degree bend's diagonal both outer walls lie at exactly 45 degrees
        (_offsets_serial if serial else _offsets_kernel)(pts, ix.A, ix.B, ix.lo[0], ix.lo[1], ix.h, int(ix.nmax[0]), int(ix.nmax[1]), self._cells, ix.items, self._seg, start, items, gx, gy, _RAY_CELL, nx, ny, np.asarray(_SEARCH, dtype=np.float64), cos, self._runs, _WIDTHS, g, t, w)
        return g, t, w

    def wrong_side(self, g: np.ndarray, t: np.ndarray, w: np.ndarray, d: np.ndarray, tau: float) -> np.ndarray:
        """How far a body of radius `tau` at centre offset `g` (corridor axis `t`, lane weight `w`) walking along unit `d`
        is on the far side of its corridor's centre, for the share of its step along the corridor: 0 with the whole body
        on its own side or crossing the corridor square, `w` walking along it with the whole body across."""
        along = d[..., 0] * t[..., 0] + d[..., 1] * t[..., 1]
        ax = np.where(along < 0.0, -1.0, 1.0)[..., None] * t
        lateral = ax[..., 0] * g[..., 1] - ax[..., 1] * g[..., 0]
        return w * np.abs(along) * np.clip(0.5 - self.side * lateral / (2.0 * tau), 0.0, 1.0)
