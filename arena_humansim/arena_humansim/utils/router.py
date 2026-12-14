from __future__ import annotations

import bisect
import functools
import math
import threading
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, overload

import numba
import numpy as np
from numba import njit, prange
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from arena_humansim.utils.directional_lanes import LaneField
from arena_humansim.utils.funnel import ARC_SAG, funnel, polyline
from arena_humansim.utils.mesh import CELL, TOL, Mesh, SegIndex, _cross, _expand, _pt_seg, _seg_seg

VERIFY_EPS = 5e-3  # accepted shortfall below r
MAX_INSERT = 4
MAX_RESEARCH = 4
ASTAR_CAP = 300  # expansions before a one-off query switches to a Dijkstra tree
TREE_CACHE = 64
#: A goal whose tree was asked for this often between two weight changes has its tree built anew in the background
#: after the next change (`Router._prefetch`): the targets of many walkers, not the one-off goals of single plans
PREFETCH_USES = 2
GAP_SHARE = 0.45  # share of a passage width that one corner disc may take
ROOM = 0.8  # share of the distance to a terminal that a corner disc may take
SLOPE = 0.5  # max growth of the corner radius per metre along a channel side
SNAP_MARGIN = 0.01  # a snapped point ends up this far outside the inflation band [m]
SNAP_TRIES = 8
REACH_NUDGE = 1e-3  # candidates start this far inside their triangle so the snap pushes them to its side of a wall [m]
REACH_TRIES = 12
#: At most this many failed requests are remembered (`Router._no_route`) until the weights next change
FAILED_MEMO = 4096
#: Crossing points are sampled along each passable mesh edge at most this far apart, at least `r` from its ends, at most
#: `PORTAL_MAX` per edge: the route search prices the straight steps between them, so the channel it picks is the one
#: whose taut path is shortest up to this spacing (pricing edge midpoints instead picks channels that zig-zag)
PORTAL_STEP, PORTAL_MAX = 0.5, 32
#: Edges are probed for crossing a corridor's lane lines at points this far apart [m]; a lane-line point this close to
#: another one on its edge replaces it [m]
LANE_LINE_STEP, LANE_LINE_MERGE = 0.1, 0.05
#: A sight line is taken as the route only where it keeps at most this share of the body on the far side of its lane
LANE_SIGHT_SHARE = 0.25
#: Points sampled along a sight line to check its lane, at most this far apart [m]
LANE_SIGHT_STEP = 1.0
#: Points sampled along a funnelled route's legs to check them against the lanes, at most this far apart [m]
#: (`Router._lane_repair`): the spacing of the crossing points the search prices
LANE_LEG_STEP = PORTAL_STEP

Route = tuple[np.ndarray, np.ndarray]
#: The per-event lists of a channel's funnel events (`Router._events`)
_EVENT_KEYS = ("sides", "ids", "xs", "ys", "forced", "virt", "lane", "portal")
#: A planning step that hands out searches to run (`Router.plan_batch_steps`): it yields the searches it needs, is sent
#: their results in that order (each search's own type), and returns its own result, `R`
type Steps[R] = Generator[list[Callable[[], object]], list[Any], R]


def _lane_lines(mesh: Mesh, frame: LaneField) -> tuple[np.ndarray, np.ndarray]:
    """Edge and distance along it where the free edges of `mesh` cross the lane lines of `frame`'s corridors: the lines
    at whole multiples of `PORTAL_STEP` from a corridor's centre (`LaneField.offsets`), found between points
    `LANE_LINE_STEP` apart and placed by linear interpolation. Cached on the mesh per frame: every router of a mesh
    samples on them."""
    hit = mesh.lane_lines.get(id(frame))
    if hit is not None and hit[0] is frame:
        return hit[1], hit[2]
    pe = np.flatnonzero(~mesh.e_con & (mesh.e_t0 >= 0) & (mesh.e_t1 >= 0))
    n = np.ceil(mesh.e_len[pe] / LANE_LINE_STEP).astype(np.int64) + 1
    e = np.repeat(pe, n)
    along = _expand(np.zeros(len(pe), np.int64), n) * np.repeat(mesh.e_len[pe] / (n - 1), n)
    pts = mesh.P[mesh.ea[e]] + (along / mesh.e_len[e])[:, None] * (mesh.P[mesh.eb[e]] - mesh.P[mesh.ea[e]])
    g, _, w = frame.offsets(pts)
    level = np.where(w > 0.0, np.hypot(g[:, 0], g[:, 1]) / PORTAL_STEP, np.nan)
    a, b = level[:-1], level[1:]
    lo = np.floor(np.fmin(a, b))
    i = np.flatnonzero((e[1:] == e[:-1]) & np.isfinite(a) & np.isfinite(b) & (np.floor(np.fmax(a, b)) > lo))
    line = np.floor(np.fmax(a[i], b[i]))  # the lane line crossed between two probes (they are close: one per pair)
    out = (e[i], along[i] + (line - a[i]) / (b[i] - a[i]) * (along[i + 1] - along[i]))
    mesh.lane_lines[id(frame)] = (frame, *out)
    return out


def _lane_line_offsets(mesh: Mesh, frame: LaneField) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`LaneField.offsets` at the lane-line points of `_lane_lines`, cached with them: they are crossing points of every
    router of the mesh."""
    le, la = _lane_lines(mesh, frame)
    hit = mesh.lane_lines[id(frame)]
    if len(hit) < 4:
        t = la / np.maximum(mesh.e_len[le], TOL)
        xy = mesh.P[mesh.ea[le]] + t[:, None] * (mesh.P[mesh.eb[le]] - mesh.P[mesh.ea[le]])
        hit = mesh.lane_lines[id(frame)] = (*hit, frame.offsets(xy))
    return hit[3]


@njit(cache=True)
def _stable_order(key: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """`np.argsort(key, kind="stable")` for keys in 0..n-1 (a counting sort), and the row pointers of the sorted keys."""
    ptr = np.zeros(n + 1, np.int64)
    for k in key:
        ptr[k + 1] += 1
    for i in range(n):
        ptr[i + 1] += ptr[i]
    pos = ptr[:-1].copy()
    order = np.empty(len(key), np.int64)
    for i in range(len(key)):
        k = key[i]
        order[pos[k]] = i
        pos[k] += 1
    return order, ptr


@njit(cache=True, parallel=True)
def _step_costs(xy: np.ndarray, src: np.ndarray, dst: np.ndarray, g: np.ndarray, t: np.ndarray, w: np.ndarray, side: float, tau: float, weight: float, tol: float, out: np.ndarray) -> None:
    """Per step src -> dst its length times `1 + weight` times the mean `LaneField.wrong_side` of its two ends."""
    for i in prange(len(src)):
        a, b = src[i], dst[i]
        sx, sy = xy[b, 0] - xy[a, 0], xy[b, 1] - xy[a, 1]
        length = math.hypot(sx, sy)
        ln = max(length, tol)
        dx, dy = sx / ln, sy / ln
        wrong = 0.0
        for k in (a, b):
            along = dx * t[k, 0] + dy * t[k, 1]
            sg = -1.0 if along < 0.0 else 1.0
            lateral = sg * t[k, 0] * g[k, 1] - sg * t[k, 1] * g[k, 0]
            wrong += w[k] * abs(along) * min(max(0.5 - side * lateral / (2.0 * tau), 0.0), 1.0)
        out[i] = length * (1.0 + weight * 0.5 * wrong)


@njit(cache=True)
def _two_mul(x: float, y: float) -> tuple[float, float]:
    """x * y rounded and its exact rounding error (Dekker's split; `fma(x, y, -z)` where the C library has it)."""
    z = x * y
    t = x * 134217729.0
    xh = t - (t - x)
    xl = x - xh
    t = y * 134217729.0
    yh = t - (t - y)
    yl = y - yh
    return z, ((xh * yh - z) + xh * yl + xl * yh) + xl * yl


@njit(cache=True)
def _hypot(dx: float, dy: float) -> float:
    """`math.hypot(dx, dy)` bit for bit as CPython 3.12 computes it (`vector_norm`: lossless scaling and squaring, a
    compensated sum, one differential correction); the C library's `hypot`, which numba calls, differs in the last bit
    for about one pair in 200, and the search's heap order (`_astar_csr`) must be the one of the Python search."""
    a, b = abs(dx), abs(dy)
    mx = a if a > b else b
    if math.isinf(mx):
        return mx
    if math.isnan(dx) or math.isnan(dy):
        return math.nan
    if mx == 0.0:
        return mx
    e = math.frexp(mx)[1]
    scale = math.ldexp(1.0, -e)
    csum, frac1, frac2 = 1.0, 0.0, 0.0
    for x in (a * scale, b * scale):
        hi, lo = _two_mul(x, x)
        s = csum + hi
        frac2 += (csum - s) + hi
        csum = s
        frac1 += lo
    h = math.sqrt(csum - 1.0 + (frac1 + frac2))
    hi, lo = _two_mul(-h, h)
    s = csum + hi
    frac2 += (csum - s) + hi
    csum = s
    frac1 += lo
    x = csum - 1.0 + (frac1 + frac2)
    h += x / (2.0 * h)
    return h / scale


@njit(cache=True, inline="always")
def _a_less(a: int, b: int, hf: np.ndarray, hg: np.ndarray, goal: int) -> bool:
    """Whether A* entry `a` pops before `b`: (f, g, node) compared as Python compares tuples, the goal (`goal`) as -1."""
    if hf[a] != hf[b]:
        return hf[a] < hf[b]
    if hg[a] != hg[b]:
        return hg[a] < hg[b]
    return (-1 if a == goal else a) < (-1 if b == goal else b)


@njit(cache=True, inline="always")
def _a_up(heap: np.ndarray, pos: np.ndarray, i: int, hf: np.ndarray, hg: np.ndarray, goal: int) -> None:
    """Move the entry at heap slot `i` up to its place."""
    n = heap[i]
    while i > 0:
        p = (i - 1) >> 1
        if not _a_less(n, heap[p], hf, hg, goal):
            break
        heap[i] = heap[p]
        pos[heap[i]] = i
        i = p
    heap[i] = n
    pos[n] = i


@njit(cache=True, nogil=True)
def _astar_csr(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, xy: np.ndarray, pe: np.ndarray, gx: float, gy: float, s_nodes: np.ndarray, s_cost: np.ndarray, g_nodes: np.ndarray, g_cost: np.ndarray, banned: np.ndarray, n_edges: int, avoid: np.ndarray, use_avoid: bool, cap: int) -> tuple[np.ndarray, bool]:
    """A* from the start crossing points (`s_nodes` at `s_cost`) to the goal (reached from `g_nodes` at `g_cost`) over
    the forward step graph (`indptr`, `indices`, `data`), the straight distance to the goal (`_hypot`) as heuristic.
    The former Python `Router._astar` step for step: it pushed (f, g, node) on a heap (the goal as node -1) on every
    lower cost and skipped the entries of closed points, so the entries it acted on popped in the order Python compares
    those tuples. Here each point has one entry, lowered in place (an indexed heap), popped in that order; a closed
    point that gets a lower cost takes it and its parent but no entry, as there. Steps between mesh edges whose key
    `a * n_edges + b` is in `banned` (sorted) are left out; with `use_avoid` a step costs its weight times the mean
    `avoid` of its two mesh edges. Returns the path and whether one was found (none past `cap` closed points, 0: none)."""
    N = len(indptr) - 1
    goal = N
    best = np.full(N + 1, np.inf)
    parent = np.empty(N + 1, np.int64)
    pos = np.full(N + 1, -1, np.int64)  # heap slot; -1 never pushed, -2 closed
    hf = np.empty(N + 1)
    hg = np.empty(N + 1)
    hcache = np.full(N, -1.0)
    heap = np.empty(N + 1, np.int64)
    is_goal = np.zeros(N, np.bool_)
    goal_cost = np.empty(N)
    for k in range(len(g_nodes)):
        is_goal[g_nodes[k]] = True
        goal_cost[g_nodes[k]] = g_cost[k]
    # the mesh edges some banned step leaves from: only their points look their steps up
    ban_from = np.zeros(n_edges if len(banned) else 0, np.bool_)
    for key in banned:
        ban_from[key // n_edges] = True
    size = 0
    for k in range(len(s_nodes)):
        n, c = int(s_nodes[k]), s_cost[k]
        best[n] = c
        parent[n] = -1
        h = hcache[n] = _hypot(xy[n, 0] - gx, xy[n, 1] - gy)
        hf[n], hg[n] = c + h, c
        heap[size] = n
        pos[n] = size
        size += 1
        _a_up(heap, pos, pos[n], hf, hg, goal)
    n_closed, nb = 0, len(banned)
    while size > 0:
        n = heap[0]
        size -= 1
        if size > 0:
            # the last entry sifts down from the top
            last = heap[size]
            i = 0
            while True:
                c = 2 * i + 1
                if c >= size:
                    break
                if c + 1 < size and _a_less(heap[c + 1], heap[c], hf, hg, goal):
                    c += 1
                if not _a_less(heap[c], last, hf, hg, goal):
                    break
                heap[i] = heap[c]
                pos[heap[i]] = i
                i = c
            heap[i] = last
            pos[last] = i
        pos[n] = -2
        if n == goal:
            cnt, m = 0, parent[goal]
            while m != -1:
                cnt += 1
                m = parent[m]
            out = np.empty(cnt, np.int64)
            m = parent[goal]
            for k in range(cnt - 1, -1, -1):
                out[k] = m
                m = parent[m]
            return out, True
        g0 = hg[n]
        n_closed += 1
        if cap > 0 and n_closed > cap:
            return np.empty(0, np.int64), False
        if is_goal[n]:
            c2 = g0 + goal_cost[n]
            if c2 < best[goal]:
                best[goal] = c2
                parent[goal] = n
                hf[goal], hg[goal] = c2, c2
                if pos[goal] < 0:
                    heap[size] = goal
                    pos[goal] = size
                    size += 1
                _a_up(heap, pos, pos[goal], hf, hg, goal)
        pn = pe[n]
        check = nb > 0 and ban_from[pn]
        for j in range(indptr[n], indptr[n + 1]):
            m = int(indices[j])
            w = data[j]
            if check:
                key = pn * n_edges + pe[m]
                k = np.searchsorted(banned, key)
                if k < nb and banned[k] == key:
                    continue
            if use_avoid:
                w *= 0.5 * (avoid[pn] + avoid[pe[m]])
            c2 = g0 + w
            if c2 < best[m]:
                best[m] = c2
                parent[m] = n
                if pos[m] == -2:
                    continue
                h = hcache[m]
                if h < 0.0:
                    h = hcache[m] = _hypot(xy[m, 0] - gx, xy[m, 1] - gy)
                hf[m], hg[m] = c2 + h, c2
                if pos[m] < 0:
                    heap[size] = m
                    pos[m] = size
                    size += 1
                _a_up(heap, pos, pos[m], hf, hg, goal)
    return np.empty(0, np.int64), False


@njit(cache=True, inline="always")
def _t_less(a: int, b: int, dist: np.ndarray) -> bool:
    """Whether tree entry `a` pops before `b`: the lesser distance, then the greater node (scipy's queue order)."""
    return dist[a] < dist[b] or dist[a] == dist[b] and a > b


@njit(cache=True, nogil=True)
def _tree_csr(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, g_nodes: np.ndarray, g_cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shortest-path tree over the transposed step graph (`indptr`, `indices`, `data`) from a virtual goal node N whose
    arcs reach `g_nodes` at `g_cost`: distances and predecessors (N + 1 each, the goal's own -9999), as scipy's
    `dijkstra(graph, indices=N, return_predecessors=True)` returns them for that graph, to the bit. scipy (1.17) pushes
    (-distance, node) on a priority queue on every strictly lower distance and pops the greatest pair first, skipping
    pairs whose distance has since dropped: the pairs it acts on pop by least distance, then greatest node. Here each
    node has one entry, lowered in place (an indexed heap), popped in that order; a popped node lowers its arcs' ends,
    in their order, where that is strictly less."""
    N = len(indptr) - 1
    dist = np.full(N + 1, np.inf)
    pred = np.full(N + 1, -9999, np.int32)
    dist[N] = 0.0
    pos = np.full(N, -1, np.int64)
    heap = np.empty(N, np.int64)
    size = 0
    for k in range(len(g_nodes)):
        # the goal node's arcs: it is the only entry at the start
        v, nd = g_nodes[k], 0.0 + g_cost[k]
        if not dist[v] > nd:
            continue
        dist[v] = nd
        pred[v] = N
        i = pos[v]
        if i < 0:
            i = size
            size += 1
        while i > 0:
            p = (i - 1) >> 1
            if not _t_less(v, heap[p], dist):
                break
            heap[i] = heap[p]
            pos[heap[i]] = i
            i = p
        heap[i] = v
        pos[v] = i
    while size > 0:
        v = heap[0]
        size -= 1
        if size > 0:
            last = heap[size]
            i = 0
            while True:
                c = 2 * i + 1
                if c >= size:
                    break
                if c + 1 < size and _t_less(heap[c + 1], heap[c], dist):
                    c += 1
                if not _t_less(heap[c], last, dist):
                    break
                heap[i] = heap[c]
                pos[heap[i]] = i
                i = c
            heap[i] = last
            pos[last] = i
        pos[v] = -1
        d = dist[v]
        for j in range(indptr[v], indptr[v + 1]):
            w = indices[j]
            nd = d + data[j]
            if not dist[w] > nd:
                continue
            dist[w] = nd
            pred[w] = v
            i = pos[w]
            if i < 0:
                i = size
                size += 1
            while i > 0:
                p = (i - 1) >> 1
                if not _t_less(w, heap[p], dist):
                    break
                heap[i] = heap[p]
                pos[heap[i]] = i
                i = p
            heap[i] = w
            pos[w] = i
    return dist, pred


@njit(cache=True, parallel=True)
def _weigh(base: np.ndarray, src: np.ndarray, dst: np.ndarray, s_edge: np.ndarray, slow: np.ndarray, order: np.ndarray, out: np.ndarray) -> None:
    """Per step (in `order`, all in turn where it is empty) its weight under congestion: `base` times the mean slowdown
    of its two ends' mesh edges, `base * 0.5 * (slow[a] + slow[b])` as numpy evaluates it."""
    if len(order) == 0:
        for i in prange(len(out)):
            out[i] = base[i] * 0.5 * (slow[s_edge[src[i]]] + slow[s_edge[dst[i]]])
    else:
        for j in prange(len(out)):
            i = order[j]
            out[j] = base[i] * 0.5 * (slow[s_edge[src[i]]] + slow[s_edge[dst[i]]])


@njit(cache=True, nogil=True)
def _weigh_serial(base: np.ndarray, src: np.ndarray, dst: np.ndarray, s_edge: np.ndarray, slow: np.ndarray, order: np.ndarray, out: np.ndarray) -> None:
    """`_weigh` in the order `order` on one thread and without the GIL, for a background thread (`Router._prefetch`)."""
    for j in range(len(out)):
        i = order[j]
        out[j] = base[i] * 0.5 * (slow[s_edge[src[i]]] + slow[s_edge[dst[i]]])


@njit(cache=True, nogil=True)
def _line_within(ax: float, ay: float, dx: float, dy: float, qx: float, qy: float, c: float) -> tuple[float, float]:
    """The `t` where `(ax, ay) + t (dx, dy)` lies within `c` of the point `(qx, qy)`, as an interval (empty: lo > hi)."""
    a = dx * dx + dy * dy
    ex, ey = ax - qx, ay - qy
    b = 2.0 * (dx * ex + dy * ey)
    k = ex * ex + ey * ey - c * c
    disc = b * b - 4.0 * a * k
    if a <= 0.0 or disc <= 0.0:
        return 1.0, 0.0
    root = math.sqrt(disc)
    return (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)


@njit(cache=True, nogil=True)
def _clip_linear(lo: float, hi: float, alpha: float, beta: float, low: float, high: float) -> tuple[float, float]:
    """`[lo, hi]` cut to the `t` where `low <= alpha + beta t <= high`."""
    if abs(beta) <= 1e-15:
        return (lo, hi) if low <= alpha <= high else (1.0, 0.0)
    t0, t1 = (low - alpha) / beta, (high - alpha) / beta
    if t0 > t1:
        t0, t1 = t1, t0
    return max(lo, t0), min(hi, t1)


@njit(cache=True, parallel=True)
def _within_lengths(p0: np.ndarray, p1: np.ndarray, c: float, A: np.ndarray, B: np.ndarray, lox: float, loy: float, h: float, mx: int, my: int, nx: int, keys: np.ndarray, start: np.ndarray, end: np.ndarray, items: np.ndarray, out: np.ndarray) -> None:
    """Per segment `p0 -> p1` its length closer than `c` to a wall A->B (`SegIndex` cells): the union over the walls of
    the stretch within `c` of each. A point's distance to a wall is convex along a line, so each stretch is one interval,
    the hull of those within `c` of either end of the wall and of its side band."""
    for i in prange(len(out)):
        x0, y0 = p0[i, 0], p0[i, 1]
        dx, dy = p1[i, 0] - x0, p1[i, 1] - y0
        length = math.hypot(dx, dy)
        out[i] = 0.0
        if length <= 0.0:
            continue
        c0x = min(max(int(math.floor((min(x0, x0 + dx) - c - lox) / h)), 0), mx)
        c0y = min(max(int(math.floor((min(y0, y0 + dy) - c - loy) / h)), 0), my)
        c1x = min(max(int(math.floor((max(x0, x0 + dx) + c - lox) / h)), 0), mx)
        c1y = min(max(int(math.floor((max(y0, y0 + dy) + c - loy) / h)), 0), my)
        n = 0
        for cy in range(c0y, c1y + 1):
            for cx in range(c0x, c1x + 1):
                key = cy * nx + cx
                k = np.searchsorted(keys, key)
                if k < len(keys) and keys[k] == key:
                    n += end[k] - start[k]
        if n == 0:
            continue
        spans = np.empty((n, 2))
        m = 0
        for cy in range(c0y, c1y + 1):
            for cx in range(c0x, c1x + 1):
                key = cy * nx + cx
                k = np.searchsorted(keys, key)
                if k >= len(keys) or keys[k] != key:
                    continue
                for q in range(start[k], end[k]):
                    j = items[q]
                    ax, ay, bx, by = A[j, 0], A[j, 1], B[j, 0], B[j, 1]
                    lo, hi = _line_within(x0, y0, dx, dy, ax, ay, c)
                    lo2, hi2 = _line_within(x0, y0, dx, dy, bx, by, c)
                    if lo2 <= hi2:
                        lo, hi = (lo2, hi2) if lo > hi else (min(lo, lo2), max(hi, hi2))
                    wx, wy = bx - ax, by - ay
                    wl = math.hypot(wx, wy)
                    if wl > 0.0:
                        ux, uy = wx / wl, wy / wl
                        slo, shi = _clip_linear(-math.inf, math.inf, ux * (x0 - ax) + uy * (y0 - ay), ux * dx + uy * dy, 0.0, wl)
                        slo, shi = _clip_linear(slo, shi, -uy * (x0 - ax) + ux * (y0 - ay), -uy * dx + ux * dy, -c, c)
                        if slo <= shi:
                            lo, hi = (slo, shi) if lo > hi else (min(lo, slo), max(hi, shi))
                    lo, hi = max(lo, 0.0), min(hi, 1.0)
                    if lo < hi:
                        spans[m, 0], spans[m, 1] = lo, hi
                        m += 1
        if m == 0:
            continue
        order = np.argsort(spans[:m, 0])
        total, reach = 0.0, -1.0
        for r in order:
            lo, hi = spans[r, 0], spans[r, 1]
            if hi <= reach:
                continue
            total += hi - max(lo, reach)
            reach = hi
        out[i] = total * length


@njit(cache=True, nogil=True)
def _keeps(px: float, py: float, r: float, need: float, A: np.ndarray, B: np.ndarray, lox: float, loy: float, h: float, mx: int, my: int, nx: int, keys: np.ndarray, start: np.ndarray, end: np.ndarray, items: np.ndarray) -> bool:
    """Whether (px, py) keeps `need` (at most `r`) from every wall A->B: `SegIndex.point_clearance(p, r) >= need`, over
    the same cells of the index and with the same arithmetic (`mesh._pt_seg`)."""
    c0x = min(max(int(math.floor((px - r - lox) / h)), 0), mx)
    c0y = min(max(int(math.floor((py - r - loy) / h)), 0), my)
    c1x = min(max(int(math.floor((px + r - lox) / h)), 0), mx)
    c1y = min(max(int(math.floor((py + r - loy) / h)), 0), my)
    for cy in range(c0y, c1y + 1):
        for cx in range(c0x, c1x + 1):
            key = cy * nx + cx
            i = np.searchsorted(keys, key)
            if i >= len(keys) or keys[i] != key:
                continue
            for q in range(start[i], end[i]):
                j = items[q]
                ax, ay = A[j, 0], A[j, 1]
                dx, dy = B[j, 0] - ax, B[j, 1] - ay
                t = min(max(((px - ax) * dx + (py - ay) * dy) / max(dx * dx + dy * dy, 1e-300), 0.0), 1.0)
                if math.hypot(px - (ax + t * dx), py - (ay + t * dy)) < need:
                    return False
    return True


@njit(cache=True, nogil=True)
def _narrow_ends(
    ch: np.ndarray,
    a_left: np.ndarray,
    nodes: np.ndarray,
    s_cnt: np.ndarray,
    s_ptr: np.ndarray,
    wrong_l: np.ndarray,
    wrong_r: np.ndarray,
    xy: np.ndarray,
    r: float,
    A: np.ndarray,
    B: np.ndarray,
    lox: float,
    loy: float,
    h: float,
    mx: int,
    my: int,
    nx: int,
    keys: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    items: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The passage ends `Router._narrow` moves, for the passages over mesh edges `ch` (`a_left`: the edge's first vertex
    on the walker's left) that its route crosses at crossing points `nodes`: per end its event (2 * passage, + 1 for the
    right end), the crossing point it moves to or past, and where to. The walls (A, B) come with their index's cells."""
    k = len(ch)
    out_e, out_n = np.empty(2 * k, np.int64), np.empty(2 * k, np.int64)
    out_x, out_y = np.empty(2 * k), np.empty(2 * k)
    m, need = 0, r - 1e-9
    for j in range(k):
        cnt, ptr = s_cnt[ch[j]], s_ptr[ch[j]]
        left = a_left[j]
        wrong = wrong_l if left else wrong_r
        # crossing points run along the edge from its first vertex: from the passage's left end to its right by `step`
        first, step = (ptr, 1) if left else (ptr + cnt - 1, -1)
        thr = wrong[nodes[j]] + 1e-9
        lo, hi = cnt, -1
        for loc in range(cnt):
            if wrong[first + step * loc] <= thr:
                lo = min(lo, loc)
                hi = loc
        for right in range(2):
            at, out = (hi, hi + 1) if right else (lo, lo - 1)
            if out < 0 or out >= cnt or at < 0 or at >= cnt:
                continue
            a, b = first + step * at, first + step * out
            wa, wb = wrong[a], wrong[b]
            f = min(max((thr - wa) / (wb - wa), 0.0), 1.0) if wb > wa else 0.0
            x, y = float(xy[a, 0] + f * (xy[b, 0] - xy[a, 0])), float(xy[a, 1] + f * (xy[b, 1] - xy[a, 1]))
            # a moved end keeps the radius from every wall (not only from its passage's ends), else the passage stays whole
            if _keeps(x, y, r, need, A, B, lox, loy, h, mx, my, nx, keys, start, end, items):
                out_e[m], out_n[m], out_x[m], out_y[m] = 2 * j + right, a, x, y
                m += 1
    return out_e[:m], out_n[:m], out_x[:m], out_y[:m]


_POOLS: dict[str, ThreadPoolExecutor] = {}


def workers() -> int:
    """Threads for the router's background and search threads: as many as numba's."""
    return max(1, numba.get_num_threads())


def _pool(name: str = "trees") -> ThreadPoolExecutor:
    """Threads for searches that run without the GIL, as many as numba's: "trees" builds trees ahead in the
    background (`Router._prefetch`), "search" runs the searches of planning steps side by side (`run_steps`)."""
    if name not in _POOLS:
        _POOLS[name] = ThreadPoolExecutor(max_workers=workers(), thread_name_prefix=f"router-{name}")
    return _POOLS[name]


def run_steps[R](steps: Steps[R]) -> R:
    """Run a planning step to its end (`Steps`), the searches it hands out at once side by side."""
    try:
        jobs = next(steps)
        while True:
            jobs = steps.send(_run_jobs(jobs))
    except StopIteration as stop:
        return stop.value


def _run_jobs(jobs: list[Callable[[], object]]) -> list:
    """The results of `jobs`, run side by side on the search threads where there are several: they search without the
    GIL (`_astar_csr`) and read nothing that changes meanwhile."""
    if len(jobs) > 1:
        return list(_pool("search").map(lambda job: job(), jobs))
    return [job() for job in jobs]


@overload
def together[A, B](a: Steps[A], b: Steps[B], /) -> Steps[tuple[A, B]]: ...
@overload
def together[R](*steps: Steps[R]) -> Steps[tuple[R, ...]]: ...
def together(*steps: Steps[Any]) -> Steps[tuple[Any, ...]]:
    """Planning steps run side by side: each one advanced in turn to the searches it needs, all of those handed out at
    once; returns their results in order. What a step does between its searches happens in the same order as without."""
    out: list = [None] * len(steps)
    live: dict[int, list] = {}
    for i, step in enumerate(steps):
        try:
            live[i] = next(step)
        except StopIteration as stop:
            out[i] = stop.value
    while live:
        results = yield [job for jobs in live.values() for job in jobs]
        k, ahead = 0, {}
        for i, jobs in live.items():
            try:
                ahead[i] = steps[i].send(results[k : k + len(jobs)])
            except StopIteration as stop:
                out[i] = stop.value
            k += len(jobs)
        live = ahead
    return tuple(out)


_WARM = False


def _warm() -> None:
    """Compile the search and weighing kernels on a toy graph, so the first plan of a run does not wait for them."""
    global _WARM
    if _WARM:
        return
    _WARM = True
    indptr, indices, data = np.array([0, 1, 2], np.int64), np.array([1, 0], np.int64), np.ones(2)
    xy, pe, one = np.zeros((2, 2)), np.array([0, 1], np.int64), np.array([0], np.int64)
    _astar_csr(indptr, indices, data, xy, pe, 1.0, 0.0, one, np.zeros(1), one + 1, np.zeros(1), np.array([1], np.int64), 2, np.ones(2), True, 0)
    _weigh(data, one, one, pe, np.ones(2), np.zeros(0, np.int64), np.empty(1))
    _tree_csr(indptr, indices, data, one, np.zeros(1))
    _weigh_serial(data, one, one, pe, np.ones(2), one, np.empty(1))
    # one passage over two crossing points, the second on the wrong side and moved to, with one wall near it
    _narrow_ends(one, np.ones(1, np.bool_), one, one + 2, one, np.array([0.0, 1.0]), np.zeros(2), np.ones((2, 2)), 0.5, np.zeros((1, 2)), np.ones((1, 2)), 0.0, 0.0, 1.0, 0, 0, 1, one, one, one + 1, one)
    # one step past one wall, as a fallback router measures its steps (`Router` `fits`)
    _within_lengths(np.zeros((1, 2)), np.ones((1, 2)), 0.5, np.zeros((1, 2)), np.array([[1.0, 0.0]]), 0.0, 0.0, 1.0, 0, 0, 1, np.zeros(1, np.int64), np.zeros(1, np.int64), np.ones(1, np.int64), np.zeros(1, np.int64), np.empty(1))


class Router:
    """Shortest paths with clearance radius over a Mesh. Corners keep comfort_radius where the passage allows.

    The search runs over crossing points sampled along the passable mesh edges (`PORTAL_STEP`), each step priced by its
    length times the congestion at its ends and, with lanes (`set_lanes`), times `1 + lane_weight * wrong_side`: the
    share of the body walking on the far side of its corridor's centre. Steps are directed, a lane costing nothing one
    way and its full weight the other. The picked channel is funnelled through its passages, each narrowed to the side
    of the walker's lane where its route crosses it there, so the taut path keeps the lane.

    With `fits` (a clearance above the radius), a router ranks routes by their length through passages too narrow for
    `fits` first, and by their price only among routes with as much of it (`_tight`): the fallback of walkers that plan
    at `fits` and find no way that keeps it, so the way they take is the one with the least of it they do not fit, not
    the one a lane or an object nearby makes a little cheaper."""

    def __init__(self, mesh: Mesh, radius: float, comfort_radius: float, lanes: LaneField | None = None, lane_weight: float = 0.0, fits: float = 0.0) -> None:
        if 2 * radius > mesh.reach:
            raise ValueError("radius above the width cap of this mesh")
        self.mesh = mesh
        self.r = radius
        self.fits = fits if fits > radius else 0.0
        #: per step of the forward graph its length through passages too narrow for `fits` (`_graph`), None without `fits`
        self._tight: np.ndarray | None = None
        #: what a metre of it costs under the current weights (`_narrowed`)
        self._tight_scale = 0.0
        #: a funnelled route keeps the radius from the walls up to this: rounding (`VERIFY_EPS`) and the sag of its arcs
        #: round the corners it wraps, a share of the radius (`ARC_SAG`; above 5 mm from a radius of 0.52 m)
        self.slack = VERIFY_EPS + ARC_SAG * radius
        self.comfort = max(comfort_radius, radius)
        self._rho: np.ndarray | None = None
        if comfort_radius > radius:
            gap = np.where(mesh.vertex_gap < mesh.reach, mesh.vertex_gap, np.inf)
            self._rho = np.clip(GAP_SHARE * gap, radius, comfort_radius)
        self._trees: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        #: per goal of a cached tree its seeds (crossing points and costs), and how often its tree was asked for since
        #: the weights last changed; the trees built ahead for the current weights (`_prefetch`)
        self._seeds: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        self._uses: dict[tuple[float, float], int] = {}
        self._ahead: tuple[Callable[[bool], np.ndarray], dict[tuple[float, float], tuple[np.ndarray, np.ndarray, Future]]] | None = None
        self._index, self._walls = mesh.index, mesh.con_edges
        self._blocked = np.zeros(0, np.int64)
        self._slow: np.ndarray | None = None
        self._samples(lanes)
        self._lane_data(lanes, lane_weight)
        #: the graph's arcs, their base weights and the order of the transposed graph, kept while only the weights change
        self._topology: tuple[np.ndarray, ...] | None = None
        #: the step weights of the forward and the transposed graph under the current congestion, weighed on first use
        self._data: np.ndarray | None = None
        self._t_data: np.ndarray | None = None
        #: the requests of `_finish` that found no route under the current weights (`_no_route`)
        self._no_route: set[tuple] = set()
        #: trees of `nearest_reachable`'s candidates built ahead (`_reach_ahead`), for `_tree` to take while it runs
        self._spare: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]] = {}
        _warm()
        self._graph()

    def _samples(self, frame: LaneField | None) -> None:
        """Crossing points along every edge wide enough for the radius (blocked or not, so their ids stay fixed): every
        `PORTAL_STEP` at most, and where the edge crosses a lane line of the corridor `frame` (distances from its centre
        in whole steps of `PORTAL_STEP`, `_lane_lines`). A route that keeps its place across a corridor then passes
        through crossing points exactly: points only on a uniform spacing make every crossing a little longer, most where
        edges are dense (fans round many-sided pillars), and steer routes to where they are sparse (along walls)."""
        mesh, r = self.mesh, self.r
        E = len(mesh.ea)
        wide = ~mesh.e_con & (mesh.e_len >= 2 * r - 1e-9)
        span = np.where(wide, np.maximum(mesh.e_len - 2 * r, 0.0), 0.0)
        cnt = np.where(wide, np.clip(np.ceil(span / PORTAL_STEP - 1e-9).astype(np.int64) + 1, 1, PORTAL_MAX), 0)
        edge = np.repeat(np.arange(E), cnt)
        k = _expand(np.zeros(E, np.int64), cnt)
        c = cnt[edge]
        along = np.where(c > 1, r + k * span[edge] / np.maximum(c - 1, 1), 0.5 * mesh.e_len[edge])
        #: per crossing point its lane-line point (`_lane_lines`), -1 for one of the uniform ones
        line = np.full(len(edge), -1, np.int64)
        if frame is not None:
            le, la = _lane_lines(mesh, frame)
            keep = wide[le] & (la >= r) & (la <= mesh.e_len[le] - r)
            lidx = np.flatnonzero(keep)
            le, la = le[keep], la[keep]
            # a uniform point next to a lane-line point gives way to it: off the line by even a few centimetres, a point
            # makes every crossing of a dense fan longer
            near = np.zeros(len(edge), dtype=bool)
            if len(le):
                ll = np.lexsort((la, le))
                le, la, lidx = le[ll], la[ll], lidx[ll]
                key = edge.astype(np.float64) * 1e6 + along
                lkey = le.astype(np.float64) * 1e6 + la
                pos = np.searchsorted(lkey, key)
                for nb in (pos - 1, pos):
                    ok = (nb >= 0) & (nb < len(lkey))
                    nb_c = np.clip(nb, 0, max(len(lkey) - 1, 0))
                    near |= ok & (le[nb_c] == edge) & (np.abs(la[nb_c] - along) < LANE_LINE_MERGE)
            edge, along = np.concatenate([edge[~near], le]), np.concatenate([along[~near], la])
            line = np.concatenate([line[~near], lidx])
            order = np.lexsort((along, edge))
            edge, along, line = edge[order], along[order], line[order]
            cnt = np.bincount(edge, minlength=E)
        ptr = np.zeros(E + 1, np.int64)
        np.cumsum(cnt, out=ptr[1:])
        t = along / np.maximum(mesh.e_len[edge], TOL)
        self._s_edge, self._s_t, self._s_cnt, self._s_ptr, self._s_line, self._s_frame = edge, t, cnt, ptr, line, frame
        self._xy = mesh.P[mesh.ea[edge]] + t[:, None] * (mesh.P[mesh.eb[edge]] - mesh.P[mesh.ea[edge]])
        #: per node of the step graph (`_graph`: crossing point `n` with the walker on side `s` of its edge is node
        #: `2 * n + s`) its mesh edge and position
        self._n_edge, self._n_xy = np.repeat(edge, 2), np.repeat(self._xy, 2, axis=0)

    def set_blocked(self, edges: np.ndarray) -> None:
        """Treat exactly these free mesh edges as walls."""
        mesh = self.mesh
        self._blocked = np.asarray(edges, dtype=np.int64)
        self._index, self._walls = mesh.index, mesh.con_edges
        if len(self._blocked):
            self._walls = np.vstack([mesh.con_edges, np.column_stack([mesh.ea[self._blocked], mesh.eb[self._blocked]])])
            self._index = SegIndex(mesh.P[self._walls[:, 0]], mesh.P[self._walls[:, 1]])
        self._forget_trees()
        self._topology = None
        self._graph()

    def set_congestion(self, slowdown: np.ndarray | None) -> None:
        """Weigh each step through the mesh by how much slower walkers move at its ends: `slowdown` per mesh edge (1 at
        free flow), a step costing its length times the mean of its two edges'. None restores plain lengths. The steps
        are weighed again only when a search needs them (`_weights`), and the cached trees stay where nothing changed."""
        slow = None if slowdown is None else np.maximum(np.asarray(slowdown, dtype=np.float64), 1.0)
        if slow is None and self._slow is None or slow is not None and self._slow is not None and np.array_equal(slow, self._slow):
            return
        self._slow = slow
        want = {key: self._seeds[key] for key, n in self._uses.items() if n >= PREFETCH_USES and key in self._seeds}
        self._forget_trees()
        self._data = self._t_data = None
        self._no_route = set()
        if want and slow is not None and self._topology is not None:
            self._prefetch(list(want), list(want.values()))

    def _forget_trees(self) -> None:
        """Drop the cached trees, the record of their use and the trees being built ahead: the weights changed."""
        self._trees.clear()
        self._seeds, self._uses = {}, {}
        if self._ahead is not None:
            for _, _, job in self._ahead[1].values():
                job.cancel()
            self._ahead = None

    def _prefetch(self, keys: list[tuple[float, float]], seeds: list[tuple[np.ndarray, np.ndarray]]) -> None:
        """Build the trees of these goals for the new weights in background threads, while the sim goes on: the
        targets of many walkers (`PREFETCH_USES`), whose trees the next plans would otherwise build one by one in the
        tick. `_tree` takes a finished one, waits for one being built and builds one not yet started itself. Which trees
        are cached (`_trees`, which `plan` looks at) does not change, nor any tree: routes are the same whenever, and on
        how many threads, the trees are built."""
        assert self._topology is not None and self._slow is not None
        src, dst, base, t_order = self._topology
        slow, s_edge, t_indptr, t_indices = self._slow, self._n_edge, self._t_indptr, self._t_indices
        lock, box = threading.Lock(), []

        def weights(here: bool = False) -> np.ndarray:
            # the transposed weights, weighed once by whoever needs them first (`here`: the sim's thread, on all cores)
            with lock:
                if not box:
                    out = np.empty(len(base))
                    (_weigh if here else _weigh_serial)(base, src, dst, s_edge, slow, t_order, out)
                    box.append(self._narrowed(out, True))
                return box[0]

        def build(gn: np.ndarray, gc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return _tree_csr(t_indptr, t_indices, weights(), gn, gc)

        pool = _pool()
        self._ahead = (weights, {key: (gn, gc, pool.submit(build, gn, gc)) for key, (gn, gc) in zip(keys, seeds, strict=True)})

    def set_lanes(self, lanes: LaneField | None, weight: float) -> None:
        """Keep the lanes of `lanes`, a step on the far side of its corridor's centre costing `1 + weight` times its
        length (`wrong_side` of the body); None or a zero weight drops them."""
        self._samples(lanes)
        self._lane_data(lanes, weight)
        self._forget_trees()
        self._topology = None
        self._graph()

    def _lane_data(self, lanes: LaneField | None, weight: float) -> None:
        """The crossing points' corridor offsets and their wrong-side shares crossing each edge either way."""
        on = lanes is not None and weight > 0.0
        self._lanes: LaneField | None = lanes if on else None
        self._lane_weight = weight if on else 0.0
        self._lane_g: np.ndarray | None = None
        self._lane_t: np.ndarray | None = None
        self._lane_w: np.ndarray | None = None
        self._wrong_l = self._wrong_r = np.zeros(len(self._s_edge))
        if self._lanes is None:
            return
        # the lane-line points' offsets are the mesh's (`_lane_line_offsets`), only the uniform ones are the router's own
        g, t, w = np.zeros((len(self._xy), 2)), np.zeros((len(self._xy), 2)), np.zeros(len(self._xy))
        line = self._s_line if self._s_frame is self._lanes else np.full(len(self._xy), -1, np.int64)
        own = line < 0
        g[own], t[own], w[own] = self._lanes.offsets(self._xy[own])
        if not own.all():
            lg, lt, lw = _lane_line_offsets(self.mesh, self._lanes)
            on = line[~own]
            g[~own], t[~own], w[~own] = lg[on], lt[on], lw[on]
        self._lane_g, self._lane_t, self._lane_w = g, t, w
        # crossing an edge with its first vertex on the left: the walker heads along the edge turned a quarter left
        mesh, e = self.mesh, self._s_edge
        along = mesh.P[mesh.eb[e]] - mesh.P[mesh.ea[e]]
        head = np.column_stack([-along[:, 1], along[:, 0]]) / np.maximum(np.hypot(along[:, 0], along[:, 1]), TOL)[:, None]
        nodes = np.arange(len(e))
        self._wrong_l, self._wrong_r = self._wrong(nodes, head), self._wrong(nodes, -head)

    def clearance(self, pts: np.ndarray) -> np.ndarray:
        """Exact distance to the nearest wall, inf beyond the comfort radius."""
        return self._index.point_clearance(np.atleast_2d(np.asarray(pts, dtype=np.float64)), self.comfort)

    def _wrong(self, nodes: np.ndarray, d: np.ndarray) -> np.ndarray:
        """`wrong_side` of a body at sample `nodes` walking along unit directions `d`; zeros without lanes."""
        if self._lanes is None or self._lane_g is None or self._lane_t is None or self._lane_w is None:
            return np.zeros(len(nodes))
        return self._lanes.wrong_side(self._lane_g[nodes], self._lane_t[nodes], self._lane_w[nodes], d, self.r)

    def _graph(self) -> None:
        """The step graph over the crossing points, weighted by length, congestion and lanes. Its steps, their order,
        the lane factors and the components depend only on the radius, the blocked edges and the lanes (`_topology`): a
        congestion update (every `congestion_interval` on every router) only weighs them again (`_weights`).

        A node is a crossing point with the side of its mesh edge the walker is on (`2 * n + side`, side 0 the edge's
        triangle `e_t0`, 1 `e_t1`), and a step leaves it only into the triangle on that side, so no path crosses an edge
        and turns back into the triangle it came from: a channel the funnel cannot walk. With nodes for the points
        alone, such paths come cheaper wherever the step weights break the triangle inequality between a triangle's
        edges (congestion and lanes at the steps' ends: a step touching a less crowded edge and turning back costs less
        than the straight one), and wherever a taut path runs along a long edge (a sliver's), between points of one edge
        that have no step between them."""
        mesh = self.mesh
        N = len(self._s_edge)
        self._data = self._t_data = None
        self._no_route = set()
        if self._topology is not None:
            return
        self._open = ~mesh.e_con & (mesh.e_len >= 2 * self.r - 1e-9)
        self._open[self._blocked] = False
        m = (mesh.arc_w >= 2 * self.r - 1e-9) & self._open[mesh.arc_a] & self._open[mesh.arc_b]
        a, b, width = mesh.arc_a[m], mesh.arc_b[m], mesh.arc_w[m]
        na, nb = self._s_cnt[a], self._s_cnt[b]
        pairs = na * nb
        arc = np.repeat(np.arange(len(a)), pairs)
        loc = _expand(np.zeros(len(a), np.int64), pairs)
        ia = self._s_ptr[a][arc] + loc // nb[arc]
        ib = self._s_ptr[b][arc] + loc % nb[arc]
        src, dst = np.concatenate([ia, ib]), np.concatenate([ib, ia])
        order, indptr = _stable_order(src, N)
        src, dst = src[order], dst[order]
        width = np.concatenate([width[arc], width[arc]])[order]
        # components of the crossing points, both sides of a point in one: a start and a goal in one triangle enter it
        # from its edges' two sides
        _, comp = connected_components(csr_matrix((np.ones(len(src)), dst, indptr), shape=(N, N)), directed=False)
        # a step's lane share: the mean of its two ends' along its direction (`LaneField.wrong_side`)
        if self._lanes is not None and self._lane_g is not None and self._lane_t is not None and self._lane_w is not None:
            g, t, w, side = self._lane_g, self._lane_t, self._lane_w, self._lanes.side
        else:
            g, t, w, side = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros(N), 1.0
        base = np.empty(len(src))
        _step_costs(self._xy, src, dst, g, t, w, side, self.r, self._lane_weight, TOL, base)
        # the step runs in the triangle its two edges share: from that side of its first point's edge, out of it across
        # its second point's
        ea, eb = self._s_edge[src], self._s_edge[dst]
        a0, a1, b0, b1 = mesh.e_t0[ea], mesh.e_t1[ea], mesh.e_t0[eb], mesh.e_t1[eb]
        tri = np.where((a0 >= 0) & ((a0 == b0) | (a0 == b1)), a0, a1)
        src, dst = 2 * src + (tri != a0), 2 * dst + (tri == b0)
        order, indptr = _stable_order(src, 2 * N)
        src, dst, base, width = src[order], dst[order], base[order], width[order]
        t_order, t_indptr = _stable_order(dst, 2 * N)
        self._tight = None
        if self.fits > 0.0:
            # a step through a passage narrower than `2 * fits` (its arc's width, `Mesh.arc_w`) counts its length closer
            # than `fits` to a wall: where the walker does not fit there, not where it brushes a wall it could step off
            # nor how far the step runs on into the room beyond the passage
            narrow = np.flatnonzero(width < 2.0 * self.fits - 1e-9)
            self._tight = np.zeros(len(src))
            self._tight[narrow] = self._line_tight(self._xy[src[narrow] // 2], self._xy[dst[narrow] // 2])
        self._topology = (src, dst, base, t_order)
        self._indptr, self._indices, self._comp = indptr, dst, np.repeat(comp, 2)
        self._t_indptr, self._t_indices = t_indptr, src[t_order]

    def _weights(self, transposed: bool = False) -> np.ndarray:
        """The step weights under the current congestion, in the order of the forward graph (`_indptr`, `_indices`) or
        of the transposed one (`_t_indptr`, `_t_indices`), weighed on first use after a change."""
        hit = self._t_data if transposed else self._data
        if hit is not None:
            return hit
        if transposed and self._ahead is not None:
            hit = self._t_data = self._ahead[0](True)
            return hit
        assert self._topology is not None
        src, dst, base, t_order = self._topology
        if self._slow is None:
            hit = base[t_order] if transposed else base
        else:
            hit = np.empty(len(base))
            _weigh(base, src, dst, self._n_edge, self._slow, t_order if transposed else np.zeros(0, np.int64), hit)
        hit = self._narrowed(hit, transposed)
        if transposed:
            self._t_data = hit
        else:
            self._data = hit
        return hit

    def _narrowed(self, weights: np.ndarray, transposed: bool) -> np.ndarray:
        """`weights` (of the forward or the transposed graph) with each step's length through passages too narrow for
        `fits` (`_tight`) priced at the sum of all weights over `VERIFY_EPS`: a route with `VERIFY_EPS` less of it
        costs less than any route with more, whatever their prices (a route's price is below the sum of all steps'), so
        the search ranks routes by that length first and by price among equal ones. The weights as they are without."""
        if not self._tightens():
            return weights
        assert self._topology is not None and self._tight is not None
        narrow = self._tight[self._topology[3]] if transposed else self._tight
        self._tight_scale = float(weights.sum()) / VERIFY_EPS
        return weights + self._tight_scale * narrow

    def _tightens(self) -> bool:
        """Whether routes are ranked by their length through passages too narrow for `fits` (`_narrowed`): some step has
        some."""
        return self._tight is not None and bool(self._tight.any())

    def _line_tight(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Per segment A->B its length closer than `fits` to a wall: through passages too narrow for `fits` it is the length
        that counts (`_tight`); a sight line keeps the comfort radius, so it has none where `fits` is no more."""
        index, out = self._index, np.empty(len(A))
        _within_lengths(np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(B, dtype=np.float64), self.fits, index.A, index.B, float(index.lo[0]), float(index.lo[1]), index.h, int(index.nmax[0]), int(index.nmax[1]), index.NX, index.keys, index.start, index.end, index.items, out)
        return out

    def _seg_clear(self, A: np.ndarray, B: np.ndarray, owner: np.ndarray, n_owner: int, pad: float) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, int, float] | None]:
        """Exact min wall distance per owner for path segments A->B (inf where nothing is within pad)."""
        index = self._index
        ln = np.hypot(*(B - A).T)
        npc = np.maximum(np.ceil(ln / CELL).astype(np.int64), 1)
        seg = np.repeat(np.arange(len(A)), npc)
        j = _expand(np.zeros(len(A), np.int64), npc)
        step = ((B - A) / npc[:, None])[seg]
        p0 = A[seg] + j[:, None] * step
        p1 = p0 + step
        q, wj = index.pairs(np.minimum(p0, p1) - pad, np.maximum(p0, p1) + pad)
        out = np.full(n_owner, np.inf)
        if not len(q):
            return out, None
        d = _seg_seg(p0[q], p1[q], index.A[wj], index.B[wj])
        np.minimum.at(out, owner[seg[q]], d)
        k = int(np.argmin(d))
        return out, (p0[q[k]], p1[q[k]], int(wj[k]), float(d[k]))

    def _violation(self, poly: np.ndarray) -> dict | None:
        P = self.mesh.P
        out, worst = self._seg_clear(poly[:-1], poly[1:], np.zeros(len(poly) - 1, np.int64), 1, self.r)
        if out[0] >= self.r - self.slack:
            return None
        assert worst is not None
        p0, p1, wj, _ = worst
        a, b = self._walls[wj]
        da, ta = _pt_seg(P[a], p0, p1)
        db, tb = _pt_seg(P[b], p0, p1)
        dp = min(float(_pt_seg(p0, P[a], P[b])[0]), float(_pt_seg(p1, P[a], P[b])[0]))
        vid, dv, tv = (int(a), float(da), float(ta)) if da <= db else (int(b), float(db), float(tb))
        q = p0 + tv * (p1 - p0)
        crossing = _seg_seg(p0[None], p1[None], P[a][None], P[b][None])[0] == 0.0
        if crossing or dv > dp + 1e-9:
            return dict(q=q, vid=None)
        side = -1 if _cross(p1 - p0, P[vid] - q) > 0 else 1
        return dict(q=q, vid=vid, side=side)

    def _events(self, path: list[int] | np.ndarray, ts: int, tg: int, s: np.ndarray, g: np.ndarray, repair: bool = True) -> tuple[dict | None, int | None]:
        """The channel of a crossing-point path from `s` to `g` as funnel events, its passages narrowed to the path's
        lanes (`_narrow`) and, with `repair`, its taut path kept in them between the passages (`_lane_repair`). On a
        channel that turns back on itself returns (None, portal index to ban)."""
        mesh = self.mesh
        nodes = np.asarray(path, dtype=np.int64) >> 1  # the crossing points of the graph's nodes
        ch = self._s_edge[nodes] if len(nodes) else nodes
        if not len(ch):
            if ts != tg:
                return None, 0
            ev = dict(sides=[], ids=[], xs=[], ys=[], forced=[], virt=[], lane=[], portal=[], L=ch, R=ch, tris=np.array([ts]), ch=ch)
            if self._lanes is not None:
                self._lane_repair(s, g, ev, nodes)
            return ev, None
        t0, t1 = mesh.e_t0[ch], mesh.e_t1[ch]
        leave = np.empty(len(ch), np.int64)
        leave[0] = ts
        leave[1:] = np.where((t0[:-1] == t0[1:]) | (t0[:-1] == t1[1:]), t0[:-1], t1[:-1])
        flip = leave != t0
        enter = np.where(flip, t0, t1)
        uturn = np.nonzero(enter[:-1] != leave[1:])[0]
        if len(uturn):
            return None, int(uturn[0]) + 1
        if enter[-1] != tg:
            return None, len(ch) - 1
        Lv = np.where(flip, mesh.ea[ch], mesh.eb[ch])
        Rv = np.where(flip, mesh.eb[ch], mesh.ea[ch])
        ids = np.column_stack([Lv, Rv]).ravel()
        xy = mesh.P[ids]
        k = len(ch)
        ev = dict(
            sides=[-1, 1] * k,
            ids=ids.tolist(),
            xs=xy[:, 0].tolist(),
            ys=xy[:, 1].tolist(),
            forced=[False] * (2 * k),
            virt=[False] * (2 * k),
            lane=[False] * (2 * k),
            portal=np.repeat(np.arange(1, k + 1), 2).tolist(),
            L=Lv,
            R=Rv,
            tris=np.concatenate([[ts], enter]),
            ch=ch,
        )
        if self._lanes is not None:
            self._narrow(ev, nodes)
            if repair:
                self._lane_repair(s, g, ev, nodes)
        return ev, None

    def _narrow(self, ev: dict, nodes: np.ndarray) -> None:
        """Narrow each passage of a channel to the crossing points no further on the wrong side of the lane than the one
        its route crosses at (`_wrong_l`/`_wrong_r` for the walker crossing with the edge's first vertex on its left/right),
        a passage end moved into the passage becoming a point corner (`virt`, no clearance disc: it is not a wall),
        where that keeps the radius from every wall. The moved ends come from `_narrow_ends`."""
        mesh = self.mesh
        ch = ev["ch"]
        index = self._index
        e, nd, x, y = _narrow_ends(ch, ev["L"] == mesh.ea[ch], nodes, self._s_cnt, self._s_ptr, self._wrong_l, self._wrong_r, self._xy, self.r, index.A, index.B, float(index.lo[0]), float(index.lo[1]), float(index.h), int(index.nmax[0]), int(index.nmax[1]), index.NX, index.keys, index.start, index.end, index.items)
        xs, ys, ids, virt = ev["xs"], ev["ys"], ev["ids"], ev["virt"]
        for i, n, px, py in zip(e.tolist(), nd.tolist(), x.tolist(), y.tolist(), strict=True):
            xs[i], ys[i] = px, py
            ids[i] = -2 - n
            virt[i] = True

    def _lane_repair(self, s: np.ndarray, g: np.ndarray, ev: dict, nodes: np.ndarray) -> None:
        """Keep the channel's taut path in its lanes between the passages too, as `_narrow` keeps it there at them. In a
        passage-free stretch (an empty corridor arm, meshed with a few large triangles) the funnel draws a straight leg
        from one passage to the next, which can cut deep across the far half of the corridor. So the legs of the taut
        path are checked against the lanes, as its clearance against the walls (`_violation`), and repaired, as there by
        inserting events (`_insert`): at points every `LANE_LEG_STEP` along them, a leg is across where it keeps more of
        the body on the far side of the centre than the search's route did there, by more than a sight line may keep
        across at all (`LANE_SIGHT_SHARE`, `lane_sight`), weighed as `LaneField.wrong_side` weighs it (the lane's
        weight, the share of the leg along the corridor). The route's share there is the one at its terminals and
        crossing points, interpolated along its straight steps between them, as the search priced each step (its length
        times the mean of its ends' shares, `_step_costs`, `_terminals`); a point where the lane weighed less than here
        counts in proportion (at a junction's mouth, where it weighs nothing, the search kept no lane). Each such point,
        moved across the corridor to where its body keeps no more than that route's share across, becomes a point
        corner on the walker's own side (`lane`, `virt`: no disc), and the channel is funnelled again, at most
        `MAX_INSERT` times; the funnel keeps the corners that bind. Lanes yield to the walls: a corner outside the
        channel, or one the body cannot slide across to from its leg keeping the radius (beyond a pillar), is left out,
        and a channel its corners take past what the walls leave is walked with its narrowed passages alone
        (`_string_pull`). Where the lanes have no weight (junction interiors, rooms) no leg is across."""
        lanes, mesh, r = self._lanes, self.mesh, self.r
        assert lanes is not None and self._lane_g is not None and self._lane_t is not None and self._lane_w is not None
        k = len(ev["ch"])
        side = int(lanes.side)
        # the search's route (its terminals and crossing points) and the lanes there
        ref = np.vstack([s[None], self._xy[nodes], g[None]])
        rd = np.diff(ref, axis=0)
        rl = np.hypot(rd[:, 0], rd[:, 1])
        rg, rt, rw = np.empty((k + 2, 2)), np.empty((k + 2, 2)), np.empty(k + 2)
        rg[1:-1], rt[1:-1], rw[1:-1] = self._lane_g[nodes], self._lane_t[nodes], self._lane_w[nodes]
        rg[[0, -1]], rt[[0, -1]], rw[[0, -1]] = lanes.offsets(ref[[0, -1]], serial=True)

        def across(off: np.ndarray, axis: np.ndarray, way: np.ndarray) -> np.ndarray:
            # the share of the body across the centre walking along `way` (`LaneField.wrong_side` before its weight)
            ax = np.where((way * axis).sum(1) < 0.0, -1.0, 1.0)[:, None] * axis
            return np.clip(0.5 - side * _cross(ax, off) / (2.0 * r), 0.0, 1.0)

        slot: np.ndarray | None = None
        # the channel's own events, and the corners as (place in the channel, along the search's step there, x, y)
        base = {key: list(ev[key]) for key in _EVENT_KEYS}
        ev["narrowed"] = base
        corners: list[tuple[int, float, float, float]] = []
        for _ in range(MAX_INSERT):
            # the pull the route takes first (`_string_pull`)
            poly = self._comfort_pull(s, g, ev) if self._rho is not None else None
            if poly is None:
                poly = self._pull(s, g, ev)
            a, d = poly[:-1], np.diff(poly, axis=0)
            ln = np.hypot(d[:, 0], d[:, 1])
            n = np.maximum(np.ceil(ln / LANE_LEG_STEP).astype(np.int64), 1)
            seg = np.repeat(np.arange(len(a)), n)
            f = (_expand(np.zeros(len(a), np.int64), n) + 0.5) / n[seg]
            pts = a[seg] + f[:, None] * d[seg]
            unit = (d / np.maximum(ln, TOL)[:, None])[seg]
            G, T, W = lanes.offsets(pts, serial=True)
            wrong = lanes.wrong_side(G, T, W, unit, r)
            c = np.flatnonzero(wrong > LANE_SIGHT_SHARE)
            if not len(c):
                return
            if slot is None:
                # per mesh triangle its place in the channel: after passage j (0: the start's), -1 off it
                slot = np.full(len(mesh.V), -1, np.int64)
                slot[ev["tris"]] = np.arange(k + 1)
            tri = mesh.tri.find_simplex(pts[c])
            j = np.where(tri >= 0, slot[np.maximum(tri, 0)], -1)
            c, j = c[j >= 0], j[j >= 0]
            p, way, w = pts[c], unit[c], W[c]
            # the share the search's route kept across at the ends of its step there, where its lane weighed as much as
            # here (a weightless crossing point, at a junction's mouth, kept none), interpolated along the step
            ends = [across(rg[jj], rt[jj], way) * np.minimum(rw[jj] / w, 1.0) for jj in (j, j + 1)]
            u = np.clip(((p - ref[j]) * rd[j]).sum(1) / np.maximum(rl[j] ** 2, TOL**2), 0.0, 1.0)
            share = ends[0] + u * (ends[1] - ends[0])
            bad = w * np.abs((way * T[c]).sum(1)) * (across(G[c], T[c], way) - share) > LANE_SIGHT_SHARE
            c, p, share = c[bad], p[bad], share[bad]
            if not len(c):
                return
            # across the corridor (left of the way along it) to the lateral offset at which the body keeps `share` across
            ax = np.where((unit[c] * T[c]).sum(1) < 0.0, -1.0, 1.0)[:, None] * T[c]
            nrm = np.column_stack([-ax[:, 1], ax[:, 0]])
            lat = (nrm * G[c]).sum(1)
            want = side * r * (1.0 - 2.0 * share)
            q = p + (want - lat)[:, None] * nrm
            tq = mesh.tri.find_simplex(q)
            jq = np.where(tq >= 0, slot[np.maximum(tq, 0)], -1)
            # a corner the leg already passes on the walker's own side (an axis turned across the leg) binds nothing; one
            # the body cannot slide across to from the leg keeping the radius (beyond a pillar) belongs to another channel
            ok = (jq >= 0) & (side * _cross(unit[c], q - p) > 0.0)
            if ok.any():
                m = int(ok.sum())
                ok[ok] = self._seg_clear(p[ok], q[ok], np.arange(m), m, r)[0] >= r - VERIFY_EPS
            if not ok.any():
                return
            q, jq = q[ok], jq[ok]
            along = ((q - ref[jq]) * rd[jq]).sum(1) / np.maximum(rl[jq] ** 2, TOL**2)
            corners += zip(jq.tolist(), along.tolist(), q[:, 0].tolist(), q[:, 1].tolist(), strict=True)
            corners.sort()
            # the corners in channel order: those of a triangle after its entry passage's ends, along the search's step
            cut = [bisect.bisect_right(base["portal"], jj) for jj, _, _, _ in corners]
            code = -2 - len(self._xy)
            add = dict(sides=[side] * len(corners), ids=[code - i for i in range(len(corners))], xs=[x for _, _, x, _ in corners], ys=[y for _, _, _, y in corners], forced=[False] * len(corners), virt=[True] * len(corners), lane=[True] * len(corners), portal=[jj for jj, _, _, _ in corners])
            for key, val in base.items():
                out, prev = [], 0
                for at, new in zip(cut, add[key], strict=True):
                    out += val[prev:at]
                    out.append(new)
                    prev = at
                ev[key] = out + val[prev:]

    def _locate(self, ev: dict, q: np.ndarray) -> int:
        """Index of the channel triangle holding q, else the one after the nearest portal."""
        tq = int(self.mesh.tri.find_simplex(q))
        at = np.nonzero(ev["tris"] == tq)[0]
        if len(at) or not len(ev["ch"]):
            return int(at[0]) if len(at) else 0
        return int(np.argmin(np.hypot(*(self.mesh.e_mid[ev["ch"]] - q).T)))

    def _insert(self, ev: dict, viol: dict) -> bool:
        """Add an off-channel vertex whose circle intrudes into the channel as an extra funnel event. A channel vertex a
        lane moved its passage ends off (`virt`) takes them back first: lanes yield to the walls' clearance."""
        P, V = self.mesh.P, self.mesh.V
        vid = viol["vid"]
        if vid is None:
            return False
        side = viol["side"]
        real = ev["L"] if side == -1 else ev["R"]
        moved = [e for e, (pj, sd, v, ln) in enumerate(zip(ev["portal"], ev["sides"], ev["virt"], ev["lane"], strict=True)) if v and not ln and sd == side and real[pj - 1] == vid]
        if moved:
            for e in moved:
                ev["xs"][e], ev["ys"][e], ev["ids"][e], ev["virt"][e] = float(P[vid][0]), float(P[vid][1]), int(vid), False
            return True
        if vid in ev["ids"]:
            for e, (i, sd) in enumerate(zip(ev["ids"], ev["sides"], strict=False)):
                if i == vid and sd == side:
                    if ev["forced"][e]:
                        return False
                    ev["forced"][e] = True
                    return True
            return False
        k = len(ev["ch"])
        i = self._locate(ev, viol["q"])
        w = P[vid]
        best, best_d = None, np.inf
        for j in range(max(0, i - 3), min(k, i + 3) + 1):
            if j in (0, k):
                tv = V[ev["tris"][j]]
                d = min(float(_pt_seg(w, P[tv[m]], P[tv[(m + 1) % 3]])[0]) for m in range(3))
            else:
                left = ev["R"][j - 1] == ev["R"][j]
                if left != (side == -1):
                    continue
                arr = ev["L"] if left else ev["R"]
                d = float(_pt_seg(w, P[arr[j - 1]], P[arr[j]])[0])
            if d < best_d:
                best, best_d = j, d
        if best is None:
            return False
        pos = 0
        while pos < len(ev["portal"]) and ev["portal"][pos] <= best:
            pos += 1
        ev["sides"].insert(pos, side)
        ev["ids"].insert(pos, vid)
        ev["xs"].insert(pos, float(w[0]))
        ev["ys"].insert(pos, float(w[1]))
        ev["portal"].insert(pos, best)
        ev["forced"].insert(pos, False)
        ev["virt"].insert(pos, False)
        ev["lane"].insert(pos, False)
        return True

    @staticmethod
    def _memo[T](ev: dict, kind: str, make: Callable[[], T]) -> T:
        """The last pull of `ev`'s events of this kind while they are unchanged (`_lane_repair` checks the pull that
        `_string_pull` then takes), else `make()`, kept."""
        key = (kind, tuple(ev["ids"]), tuple(ev["xs"]), tuple(ev["forced"]))
        hit = ev.get("memo")
        if hit is not None and hit[0] == key:
            return hit[1]
        poly = make()
        ev["memo"] = (key, poly)
        return poly

    def _pull(self, s: np.ndarray, g: np.ndarray, ev: dict) -> np.ndarray:
        return self._memo(ev, "pull", lambda: polyline(funnel(s, g, ev["sides"], ev["ids"], ev["xs"], ev["ys"], ev["forced"], [0.0 if v else self.r for v in ev["virt"]])))

    def _radii(self, s: np.ndarray, g: np.ndarray, ev: dict) -> np.ndarray:
        """Comfort radius per event: the two ends of a portal share its length, terminals stay outside, no disc swallows its chain neighbour; a passage end moved by a lane (`virt`) keeps none."""
        ends = np.stack([ev["L"], ev["R"]])
        v = self.mesh.P[ends]
        x, y = v[..., 0], v[..., 1]
        assert self._rho is not None
        rho = self._rho[ends]
        span = 2 * GAP_SHARE * np.hypot(x[0] - x[1], y[0] - y[1])
        rho = np.minimum(rho, np.maximum(span / 2, span - rho[::-1]))
        room = np.minimum(np.hypot(x - s[0], y - s[1]), np.hypot(x - g[0], y - g[1]))
        rho = np.maximum(np.minimum(rho, ROOM * room), self.r)
        run = np.zeros_like(rho)
        np.cumsum(SLOPE * np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)), axis=1, out=run[:, 1:])
        rho = np.minimum(run + np.minimum.accumulate(rho - run, axis=1), np.minimum.accumulate((rho + run)[:, ::-1], axis=1)[:, ::-1] - run)
        lane = np.asarray(ev["lane"], dtype=bool)
        out = np.zeros(len(lane))
        out[~lane] = rho.T.ravel()
        out[np.asarray(ev["virt"], dtype=bool)] = 0.0
        return out

    def _comfort_pull(self, s: np.ndarray, g: np.ndarray, ev: dict) -> np.ndarray | None:
        """Pull with per-corner comfort radii, unverified. None when the funnel degenerates or ev carries inserted wall
        vertices (`_insert`; a lane's corners, `_lane_repair`, keep none)."""
        if len(ev["ids"]) - sum(ev["lane"]) != 2 * len(ev["ch"]):
            return None
        return self._memo(ev, "comfort", lambda: polyline(funnel(s, g, ev["sides"], ev["ids"], ev["xs"], ev["ys"], ev["forced"], self._radii(s, g, ev).tolist(), nearest_first=True), strict=True))

    def _string_pull(self, s: np.ndarray, g: np.ndarray, ev: dict, first: np.ndarray | None = None) -> tuple[np.ndarray | None, int | None]:
        """Funnel, verify, repair by vertex insertion. Returns (path, None) or (None, channel triangle index to ban)."""
        if self._rho is not None and first is None:
            poly = self._comfort_pull(s, g, ev)
            if poly is not None and self._violation(poly) is None:
                return poly, None
        viol = None
        for rep in range(MAX_INSERT + 1):
            poly = first if rep == 0 and first is not None else self._pull(s, g, ev)
            viol = self._violation(poly)
            if viol is None:
                return poly, None
            if not self._insert(ev, viol):
                break
        assert viol is not None
        if any(ev["lane"]):
            # the lane's corners between the passages took the route past what the walls leave: walk the narrowed
            # passages alone (lanes yield to clearance)
            return self._string_pull(s, g, dict(ev, **{key: list(val) for key, val in ev["narrowed"].items()}), first=None)
        if any(ev["virt"]):
            # the lanes narrowed the channel past what its walls leave: walk it whole (lanes yield to clearance)
            return self._string_pull(s, g, self._unnarrowed(ev), first=None)
        return None, self._locate(ev, viol["q"])

    def _unnarrowed(self, ev: dict) -> dict:
        """The plain events of `ev`'s channel: every passage end on its wall vertex, nothing inserted."""
        P, k = self.mesh.P, len(ev["ch"])
        real = np.column_stack([ev["L"], ev["R"]]).ravel()
        return dict(ev, sides=[-1, 1] * k, ids=real.tolist(), xs=P[real, 0].tolist(), ys=P[real, 1].tolist(), forced=[False] * (2 * k), virt=[False] * (2 * k), lane=[False] * (2 * k), portal=np.repeat(np.arange(1, k + 1), 2).tolist())

    def _terminals(self, pts: np.ndarray, goal: np.ndarray | bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Validity, triangle and the crossing points of its passable edges (n, K) with their costs for query points,
        unused slots -1 at inf: the straight leg's length, with lanes priced like a step (from the point to the crossing
        point, or from it to the point where `goal` marks the point a goal). The crossing points as nodes of the step
        graph (`_graph`): on the far side of their edge from the point, or on its side for a goal."""
        mesh = self.mesh
        pts = np.atleast_2d(pts)
        n = len(pts)
        t = mesh.tri.find_simplex(pts).astype(np.int64)
        ok = (t >= 0) & (self._index.point_clearance(pts, self.r) >= self.r - 1e-9)
        edges = mesh.he[np.maximum(t, 0)]
        cnt = np.where(ok[:, None] & self._open[edges], self._s_cnt[edges], 0)
        tot = cnt.sum(1)
        width = max(int(tot.max(initial=0)), 1)
        nodes = np.full((n, width), -1, np.int64)
        cost = np.full((n, width), np.inf)
        if tot.any():
            flat = cnt.ravel()
            row = np.repeat(np.repeat(np.arange(n), 3), flat)
            node = np.repeat(self._s_ptr[edges.ravel()], flat) + _expand(np.zeros(len(flat), np.int64), flat)
            col = _expand(np.zeros(n, np.int64), tot)
            nodes[row, col] = node
            leg = self._xy[node] - pts[row]
            length = np.hypot(leg[:, 0], leg[:, 1])
            if self._lanes is not None:
                into = np.broadcast_to(np.asarray(goal, dtype=bool), (n,))[row]
                unit = np.where(into[:, None], -1.0, 1.0) * leg / np.maximum(length, TOL)[:, None]
                g, tt, w = self._lanes.offsets(pts)
                here = self._lanes.wrong_side(g[row], tt[row], w[row], unit, self.r)
                length = length * (1.0 + self._lane_weight * 0.5 * (here + self._wrong(node, unit)))
            cost[row, col] = length
            # the graph node: across the edge, out of the point's triangle, or into a goal's
            into = np.broadcast_to(np.asarray(goal, dtype=bool), (n,))[row]
            nodes[row, col] = 2 * node + ((self.mesh.e_t0[self._s_edge[node]] == t[row]) != into)
        return ok, t, nodes, cost

    def _astar(self, g: np.ndarray, snodes: dict[int, float], gnodes: dict[int, float], banned: set[tuple[int, int]] | None, cap: int = 0, avoid: dict[int, float] | None = None) -> list[int] | None:
        """A* over the step graph from the start crossing points (at their costs) to `g` (reached from `gnodes` at
        theirs), without the steps between `banned` mesh edge pairs and with `avoid` pricing mesh edges up (`plan`);
        None where no path or none within `cap` closed points (0: no cap). Runs in `_astar_csr`."""
        path, found = _astar_csr(*self._astar_args(g, snodes, gnodes, banned, cap, avoid))
        return path.tolist() if found else None

    def _astar_args(self, g: np.ndarray, snodes: dict[int, float], gnodes: dict[int, float], banned: set[tuple[int, int]] | None, cap: int = 0, avoid: dict[int, float] | None = None) -> tuple:
        """The arguments of `_astar_csr` for `_astar`'s."""
        E = len(self.mesh.ea)
        sn = np.fromiter(snodes.keys(), np.int64, len(snodes))
        sc = np.fromiter(snodes.values(), np.float64, len(snodes))
        gn = np.fromiter(gnodes.keys(), np.int64, len(gnodes))
        gc = np.fromiter(gnodes.values(), np.float64, len(gnodes))
        keys = np.unique(np.array([a * E + b for a, b in banned], dtype=np.int64)) if banned else np.zeros(0, np.int64)
        price = np.ones(0)
        if avoid:
            price = np.ones(E)
            price[np.fromiter(avoid.keys(), np.int64, len(avoid))] = np.fromiter(avoid.values(), np.float64, len(avoid))
        return (self._indptr, self._indices, self._weights(), self._n_xy, self._n_edge, float(g[0]), float(g[1]), sn, sc, gn, gc, keys, E, price, bool(avoid), int(cap))

    def _route(self, s: np.ndarray, g: np.ndarray, ts: int, tg: int, snodes: dict[int, float], gnodes: dict[int, float], path: list[int] | None = None, avoid: dict[int, float] | None = None) -> Route | None:
        """String-pull the channel of a crossing-point path. On an unrepairable violation ban the offending traversal and
        search again."""
        comp = self._comp
        gcomp = {int(comp[n]) for n in gnodes}
        snodes = {n: c for n, c in snodes.items() if int(comp[n]) in gcomp}
        banned: set[tuple[int, int]] = set()
        for _ in range(MAX_RESEARCH + 1):
            if not snodes or not gnodes:
                return None
            if path is None:
                path = self._astar(g, snodes, gnodes, banned, avoid=avoid)
            if path is None:
                return None
            ev, hint = self._events(path, ts, tg, s, g)
            if ev is not None:
                poly, hint = self._string_pull(s, g, ev)
                if poly is not None:
                    return poly, ev["ch"]
            if len(path) == 1 and ts == tg:
                return None
            assert hint is not None
            if hint <= 0:
                snodes.pop(path[0], None)
            elif hint >= len(path):
                gnodes.pop(path[-1], None)
            else:
                a, b = int(self._n_edge[path[hint - 1]]), int(self._n_edge[path[hint]])
                banned.add((a, b))
                banned.add((b, a))
            path = None
        return None

    def _tree(self, g: np.ndarray, gnodes: np.ndarray, gcost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shortest-path tree towards goal g over the step graph, searched backwards along the directed steps, cached per
        goal: the predecessor of a crossing point is the next one on its way to g."""
        key = (float(g[0]), float(g[1]))
        self._uses[key] = self._uses.get(key, 0) + 1
        hit = self._trees.pop(key, None)
        if hit is None:
            gm = (gnodes >= 0) & np.isfinite(gcost)
            gn, gc = np.ascontiguousarray(gnodes[gm], dtype=np.int64), np.ascontiguousarray(gcost[gm], dtype=np.float64)
            hit = self._built_ahead(key, gn, gc)
            spare = self._spare.pop(key, None) if hit is None and self._spare else None
            if spare is not None and np.array_equal(spare[0], gn) and np.array_equal(spare[1], gc):
                hit = spare[2]
            if hit is None:
                hit = _tree_csr(self._t_indptr, self._t_indices, self._weights(transposed=True), gn, gc)
            if len(self._trees) >= TREE_CACHE:
                old = next(iter(self._trees))
                self._trees.pop(old)
                self._seeds.pop(old, None)
            self._seeds[key] = (gn, gc)
        self._trees[key] = hit
        return hit

    def _built_ahead(self, key: tuple[float, float], gn: np.ndarray, gc: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """The tree of goal `key` from `_prefetch` (waiting while it is built), None where none is under way for these
        seeds or it has not started (`_tree` builds it then)."""
        hit = None if self._ahead is None else self._ahead[1].pop(key, None)
        if hit is None or not (np.array_equal(hit[0], gn) and np.array_equal(hit[1], gc)) or hit[2].cancel():
            return None
        return hit[2].result()

    def _walk(self, pred: np.ndarray, first: int) -> list[int]:
        path, m, N = [], int(first), len(self._n_edge)
        while m != N:
            path.append(m)
            m = int(pred[m])
        return path

    def snap(self, p: np.ndarray) -> np.ndarray | None:
        """p itself when it keeps the radius, else p pushed off the nearest walls, None when that fails."""
        for flip in (1.0, -1.0):
            q = p
            for _ in range(SNAP_TRIES):
                hit = self._index.nearest(q, self.r)
                if hit is None or hit[0] >= self.r:
                    return q
                d, wall, along = hit
                away = (q - wall) / d if d > 1e-9 else flip * np.array([-along[1], along[0]]) / np.hypot(*along)
                q = wall + away * (self.r + SNAP_MARGIN)
        return None

    def nearest_reachable(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        """Point of the free space connected to start that lies closest to goal, None when start is walled in."""
        s, g = np.asarray(start, dtype=np.float64), np.asarray(goal, dtype=np.float64)
        ok, t, nodes, cost = self._terminals(s[None])
        use = np.isfinite(cost[0])
        if not ok[0] or not use.any():
            return None
        mesh = self.mesh
        e = np.unique(self._n_edge[np.isin(self._comp, self._comp[nodes[0][use]])])
        e = e[self._open[e]]
        tris = np.unique(np.concatenate([mesh.e_t0[e], mesh.e_t1[e], t]))
        V = mesh.P[mesh.V[tris[tris >= 0]]]
        A, D = V, V[:, [1, 2, 0]] - V
        u = np.clip(((g - A) * D).sum(2) / np.maximum((D * D).sum(2), TOL**2), 0.0, 1.0)
        C = A + u[..., None] * D
        inward = V.mean(1)[:, None] - C
        cand = (C + inward / np.maximum(np.hypot(inward[..., 0], inward[..., 1]), TOL)[..., None] * REACH_NUDGE).reshape(-1, 2)
        best, best_d = s, float(np.hypot(*(s - g)))
        qs = [self.snap(q0) for q0 in cand[np.argsort(np.hypot(*(cand - g).T), kind="stable")[:REACH_TRIES]]]
        ahead = False
        try:
            for k, q in enumerate(qs):
                if q is not None and np.hypot(*(q - g)) < best_d:
                    if self.plan(s, q) is not None:
                        best, best_d = q, float(np.hypot(*(q - g)))
                    elif not ahead:
                        # none to the nearest candidate: likely none to the others either, whose searches run ahead
                        ahead = True
                        self._reach_ahead(s, [p for p in qs[k + 1 :] if p is not None and np.hypot(*(p - g)) < best_d])
        finally:
            self._spare.clear()
        return best

    def _reach_ahead(self, s: np.ndarray, qs: list[np.ndarray]) -> None:
        """The searches `plan(s, q)` would run for each of `qs`, run side by side: their trees (`_spare`, which `_tree`
        takes) and the requests without a route among them (`_no_route`), so `nearest_reachable`, asking them in turn,
        has those at once. Changes no other state: the trees are cached only where `plan` asks for them."""
        _, jobs = self._requests([(s, q, True, None) for q in qs], peek=True, spare=True)
        if len(jobs) < 2:
            return
        self._weights()
        self._weights(transposed=True)
        _run_jobs([functools.partial(self._spare_finish, *job[1:]) for job in jobs])

    def _spare_finish(self, s: np.ndarray, g: np.ndarray, ts: int, tg: int, snodes: dict[int, float], gnodes: dict[int, float], path: list[int] | None, seeds: tuple[np.ndarray, np.ndarray] | None) -> Route | None:
        """`_finish` of a request of `_reach_ahead`, first building its goal's tree where it has no path yet (`seeds`:
        the terminals' crossing points and costs) and keeping it in `_spare`."""
        if path is None:
            assert seeds is not None and self._t_data is not None
            nodes, cost = seeds
            gm = (nodes[1] >= 0) & np.isfinite(cost[1])
            gn, gc = np.ascontiguousarray(nodes[1][gm], dtype=np.int64), np.ascontiguousarray(cost[1][gm], dtype=np.float64)
            tree = _tree_csr(self._t_indptr, self._t_indices, self._t_data, gn, gc)
            self._spare[(float(g[0]), float(g[1]))] = (gn, gc, tree)
            total = cost[0] + tree[0][nodes[0]]
            if not np.isfinite(total).any():
                return None
            path = self._walk(tree[1], nodes[0][np.argmin(total)])
        return self._finish(s, g, ts, tg, snodes, gnodes, path, None)

    def components(self, pts: np.ndarray) -> list[frozenset[int]]:
        """Step graph components each point enters after a snap, empty when it is walled in or off the mesh."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64)).copy()
        for i in np.nonzero(self.clearance(pts) < self.r)[0]:
            q = self.snap(pts[i])
            if q is not None:
                pts[i] = q
        _, _, nodes, cost = self._terminals(pts)
        comp = self._comp[nodes]
        return [frozenset(comp[i][np.isfinite(cost[i])].tolist()) for i in range(len(pts))]

    def line_of_sight(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Per segment A->B: clear of walls by the comfort radius."""
        n = len(A)
        clear, _ = self._seg_clear(A, B, np.arange(n), n, self.comfort)
        return clear >= self.comfort - VERIFY_EPS

    def lane_sight(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Per segment A->B: walked straight it keeps at most `LANE_SIGHT_SHARE` of the body on the far side of its
        lane (all True without lanes), so a sight line is the route only where the search would not leave it."""
        A, B = np.atleast_2d(A), np.atleast_2d(B)
        ok = np.ones(len(A), dtype=bool)
        if self._lanes is None or not len(A):
            return ok
        step = B - A
        ln = np.hypot(step[:, 0], step[:, 1])
        cnt = np.maximum(np.ceil(ln / LANE_SIGHT_STEP).astype(np.int64), 1) + 1
        seg = np.repeat(np.arange(len(A)), cnt)
        f = _expand(np.zeros(len(A), np.int64), cnt) / (cnt[seg] - 1)
        pts = A[seg] + f[:, None] * step[seg]
        g, t, w = self._lanes.offsets(pts)
        unit = step / np.maximum(ln, TOL)[:, None]
        wrong = self._lanes.wrong_side(g, t, w, unit[seg], self.r)
        worst = np.zeros(len(A))
        np.maximum.at(worst, seg, wrong)
        return worst <= LANE_SIGHT_SHARE

    def _sight(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Per segment A->B: a usable route on its own, clear of the walls and of the far side of its lane."""
        ok = self.line_of_sight(A, B)
        if ok.any() and self._lanes is not None:
            ok[ok] = self.lane_sight(A[ok], B[ok])
        return ok

    def plan(self, start: np.ndarray, goal: np.ndarray, try_line_of_sight: bool = True, avoid: dict[int, float] | None = None) -> Route | None:
        """A route from `start` to `goal`. `avoid` prices mesh edges up for this request alone (mesh edge: factor >= 1): a
        step costs its weight times the mean of its two edges' factors, as `set_congestion` weighs them, and the search
        runs without the cached trees, which know no such prices. A sight line ignores the prices: ask without it."""
        return self.plan_batch([(start, goal, try_line_of_sight, avoid)])[0]

    def plan_batch(self, asks: list[tuple[np.ndarray, np.ndarray, bool, dict[int, float] | None]]) -> list[Route | None]:
        """`plan(start, goal, try_line_of_sight, avoid)` for each of `asks`, the same routes (`plan_batch_steps`)."""
        return run_steps(self.plan_batch_steps(asks))

    def plan_avoiding_steps(self, asks: list[tuple[np.ndarray, np.ndarray, dict[int, float]]]) -> Steps[list[Route | None]]:
        """`plan(start, goal, try_line_of_sight=False, avoid=avoid)` for each (start, goal, avoid) of `asks`, as a
        planning step (`plan_batch_steps`): each such search with its own prices searches the whole map."""
        return self.plan_batch_steps([(start, goal, False, avoid) for start, goal, avoid in asks])

    def plan_batch_steps(self, asks: list[tuple[np.ndarray, np.ndarray, bool, dict[int, float] | None]]) -> Steps[list[Route | None]]:
        """`plan(start, goal, try_line_of_sight, avoid)` for each of `asks`, the same routes. Each request first finds
        its terminals and first path (from a cached tree, a short search or, with prices, none yet) in turn, as only
        that touches the router's state (the trees); then the requests search and funnel side by side
        (`_finish`), their searches running without the GIL: a route that its funnel cannot repair searches the map
        again for every traversal it bans (`_route`), and a priced one searches all of it, while depending on nothing
        but the router's weights. A planning step (`Steps`): it hands those out, to run with other steps' (`together`)."""
        out, jobs = self._requests(asks)
        if not jobs:
            return out
        self._weights()  # weighed here, not by every thread
        done = yield [functools.partial(self._finish, *job[1:]) for job in jobs]
        for job, route in zip(jobs, done, strict=True):
            out[job[0]] = route
        return out

    def speculate_steps(self, starts: np.ndarray, goal: np.ndarray) -> Steps[None]:
        """The searches `plan_many_steps(starts, goal)` would hand out for starts whose channel it cannot funnel, run
        ahead for starts that likely need them (walkers that found no route at another clearance or a tick before): a
        planning step that returns nothing. It changes no state but the record of requests without a route (`_no_route`),
        which the requests it guessed right then answer at once; a wrong guess is a request no one asks."""
        _, jobs = self._requests([(s, goal, True, None) for s in np.atleast_2d(starts)], peek=True)
        if jobs:
            self._weights()
            yield [functools.partial(self._finish, *job[1:]) for job in jobs]

    def _requests(self, asks: list[tuple[np.ndarray, np.ndarray, bool, dict[int, float] | None]], peek: bool = False, spare: bool = False) -> tuple[list[Route | None], list[tuple]]:
        """The routes of `plan_batch_steps` found without a search of their own (sight lines, the goal's triangle) and
        the requests left to `_finish` (index, start, goal, terminals, crossing points, first path, prices). With `peek`
        the trees are only looked at, not built nor touched: a request whose tree is not cached is left out, or with
        `spare` kept with no path and its terminals' crossing points and costs in place of the prices
        (`_spare_finish`)."""
        out: list[Route | None] = [None] * len(asks)
        jobs: list[tuple] = []
        for k, (start, goal, try_line_of_sight, avoid) in enumerate(asks):
            s, g = np.asarray(start, dtype=np.float64), np.asarray(goal, dtype=np.float64)
            ok, t, nodes, cost = self._terminals(np.array([s, g]), np.array([False, True]))
            if not ok.all():
                continue
            none = np.zeros(0, np.int64)
            # a router that ranks by the length too narrow (`_tightens`) takes the sight line here only with none of it:
            # with some, a way round may have less, which the search finds
            if try_line_of_sight and self._sight(s[None], g[None])[0] and not (self._tightens() and self._line_tight(s[None], g[None])[0] > VERIFY_EPS):
                out[k] = (np.array([s, g]), none)
                continue
            if t[0] == t[1]:
                ev, _ = self._events([], int(t[0]), int(t[1]), s, g)
                assert ev is not None
                poly, _ = self._string_pull(s, g, ev)
                if poly is not None:
                    out[k] = (poly, none)
                    continue
            snodes = {int(n): float(c) for n, c in zip(nodes[0], cost[0], strict=True) if np.isfinite(c)}
            gnodes = {int(n): float(c) for n, c in zip(nodes[1], cost[1], strict=True) if np.isfinite(c)}
            comp = self._comp
            if not {int(comp[n]) for n in snodes} & {int(comp[n]) for n in gnodes}:
                continue
            path = None
            if not avoid:
                if (float(g[0]), float(g[1])) not in self._trees:
                    path = self._astar(g, snodes, gnodes, None, cap=ASTAR_CAP)
                if path is None:
                    if peek:
                        cached = self._trees.get((float(g[0]), float(g[1])))
                        if cached is None:
                            if spare:
                                jobs.append((k, s, g, int(t[0]), int(t[1]), snodes, gnodes, None, (nodes, cost)))
                            continue
                        dist, pred = cached
                    else:
                        dist, pred = self._tree(g, nodes[1], cost[1])
                    total = cost[0] + dist[nodes[0]]
                    if not np.isfinite(total).any():
                        continue
                    path = self._walk(pred, nodes[0][np.argmin(total)])
            jobs.append((k, s, g, int(t[0]), int(t[1]), snodes, gnodes, path, avoid))
        return out, jobs

    def _finish(self, s: np.ndarray, g: np.ndarray, ts: int, tg: int, snodes: dict[int, float], gnodes: dict[int, float], path: list[int] | None, avoid: dict[int, float] | None) -> Route | None:
        """The route of a request of `plan_batch` from its first path, the priced search first where it has none. A
        request that found none is remembered until the weights change (`_no_route`): asked again, it finds none at once."""
        key = self._failed_key(s, g, ts, tg, snodes, gnodes, path, avoid)
        if key in self._no_route:
            return None
        if path is None:
            path = self._astar(g, snodes, gnodes, None, avoid=avoid)
        route = None if path is None else self._route(s, g, ts, tg, snodes, gnodes, path, avoid)
        if route is None:
            no_route = self._no_route
            if len(no_route) >= FAILED_MEMO:
                no_route.clear()
            no_route.add(key)
        return route

    @staticmethod
    def _failed_key(s: np.ndarray, g: np.ndarray, ts: int, tg: int, snodes: dict[int, float], gnodes: dict[int, float], path: list[int] | None, avoid: dict[int, float] | None) -> tuple:
        """Everything a request of `_finish` depends on besides the router's state, which `_no_route` is cleared with:
        a failed request is a walker pushed where no route at its clearance can be funnelled, which the planner asks
        again for in the same tick (the unverified retry of `plan_many_steps`, the inflation router, `_escape`, the
        detour to the nearest reachable point) and whose search of the whole map, once per traversal it bans
        (`MAX_RESEARCH`), would run again each time. The order of the terminals' points is part of it, as the searches
        start from them in that order."""
        return (s.tobytes(), g.tobytes(), ts, tg, tuple(snodes.items()), tuple(gnodes.items()), None if path is None else tuple(path), None if not avoid else tuple(avoid.items()))

    def _clear_many(self, polys: list[np.ndarray]) -> np.ndarray:
        cnt = np.array([len(p) - 1 for p in polys])
        A = np.vstack([p[:-1] for p in polys])
        B = np.vstack([p[1:] for p in polys])
        return self._seg_clear(A, B, np.repeat(np.arange(len(polys)), cnt), len(polys), self.r)[0]

    def plan_many(self, starts: np.ndarray, goal: np.ndarray, verify: bool = True, walked: bool = True) -> list[Route | None]:
        """Routes from each start to `goal` (`plan_many_steps`)."""
        return run_steps(self.plan_many_steps(starts, goal, verify, walked))

    def plan_many_steps(self, starts: np.ndarray, goal: np.ndarray, verify: bool = True, walked: bool = True) -> Steps[list[Route | None]]:
        """Routes from each start to `goal`. Without `verify` the funnelled routes are not checked against the walls (nor
        repaired where they cut a corner closer than the radius) and a start in sight of the goal is not looked for
        first. Without `walked` they are only priced, by their length: their legs between the passages are not checked
        against the lanes either (`_lane_repair`, which funnels a route again up to `MAX_INSERT` times to move it
        sideways). A planning step (`Steps`): the starts its tree does not serve plan on their own at its end
        (`plan_batch_steps`)."""
        starts = np.atleast_2d(np.asarray(starts, dtype=np.float64))
        g = np.asarray(goal, dtype=np.float64)
        n = len(starts)
        out: list[Route | None] = [None] * n
        gok, gt, gnodes, gcost = self._terminals(g[None], True)
        if not gok[0]:
            return out
        ok, ts, nodes, cost = self._terminals(starts)
        dist, pred = self._tree(g, gnodes[0], gcost[0])
        total = cost + dist[nodes]
        pick = np.argmin(total, axis=1)
        reach = np.min(total, axis=1)
        first = nodes[np.arange(n), pick]
        euclid = np.hypot(*(starts - g).T)

        if self._tightens():
            # the price of the best channel and its length too narrow are apart in `reach` up to `VERIFY_EPS`
            # (`_narrowed`): a sight line with less of that length than the channel, or as much and priced as above
            tight = self._line_tight(starts, np.repeat(g[None], n, 0))
            best = np.where(np.isfinite(reach), reach / max(self._tight_scale, 1e-300), np.inf)
            less = tight < best - VERIFY_EPS
            even = (np.abs(tight - best) <= VERIFY_EPS) & (reach - self._tight_scale * tight <= 1.5 * euclid + 1.0)
            cand = np.nonzero(ok & (~np.isfinite(reach) | less | even | (ts == gt[0])))[0]
        else:
            cand = np.nonzero(ok & (~np.isfinite(reach) | (reach <= 1.5 * euclid + 1.0) | (ts == gt[0])))[0]
        if not verify:  # priced only: a route in sight of its goal funnels to the straight line anyway
            cand = cand[~np.isfinite(reach[cand]) | (ts[cand] == gt[0])]
        if len(cand):
            for i in cand[self._sight(starts[cand], np.repeat(g[None], len(cand), 0))]:
                out[i] = (np.array([starts[i], g]), np.zeros(0, np.int64))

        # the starts whose own plan (`plan_batch`, all at the end) takes over: in the goal's triangle, or whose channel
        # turns back on itself or cannot be funnelled clear of the walls
        todo, evs, again = [], [], {}
        # a start in the goal's triangle leaves it across an edge and the goal enters it across one, two nodes apart
        # (`_graph`): it plans on its own wherever it has crossing points
        for i in np.nonzero(ok & (np.isfinite(reach) | (ts == gt[0]) & np.isfinite(cost).any(axis=1)))[0]:
            if out[i] is not None:
                continue
            if ts[i] == gt[0]:
                again[i] = False
                continue
            ev, _ = self._events(self._walk(pred, first[i]), int(ts[i]), int(gt[0]), starts[i], g, repair=walked)
            if ev is None:
                again[i] = True
                continue
            todo.append(i)
            evs.append(ev)
        if todo and self._rho is not None:
            soft = [self._comfort_pull(starts[i], g, ev) for i, ev in zip(todo, evs, strict=True)]
            have = [k for k, poly in enumerate(soft) if poly is not None]
            if have and not verify:
                for k in have:
                    out[todo[k]] = (soft[k], evs[k]["ch"])
            elif have:
                clear = self._clear_many([poly for poly in soft if poly is not None])
                for k, c in zip(have, clear, strict=True):
                    if c >= self.r - self.slack:
                        out[todo[k]] = (soft[k], evs[k]["ch"])
            keep = [k for k, i in enumerate(todo) if out[i] is None]
            todo, evs = [todo[k] for k in keep], [evs[k] for k in keep]
        if todo and not verify:
            for i, ev in zip(todo, evs, strict=True):
                if out[i] is None:
                    out[i] = (self._pull(starts[i], g, ev), ev["ch"])
            todo = []
        if todo:
            polys = [self._pull(starts[i], g, ev) for i, ev in zip(todo, evs, strict=True)]
            clear = self._clear_many(polys)
            for i, ev, poly, c in zip(todo, evs, polys, clear, strict=True):
                if c >= self.r - self.slack:
                    out[i] = (poly, ev["ch"])
                    continue
                fixed, _ = self._string_pull(starts[i], g, ev, first=poly)
                if fixed is not None:
                    out[i] = (fixed, ev["ch"])
                else:
                    again[i] = True
        if again:
            routes = yield from self.plan_batch_steps([(starts[i], g, sight, None) for i, sight in again.items()])
            for i, route in zip(again, routes, strict=True):
                out[i] = route
        return out
