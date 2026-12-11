"""`Router._narrow` (the passages of a channel narrowed to the route's lane) in its numba kernel: the same passage ends, to
the bit, as the Python version it replaced, and compiled before the first plan."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from arena_humansim.global_planner.navmesh import NavMeshPlanner
from arena_humansim.utils import router as router_module
from arena_humansim.utils.mesh import _expand
from arena_humansim.utils.router import Router
from arena_humansim.utils.types import Segments


def _corridor() -> Segments:
    """A 60 x 8 m corridor with round pillars down its middle (dense fans of narrow passages) and a bay off its north
    wall, then a 6 m wide bend south."""
    outline = [(0.0, 0.0), (54.0, 0.0), (54.0, -30.0), (60.0, -30.0), (60.0, 8.0), (34.0, 8.0), (34.0, 11.0), (30.0, 11.0), (30.0, 8.0), (0.0, 8.0)]
    walls: Segments = list(zip(outline, outline[1:] + outline[:1], strict=True))
    for cx in (9.0, 18.0, 27.0, 36.0, 45.0):
        ang = np.linspace(0.0, 2 * np.pi, 17)
        pts = np.column_stack([cx + 0.4 * np.cos(ang), 4.0 + 0.4 * np.sin(ang)])
        walls += [((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))) for a, b in zip(pts[:-1], pts[1:], strict=True)]
    return walls


def _python_narrow(router: Router, ev: dict, nodes: np.ndarray) -> int:
    """`Router._narrow` as it ran in Python and numpy before `_narrow_ends`; the number of passage ends it moved."""
    mesh = router.mesh
    ch = ev["ch"]
    k = len(ch)
    cnt, ptr = router._s_cnt[ch], router._s_ptr[ch]
    a_left = ev["L"] == mesh.ea[ch]
    rep = np.repeat(np.arange(k), cnt)
    loc = _expand(np.zeros(k, np.int64), cnt)
    node = ptr[rep] + np.where(a_left[rep], loc, cnt[rep] - 1 - loc)
    wrong = np.where(a_left[rep], router._wrong_l[node], router._wrong_r[node])
    thr = np.where(a_left, router._wrong_l[nodes], router._wrong_r[nodes]) + 1e-9
    allowed = wrong <= thr[rep]
    lo = np.full(k, np.iinfo(np.int64).max)
    hi = np.full(k, -1)
    np.minimum.at(lo, rep[allowed], loc[allowed])
    np.maximum.at(hi, rep[allowed], loc[allowed])
    start = np.zeros(k, np.int64)
    np.cumsum(cnt[:-1], out=start[1:])
    cand: list[tuple[int, int, np.ndarray]] = []
    for j in np.flatnonzero((lo > 0) | (hi < cnt - 1)).tolist():
        for end, edge_side in ((int(lo[j]), 0), (int(hi[j]), 1)):
            out = end - 1 if edge_side == 0 else end + 1
            if out < 0 or out >= cnt[j]:
                continue
            fa, fo = start[j] + end, start[j] + out
            wa, wo = float(wrong[fa]), float(wrong[fo])
            f = (float(thr[j]) - wa) / (wo - wa) if wo > wa else 0.0
            cand.append((2 * j + edge_side, int(node[fa]), router._xy[node[fa]] + min(max(f, 0.0), 1.0) * (router._xy[node[fo]] - router._xy[node[fa]])))
    if not cand:
        return 0
    clear = router._index.point_clearance(np.array([c[2] for c in cand]), router.r) >= router.r - 1e-9
    xs, ys, ids, virt = ev["xs"], ev["ys"], ev["ids"], ev["virt"]
    for (e, nd, p), ok in zip(cand, clear.tolist(), strict=True):
        if ok:
            xs[e], ys[e] = float(p[0]), float(p[1])
            ids[e] = -2 - nd
            virt[e] = True
    return int(clear.sum()) * 10**6 + len(cand)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("clearance", [0.38, 0.6])
def test_the_narrowed_passages_are_those_of_the_python_version(monkeypatch: pytest.MonkeyPatch, side: str, clearance: float) -> None:
    """Over random routes, plain, congested and with mesh edges blocked (walls on an index of the router's own): every
    channel's events after `_narrow` are to the bit what the Python version makes of them."""
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, clearance_margin=0.25, lane_side=side, lane_weight=1.0)
    planner.set_walls(_corridor())
    router = planner._router_for(clearance)
    assert router.r == clearance
    calls, moved, kept = 0, 0, 0
    narrow = Router._narrow

    def checked(self: Router, ev: dict, nodes: np.ndarray) -> None:
        nonlocal calls, moved, kept
        want = copy.deepcopy(ev)
        n = _python_narrow(self, want, nodes)
        narrow(self, ev, nodes)
        for key in ("xs", "ys"):
            assert np.array(ev[key]).tobytes() == np.array(want[key]).tobytes()
            assert all(type(v) is float for v in ev[key])
        assert ev["ids"] == want["ids"] and ev["virt"] == want["virt"]
        assert all(type(v) is int for v in ev["ids"]) and all(type(v) is bool for v in ev["virt"])
        calls, moved, kept = calls + 1, moved + n // 10**6, kept + n % 10**6 - n // 10**6

    monkeypatch.setattr(Router, "_narrow", checked)
    rng = np.random.default_rng(17)
    E = len(router.mesh.ea)
    free = np.flatnonzero(router._open)

    def plan() -> None:
        for goal in ((2.0, 2.0), (2.0, 6.0), (57.0, -28.0), (32.0, 10.0)):
            router.plan_many(np.vstack([rng.uniform([1.0, 1.0], [52.0, 7.0], (15, 2)), rng.uniform([55.0, -28.0], [59.0, 7.0], (10, 2))]), np.array(goal))

    plan()
    router.set_congestion(np.where(rng.random(E) < 0.3, 1.0 + 3.0 * rng.random(E), 1.0))
    plan()
    router.set_blocked(rng.choice(free, 6, replace=False))
    plan()
    # channels narrowed, ends left where they would come too near a wall, and one kernel for all of it
    assert calls > 150 and moved > 500 and kept > 0


def test_the_kernel_is_compiled_with_the_router() -> None:
    """Building a router compiles `_narrow_ends` for the arrays its plans pass it (`router._warm`), so no plan, which runs
    within a tick, compiles it."""
    planner = NavMeshPlanner(inflation_radius=0.38, comfort_radius=0.6, lane_side="left", lane_weight=1.0)
    planner.set_walls(_corridor())
    router = planner._router
    assert router is not None
    built = list(router_module._narrow_ends.signatures)
    assert len(built) == 1
    start, goal = np.array([[2.0, 2.0]]), np.array([57.0, -28.0])
    assert router.plan_many(start, goal)[0] is not None
    router.set_blocked(np.flatnonzero(router._open)[:1])
    router.plan_many(start, goal)
    assert list(router_module._narrow_ends.signatures) == built
