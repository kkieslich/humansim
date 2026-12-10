from __future__ import annotations

import numpy as np
import pytest

from arena_humansim.utils.mesh import Mesh
from arena_humansim.utils.router import SNAP_MARGIN, VERIFY_EPS, Router
from arena_humansim.utils.types import Segments

from ._helpers import two_rooms, wall_clearance

_R = 0.3
_REACH = 1.0
_CLOSED: Segments = [*two_rooms(2.0)[:4], ((6.0, 0.0), (6.0, 6.0))]
_CLOSET: Segments = [((0.0, 0.0), (3.0, 0.0)), ((3.0, 0.0), (3.0, 0.4)), ((3.0, 0.4), (0.0, 0.4)), ((0.0, 0.4), (0.0, 0.0))]


def _router(walls: Segments, comfort: float = _R) -> Router:
    return Router(Mesh.build(np.array(walls).reshape(-1, 4), _REACH), _R, comfort)


def _samples(poly: np.ndarray) -> np.ndarray:
    return np.vstack([np.linspace(a, b, 200) for a, b in zip(poly[:-1], poly[1:], strict=True)])


def _crossing_y(poly: np.ndarray, x: float) -> float:
    for (x0, y0), (x1, y1) in zip(poly[:-1], poly[1:], strict=True):
        if (x0 - x) * (x1 - x) <= 0 and x0 != x1:
            return float(y0 + (x - x0) / (x1 - x0) * (y1 - y0))
    raise AssertionError("path does not cross x")


def _assert_route(poly: np.ndarray, start: tuple[float, float], goal: tuple[float, float], walls: Segments) -> None:
    assert poly[0].tolist() == list(start)
    assert poly[-1].tolist() == list(goal)
    assert wall_clearance(_samples(poly), walls).min() >= _R - VERIFY_EPS - 1e-6


def test_radius_above_the_mesh_cap_is_refused() -> None:
    mesh = Mesh.build(np.array(two_rooms(2.0)).reshape(-1, 4), _REACH)
    with pytest.raises(ValueError, match="width cap"):
        Router(mesh, 0.6, 0.6)


def test_line_of_sight_query_returns_the_two_terminals() -> None:
    route = _router(two_rooms(2.0)).plan(np.array([2.0, 3.0]), np.array([4.0, 3.0]))
    assert route is not None
    assert route[0].tolist() == [[2.0, 3.0], [4.0, 3.0]]
    assert len(route[1]) == 0


def test_route_through_a_door_keeps_the_radius_from_every_wall() -> None:
    walls = two_rooms(2.0)
    route = _router(walls).plan(np.array([3.0, 1.0]), np.array([9.0, 1.0]))
    assert route is not None
    poly, channel = route
    assert len(channel) > 0
    _assert_route(poly, (3.0, 1.0), (9.0, 1.0), walls)
    assert 2.0 + _R - VERIFY_EPS <= _crossing_y(poly, 6.0) <= 4.0 - _R + VERIFY_EPS


def test_door_narrower_than_the_body_has_no_route() -> None:
    assert _router(two_rooms(0.4)).plan(np.array([3.0, 3.0]), np.array([9.0, 3.0])) is None


def test_terminal_inside_the_inflation_band_has_no_route() -> None:
    router = _router(two_rooms(2.0))
    assert router.plan(np.array([0.1, 3.0]), np.array([3.0, 3.0])) is None
    assert router.plan(np.array([3.0, 3.0]), np.array([0.1, 3.0])) is None


def test_plan_many_routes_each_start_to_the_shared_goal() -> None:
    walls = two_rooms(2.0)
    goal = (9.0, 3.0)
    starts = [(3.0, 1.0), (3.0, 3.0), (1.0, 5.0), (0.1, 3.0)]
    routes = _router(walls).plan_many(np.array(starts), np.array(goal))
    assert routes[3] is None
    for start, route in zip(starts[:3], routes[:3], strict=True):
        assert route is not None
        _assert_route(route[0], start, goal, walls)


def test_blocking_a_door_edge_closes_it_until_released() -> None:
    router = _router(two_rooms(2.0))
    start, goal = np.array([3.0, 3.0]), np.array([9.0, 3.0])
    door = router.mesh.free_edges(np.array([[6.0, 2.0]]), np.array([[6.0, 4.0]]))
    assert door[0] >= 0
    router.set_blocked(door)
    assert router.plan(start, goal) is None
    router.set_blocked(np.zeros(0, np.int64))
    assert router.plan(start, goal) is not None


def test_clearance_is_exact_near_walls_and_inf_beyond_the_comfort_radius() -> None:
    router = _router(two_rooms(2.0), comfort=0.5)
    got = router.clearance(np.array([[3.0, 0.2], [3.0, 3.0]]))
    assert got[0] == pytest.approx(0.2)
    assert got[1] == np.inf


def test_line_of_sight_is_per_segment() -> None:
    router = _router(two_rooms(2.0))
    a = np.array([[3.0, 3.0], [3.0, 1.0]])
    b = np.array([[9.0, 3.0], [9.0, 1.0]])
    assert router.line_of_sight(a, b).tolist() == [True, False]


def test_snap_leaves_a_clear_point_alone() -> None:
    p = np.array([3.0, 3.0])
    q = _router(two_rooms(2.0)).snap(p)
    assert q is not None
    assert q.tolist() == p.tolist()


def test_snap_pushes_a_point_past_the_inflation_band() -> None:
    q = _router(two_rooms(2.0)).snap(np.array([3.0, 0.1]))
    assert q is not None
    assert q == pytest.approx((3.0, _R + SNAP_MARGIN))


def test_snap_resolves_a_corner_through_both_walls() -> None:
    walls = two_rooms(2.0)
    q = _router(walls).snap(np.array([0.1, 0.1]))
    assert q is not None
    assert wall_clearance(q, walls) >= _R


def test_snap_fails_in_a_gap_narrower_than_the_body() -> None:
    assert _router(_CLOSET).snap(np.array([1.5, 0.2])) is None


def test_nearest_reachable_stops_at_the_wall_of_a_closed_room() -> None:
    router = _router(_CLOSED)
    start = np.array([3.0, 3.0])
    q = router.nearest_reachable(start, np.array([9.0, 3.0]))
    assert q is not None
    assert q[0] == pytest.approx(6.0 - _R - SNAP_MARGIN, abs=0.02)
    assert abs(q[1] - 3.0) < 0.5
    assert router.plan(start, q) is not None


def test_nearest_reachable_of_a_blocked_start_is_none() -> None:
    assert _router(_CLOSED).nearest_reachable(np.array([0.1, 3.0]), np.array([9.0, 3.0])) is None


def test_components_tell_joined_rooms_from_separate_ones() -> None:
    pts = np.array([[3.0, 3.0], [9.0, 3.0]])
    joined = _router(two_rooms(2.0)).components(pts)
    assert joined[0] & joined[1]
    closed = _router(_CLOSED).components(pts)
    assert closed[0]
    assert closed[1]
    assert not closed[0] & closed[1]


def test_components_snap_a_point_in_the_band_and_drop_one_off_the_mesh() -> None:
    near, inside, off = _router(two_rooms(2.0)).components(np.array([[3.0, 0.1], [3.0, 3.0], [50.0, 50.0]]))
    assert near & inside
    assert off == frozenset()


def test_a_congestion_update_weighs_the_arcs_as_a_full_rebuild_does() -> None:
    """The step weights after an update, of the forward and the transposed graph, are those a router built from scratch
    with the same congestion has, update after update, back to plain lengths too."""
    router = _router(two_rooms(2.0))
    rng = np.random.default_rng(2)
    E = len(router.mesh.ea)
    for slow in (np.maximum(1.0, rng.normal(1.5, 0.6, E)), np.where(rng.random(E) < 0.1, 3.0, 1.0), None, np.ones(E)):
        router.set_congestion(slow)
        fresh = _router(two_rooms(2.0))
        fresh.set_congestion(slow)
        sl = None if slow is None else np.maximum(np.asarray(slow, dtype=np.float64), 1.0)
        src, dst, base, t_order = fresh._topology
        cst = base if sl is None else base * 0.5 * (sl[fresh._n_edge[src]] + sl[fresh._n_edge[dst]])
        assert router._weights().tobytes() == cst.tobytes() == fresh._weights().tobytes()
        assert router._weights(transposed=True).tobytes() == cst[t_order].tobytes()
        start, goal = np.array([2.0, 1.0]), np.array([10.0, 5.0])
        a, b = router.plan(start, goal), fresh.plan(start, goal)
        assert (a is None) == (b is None)
        assert a is None or b is None or a[0].tobytes() == b[0].tobytes()


def _python_astar(router: Router, g: np.ndarray, snodes: dict[int, float], gnodes: dict[int, float], banned: set[tuple[int, int]] | None, cap: int = 0, avoid: dict[int, float] | None = None) -> list[int] | None:
    """The search `Router._astar` ran in Python before `_astar_csr`: a heap of (f, g, node) tuples, the goal as -1."""
    import heapq
    import math

    w_all, ptr, idx, pe = router._weights(), router._indptr, router._indices, router._n_edge.tolist()
    mx, my = router._n_xy[:, 0].tolist(), router._n_xy[:, 1].tolist()
    gx, gy = float(g[0]), float(g[1])
    best: dict[int, float] = {}
    parent: dict[int, int | None] = {}
    closed: set[int] = set()
    heap: list[tuple[float, float, int]] = []
    for n, c in snodes.items():
        best[n] = c
        parent[n] = None
        heapq.heappush(heap, (c + math.hypot(mx[n] - gx, my[n] - gy), c, n))
    while heap:
        _, gc, n = heapq.heappop(heap)
        if n == -1:
            out = []
            m = parent[-1]
            while m is not None:
                out.append(m)
                m = parent[m]
            return out[::-1]
        if n in closed:
            continue
        closed.add(n)
        if cap and len(closed) > cap:
            return None
        if n in gnodes:
            c2 = gc + gnodes[n]
            if c2 < best.get(-1, math.inf):
                best[-1] = c2
                parent[-1] = n
                heapq.heappush(heap, (c2, c2, -1))
        pn = pe[n]
        for j in range(int(ptr[n]), int(ptr[n + 1])):
            m, w = int(idx[j]), float(w_all[j])
            if banned and (pn, pe[m]) in banned:
                continue
            if avoid:
                w *= 0.5 * (avoid.get(pn, 1.0) + avoid.get(pe[m], 1.0))
            c2 = gc + w
            if c2 < best.get(m, math.inf):
                best[m] = c2
                parent[m] = n
                heapq.heappush(heap, (c2 + math.hypot(mx[m] - gx, my[m] - gy), c2, m))
    return None


def _pillar_hall() -> Segments:
    """A 12 x 6 m hall with a row of round pillars down its middle: dense fans, many equal-length steps."""
    walls: Segments = [((0.0, 0.0), (12.0, 0.0)), ((12.0, 0.0), (12.0, 6.0)), ((12.0, 6.0), (0.0, 6.0)), ((0.0, 6.0), (0.0, 0.0))]
    for cx in (3.0, 6.0, 9.0):
        ang = np.linspace(0.0, 2 * np.pi, 17)
        pts = np.column_stack([cx + 0.35 * np.cos(ang), 3.0 + 0.35 * np.sin(ang)])
        walls += [((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))) for a, b in zip(pts[:-1], pts[1:], strict=True)]
    return walls


@pytest.mark.parametrize("congested", [False, True])
def test_the_search_pops_as_the_python_heap_did(congested: bool) -> None:
    """`_astar_csr` finds the path the Python heap search found, to the node, with bans, prices and a cap."""
    router = _router(_pillar_hall())
    rng = np.random.default_rng(7)
    E = len(router.mesh.ea)
    if congested:
        router.set_congestion(np.where(rng.random(E) < 0.3, 1.0 + 3.0 * rng.random(E), 1.0))
    done = 0
    while done < 40:
        pts = rng.uniform([0.5, 0.5], [11.5, 5.5], (2, 2))
        ok, _, nodes, cost = router._terminals(pts, np.array([False, True]))
        snodes = {int(n): float(c) for n, c in zip(nodes[0], cost[0], strict=True) if np.isfinite(c)}
        gnodes = {int(n): float(c) for n, c in zip(nodes[1], cost[1], strict=True) if np.isfinite(c)}
        if not ok.all() or not snodes or not gnodes:
            continue
        done += 1
        g = pts[1]
        plain = _python_astar(router, g, snodes, gnodes, None)
        assert router._astar(g, snodes, gnodes, None) == plain
        assert router._astar(g, snodes, gnodes, None, cap=50) == _python_astar(router, g, snodes, gnodes, None, cap=50)
        avoid = {int(e): float(f) for e, f in zip(rng.integers(0, E, 15), rng.uniform(2.0, 6.0, 15), strict=True)}
        assert router._astar(g, snodes, gnodes, None, avoid=avoid) == _python_astar(router, g, snodes, gnodes, None, avoid=avoid)
        if plain and len(plain) > 2:
            a, b = int(router._n_edge[plain[len(plain) // 2 - 1]]), int(router._n_edge[plain[len(plain) // 2]])
            banned = {(a, b), (b, a)}
            assert router._astar(g, snodes, gnodes, banned) == _python_astar(router, g, snodes, gnodes, banned)


@pytest.mark.parametrize("congested", [False, True])
def test_the_tree_is_scipys_dijkstra_to_the_bit(congested: bool) -> None:
    """`_tree_csr` returns the distances and predecessors scipy's Dijkstra gives on the graph with a virtual goal node."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    router = _router(_pillar_hall())
    rng = np.random.default_rng(3)
    E = len(router.mesh.ea)
    if congested:
        router.set_congestion(np.where(rng.random(E) < 0.3, 1.0 + 3.0 * rng.random(E), 1.0))
    N = len(router._n_edge)
    for g in rng.uniform([0.5, 0.5], [11.5, 5.5], (12, 2)):
        ok, _, nodes, cost = router._terminals(g[None], True)
        if not ok[0]:
            continue
        gm = (nodes[0] >= 0) & np.isfinite(cost[0])
        indptr = np.append(router._t_indptr, router._t_indptr[-1] + gm.sum())
        graph = csr_matrix((np.append(router._weights(transposed=True), cost[0][gm]), np.append(router._t_indices, nodes[0][gm]), indptr), shape=(N + 1, N + 1))
        dist, pred = dijkstra(graph, directed=True, indices=N, return_predecessors=True)
        mine = router._tree(g, nodes[0], cost[0])
        assert mine[0].tobytes() == dist.tobytes()
        assert mine[1].tobytes() == pred.tobytes()


def test_trees_built_ahead_after_an_update_are_the_trees_built_in_place() -> None:
    """A goal asked for often keeps its tree built in the background after a congestion update (`_prefetch`); the tree
    `_tree` then takes is the one it would build, and the cached trees `plan` looks at are the same as without."""
    router = _router(_pillar_hall())
    rng = np.random.default_rng(5)
    E = len(router.mesh.ea)
    goal, starts = np.array([11.0, 1.0]), rng.uniform([0.5, 0.5], [6.0, 5.5], (8, 2))
    router.plan_many(starts, goal)
    router.plan_many(starts, goal)
    for _ in range(3):
        slow = np.where(rng.random(E) < 0.3, 1.0 + 3.0 * rng.random(E), 1.0)
        router.set_congestion(slow)
        assert router._ahead is not None and (11.0, 1.0) in router._ahead[1]
        assert not router._trees
        fresh = _router(_pillar_hall())
        fresh.set_congestion(slow)
        ok, _, nodes, cost = fresh._terminals(goal[None], True)
        ahead = router._tree(goal, nodes[0], cost[0])
        built = fresh._tree(goal, nodes[0], cost[0])
        assert ahead[0].tobytes() == built[0].tobytes() and ahead[1].tobytes() == built[1].tobytes()
        assert list(router._trees) == list(fresh._trees)
        for a, b in zip(router.plan_many(starts, goal), fresh.plan_many(starts, goal), strict=True):
            assert (a is None) == (b is None)
            assert a is None or b is None or a[0].tobytes() == b[0].tobytes()


def test_a_batch_plans_as_one_plan_after_another() -> None:
    """`plan_batch` (its searches side by side) gives each request the route `plan` gives it alone."""
    router = _router(_pillar_hall())
    rng = np.random.default_rng(11)
    E = len(router.mesh.ea)
    router.set_congestion(np.where(rng.random(E) < 0.3, 1.0 + 3.0 * rng.random(E), 1.0))
    asks = []
    for start, goal in rng.uniform([0.5, 0.5], [11.5, 5.5], (12, 2, 2)):
        avoid = {int(e): 4.0 for e in rng.integers(0, E, 10)} if rng.random() < 0.5 else None
        asks.append((start, goal, bool(rng.random() < 0.5), avoid))
    together = router.plan_batch(asks)
    alone = [_router(_pillar_hall()) for _ in asks]
    for r in alone:
        r.set_congestion(router._slow)
    for (start, goal, sight, avoid), a, r in zip(asks, together, alone, strict=True):
        b = r.plan(start, goal, try_line_of_sight=sight, avoid=avoid)
        assert (a is None) == (b is None)
        assert a is None or b is None or (a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes())


@pytest.mark.parametrize("congested", [False, True])
def test_no_path_turns_back_on_itself(congested: bool) -> None:
    """The search's paths and the trees' never cross an edge and turn back into the triangle they came from (`_events`
    finds a channel), where congestion makes touching a less crowded edge and turning back cheaper than the straight
    step, and where a taut path runs along a long edge."""
    router = _router(_pillar_hall())
    rng = np.random.default_rng(13)
    E = len(router.mesh.ea)
    if congested:
        router.set_congestion(np.where(rng.random(E) < 0.5, 1.0 + 3.0 * rng.random(E), 1.0))
    done = 0
    while done < 60:
        pts = rng.uniform([0.5, 0.5], [11.5, 5.5], (2, 2))
        ok, t, nodes, cost = router._terminals(pts, np.array([False, True]))
        snodes = {int(n): float(c) for n, c in zip(nodes[0], cost[0], strict=True) if np.isfinite(c)}
        gnodes = {int(n): float(c) for n, c in zip(nodes[1], cost[1], strict=True) if np.isfinite(c)}
        if not ok.all() or not snodes or not gnodes or t[0] == t[1]:
            continue
        done += 1
        path = router._astar(pts[1], snodes, gnodes, None)
        assert path is not None and router._events(path, int(t[0]), int(t[1]), pts[0], pts[1])[0] is not None
        dist, pred = router._tree(pts[1], nodes[1], cost[1])
        first = nodes[0][np.argmin(cost[0] + dist[nodes[0]])]
        assert router._events(router._walk(pred, first), int(t[0]), int(t[1]), pts[0], pts[1])[0] is not None


def test_a_congested_route_that_turned_back_at_many_places_is_found() -> None:
    """g1_lbend_a at 286 s (preflight replay): the cheapest path of a walker in the open bend towards the far dock, over
    crossing points alone, touched an edge and turned back (an edge of a sliver along the corridor, or a less crowded
    edge) at more places than `_route` searched again, each search banning one edge pair, so it had no route at any
    radius although its way is free. It has one, at its radius."""
    from pathlib import Path

    from arena_humansim.utils.directional_lanes import LaneField

    z = np.load(Path(__file__).parent / "golden" / "router_lbend_congested.npz")
    mesh = Mesh.build(z["segs"], float(z["reach"]))
    assert len(mesh.ea) == int(z["n_edges"])
    slow = np.ones(len(mesh.ea))
    slow[z["slow_idx"]] = z["slow_val"]
    field = LaneField(z["guide"], float(z["side"]))
    for r in z["radii"].tolist():
        router = Router(mesh, r, float(z["comfort"]), field, 0.0)
        router.set_congestion(slow)
        route = router.plan(z["start"], z["goal"])
        assert route is not None
        assert router._clear_many([route[0]])[0] >= r - VERIFY_EPS
        many = router.plan_many(z["start"][None], z["goal"])[0]
        assert many is not None and many[0].tobytes() == route[0].tobytes()


@pytest.mark.parametrize("dy", [-0.6, -0.3, 0.0, 0.3, 0.6])
@pytest.mark.parametrize("dx", [-0.6, -0.3, 0.0, 0.3, 0.6])
def test_a_wheelchair_route_wraps_a_square_corner_without_a_detour(dx: float, dy: float) -> None:
    # a 0.6 m clearance: the arc round the corner dips into its disc by up to `ARC_SAG` of the radius, more than the
    # rounding allowance alone, and a route that verification refused for that searched other channels (`Router.slack`)
    walls: Segments = [((0.0, 0.0), (10.0, 0.0)), ((10.0, 0.0), (10.0, 10.0)), ((0.0, 3.0), (7.0, 3.0)), ((7.0, 3.0), (7.0, 10.0)), ((0.0, 0.0), (0.0, 3.0)), ((7.0, 10.0), (10.0, 10.0))]
    router = Router(Mesh.build(np.array(walls).reshape(-1, 4), 2.0), 0.6, 0.6)
    start, goal = (1.5, 1.5 + dy), (8.5 + dx, 8.5)
    route = router.plan(np.array(start), np.array(goal))
    assert route is not None
    poly = route[0]
    assert wall_clearance(_samples(poly), walls).min() >= 0.6 - router.slack - 1e-6
    corner = np.array([7.0, 3.0])
    # no longer than through the corner point and once round the corner's disc
    assert np.hypot(*np.diff(poly, axis=0).T).sum() <= np.hypot(*(corner - start)) + np.hypot(*(goal - corner)) + 0.6 * np.pi / 2
