from __future__ import annotations

import math

import numpy as np
import pytest

from arena_humansim.utils.funnel import ARC_SAG, Corner, _beyond, _reach, _tangent, funnel, polyline

Point = tuple[float, float]


def _taut(s: Point, g: Point, portals: list[tuple[Point, Point]], pinned: tuple[int, ...] = (), rho: float = 0.0) -> list:
    events = [p for portal in portals for p in portal]
    return funnel(
        np.array(s),
        np.array(g),
        [-1, 1] * len(portals),
        list(range(len(events))),
        [p[0] for p in events],
        [p[1] for p in events],
        [e in pinned for e in range(len(events))],
        [rho] * len(events),
    )


def _xy(corners: list) -> list[Point]:
    return [(c[0], c[1]) for c in corners]


def test_tangent_of_two_points_is_their_direction() -> None:
    assert _tangent((0.0, 0.0, 0.0, 0.0), (3.0, 4.0, 0.0, 0.0)) == pytest.approx((0.6, 0.8))


@pytest.mark.parametrize("sigma", [-1.0, 1.0])
def test_tangent_touches_the_disc_of_its_end_corner(sigma: float) -> None:
    u = _tangent((0.0, 0.0, 0.0, 0.0), (2.0, 0.0, sigma, 1.0))
    assert math.hypot(*u) == pytest.approx(1.0)
    assert abs(u[0] * 0.0 - u[1] * 2.0) == pytest.approx(1.0)


def test_tangent_of_coincident_corners_falls_back_to_the_x_axis() -> None:
    assert _tangent((1.0, 1.0, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0)) == (1.0, 0.0)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0.0, 0.0, 0.0, 0.0), (2.0, 0.0, 1.0, 1.0), math.sqrt(3.0)),
        ((0.0, 0.0, 1.0, 0.5), (2.0, 0.0, 1.0, 0.5), 2.0),
        ((0.0, 0.0, 0.0, 0.0), (0.5, 0.0, 1.0, 1.0), 0.0),
    ],
    ids=["point_to_disc", "same_side_discs", "inside_the_disc"],
)
def test_reach_is_the_tangent_leg_length(a: Corner, b: Corner, expected: float) -> None:
    assert _reach(a, b) == pytest.approx(expected)


def test_beyond_compares_projections_on_the_leg() -> None:
    origin = (0.0, 0.0, 0.0, 0.0)
    goal = (2.0, 0.0, 0.0, 0.0)
    assert _beyond((3.0, 1.0, 0.0, 0.0), origin, (1.0, 0.0), goal)
    assert not _beyond((1.0, 1.0, 0.0, 0.0), origin, (1.0, 0.0), goal)


def test_channel_without_portals_is_the_straight_line() -> None:
    assert _xy(_taut((0.0, 0.0), (5.0, 1.0), [])) == [(0.0, 0.0), (5.0, 1.0)]


def test_wide_portal_leaves_the_line_straight() -> None:
    assert _xy(_taut((0.0, 0.0), (2.0, 0.0), [((1.0, 1.0), (1.0, -1.0))])) == [(0.0, 0.0), (2.0, 0.0)]


@pytest.mark.parametrize(
    ("portal", "goal", "corner"),
    [
        (((1.0, 3.0), (1.0, 1.0)), (2.0, 1.0), (1.0, 1.0)),
        (((1.0, -1.0), (1.0, -3.0)), (2.0, -1.0), (1.0, -1.0)),
    ],
    ids=["right_vertex", "left_vertex"],
)
def test_goal_outside_the_portal_turns_at_its_near_vertex(portal: tuple[Point, Point], goal: Point, corner: Point) -> None:
    assert _xy(_taut((0.0, 0.0), goal, [portal])) == [(0.0, 0.0), corner, goal]


def test_consecutive_corners_come_out_in_channel_order() -> None:
    portals = [((1.0, 3.0), (1.0, 1.0)), ((2.0, 3.0), (2.0, 1.0))]
    assert _xy(_taut((0.0, 0.0), (3.0, 0.0), portals)) == [(0.0, 0.0), (1.0, 1.0), (2.0, 1.0), (3.0, 0.0)]


def test_forced_event_becomes_a_corner_of_a_straight_channel() -> None:
    portals = [((1.0, 1.0), (1.0, -1.0))]
    assert _xy(_taut((0.0, 0.0), (2.0, 0.0), portals, pinned=(1,))) == [(0.0, 0.0), (1.0, -1.0), (2.0, 0.0)]


def test_corner_keeps_its_side_and_radius() -> None:
    corner = _taut((0.0, 0.0), (2.0, 1.0), [((1.0, 3.0), (1.0, 1.0))], rho=0.2)[1]
    assert corner[:4] == (1.0, 1.0, 1.0, 0.2)


def test_polyline_of_a_straight_leg_is_its_end_points() -> None:
    assert polyline([(0.0, 0.0, 0.0, 0.0), (2.0, 1.0, 0.0, 0.0)]).tolist() == [[0.0, 0.0], [2.0, 1.0]]


def test_polyline_arc_stays_within_one_percent_of_the_corner_radius() -> None:
    r = 0.2
    poly = polyline([(0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, r), (2.0, 1.0, 0.0, 0.0)])
    assert poly[0].tolist() == [0.0, 0.0]
    assert poly[-1].tolist() == [2.0, 1.0]
    assert len(poly) == 5
    dist = np.hypot(*(poly[1:-1] - np.array([1.0, 1.0])).T)
    assert np.all(dist >= r)
    assert np.all(dist <= 1.01 * r)


def test_strict_polyline_refuses_a_turn_against_the_corner_side() -> None:
    corners: list = [(0.0, 0.0, 0.0, 0.0), (1.0, 1.0, -1.0, 0.2), (2.0, 1.0, 0.0, 0.0)]
    assert polyline(corners, strict=True) is None
    assert len(polyline(corners)) == 3


def test_strict_polyline_accepts_a_small_turn_against_the_corner_side() -> None:
    corners: list = [(0.0, 0.0, 0.0, 0.0), (1.0, 0.0, -1.0, 0.0), (2.0, -0.05, 0.0, 0.0)]
    poly = polyline(corners, strict=True)
    assert poly is not None
    assert poly.tolist() == [[0.0, 0.0], [1.0, 0.0], [2.0, -0.05]]


def test_strict_polyline_refuses_overlapping_discs() -> None:
    assert polyline([(0.0, 0.0, 0.0, 0.0), (0.1, 0.0, 1.0, 0.5), (2.0, 0.0, 0.0, 0.0)], strict=True) is None


def _pillar_and_corner(n: int = 64, radius: float = 0.35) -> tuple[list[Point], Point, list[tuple[Point, Point]]]:
    """A pillar (an n-gon about the origin) on the left of a passage and a wall corner below it on the right: the fan of
    portals from the wall, then from the corner, to the pillar's vertices round its underside (a crossroads' pillar beside
    the inner corner of a turn)."""
    corner, wall = (0.5, -2.75), (-2.5, -2.75)
    pillar = [(radius * math.cos(math.pi * (1.0 + 2.0 * k / n)), radius * math.sin(math.pi * (1.0 + 2.0 * k / n))) for k in range(n // 2 + 1)]
    return pillar, corner, [(p, wall) for p in pillar[:5]] + [(p, corner) for p in pillar[4:]]


def _clearance(poly: np.ndarray, q: Point) -> float:
    a, b = poly[:-1], poly[1:]
    d = b - a
    t = np.clip(((np.array(q) - a) * d).sum(1) / (d * d).sum(1), 0.0, 1.0)
    return float(np.hypot(*(a + t[:, None] * d - np.array(q)).T).min())


def test_a_disc_across_the_leg_to_the_opposite_corner_is_wrapped_first() -> None:
    # past the pillar's south-west the funnel closes over the corner: the tangent to each next pillar vertex turns past the
    # one to the corner's disc, which the sum of the two radii tilts towards the pillar. Those vertices still come before
    # the corner, and the leg to it would cut through their discs.
    rho = 0.6
    pillar, corner, portals = _pillar_and_corner()
    poly = polyline(_taut((-1.0, 0.0), (4.5, -20.0), portals, rho=rho))
    assert min(_clearance(poly, p) for p in pillar) >= rho * (1.0 - ARC_SAG) - 1e-9
    assert _clearance(poly, corner) >= rho * (1.0 - ARC_SAG) - 1e-9


def test_a_disc_beyond_the_opposite_corner_still_turns_the_path_there() -> None:
    # the pillar's far vertices lie past the corner along the leg: the path turns at the corner and leaves the pillar be
    rho = 0.6
    pillar, corner, portals = _pillar_and_corner()
    corners = _taut((-5.9, 2.75), (4.5, -20.0), portals, rho=rho)
    assert _xy(corners) == [(-5.9, 2.75), corner, (4.5, -20.0)]


@pytest.mark.parametrize("turn", np.linspace(0.1, 2.6, 26).tolist())
def test_polyline_legs_dip_into_a_wrapped_disc_by_at_most_arc_sag(turn: float) -> None:
    # a wheelchair's clearance: the sag (5.8 mm) is more than the router's rounding allowance alone (`Router.slack`)
    rho = 0.6
    end = (1.0 + 2.0 * math.cos(turn), rho + 2.0 * math.sin(turn))
    poly = polyline([(0.0, 0.0, 0.0, 0.0), (1.0, rho, -1.0, rho), (end[0], end[1], 0.0, 0.0)])
    assert _clearance(poly, (1.0, rho)) >= rho * (1.0 - ARC_SAG) - 1e-12


def _segment_clearance(poly: np.ndarray, a: Point, b: Point) -> float:
    """The least distance between the polyline and the segment a-b (a wall face)."""
    pts = np.concatenate([np.linspace(p, q, 200) for p, q in zip(poly[:-1], poly[1:], strict=True)])
    d = np.array(b) - np.array(a)
    t = np.clip(((pts - np.array(a)) @ d) / (d @ d), 0.0, 1.0)
    return float(np.hypot(*(np.array(a) + t[:, None] * d - pts).T).min())


@pytest.mark.parametrize("off", [-1e-9, 0.0, 1e-9])
def test_a_lane_point_on_the_rim_of_the_opposite_disc_binds(off: float) -> None:
    # a box on the left of the way (its face x = 0 between its corners at y = 0 and 1.2), approached at a slant from the
    # right; a lane moved the right end of the passage at its first corner onto the crossing point next to it, as far from
    # it as the clearance: the path passes through that point and on along the face. Dropped as if the corner's disc
    # covered it, the path met the disc further round, turned against its side and cut the face at 0.47 of 0.5.
    r = 0.5
    c1, c2 = (0.0, 0.0), (0.0, 1.2)
    q = ((r + off) * math.cos(-0.09), (r + off) * math.sin(-0.09))
    events = [c1, q, c1, (3.3, 0.6), c2, (3.3, 1.4)]
    poly = polyline(
        funnel(np.array([1.6, -3.0]), np.array([0.5, 4.0]), [-1, 1] * 3, [0, 1, 0, 2, 3, 4], [p[0] for p in events], [p[1] for p in events], [False] * 6, [r, 0.0, r, r, r, r])
    )
    assert _segment_clearance(poly, c1, c2) >= r * (1.0 - ARC_SAG) - 1e-9
    assert _clearance(poly, q) <= 1e-6


def test_a_lane_point_on_the_rim_of_its_own_sides_disc_is_dropped() -> None:
    # on the rim of a disc on its own side the point adds nothing: the path wraps the disc past it anyway
    r = 0.5
    q = (r * math.cos(math.pi - 0.3), r * math.sin(math.pi - 0.3))
    corners: list = [(-2.0, -3.0, 0.0, 0.0), (q[0], q[1], -1.0, 0.0), (0.0, 0.0, -1.0, r), (-1.0, 3.0, 0.0, 0.0)]
    poly = polyline(corners)
    assert not any(math.hypot(x - q[0], y - q[1]) < 1e-9 for x, y in poly.tolist())
