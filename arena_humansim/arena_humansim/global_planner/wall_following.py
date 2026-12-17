from __future__ import annotations

import math
from collections.abc import Callable

import attrs
import numpy as np

from arena_humansim.utils.directional_lanes import LANE_CAST_FAR

#: Spacing of the samples a route is measured and moved at [m]
STEP = 0.5
#: A route nears or leaves a wall by at most this much per metre along it (about 27 degrees)
RAMP = 0.5
#: A wall runs along the route where its distance from the route changes by less than this per metre (45 degrees)
ALONG = 1.0
#: A wall is followed where it runs along the route for longer than the way to it and back times this
WORTH = 1.0
#: The other side than the preferred one costs this much per metre followed, where the route has no traffic side (no
#: lanes there: a room, a junction's interior, a corridor too narrow to pass in). Where it has one, the other side's wall
#: is the other direction's and is never followed (`follow_walls`, `lanes`)
OTHER_SIDE = 0.25
#: A stretch of wall shorter than this is no wall to follow [m]
MIN_RUN = 1.5
#: A corner counts from this turn of the route on [rad]
CORNER = 0.15
#: A sideways move smaller than this is none [m]
SMALL = 0.02
#: A walker waiting before a narrow stretch keeps its body this far to the side of the stretch's mouth [m]
PASSING_GAP = 0.15
#: The approach comes in from beside the mouth to the lane by this much sideways per metre (35 degrees)
ENTRY_RAMP = 0.7
#: The leg onto an approach line leaves the route at most this far before the line [m]
JOIN_REACH = 10.0
#: A corner point added where the route turns away from its wall keeps this much more than the body's clearance from
#: the walls [m]: where walls meet, the social-force wall push holds a body's middle up to about 0.14 m further out than
#: its radius (two walls, strength 3.0, range 0.1, pull 1.5 m/s2), and the body clearance already holds 0.05 of that. A
#: corner point closer than that is one the walker cannot reach. No source beyond that.
CORNER_MARGIN = 0.10
#: A route point where the route turns back on itself by more than this [rad] (120 degrees) is a hairpin: a spike into a
#: corner that the walker would have to turn round on the spot
HAIRPIN = 2.0 * math.pi / 3.0
#: Lateral ray overlap across the route line so tactile rays catch strips on or crossing `d ≈ 0` [m]
TACTILE_OVERLAP = 0.35
#: Extra per-metre cost saved by following a floor tactile guide strip (`offset = 0`) over trailing a wall
TACTILE_PREF = 1.25

Cast = Callable[[np.ndarray, np.ndarray, float], np.ndarray]
Clearance = Callable[[np.ndarray], np.ndarray]


@attrs.frozen
class Shaped:
    """A route laid along walls: its points, where it follows a wall, the side (+1 left, -1 right, 0 none), the free
    width across it (inf where a side has no wall within the rays' range), where a walker waiting for the narrow
    stretch ahead stands (`approach`), and for each point where it would lie at the full offset from its wall (`line`:
    the point itself where it follows none or is there already; `approach` and `leave` put the route's ends on it)."""

    points: np.ndarray
    follows: np.ndarray
    side: np.ndarray
    width: np.ndarray
    waits: np.ndarray
    line: np.ndarray

    def keep(self, mask: np.ndarray) -> Shaped:
        return Shaped(self.points[mask], self.follows[mask], self.side[mask], self.width[mask], self.waits[mask], self.line[mask])


def sample(polyline: np.ndarray, step: float = STEP) -> tuple[np.ndarray, np.ndarray]:
    """Points every `step` or less along `polyline`, its vertices among them, and the unit direction of the leg each
    lies on (a vertex: the leg it starts; the last point: the leg it ends)."""
    legs = np.diff(polyline, axis=0)
    length = np.hypot(legs[:, 0], legs[:, 1])
    keep = length > 1e-9
    starts, legs, length = polyline[:-1][keep], legs[keep], length[keep]
    if not len(legs):
        return polyline[:1].copy(), np.array([[1.0, 0.0]])
    pieces = np.maximum(np.ceil(length / step - 1e-9).astype(np.int64), 1)
    leg = np.repeat(np.arange(len(legs)), pieces)
    first = np.concatenate([[0], np.cumsum(pieces)[:-1]])
    share = (np.arange(len(leg)) - first[leg]) / pieces[leg]
    points = starts[leg] + share[:, None] * legs[leg]
    tangents = (legs / length[:, None])[leg]
    return np.vstack([points, polyline[-1]]), np.vstack([tangents, tangents[-1]])


def _along(points: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])


def _edges(mask: np.ndarray) -> list[tuple[int, int]]:
    """The runs of True in `mask` as (first index, index after the last)."""
    cut = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    return list(zip(cut[::2].tolist(), cut[1::2].tolist(), strict=True))


def _runs(mask: np.ndarray, at: np.ndarray, min_run: float) -> np.ndarray:
    """`mask` without its runs shorter than `min_run` along the arc lengths `at`."""
    out = mask.copy()
    for a, b in _edges(mask):
        if at[b - 1] - at[a] < min_run:
            out[a:b] = False
    return out


def _bridge(mask: np.ndarray, d: np.ndarray, known: np.ndarray, at: np.ndarray, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """`mask` with its gaps of up to `gap` metres closed, and the wall distance `d` over each closed gap: the measured
    one where `known` (the wall itself, met further in or further out), else a straight line between the gap's two ends.
    So a wall is followed straight across a door or a side passage, and past what stands free in front of it."""
    out, filled = mask.copy(), d.copy()
    held = np.flatnonzero(mask)
    for i, j in zip(held[:-1].tolist(), held[1:].tolist(), strict=True):
        if j - i > 1 and at[j] - at[i] <= gap:
            out[i + 1 : j] = True
            across = np.interp(at[i + 1 : j], [at[i], at[j]], [d[i], d[j]])
            filled[i + 1 : j] = np.where(known[i + 1 : j], np.minimum(d[i + 1 : j], across), across)
    return out, filled


def _ramp(shift: np.ndarray, at: np.ndarray, slope: float) -> np.ndarray:
    """`shift` lowered so that it starts and ends at 0 and changes by at most `slope` per metre along `at`."""
    out = shift.copy()
    out[0] = out[-1] = 0.0
    gap = np.diff(at) * slope
    for i in range(1, len(out)):
        out[i] = min(out[i], out[i - 1] + gap[i - 1])
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(out[i], out[i + 1] + gap[i])
    return out


def _spread(shift: np.ndarray, at: np.ndarray, slope: float) -> np.ndarray:
    """`shift` raised so that it falls off by `slope` per metre beyond each stretch: the route starts towards a wall
    before the wall's stretch begins and is at the wall where it does."""
    out = shift.copy()
    gap = np.diff(at) * slope
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] - gap[i - 1])
    for i in range(len(out) - 2, -1, -1):
        out[i] = max(out[i], out[i + 1] - gap[i])
    return out


def _choose(cost: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """The cheapest sequence of states (0 none, 1..2 walls, optional 3..4 tactile guides) along the samples: `cost` per
    sample and state plus the sideways way between neighbouring samples' `shift`s."""
    n, m = cost.shape
    total = cost[0].copy()
    back = np.zeros((n, m), dtype=np.int64)
    cols = np.arange(m)
    for i in range(1, n):
        step = total[:, None] + np.abs(shift[i][None, :] - shift[i - 1][:, None])
        back[i] = np.argmin(step, axis=0)
        total = step[back[i], cols] + cost[i]
    states = np.zeros(n, dtype=np.int64)
    states[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        states[i - 1] = back[i, states[i]]
    return states


def _fits(points: np.ndarray, clearance: Clearance, body: float, axial: float, ends: float, facing: np.ndarray | None = None) -> np.ndarray:
    """Per point of a polyline whether a body keeps its distance from the walls there: `body` at its middle and, for a
    long body, `ends` at the middles of its two end discs, `axial` before and behind along both legs that meet at the
    point (or along `facing`, a unit direction per point)."""
    ok = clearance(points) >= body
    if axial <= 0.0 or len(points) < 2:
        return ok
    if facing is None:
        legs = np.diff(points, axis=0)
        legs = legs / np.maximum(np.hypot(legs[:, 0], legs[:, 1]), 1e-9)[:, None]
        ways = (np.vstack([legs[:1], legs]), np.vstack([legs, legs[-1:]]))
    else:
        ways = (facing,)
    for along in ways:
        ok &= clearance(points + axial * along) >= ends
        ok &= clearance(points - axial * along) >= ends
    return ok


def _legs(points: np.ndarray, clearance: Clearance, body: float, axial: float = 0.0, ends: float = 0.0) -> np.ndarray:
    """Per leg of the polyline whether a body keeps its distance from the walls along it, checked every 0.1 m: `body`
    at its middle and, for a long body (`axial`), `ends` at its two end discs along the leg."""
    legs = np.diff(points, axis=0)
    length = np.hypot(legs[:, 0], legs[:, 1])
    pieces = np.maximum(np.ceil(length / 0.1).astype(np.int64), 1)
    leg = np.concatenate([np.arange(len(legs)), np.repeat(np.arange(len(legs)), pieces)])
    first = np.concatenate([[0], np.cumsum(pieces)[:-1]])
    inner = np.repeat(np.arange(len(legs)), pieces)
    share = (np.arange(len(inner)) - first[inner] + 1) / pieces[inner]
    dense = np.vstack([points[:-1], points[:-1][inner] + share[:, None] * legs[inner]])
    ok = clearance(dense) >= body - 5e-3
    if axial > 0.0:
        along = (legs / np.maximum(length, 1e-9)[:, None])[leg]
        ok &= (clearance(dense + axial * along) >= ends - 5e-3) & (clearance(dense - axial * along) >= ends - 5e-3)
    out = np.ones(len(legs), dtype=bool)
    np.logical_and.at(out, leg, ok)
    return out


def _clear(points: np.ndarray, clearance: Clearance, body: float, axial: float = 0.0, ends: float = 0.0, moved: np.ndarray | None = None) -> bool:
    """Whether a body keeps its distance from the walls along the whole polyline (`_legs`). With `moved` (per point)
    only the legs that touch a moved point count."""
    ok = _legs(points, clearance, body, axial, ends)
    return bool(ok.all() if moved is None else ok[moved[:-1] | moved[1:]].all())


def _square(points: np.ndarray, left: np.ndarray, d: np.ndarray, held: np.ndarray, along: float) -> np.ndarray:
    """Per sample and side (columns: left, right) the cosine of the angle between the route and the wall the ray across
    it meets at `d`, where that wall is `held`, else 1. A ray square to the route meets a wall at a slant 1/cos further
    than the wall's own distance, so the route lies `offset` square to the wall where it lies `offset`/cos along the ray.
    The wall's direction comes from the rays' hit points on it at the neighbouring samples; where the two neighbours
    give different ones (a corner of the wall), the one nearer the route's direction. A steady wall (`along`) turns
    from the route by at most atan(`along`), and the cosine is kept to that."""
    out = np.ones_like(d)
    n = len(points)
    if n < 2:
        return out
    for k, sign in enumerate((1.0, -1.0)):
        hits = points + (sign * d[:, k])[:, None] * left
        legs = np.diff(hits, axis=0)
        length = np.hypot(legs[:, 0], legs[:, 1])
        ok = held[:-1, k] & held[1:, k] & (length > 1e-9)
        safe = np.maximum(length, 1e-9)
        back = np.where(ok, np.abs(legs[:, 0] * left[1:, 1] - legs[:, 1] * left[1:, 0]) / safe, 0.0)
        ahead = np.where(ok, np.abs(legs[:, 0] * left[:-1, 1] - legs[:, 1] * left[:-1, 0]) / safe, 0.0)
        best = np.zeros(n)
        best[1:] = back
        best[:-1] = np.maximum(best[:-1], ahead)
        out[:, k] = np.where(best > 0.0, best, 1.0)
    return np.clip(out, 1.0 / math.hypot(1.0, along), 1.0)


def _lane_wall(points: np.ndarray, toward: np.ndarray, lane: np.ndarray, gap: np.ndarray, cast: Cast, guide_cast: Cast | None, along: float) -> tuple[np.ndarray, np.ndarray]:
    """Per sample whether the guide wall on the traffic side (unit directions `toward`) can be trailed although it lies
    beyond the reach, and its distance: the sample lies in a corridor where the crowd keeps lanes (`lane`), and the ray
    to that side meets a steady guide wall within the lane field's own range (`LANE_CAST_FAR`): the wall that bounds the
    walker's own lane. A long-cane user keeps right (or left) as the crowd does, by the wall on its own side, and
    crosses open floor to it (plans/CANE_ENCOUNTERS.md R8: the Osaka City tactile block guideline teaches keeping to one
    side, NFB writes that traffic puts cane users on the right of a path). A free-standing pillar is no guide wall."""
    d = cast(points, toward, LANE_CAST_FAR)
    hit = d < LANE_CAST_FAR - 1e-9
    if guide_cast is not None:
        hit &= np.abs(d - guide_cast(points, toward, LANE_CAST_FAR)) <= 1e-6
    change = np.abs(np.diff(d)) / gap
    steady = np.ones(len(d), dtype=bool)
    steady[1:] &= change <= along
    steady[:-1] |= change <= along
    steady[0] = change[0] <= along
    return hit & steady & lane, d


def follow_walls(
    polyline: np.ndarray,
    cast: Cast,
    clearance: Clearance,
    *,
    body: float,
    offset: float,
    reach: float,
    prefer: float,
    either: bool,
    corridor: float = 0.0,
    span: float = 0.0,
    ramp: float = RAMP,
    early: bool = True,
    along: float = ALONG,
    bridge: float = 0.0,
    axial: float = 0.0,
    ends: float = 0.0,
    guide_cast: Cast | None = None,
    tactile_cast: Cast | None = None,
    lanes: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Shaped:
    """`polyline` moved sideways so that it keeps `offset` from a wall wherever one runs along it.

    A wall counts on a side where a ray across the route meets it within `reach`, its distance changing by less than
    `along` per metre over `MIN_RUN` or more, and, with `corridor` set, only between two such walls less than `corridor`
    apart; a gap of up to `bridge` metres in it (a door, a side passage, a pillar standing in front of it) is crossed
    straight. `prefer` is the side taken where both have a wall (+1 left, -1 right, 0 the nearer); `either` False follows
    the preferred side only. With `either`, a wall is followed where that is worth the way to it and back (`WORTH`), and
    the route crosses to the other side only where that is the shorter way (`OTHER_SIDE`); between two walls it follows,
    it crosses the open floor straight (`_cross`). `lanes(points)`, per point whether it lies where the crowd keeps
    lanes, gives the route a traffic side there: with `either` and a `prefer` side, the other side's wall there is the
    other direction's and is never followed, and the wall on the own side is followed however far across the corridor
    it lies (`_lane_wall`). The route nears and leaves a wall by `ramp` sideways per metre, with
    `early` starting before the wall's stretch where the floor allows, goes round outer corners along the wall, keeps
    its ends, and never comes closer to a wall than `body`; where it would, it moves less. A long body (`axial`: from
    its middle to the middle of each end disc) also keeps `ends` at both end discs, along the route's direction.
    `cast(origins, directions, range)` gives the distance to the first wall along each ray, `clearance(points)` the
    distance to the nearest wall. Rays reach `span` at least, for the widths the result carries. With `offset` 0 the
    route is only sampled and measured."""
    points, tangents = sample(polyline)
    n = len(points)
    left = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    far = max(reach, corridor, span) + offset
    d = np.column_stack([cast(points, left, far), cast(points, -left, far)])
    hit = d < far - 1e-9
    width = np.where(hit.all(axis=1), d.sum(axis=1), np.inf)
    at = _along(points)
    none = Shaped(points, np.zeros(n, dtype=bool), np.zeros(n), width, np.zeros(n, dtype=bool), points)
    if n < 3 or offset <= 0.0:
        return none

    gap = np.maximum(np.diff(at), 1e-9)
    change = np.abs(np.diff(d, axis=0)) / gap[:, None]
    steady = np.ones((n, 2), dtype=bool)
    steady[1:] &= change <= along
    steady[:-1] |= change <= along
    steady[0] = change[0] <= along
    steady &= hit
    if guide_cast is not None:
        d_guide = np.column_stack([guide_cast(points, left, far), guide_cast(points, -left, far)])
        is_guide = hit & (np.abs(d - d_guide) <= 1e-6)
    else:
        is_guide = hit
    allowed = (d <= reach) & steady & is_guide
    if corridor > 0.0:
        allowed &= (steady.all(axis=1) & (width < corridor))[:, None]
    sides = (1.0, -1.0)
    # the traffic side: where the crowd keeps lanes, the other side's wall is the other direction's
    lane = np.asarray(lanes(points), dtype=bool) if lanes is not None and either and prefer != 0.0 else np.zeros(n, dtype=bool)
    for k in range(2):
        if not either and sides[k] != prefer:
            allowed[:, k] = False
        if bridge > 0.0:
            allowed[:, k], d[:, k] = _bridge(allowed[:, k], d[:, k], is_guide[:, k] & (d[:, k] <= reach), at, bridge)
        if sides[k] != prefer:
            allowed[:, k] &= ~lane
        allowed[:, k] = _runs(allowed[:, k], at, MIN_RUN)
    tac_allowed: np.ndarray | None = None
    tac_near: np.ndarray | None = None
    s_tac: np.ndarray | None = None
    if tactile_cast is not None:
        tac_eps = min(TACTILE_OVERLAP, reach)
        tac_far = reach + tac_eps
        raw_l = tactile_cast(points - tac_eps * left, left, tac_far)
        raw_r = tactile_cast(points + tac_eps * left, -left, tac_far)
        tac_hit = np.column_stack([raw_l < tac_far - 1e-9, raw_r < tac_far - 1e-9])
        s_tac = np.column_stack([raw_l - tac_eps, tac_eps - raw_r])
        for k in range(2):
            clear_los = np.where(s_tac[:, k] >= 0.0, s_tac[:, k] < d[:, 0] - 1e-6, -s_tac[:, k] < d[:, 1] - 1e-6)
            tac_hit[:, k] &= clear_los & (np.abs(s_tac[:, k]) <= reach + 1e-9)
        tac_near = tac_hit[:, 0] | tac_hit[:, 1]
        both_hit = tac_hit[:-1] & tac_hit[1:]
        tac_change = np.where(both_hit, np.abs(np.diff(s_tac, axis=0)) / gap[:, None], np.inf)
        tac_steady = np.ones((n, 2), dtype=bool)
        tac_steady[1:] &= tac_change <= along
        tac_steady[:-1] |= tac_change <= along
        tac_steady[0] = tac_change[0] <= along
        tac_steady &= tac_hit
        tac_allowed = tac_steady.copy()
        if corridor > 0.0:
            tac_allowed &= (steady.all(axis=1) & (width < corridor))[:, None]
        no_known = np.zeros(n, dtype=bool)
        for k in range(2):
            if not either and sides[k] != prefer:
                tac_allowed[:, k] = False
            if bridge > 0.0:
                tac_allowed[:, k], s_tac[:, k] = _bridge(tac_allowed[:, k], s_tac[:, k], no_known, at, bridge)
            tac_allowed[:, k] = _runs(tac_allowed[:, k], at, MIN_RUN)

    if lane.any() and reach > 0.0:
        # the wall on the traffic side, where no floor tactile guide is in reach (those stay first)
        k = sides.index(prefer)
        lane_wall, d_lane = _lane_wall(points, left * prefer, lane, gap, cast, guide_cast, along)
        if tac_near is not None:
            lane_wall &= ~tac_near
        if lane_wall.any():
            d[:, k] = np.where(lane_wall & ~allowed[:, k], d_lane, d[:, k])
            held = allowed[:, k] | lane_wall
            if bridge > 0.0:
                held, d[:, k] = _bridge(held, d[:, k], held, at, bridge)
            allowed[:, k] = _runs(held, at, MIN_RUN)

    has_tactile = tac_allowed is not None and bool(tac_allowed.any())
    across = offset / _square(points, left, d, allowed, along)
    if not has_tactile:
        if not allowed.any():
            return none
        weight = np.concatenate([[gap[0] / 2], (gap[:-1] + gap[1:]) / 2, [gap[-1] / 2]])
        want = np.column_stack([np.zeros(n), np.maximum(d[:, 0] - across[:, 0], 0.0), -np.maximum(d[:, 1] - across[:, 1], 0.0)])
        cost = np.full((n, 3), np.inf)
        cost[:, 0] = np.where(allowed.any(axis=1), weight * (WORTH if either else 1e6), 0.0)
        for k in range(2):
            other = OTHER_SIDE if prefer not in (0.0, sides[k]) else 0.0
            cost[:, k + 1] = np.where(allowed[:, k], weight * other, np.inf)
        cost[0, 1:] = cost[-1, 1:] = np.inf
        cost[0, 0] = cost[-1, 0] = 0.0
        states = _choose(cost, want)
    else:
        assert tac_allowed is not None and s_tac is not None
        weight = np.concatenate([[gap[0] / 2], (gap[:-1] + gap[1:]) / 2, [gap[-1] / 2]])
        any_guide = allowed.any(axis=1) | tac_allowed.any(axis=1)
        want = np.column_stack([np.zeros(n), np.maximum(d[:, 0] - across[:, 0], 0.0), -np.maximum(d[:, 1] - across[:, 1], 0.0), s_tac[:, 0], s_tac[:, 1]])
        cost = np.full((n, 5), np.inf)
        cost[:, 0] = np.where(any_guide, weight * ((WORTH + TACTILE_PREF) if either else 1e6), 0.0)
        for k in range(2):
            other = OTHER_SIDE if prefer not in (0.0, sides[k]) else 0.0
            cost[:, k + 1] = np.where(allowed[:, k], weight * (TACTILE_PREF + other), np.inf)
            tac_other = 0.1 * OTHER_SIDE if prefer not in (0.0, sides[k]) else 0.0
            cost[:, k + 3] = np.where(tac_allowed[:, k], weight * tac_other, np.inf)
        cost[0, 1:] = cost[-1, 1:] = np.inf
        cost[0, 0] = cost[-1, 0] = 0.0
        states = _choose(cost, want)
    full = want[np.arange(n), states]
    on_wall = states != 0
    wall_shift = full.copy()
    spread_cap = np.full(n, np.inf)
    for _ in range(12):
        shift = wall_shift.copy()
        if early:
            spread = _spread(np.maximum(wall_shift, 0.0), at, ramp) - _spread(np.maximum(-wall_shift, 0.0), at, ramp)
            shift = np.where(on_wall, wall_shift, np.clip(spread, -spread_cap, spread_cap))
        shift = _ramp(np.maximum(shift, 0.0), at, ramp) - _ramp(np.maximum(-shift, 0.0), at, ramp)
        shift = np.where(np.abs(shift) < SMALL, 0.0, shift)
        there = points + shift[:, None] * left
        cut = ~_legs(there, clearance, body, axial, ends)
        tight = (~_fits(there, clearance, body, axial, ends) | np.concatenate([[False], cut]) | np.concatenate([cut, [False]])) & (shift != 0.0)
        if not tight.any():
            break
        wall_shift = np.where(tight & on_wall, 0.5 * wall_shift, wall_shift)
        spread_cap = np.where(tight & ~on_wall, 0.5 * np.abs(shift), spread_cap)
    else:
        return none
    moved = points + shift[:, None] * left
    if either:
        moved, crossed = _cross(moved, states, clearance, body, axial, ends)
        shift = np.where(crossed, np.hypot(*(moved - points).T), shift)
    lined = points + full[:, None] * left
    line = np.where((_fits(lined, clearance, body, axial, ends, tangents) & (states != 0))[:, None], lined, moved)
    for corners in (True, False):
        out, follows, side, wide, changed, on = _corners(moved, line, tangents, states, shift, width, clearance, body, far, corners)
        if _clear(out, clearance, body, axial, ends, changed):
            return Shaped(out, follows, side, wide, np.zeros(len(out), dtype=bool), on)
    return none


def _cross(moved: np.ndarray, states: np.ndarray, clearance: Clearance, body: float, axial: float, ends: float) -> tuple[np.ndarray, np.ndarray]:
    """`moved` with each stretch that follows no wall between two that do laid straight from the last point on the one
    wall to the first on the next, where that leg keeps the body clear: a cane user whose turn leaves the wall it
    trails, or whose wall breaks off, crosses the open floor straight to the next wall, not back to the way it would
    walk without one and out again. Also which points moved."""
    out = moved.copy()
    crossed = np.zeros(len(moved), dtype=bool)
    walls = (states == 1) | (states == 2)
    for a, b in _edges(states == 0):
        if a == 0 or b == len(moved) or not (walls[a - 1] and walls[b]):
            continue
        p, q = moved[a - 1], moved[b]
        if not _legs(np.vstack([p, q]), clearance, body, axial, ends).all():
            continue
        share = np.arange(1, b - a + 1) / (b - a + 1)
        out[a:b] = p + share[:, None] * (q - p)
        crossed[a:b] = True
    return out, crossed


def _corners(moved: np.ndarray, line: np.ndarray, tangents: np.ndarray, states: np.ndarray, shift: np.ndarray, width: np.ndarray, clearance: Clearance, body: float, far: float, add: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The moved route with its sides, widths, which points moved and each point's place at the full offset, and with
    `add` the corner of the wall's offset line (or tactile guide L-turn vertex) added where the route turns, so that it
    goes round the corner along the guide instead of cutting a chord."""
    side = np.where(states == 1, 1.0, np.where(states == 2, -1.0, 0.0))
    pts: list[np.ndarray] = []
    on: list[np.ndarray] = []
    follows: list[bool] = []
    sides: list[float] = []
    wide: list[float] = []
    changed: list[bool] = []
    n = len(moved)
    i = 0
    while i < n:
        pts.append(moved[i])
        on.append(line[i])
        follows.append(bool(states[i] != 0))
        sides.append(float(side[i]))
        wide.append(float(width[i]))
        changed.append(bool(shift[i] != 0.0))
        if add and i < n - 1 and states[i] in (3, 4) and states[i + 1] in (3, 4):
            t0 = tangents[i, 0] * tangents[i + 1, 1] - tangents[i, 1] * tangents[i + 1, 0]
            if abs(t0) > 1e-3:
                j = i + 1
                while j < n - 1 and states[j + 1] in (3, 4):
                    tj = tangents[j, 0] * tangents[j + 1, 1] - tangents[j, 1] * tangents[j + 1, 0]
                    if tj * t0 <= 1e-3:
                        break
                    j += 1
                if float(np.max(np.abs(shift[i : j + 1]))) > SMALL:
                    a, b = tangents[i], tangents[j]
                    if i > 0 and states[i - 1] in (3, 4):
                        da = moved[i] - moved[i - 1]
                        la = float(np.hypot(da[0], da[1]))
                        if la > 1e-6:
                            a = da / la
                    if j + 1 < n and states[j + 1] in (3, 4):
                        db = moved[j + 1] - moved[j]
                        lb = float(np.hypot(db[0], db[1]))
                        if lb > 1e-6:
                            b = db / lb
                    turn = a[0] * b[1] - a[1] * b[0]
                    if abs(turn) >= math.sin(CORNER):
                        gap = moved[j] - moved[i]
                        u = (gap[0] * b[1] - gap[1] * b[0]) / turn
                        v = (a[0] * gap[1] - a[1] * gap[0]) / turn
                        if 0.0 < u <= 2.0 * far and 0.0 < v <= 2.0 * far:
                            corner = moved[i] + u * a
                            if clearance(corner[None])[0] >= body and _legs(np.array([moved[i], corner, moved[j]]), clearance, body).all():
                                pts.append(corner)
                                on.append(corner)
                                follows.append(True)
                                sides.append(float(side[i]))
                                wide.append(float(width[i]))
                                changed.append(True)
                                i = j
                                continue
        elif add and i < n - 1 and states[i] in (1, 2) and states[i] == states[i + 1] and shift[i] != 0.0 and shift[i + 1] != 0.0:
            a, b = tangents[i], tangents[i + 1]
            turn = a[0] * b[1] - a[1] * b[0]
            if abs(turn) >= math.sin(CORNER) and turn * side[i] <= 0.0:
                gap = moved[i + 1] - moved[i]
                u = (gap[0] * b[1] - gap[1] * b[0]) / turn
                v = (a[0] * gap[1] - a[1] * gap[0]) / turn
                if 0.0 < u <= 2.0 * far and 0.0 < v <= 2.0 * far:
                    corner = moved[i] + u * a
                    if clearance(corner[None])[0] >= body + CORNER_MARGIN:
                        pts.append(corner)
                        on.append(corner)
                        follows.append(True)
                        sides.append(float(side[i]))
                        wide.append(float(width[i]))
                        changed.append(True)
        i += 1
    return np.array(pts), np.array(follows, dtype=bool), np.array(sides), np.array(wide), np.array(changed, dtype=bool), np.array(on)


def _join(points: np.ndarray, at: np.ndarray, spot: np.ndarray, axis: np.ndarray, candidates: range, clearance: Clearance, body: float, axial: float, ends: float, slope: float) -> int | None:
    """The route point among `candidates` (nearest first) from which a straight leg to `spot` is clear and makes
    `slope` or less sideways per metre against `axis`; where none is that flat, the flattest clear one; None where no
    leg is clear within `JOIN_REACH` along the route."""
    best, flattest = None, np.inf
    for j in candidates:
        if abs(at[j] - at[candidates[0]]) > JOIN_REACH:
            break
        leg = spot - points[j]
        along, across = abs(float(leg @ axis)), abs(float(leg[0] * axis[1] - leg[1] * axis[0]))
        steep = across / along if along > 1e-9 else np.inf
        if steep >= flattest or not _clear(np.vstack([points[j], spot]), clearance, body, axial, ends):
            continue
        best, flattest = j, steep
        if steep <= slope:
            break
    return best


def _splice(shaped: Shaped, stop: int, block: np.ndarray, go: int, side: float, waits: np.ndarray, stretch: np.ndarray) -> tuple[Shaped, np.ndarray]:
    """`shaped` with its points from `stop` up to `go` replaced by `block` (followed, on `side`, on their line), and the
    stretch mask with it."""
    count = len(block)
    return (
        Shaped(
            np.vstack([shaped.points[:stop], block, shaped.points[go:]]),
            np.concatenate([shaped.follows[:stop], np.ones(count, dtype=bool), shaped.follows[go:]]),
            np.concatenate([shaped.side[:stop], np.full(count, side), shaped.side[go:]]),
            np.concatenate([shaped.width[:stop], np.full(count, np.inf), shaped.width[go:]]),
            np.concatenate([shaped.waits[:stop], waits, shaped.waits[go:]]),
            np.vstack([shaped.line[:stop], block, shaped.line[go:]]),
        ),
        np.concatenate([stretch[:stop], np.zeros(count, dtype=bool), stretch[go:]]),
    )


def approach(
    shaped: Shaped,
    stretch: np.ndarray,
    clearance: Clearance,
    *,
    body: float,
    length: float,
    lateral: float = 0.0,
    prefer: float = 0.0,
    waits: bool = False,
    ramp: float = ENTRY_RAMP,
    ramp_in: float = 1.0,
    axial: float = 0.0,
    ends: float = 0.0,
) -> Shaped:
    """`shaped` with a straight approach before each stretch (`stretch`: per point whether it belongs to one): for
    `length` before the stretch the route runs along the stretch's own direction and enters it on its line
    (`Shaped.line`), so that a walker that cannot sidestep is lined up before it enters, on its own side of the mouth,
    and those waiting for it stand in a line. With `lateral` the approach lies that far out on the `prefer` side,
    beside the mouth rather than in front of it, where the floor allows, and comes in to the stretch's line by `ramp`
    at the entry; with `waits` its points before it comes in are marked as where a walker waits (`Shaped.waits`). The
    route leaves its old line early enough to reach the approach at `ramp_in` sideways per metre or less where a clear
    leg allows (within `JOIN_REACH`), else by the flattest clear leg. The approach is cut where the floor ends, and left
    out where no clear leg leads onto it; the route then comes in as `follow_walls` laid it. Its points count as
    followed."""
    for a, b in _edges(stretch)[::-1]:
        points, line = shaped.points, shaped.line
        if a == 0 or a + 1 >= len(points):
            continue
        at = _along(points)
        head = a
        while head < b and np.hypot(*(line[head] - points[head])) > SMALL:
            head += 1
        ahead = max(min(int(np.searchsorted(at, at[a] + STEP)), len(points) - 1), a + 1)
        axis = line[ahead] - line[a]
        span = float(np.hypot(axis[0], axis[1]))
        if span <= 1e-9:
            continue
        axis = axis / span
        out = prefer * np.array([-axis[1], axis[0]])
        before = int(np.flatnonzero(stretch[:a])[-1]) if stretch[:a].any() else 0
        room = min(length, float(at[a] - at[before]) - (STEP if before else 0.0))
        if float(np.hypot(*(line[a] - points[0]))) <= length + STEP:
            room = min(room, float((line[a] - points[0]) @ axis) - STEP / 2.0)
        xs = np.arange(STEP, room + 1e-9, STEP)
        if not len(xs):
            continue
        shift = np.minimum(lateral if prefer != 0.0 else 0.0, xs * ramp)
        ok = np.ones(len(xs), dtype=bool)
        for k in range(len(xs)):
            if k:
                shift[k] = min(shift[k], shift[k - 1] + ramp * STEP)
            for share in (1.0, 0.5, 0.0):
                spot = line[a] - xs[k] * axis + shift[k] * share * out
                if clearance(spot[None])[0] >= body and clearance(np.array([spot + axial * axis, spot - axial * axis])).min() >= ends:
                    shift[k] *= share
                    break
            else:
                ok[k] = False
        way_in = line[a] - xs[:, None] * axis + shift[:, None] * out
        count = int(np.argmin(ok)) if not ok.all() else len(xs)
        tail = np.vstack([line[a:head], points[head : head + 1]]) if head < len(points) else line[a:head]
        while count and not _clear(np.vstack([way_in[:count][::-1], tail]), clearance, body, axial, ends):
            count -= 1
        if count == 0:
            continue
        block = way_in[:count][::-1]
        first = max(int(np.searchsorted(at, at[a] - xs[count - 1] - STEP / 2.0, side="right")) - 1, before)
        old = points[first + 1 : a]
        if head == a and len(old) == count and np.hypot(*(old - block).T).max() < SMALL:
            continue
        join = _join(points, at, block[0], axis, range(first, before - 1, -1), clearance, body, axial, ends, ramp_in)
        if join is None:
            continue
        stands = (shift[:count] >= shift[:count].max() - 1e-9)[::-1] if waits else np.zeros(count, dtype=bool)
        if head > a:
            shaped = attrs.evolve(shaped, points=np.vstack([points[:a], line[a:head], points[head:]]))
        shaped, stretch = _splice(shaped, join + 1, block, a, prefer, stands, stretch)
    return shaped


def leave(shaped: Shaped, stretch: np.ndarray, clearance: Clearance, *, body: float, length: float, ramp_out: float = 1.0, axial: float = 0.0, ends: float = 0.0) -> Shaped:
    """`shaped` with a straight way out after each stretch (`stretch`: per point whether it belongs to one): the route
    stays on the stretch's line (`Shaped.line`) to its end and runs on along its direction for `length` beyond, as far
    as the floor allows, so that a walker that cannot sidestep leaves on its own side of the mouth with its body in
    line, and only then turns for its old route, by `ramp_out` sideways per metre or less where a clear leg allows,
    else by the flattest clear leg. Left out where no clear leg leads back; the route then leaves as `follow_walls` laid
    it. Its points count as followed."""
    for a, b in _edges(stretch)[::-1]:
        points, line = shaped.points, shaped.line
        last = b - 1
        if last <= 0 or b >= len(points) - 1:
            continue
        at = _along(points)
        tail = b
        while tail > a and np.hypot(*(line[tail - 1] - points[tail - 1])) > SMALL:
            tail -= 1
        behind = min(max(int(np.searchsorted(at, at[last] - STEP, side="right")) - 1, 0), last - 1)
        axis = line[last] - line[behind]
        span = float(np.hypot(axis[0], axis[1]))
        if span <= 1e-9:
            continue
        axis = axis / span
        after = b + int(np.flatnonzero(stretch[b:])[0]) if stretch[b:].any() else len(points) - 1
        room = min(length, float(at[after] - at[last]) - STEP)
        if float(np.hypot(*(points[-1] - line[last]))) <= length + STEP:
            room = min(room, float((points[-1] - line[last]) @ axis) - STEP / 2.0)
        xs = np.arange(STEP, room + 1e-9, STEP)
        if not len(xs):
            continue
        way_out = line[last] + xs[:, None] * axis
        ok = (clearance(way_out) >= body) & (clearance(way_out + axial * axis) >= ends) & (clearance(way_out - axial * axis) >= ends)
        count = int(np.argmin(ok)) if not ok.all() else len(xs)
        lead = np.vstack([points[tail - 1 : tail], line[tail:b]]) if tail > 0 else line[tail:b]
        while count and not _clear(np.vstack([lead, way_out[:count]]), clearance, body, axial, ends):
            count -= 1
        if count == 0:
            continue
        block = way_out[:count]
        first = min(int(np.searchsorted(at, at[last] + xs[count - 1] + STEP / 2.0)), after)
        old = points[b:first]
        if tail == b and len(old) == count and np.hypot(*(old - block).T).max() < SMALL:
            continue
        join = _join(points, at, block[-1], axis, range(first, after + 1), clearance, body, axial, ends, ramp_out)
        if join is None:
            continue
        if tail < b:
            shaped = attrs.evolve(shaped, points=np.vstack([points[:tail], line[tail:b], points[b:]]))
        shaped, stretch = _splice(shaped, b, block, join, float(shaped.side[last]), np.zeros(count, dtype=bool), stretch)
    return shaped


def unspike(shaped: Shaped, clearance: Clearance, *, body: float, axial: float = 0.0, ends: float = 0.0) -> Shaped:
    """`shaped` without its hairpins: a point where the route turns back on itself by more than `HAIRPIN` is dropped
    where the straight leg between its neighbours keeps the body clear of the walls (`_legs`), so the route turns the
    corner instead of running into it and back. Its ends stay."""
    p = shaped.points
    keep = np.ones(len(p), dtype=bool)
    if len(p) < 3:
        return shaped
    changed = True
    while changed:
        changed = False
        idx = np.flatnonzero(keep)
        for k in range(1, len(idx) - 1):
            i, j, m = idx[k - 1], idx[k], idx[k + 1]
            a, b = p[j] - p[i], p[m] - p[j]
            na, nb = float(np.hypot(a[0], a[1])), float(np.hypot(b[0], b[1]))
            if na < 1e-9 or nb < 1e-9 or float(a @ b) / (na * nb) >= math.cos(HAIRPIN):
                continue
            if _legs(np.vstack([p[i], p[m]]), clearance, body, axial, ends).all():
                keep[j] = False
                changed = True
                break
    return shaped if keep.all() else shaped.keep(keep)


def thin(shaped: Shaped, narrow: float = 0.0) -> Shaped:
    """`shaped` without the points that lie on the straight line between their neighbours and change nothing: same side
    as both, on the same side of the `narrow` width, and waiting or not as both."""
    p = shaped.points
    if len(p) < 3:
        return shaped
    tight = shaped.width < narrow
    a, b = p[1:-1] - p[:-2], p[2:] - p[1:-1]
    straight = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) <= 1e-6 * np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-12)
    straight &= (a * b).sum(axis=1) > 0.0
    same = np.ones(len(p) - 2, dtype=bool)
    for flag in (shaped.side, tight, shaped.waits, shaped.follows):
        same &= (flag[1:-1] == flag[:-2]) & (flag[1:-1] == flag[2:])
    return shaped.keep(np.concatenate([[True], ~(straight & same), [True]]))
