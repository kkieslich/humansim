from __future__ import annotations

import math
from collections import deque
from typing import Literal, overload

import numpy as np

ARC_STEP = math.pi / 8  # max turn per arc waypoint
TURN_TOL = 0.1  # accepted turn against the side of a corner [rad]
#: The most a polyline's legs and chords dip into a corner's disc, as a share of its radius (`polyline`: its arc
#: waypoints balance that sag against their overshoot outside the disc)
ARC_SAG = (1.0 - math.cos(ARC_STEP / 2)) / (1.0 + math.cos(ARC_STEP / 2))

Vec = tuple[float, float]
Corner = tuple[float, float, float, float]
Link = tuple[float, float, float, float, Vec]


def _tangent(a: Corner | Link, b: Corner | Link) -> Vec:
    """Unit direction of the path leg from corner a to corner b. Corner = (x, y, sigma, rho), sigma -1 left, +1 right, 0 point."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy)
    if d < 1e-12:
        return (1.0, 0.0)
    cx, cy = dx / d, dy / d
    k = b[2] * b[3] - a[2] * a[3]
    if k == 0.0:
        return (cx, cy)
    q = max(-1.0, min(1.0, k / d))
    c = math.sqrt(1.0 - q * q)
    return (cx * c - cy * q, cx * q + cy * c)


def _beyond(a: Corner | Link, p: Corner | Link, u: Vec, g: Corner) -> bool:
    """True when corner a projects past the end point g of the leg that leaves p with direction u."""
    return (a[0] - p[0]) * u[0] + (a[1] - p[1]) * u[1] > (g[0] - p[0]) * u[0] + (g[1] - p[1]) * u[1]


def _reach(a: Corner | Link, b: Corner | Link) -> float:
    """Length of the tangent leg from corner a to corner b."""
    k = b[2] * b[3] - a[2] * a[3]
    return math.sqrt(max((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 - k * k, 0.0))


def _in_way(p: Corner | Link, a: Link, v: Corner) -> bool:
    """True when the disc of corner v, kept on its own side, reaches across the leg from p to corner a short of a's disc:
    the taut path wraps v before a. The tangent from p to v turning past the one to a only says that v closes the funnel;
    with discs it does so also where v comes first: a's disc turns the leg to it towards v's side by the sum of the two
    radii (an internal tangent), so a corner of a fan of close vertices on v's side (a pillar's polygon on one side of a
    passage, the far wall's corner on the other) closes the funnel while it lies between p and a. Not where the two discs
    overlap: no leg runs between them, as none runs between a point and a disc it lies in. Two that only touch (to
    within 1e-6, as `_binding` takes a point on a rim) leave the path the one point between them, which it passes
    through: a lane's passage end moved onto the crossing point next to the opposite wall vertex, as far from it as the
    clearance (`Router._narrow`)."""
    u = a[4]
    nx, ny = -u[1], u[0]  # left of the leg
    tx, ty = p[0] + p[2] * p[3] * nx, p[1] + p[2] * p[3] * ny  # where it leaves p's disc
    if math.hypot(v[0] - a[0], v[1] - a[1]) < v[3] + a[3] - 1e-6:
        return False
    along = (v[0] - tx) * u[0] + (v[1] - ty) * u[1]
    return 0.0 <= along <= _reach(p, a) and -v[2] * ((v[0] - tx) * nx + (v[1] - ty) * ny) < v[3]


def funnel(s: np.ndarray, g: np.ndarray, sides: list[int], ids: list[int], xs: list[float], ys: list[float], forced: list[bool], rho: list[float], nearest_first: bool = False) -> list[Corner | Link]:
    """Corner sequence of the taut path through a channel given as left/right vertex events, event e kept at distance rho[e].

    A forced event must become a corner: the funnel collapses onto it and restarts from there, as does one that closes
    the funnel over the opposite chain's first corner while its disc lies across the leg to that corner (`_in_way`).
    With nearest_first an event that closes the funnel is forced when its disc is touched before the opposite one.
    """
    apex = (s[0], s[1], 0.0, 0.0)
    path: list[Corner | Link] = [apex]
    chains: dict[int, deque[Link]] = {-1: deque(), 1: deque()}
    last = {-1: -1, 1: -1}
    cur: dict[int, tuple[Corner, int] | None] = {-1: None, 1: None}
    n = len(sides)
    for e in range(n + 1):
        goal = e == n
        if goal:
            side, v = -1, (g[0], g[1], 0.0, 0.0)
        else:
            side = sides[e]
            if ids[e] == last[side]:
                continue
            last[side] = ids[e]
            v = (xs[e], ys[e], float(side), rho[e])
            cur[side] = (v, ids[e])
        own, opp = chains[side], chains[-side]
        pin = not goal and forced[e]
        # side -1 is the left chain, kept turning left. Mirror the sign for the right chain.
        sg = -side
        while own:
            a = own[-1]
            u1 = a[4]
            u2 = _tangent(a, v) if goal or a[3] != v[3] else (v[0] - a[0], v[1] - a[1])
            if (u1[0] * u2[1] - u1[1] * u2[0]) * sg > 0:
                if not goal:
                    break
                b = own[-2] if len(own) > 1 else apex
                if not _beyond(a, b, _tangent(b, v), v):
                    break
            own.pop()
        if own:
            own.append((v[0], v[1], v[2], v[3], _tangent(own[-1], v)))
        else:
            while opp and not pin:
                a = opp[0]
                u2 = _tangent(apex, v)
                u1 = a[4]
                if (u1[0] * u2[1] - u1[1] * u2[0]) * sg >= 0 or (goal and _beyond(a, apex, u2, v)):
                    break
                if not goal and _in_way(apex, a, v):
                    pin = True
                    break
                if nearest_first and not goal and _reach(apex, v) < _reach(apex, a):
                    pin = True
                    break
                opp.popleft()
                apex = a
                path.append(a)
            own.append((v[0], v[1], v[2], v[3], _tangent(apex, v)))
        if pin:
            path.extend(own)
            apex = own[-1]
            own.clear()
            opp.clear()
            last[-side] = -1
            pending = cur[-side]
            if pending is not None:
                c, cid = pending
                opp.append((c[0], c[1], c[2], c[3], _tangent(apex, c)))
                last[-side] = cid
    path.extend(chains[-1])
    return path


def _covers(n: Corner | Link, c: Corner | Link, d: float) -> bool:
    """Whether the disc of corner `n` makes point corner `c`, `d` from it, redundant: `c` lies inside the disc, or on its
    rim with the disc on its own side. On the rim with the disc on the other side, `c` closes the gap between the two
    to nothing: the path passes through `c` (a lane's passage end moved onto the crossing point next to a wall vertex,
    as far from it as the body's clearance), and without it the path would meet the disc elsewhere and run inside it."""
    return d < n[3] - 1e-6 or (d <= n[3] + 1e-6 and n[2] == c[2])


def _binding(corners: list[Corner | Link]) -> list[Corner | Link]:
    """`corners` without the point corners (rho 0: passage ends a lane moved) that do not bind: one the path would turn
    back through (more than a right angle), or one a neighbouring corner's disc covers (`_covers`: the path wraps that
    disc anyway; a point on it only adds a leg of no length). A lane's ends on consecutive passages of a fan
    can lie out of order along the way; the taut path through the lane passes them without stepping back."""
    pts = list(corners)
    i = 1
    while i < len(pts) - 1:
        a, c, b = pts[i - 1], pts[i], pts[i + 1]
        ux, uy, vx, vy = c[0] - a[0], c[1] - a[1], b[0] - c[0], b[1] - c[1]
        inside = _covers(a, c, math.hypot(ux, uy)) or _covers(b, c, math.hypot(vx, vy))
        if c[3] == 0.0 and (inside or ux * vx + uy * vy < 0.0):
            del pts[i]
            i = max(i - 1, 1)
            continue
        i += 1
    return pts


@overload
def polyline(corners: list[Corner | Link], strict: Literal[False] = False) -> np.ndarray: ...
@overload
def polyline(corners: list[Corner | Link], strict: bool) -> np.ndarray | None: ...
def polyline(corners: list[Corner | Link], strict: bool = False) -> np.ndarray | None:
    """Tangent legs plus arc waypoints. Waypoint radius balances overshoot and chord sag, both below 1 % of the corner radius.

    A corner that turns against its side gets no arc. With strict the result is None when such a turn exceeds TURN_TOL
    or when two discs overlap so that a leg has no tangent.
    """
    corners = _binding(corners)
    out = [(corners[0][0], corners[0][1])]
    if strict and any(math.hypot(b[0] - a[0], b[1] - a[1]) < abs(b[2] * b[3] - a[2] * a[3]) * (1 - 1e-9) for a, b in zip(corners[:-1], corners[1:], strict=True)):
        return None
    dirs = [_tangent(corners[i], corners[i + 1]) for i in range(len(corners) - 1)]
    for i in range(1, len(corners) - 1):
        x, y, sg = corners[i][0], corners[i][1], corners[i][2]
        if corners[i][3] == 0.0:  # a point corner (a passage end moved by a lane) has no disc to wrap
            out.append((x, y))
            continue
        t_in = math.atan2(dirs[i - 1][1], dirs[i - 1][0])
        dl = (math.atan2(dirs[i][1], dirs[i][0]) - t_in + math.pi) % (2 * math.pi) - math.pi
        if dl * sg > 0:
            if strict and dl * sg > TURN_TOL:
                return None
            dl = 0.0
        k = max(1, math.ceil(abs(dl) / ARC_STEP))
        rho = sg * corners[i][3] * 2 / (1 + math.cos(dl / (2 * k)))
        for j in range(k):
            th = t_in + (j + 0.5) * dl / k
            out.append((x - rho * math.sin(th), y + rho * math.cos(th)))
    out.append((corners[-1][0], corners[-1][1]))
    return np.array(out)
