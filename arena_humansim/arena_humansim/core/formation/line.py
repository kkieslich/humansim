from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import attrs
import numpy as np

from arena_humansim.utils import DISTANCE_TOLERANCE
from arena_humansim.utils.types import Pose2D, pose_distance

from . import AgentLookup, Formation
from .anchor import AgentAnchor, Anchor

if TYPE_CHECKING:
    from .clearance import Clearance

LINE_WALL_MARGIN = 0.45
_FOLD_PROBE_REACH = 8.0


def fold_line_slots(
    front_pose: Pose2D,
    spacings: Sequence[float],
    clearance: Clearance | None = None,
    wall_margin: float = LINE_WALL_MARGIN,
    base_step: float | None = None,
) -> list[Pose2D]:
    """Lay queue slots backward from ``front_pose`` along ``theta + pi``, folding 90 degrees along walls when ``clearance``
    shows a wall closer than ``wall_margin`` ahead so no queue slot or approach target projects across a solid wall.

    The slots keep ``wall_margin`` from every wall, not only from the one ahead: they are laid from the front pushed off
    the walls beside it (`_line_start`), and a leg ends where a body of that radius would touch a wall beside it or a
    corner it passes (`_room`). ``wall_margin`` exceeds the navmesh's inflation radius (0.38 m by default), so every
    slot lies on the floor the walkers are routed on; a slot nearer a wall than that could lie in a gap where no point
    keeps the radius, which no route reaches."""
    if not spacings:
        return []
    has_walls = clearance is not None and clearance._grid.segments.shape[0] > 0
    if not has_walls:
        yaw = front_pose.theta
        back = yaw + math.pi
        cb, sb = math.cos(back), math.sin(back)
        out: list[Pose2D] = []
        ox = oy = 0.0
        for step in spacings:
            ox += step * cb
            oy += step * sb
            out.append(Pose2D(x=front_pose.x + ox, y=front_pose.y + oy, theta=yaw))
        return out

    assert clearance is not None
    x, y, body = _line_start(front_pose, clearance, wall_margin)
    grow_yaw = front_pose.theta + math.pi
    face_yaw = front_pose.theta
    prev_grow: float | None = None
    leg_len = 0.0
    min_u_leg = max(float(base_step if base_step is not None else min(spacings)), 0.75)
    poses: list[Pose2D] = []
    for step in spacings:
        rem = float(step)
        for _ in range(3):
            if rem <= 1e-9:
                break
            ux, uy = math.cos(grow_yaw), math.sin(grow_yaw)
            reach = rem + wall_margin + 2.0
            free = float(_room(clearance, x, y, np.array([[ux, uy]], dtype=np.float64), reach, wall_margin, body)[0])
            avail = max(0.0, free - wall_margin)
            if avail >= rem - 1e-9:
                x += rem * ux
                y += rem * uy
                leg_len += rem
                rem = 0.0
                break
            x += avail * ux
            y += avail * uy
            leg_len += avail
            rem -= avail
            cands = (grow_yaw + 0.5 * math.pi, grow_yaw - 0.5 * math.pi)
            dirs = np.array([[math.cos(c), math.sin(c)] for c in cands], dtype=np.float64)
            frees = _room(clearance, x, y, dirs, max(_FOLD_PROBE_REACH, rem + wall_margin + 2.0), wall_margin, body)
            best_idx = 0 if float(frees[0]) >= float(frees[1]) else 1
            if prev_grow is not None:
                rev = prev_grow + math.pi
                non_rev = [i for i, c in enumerate(cands) if abs(math.remainder(c - rev, math.tau)) > 0.5 and float(frees[i]) > wall_margin + 0.25]
                if len(non_rev) == 1:
                    best_idx = non_rev[0]
                elif leg_len < min_u_leg and abs(math.remainder(cands[best_idx] - rev, math.tau)) <= 0.5:
                    other_idx = 1 - best_idx
                    if float(frees[other_idx]) <= wall_margin + 0.05:
                        rem = 0.0
                        break
                    best_idx = other_idx
            if float(frees[best_idx]) <= wall_margin + 0.05:
                rem = 0.0
                break
            prev_grow = grow_yaw
            grow_yaw = cands[best_idx]
            leg_len = 0.0
            face_yaw = math.remainder(grow_yaw + math.pi, math.tau)
        poses.append(Pose2D(x=x, y=y, theta=face_yaw))
    return poses


def _line_start(front_pose: Pose2D, clearance: Clearance, wall_margin: float) -> tuple[float, float, float]:
    """Where `fold_line_slots` lays the slots behind the front from, and the radius they keep from every wall: the front
    pushed off the walls nearer than ``wall_margin`` (an object against a wall that faces along it puts its front that
    near the wall), and ``wall_margin``; where the floor there is narrower than two margins, the front itself and the
    room it has."""
    seated = clearance.seat(front_pose.x, front_pose.y, wall_margin)
    if seated is not None:
        return seated[0], seated[1], wall_margin
    return front_pose.x, front_pose.y, max(0.0, clearance.distance(front_pose.x, front_pose.y, wall_margin) - 1e-6)


def _room(clearance: Clearance, x: float, y: float, dirs: np.ndarray, reach: float, wall_margin: float, body: float) -> np.ndarray:
    """Room from (x, y) along each unit direction as a ray reads it, cut to where a body of radius ``body`` moving that
    way touches a wall, plus ``wall_margin``: a slot ``wall_margin`` short of it keeps ``body`` from a wall beside the
    line or a corner it passes as well as ``wall_margin`` from the wall straight ahead."""
    origins = np.repeat(np.array([[x, y]], dtype=np.float64), len(dirs), axis=0)
    room = clearance.free(origins, dirs, reach)
    if body > 0.0:
        room = np.minimum(room, clearance.free(origins, dirs, reach, radius=body) + wall_margin)
    return room


@attrs.define
class _Slot:
    agent_id: int
    target: Pose2D
    prev_target: Pose2D


class LineFormation(Formation):
    """Ordered line with target-propagation shuffle.

    Invariant: slot k's target is, after a reaction delay, a delayed echo of
    slot k-1's target. Slot 0 is anchored to the formation's anchor pose.
    The line extends backward along (anchor.theta + pi).

    With ``points`` > 1 (an object several walkers use at once) the front is a row of that many use points side by side,
    ``point_step`` apart across the anchor's heading, centred on the front pose. A participant keeps its point until it
    leaves; members not served yet wait in one line behind the row's centre and the head takes the next point that
    frees. The line formation of one use point is the plain line.
    """

    def __init__(
        self,
        anchor: Anchor,
        agent_lookup: AgentLookup,
        base_step: float = 1.0,
        formation_scale: float = 1.0,
        front_offset: float = 0.0,
        points: int = 1,
        point_step: float | None = None,
    ) -> None:
        if points < 1:
            raise ValueError(f"a line needs at least one use point, got {points}")
        self.anchor = anchor
        self.agent_lookup = agent_lookup
        self.base_step = base_step
        self.formation_scale = formation_scale
        self.front_offset = front_offset
        self._slots: list[_Slot] = []
        self._points: list[int | None] = [None] * points if points > 1 else []
        self._point_step = (base_step if point_step is None else point_step) * formation_scale
        self._cached_front_key: tuple[float, float, float] | None = None
        self._cached_front_pose: Pose2D | None = None
        self._cached_slots_key: tuple[object, ...] | None = None
        self._cached_slot_poses: list[Pose2D] | None = None

    def _front_pose(self, anchor_pose: Pose2D) -> Pose2D:
        key = (anchor_pose.x, anchor_pose.y, anchor_pose.theta)
        if key == self._cached_front_key and self._cached_front_pose is not None:
            return self._cached_front_pose
        if self.front_offset == 0.0:
            result = Pose2D(x=anchor_pose.x, y=anchor_pose.y, theta=anchor_pose.theta)
        else:
            result = Pose2D(
                x=anchor_pose.x - self.front_offset * math.cos(anchor_pose.theta),
                y=anchor_pose.y - self.front_offset * math.sin(anchor_pose.theta),
                theta=anchor_pose.theta,
            )
        self._cached_front_key = key
        self._cached_front_pose = result
        return result

    def _spacing_for(self, agent_id: int) -> float:
        agent = self.agent_lookup(agent_id)
        if agent is None:
            floor = self.base_step
        else:
            floor = max(self.base_step, agent.params.personal_space_min)
        return floor * self.formation_scale

    def _backward_offset(self, step: float, yaw: float) -> tuple[float, float]:
        backward = yaw + math.pi
        return step * math.cos(backward), step * math.sin(backward)

    def on_join(self, agent_id: int, *, participant: bool = True) -> None:
        if agent_id in self._points:
            return
        if participant and self._points and None in self._points:
            self._slots = [s for s in self._slots if s.agent_id != agent_id]
            self._points[self._free_point_for(agent_id)] = agent_id
            self._cached_slots_key = None
            self._cached_slot_poses = None
            return
        if any(s.agent_id == agent_id for s in self._slots):
            return
        self._slots.append(_Slot(agent_id=agent_id, target=Pose2D(), prev_target=Pose2D()))
        self._cached_slots_key = None
        self._cached_slot_poses = None

    def on_leave(self, agent_id: int) -> None:
        self._points = [None if p == agent_id else p for p in self._points]
        self._slots = [s for s in self._slots if s.agent_id != agent_id]
        self._cached_slots_key = None
        self._cached_slot_poses = None

    def _point_poses(self) -> list[Pose2D]:
        front = self._front_pose(self.anchor.pose())
        across = front.theta + 0.5 * math.pi
        mid = 0.5 * (len(self._points) - 1)
        return [Pose2D(x=front.x + (k - mid) * self._point_step * math.cos(across), y=front.y + (k - mid) * self._point_step * math.sin(across), theta=front.theta) for k in range(len(self._points))]

    def _free_point_for(self, agent_id: int) -> int:
        """The free use point nearest the joining member, the lowest index among equally near ones."""
        free = [k for k, p in enumerate(self._points) if p is None]
        agent = self.agent_lookup(agent_id)
        if agent is None:
            return free[0]
        poses = self._point_poses()
        return min(free, key=lambda k: (pose_distance(poses[k], agent.state.pose), k))

    def _slot_poses(self) -> list[Pose2D]:
        anchor_pose = self.anchor.pose()
        front_target = self._front_pose(anchor_pose)
        spacings = [self._spacing_for(slot.agent_id) for slot in (self._slots if self._points else self._slots[1:])]
        walls_rev = getattr(self.clearance, "_walls_rev", -1) if self.clearance is not None else None
        grid_ref = getattr(self.clearance, "_grid", None) if self.clearance is not None else None
        key = (
            front_target.x,
            front_target.y,
            front_target.theta,
            bool(self._points),
            tuple(slot.agent_id for slot in self._slots),
            tuple(spacings),
            self.clearance,
            walls_rev,
            grid_ref,
        )
        if key == self._cached_slots_key and self._cached_slot_poses is not None:
            return list(self._cached_slot_poses)
        step_floor = self.base_step * self.formation_scale
        folded = fold_line_slots(front_target, spacings, self.clearance, base_step=step_floor)
        poses = folded if self._points else [front_target, *folded]
        self._cached_slots_key = key
        self._cached_slot_poses = poses
        return list(poses)

    def _anchors_front(self) -> bool:
        return not self._points and isinstance(self.anchor, AgentAnchor) and self.anchor.agent_id == self._slots[0].agent_id

    def tick(self, dt: float) -> dict[int, Pose2D]:
        del dt
        targets: dict[int, Pose2D] = {}
        if self._points:
            targets = {p: pose for p, pose in zip(self._points, self._point_poses(), strict=True) if p is not None}
        if not self._slots:
            return targets

        for slot, pose in zip(self._slots, self._slot_poses(), strict=True):
            slot.target = pose

        if self._anchors_front():
            return {s.agent_id: s.target for s in self._slots[1:]}
        return {**targets, **{s.agent_id: s.target for s in self._slots}}

    def speeds(self) -> dict[int, float]:
        if len(self._slots) < 2 or not self._anchors_front():
            return {}
        lead = self.agent_lookup(self._slots[0].agent_id)
        followers = [agent.state.desired_velocity for s in self._slots[1:] if (agent := self.agent_lookup(s.agent_id)) is not None]
        if lead is None or not followers:
            return {}
        return {lead.state.agent_id: min(lead.state.desired_velocity, *followers)}

    def slot_of(self, agent_id: int) -> Pose2D | None:
        if agent_id in self._points:
            return self._point_poses()[self._points.index(agent_id)]
        idx = next((i for i, s in enumerate(self._slots) if s.agent_id == agent_id), None)
        if idx is None or (idx == 0 and self._anchors_front()):
            return None
        return self._slot_poses()[idx]

    def arrived(self, agent_id: int) -> bool:
        if agent_id in self._points:
            target = self._point_poses()[self._points.index(agent_id)]
        else:
            slot = next((s for s in self._slots if s.agent_id == agent_id), None)
            if slot is None:
                return True
            target = slot.target
        agent = self.agent_lookup(agent_id)
        if agent is None:
            return True
        return pose_distance(agent.state.pose, target) < DISTANCE_TOLERANCE
