from __future__ import annotations

import math
from typing import Any

import attrs

from arena_humansim.utils.loggable import Loggable
from arena_humansim.utils.types import AnchorKind, FormationSpec, Pose2D

__all__ = ["AnchorKind", "FormationSpec", "WorldKnowledge", "WorldObject"]


@attrs.define
class WorldObject:
    """An object walkers use. ``capacity`` is how many use it at once (`use_points`; a seated object's seats instead).
    Needs-driven route choice passes the object over while its queue is at least its capacity, never for <= 0."""

    object_id: str
    type: str
    pose: Pose2D = attrs.Factory(Pose2D)
    capacity: int = 1
    satisfies: dict[str, float] = attrs.Factory(dict)
    formation: FormationSpec | None = None
    interaction_radius: float | None = None
    seats: list[Pose2D] = attrs.Factory(list)
    seat_approach: list[float] = attrs.Factory(list)
    seat_conflicts: list[frozenset[int]] = attrs.Factory(list)

    @property
    def use_points(self) -> int:
        """Walkers one interaction on the object serves at once: its capacity, 1 for a seated object (one interaction
        per seat) and for a capacity below 2."""
        return self.capacity if self.capacity > 1 and not self.seats else 1


class WorldKnowledge(Loggable):
    def __init__(self, clearance: object | None = None) -> None:
        self._objects: dict[str, WorldObject] = {}
        self._by_type: dict[str, list[WorldObject]] = {}
        self._queue_lengths: dict[str, int] = {}
        self._participants_counts: dict[str, int] = {}
        self.clearance: Any = clearance

    def add_object(self, obj: WorldObject) -> None:
        if (previous := self._objects.get(obj.object_id)) is not None:
            self._drop_type_entry(previous)
        self._objects[obj.object_id] = obj
        self._by_type.setdefault(obj.type, []).append(obj)
        self._logger.debug(f"World object added: {obj.object_id} ({obj.type})")

    def remove_object(self, object_id: str) -> WorldObject | None:
        obj = self._objects.pop(object_id, None)
        if obj is not None:
            self._drop_type_entry(obj)
            self._queue_lengths.pop(object_id, None)
            self._participants_counts.pop(object_id, None)
        return obj

    def _drop_type_entry(self, obj: WorldObject) -> None:
        type_list = self._by_type.get(obj.type)
        if type_list:
            type_list[:] = [o for o in type_list if o.object_id != obj.object_id]
            if not type_list:
                del self._by_type[obj.type]

    def get(self, object_id: str) -> WorldObject | None:
        return self._objects.get(object_id)

    def find(self, name: str) -> WorldObject | None:
        """Exact id, else the unique object whose id ends in ``/name``."""
        obj = self._objects.get(name)
        if obj is not None:
            return obj
        hits = [o for oid, o in self._objects.items() if oid.rsplit("/", 1)[-1] == name]
        return hits[0] if len(hits) == 1 else None

    def get_by_type(self, object_type: str) -> list[WorldObject]:
        return list(self._by_type.get(object_type, []))

    def resolve(self, target: str, from_pose: Pose2D | None = None, exclude_full: bool = False) -> WorldObject | None:
        """Try target as an object id; else as a type name, the nearest of that type visible-by-pose; else as a scenario
        name under a namespaced id (`find`). A type comes before a name, so a step aimed at a type still picks the
        nearest of its objects when one of them is named like the type."""
        obj = self.get(target)
        if obj is not None:
            return obj
        if from_pose is not None and target in self._by_type:
            return self.nearest_object(target, from_pose, exclude_full=exclude_full)
        return self.find(target)

    def nearest_object(
        self,
        object_type: str,
        from_pose: Pose2D,
        exclude_full: bool = True,
    ) -> WorldObject | None:
        candidates = self._by_type.get(object_type, [])
        best: WorldObject | None = None
        best_dist = float("inf")

        for obj in candidates:
            if exclude_full:
                q_len = self._queue_lengths.get(obj.object_id, 0)
                if obj.capacity > 0 and q_len >= obj.capacity:
                    continue

            dx = obj.pose.x - from_pose.x
            dy = obj.pose.y - from_pose.y
            dist = math.hypot(dx, dy)
            if dist < best_dist:
                best_dist = dist
                best = obj

        return best

    def object_pose(self, object_id: str) -> Pose2D | None:
        obj = self._objects.get(object_id)
        return obj.pose if obj else None

    def set_queue_length(self, object_id: str, length: int) -> None:
        self._queue_lengths[object_id] = length

    def queue_length(self, object_type: str) -> int:
        total = 0
        for obj in self._by_type.get(object_type, []):
            total += self._queue_lengths.get(obj.object_id, 0)
        return total

    def queue_length_for_object(self, object_id: str) -> int:
        return self._queue_lengths.get(object_id, 0)

    def set_participants_count(self, object_id: str, count: int) -> None:
        self._participants_counts[object_id] = count

    def participants_count_for_object(self, object_id: str) -> int:
        return self._participants_counts.get(object_id, 0)

    def set_counts(self, queue_lengths: dict[str, int], participants_counts: dict[str, int]) -> None:
        """Replace every object's queue length and participant count, objects left out count zero."""
        self._queue_lengths = queue_lengths
        self._participants_counts = participants_counts

    def clear(self) -> None:
        self._objects.clear()
        self._by_type.clear()
        self._queue_lengths.clear()
        self._participants_counts.clear()

    def __len__(self) -> int:
        return len(self._objects)

    def __bool__(self) -> bool:
        return bool(self._objects)
