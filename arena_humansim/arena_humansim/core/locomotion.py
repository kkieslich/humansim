from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from arena_humansim.core import interaction_classes
from arena_humansim.core.agents.types import MAX_HARMONICS
from arena_humansim.core.pool import AgentPool, PoolAware

if TYPE_CHECKING:
    from collections.abc import Mapping

    from arena_humansim.core.agents import BaseAgent
    from arena_humansim.global_planner import PassageCommand

#: A row told to roll back behind its hold point (`PassageCommand.back`) does so at this speed [m/s]
REVERSE_SPEED = 0.3
#: A long body this close to its goal turns to its velocity as any other (`body_heading_target`) [m]
GOAL_NEAR_M = 0.3
MIN_SPEED_FACTOR = 0.05
_TWO_PI = 2.0 * math.pi
_HARMONIC_K = np.arange(1, MAX_HARMONICS + 1, dtype=np.float64)


def body_heading_target(pool: AgentPool, rows: np.ndarray, vel_theta: np.ndarray, *, steers: bool = False) -> np.ndarray:
    """Heading a body turns to when its heading follows its velocity: the velocity's direction, except for a long body
    (capsule, `axial_offset` > 0) whose velocity points backwards of the bearing to its goal. Such a body is being pushed
    back (crowd ahead, contacts), it does not turn round to face the push: it keeps facing the bearing to its goal. A
    turned 1.1 m body blocks a stream across 0.65 m + 0.45 m * |sin(angle)| and pokes its ends into its neighbours; in
    a dense two-way crowd such turned bodies lock (log jam). Round bodies are unaffected (their heading only steers).

    A body that only moves along its heading (`steers`, `along_heading` kinematics) has no other way round what pushes
    it back than to turn: facing its goal it would stand before a parked robot for good. It turns to the side the push
    leaves it, at most square to the bearing to its goal (a push straight back counts as from the right, it turns left),
    never round to face the push."""
    target = np.asarray(vel_theta, dtype=np.float64).copy()
    capsule = (pool.axial_offset[rows] > 0.0) & pool.has_goal[rows]
    if not capsule.any():
        return target
    goal = pool.goal_pos[rows] - pool.pos[rows]
    bearing = np.arctan2(goal[:, 1], goal[:, 0])
    pushed = capsule & (np.cos(target - bearing) < 0.0) & (np.hypot(goal[:, 0], goal[:, 1]) > GOAL_NEAR_M)
    if steers:
        off = np.arctan2(np.sin(target - bearing), np.cos(target - bearing))
        target[pushed] = (bearing + np.clip(off, -0.5 * math.pi, 0.5 * math.pi))[pushed]
    else:
        target[pushed] = bearing[pushed]
    return target


class LocomotionExtension(PoolAware):
    """Gait phase, speed and sway profiles and kinematics modes for the pool's active rows. A row that stalls is the
    global planner's: it judges a stall by the row's own progress along its route and plans the row round the passage it
    is stuck in (`GlobalPlanner._stalled`). An `along_heading` row turns onto that route as it drives, pivoting on the
    spot at `pivot_angular_velocity` where the route turns back (manual and power wheelchairs turn on the spot), so it
    needs no manoeuvre of its own."""

    _pool: AgentPool
    _commanded: bool = False

    def attach(self, pool: AgentPool) -> None:
        self._pool = pool
        self._alloc(pool.capacity)
        pool.register_extension(self)

    def _alloc(self, capacity: int) -> None:
        f64 = np.float64
        self.active = np.zeros(capacity, dtype=np.bool_)
        self.phase = np.zeros(capacity, dtype=f64)
        self.cadence = np.zeros(capacity, dtype=f64)
        self.kinematics = np.zeros(capacity, dtype=np.uint8)
        self.cadence_base = np.zeros(capacity, dtype=f64)
        self.cadence_per_speed = np.zeros(capacity, dtype=f64)
        self.cadence_min = np.zeros(capacity, dtype=f64)
        self.cadence_max = np.zeros(capacity, dtype=f64)
        self.warp_split = np.full(capacity, 0.5, dtype=f64)
        self.speed_amp = np.zeros((capacity, MAX_HARMONICS), dtype=f64)
        self.speed_phase = np.zeros((capacity, MAX_HARMONICS), dtype=f64)
        self.speed_scale = np.zeros(capacity, dtype=f64)
        self.speed_bias = np.zeros(capacity, dtype=f64)
        self.lateral_bias = np.zeros(capacity, dtype=f64)
        self.lateral_amp = np.zeros((capacity, MAX_HARMONICS), dtype=f64)
        self.lateral_phase = np.zeros((capacity, MAX_HARMONICS), dtype=f64)
        self.overlay_stored = np.zeros(capacity, dtype=np.bool_)
        self.overlay_factor = np.ones(capacity, dtype=f64)
        self.overlay_sway = np.zeros((capacity, 2), dtype=f64)
        self.overlay_vel = np.zeros((capacity, 2), dtype=f64)
        self.pre_theta = np.zeros(capacity, dtype=f64)
        self.hold = np.zeros(capacity, dtype=np.bool_)
        self.hold_at = np.zeros((capacity, 4), dtype=f64)
        self.back = np.zeros(capacity, dtype=np.bool_)

    def _arrays(self) -> tuple[np.ndarray, ...]:
        return (
            self.active,
            self.phase,
            self.cadence,
            self.kinematics,
            self.cadence_base,
            self.cadence_per_speed,
            self.cadence_min,
            self.cadence_max,
            self.warp_split,
            self.speed_amp,
            self.speed_phase,
            self.speed_scale,
            self.speed_bias,
            self.lateral_bias,
            self.lateral_amp,
            self.lateral_phase,
            self.overlay_stored,
            self.overlay_factor,
            self.overlay_sway,
            self.overlay_vel,
            self.pre_theta,
            self.hold,
            self.hold_at,
            self.back,
        )

    def on_pool_grow(self, new_capacity: int, old_capacity: int) -> None:
        old = self._arrays()
        self._alloc(new_capacity)
        for src, dst in zip(old, self._arrays(), strict=True):
            dst[:old_capacity] = src[:old_capacity]

    def on_pool_swap(self, idx: int, last: int) -> None:
        for arr in self._arrays():
            arr[idx] = arr[last]

    def on_pool_add(self, idx: int, agent: BaseAgent) -> None:
        loc = agent.params.locomotion
        self.active[idx] = loc.active
        self.phase[idx] = (agent.state.agent_id % 360) * math.pi / 180.0
        self.cadence[idx] = 0.0
        self.kinematics[idx] = loc.kinematics
        self.cadence_base[idx] = loc.cadence_base
        self.cadence_per_speed[idx] = loc.cadence_per_speed
        self.cadence_min[idx] = loc.cadence_min
        self.cadence_max[idx] = loc.cadence_max
        self.warp_split[idx] = min(max(loc.phase_warp_split, 1e-3), 1.0 - 1e-3)
        self.speed_amp[idx] = 0.0
        self.speed_phase[idx] = 0.0
        for k, (amp, phase) in enumerate(loc.speed_profile):
            self.speed_amp[idx, k] = amp
            self.speed_phase[idx, k] = phase
        self.speed_scale[idx] = loc.speed_amplitude_scale
        self.lateral_amp[idx] = 0.0
        self.lateral_phase[idx] = 0.0
        for k, (amp, phase) in enumerate(loc.lateral_profile):
            self.lateral_amp[idx, k] = amp
            self.lateral_phase[idx, k] = phase
        self.speed_bias[idx] = self._time_mean(idx, self.speed_amp, self.speed_phase)
        self.lateral_bias[idx] = self._time_mean(idx, self.lateral_amp, self.lateral_phase)
        self.overlay_stored[idx] = False
        self.overlay_factor[idx] = 1.0
        self.overlay_sway[idx] = 0.0
        self.overlay_vel[idx] = 0.0
        self.hold[idx] = False
        self.hold_at[idx] = 0.0
        self.back[idx] = False
        pool = self._pool
        self.pre_theta[idx] = pool.theta[idx]
        pool.axial_offset[idx] = max(0.0, loc.footprint_length / 2.0 - agent.params.agent_radius)
        pool.interaction_class[idx] = interaction_classes.index(agent.params.interaction_class)

    def _rows(self) -> np.ndarray:
        return np.flatnonzero(self.active[: self._pool.n])

    def warped_phase(self, rows: np.ndarray) -> np.ndarray:
        """Phase in [0, 2 pi) with the first half-cycle stretched to warp_split of the period."""
        u = np.mod(self.phase[rows], _TWO_PI) / _TWO_PI
        split = self.warp_split[rows]
        first = u < split
        return np.where(first, math.pi * u / split, math.pi + math.pi * (u - split) / (1.0 - split))

    def _profile(self, rows: np.ndarray, amp: np.ndarray, phase: np.ndarray, bias: np.ndarray) -> np.ndarray:
        w = self.warped_phase(rows)
        return np.sum(amp[rows] * np.sin(_HARMONIC_K[None, :] * w[:, None] + phase[rows]), axis=1) - bias[rows]

    def _time_mean(self, idx: int, amp: np.ndarray, phase: np.ndarray) -> float:
        """Mean over one cycle of the warped profile, zero for an unwarped one."""
        lobe = (np.cos(phase[idx]) - np.cos(_HARMONIC_K * math.pi + phase[idx])) / (_HARMONIC_K * math.pi)
        return float((2.0 * self.warp_split[idx] - 1.0) * np.sum(amp[idx] * lobe))

    def heading_owned_mask(self, n: int) -> np.ndarray:
        """Rows over [:n] whose heading must not follow the velocity in the integrator: along_heading rows."""
        return self.active[:n] & (self.kinematics[:n] == 1)

    def restore(self, pool: AgentPool) -> None:
        """Take the previous tick's overlay back out of pool.vel and note each active row's heading before the planners run."""
        active = self._rows()
        self.pre_theta[active] = pool.theta[active]
        rows = np.flatnonzero(self.overlay_stored[: pool.n])
        if rows.size == 0:
            return
        vel = pool.vel[rows]
        untouched = np.all(vel == self.overlay_vel[rows], axis=1)
        sway = np.where(untouched[:, None], self.overlay_sway[rows], 0.0)
        pool.vel[rows] = (vel - sway) / self.overlay_factor[rows][:, None]
        self.overlay_stored[rows] = False
        self.overlay_factor[rows] = 1.0
        self.overlay_sway[rows] = 0.0

    def set_passage(self, pool: AgentPool, commands: Mapping[int, PassageCommand]) -> None:
        """Take the planner's lane and hold commands until the next call: a row with a locomotion profile in a lane steers
        its heading at its goal (`pool.steer_to_goal`); any held row slows down to stop at its hold point, a row told to roll
        back does so until it is behind the point."""
        n = pool.n
        if not commands and not self._commanded:
            return
        self._commanded = bool(commands)
        self.hold[:n] = False
        self.back[:n] = False
        pool.steer_to_goal[:n] = False
        for aid, command in commands.items():
            idx = pool._id_to_idx.get(aid)
            if idx is None or (not self.active[idx] and command.hold is None):
                continue
            pool.steer_to_goal[idx] = command.lane and bool(self.active[idx])
            if command.hold is not None:
                self.hold[idx] = True
                self.hold_at[idx] = command.hold
                self.back[idx] = command.back

    def _hold(self, pool: AgentPool, rows: np.ndarray, dt: float) -> None:
        """Slow each held row so that it stops at its hold point (at its `max_acceleration`, never past it), or roll it
        back behind it."""
        held = rows[self.hold[rows]]
        if held.size == 0:
            return
        at = self.hold_at[held]
        left = (at[:, 0] - pool.pos[held, 0]) * at[:, 2] + (at[:, 1] - pool.pos[held, 1]) * at[:, 3]
        vel = pool.vel[held]
        along = vel[:, 0] * at[:, 2] + vel[:, 1] * at[:, 3]
        cap = np.minimum(np.sqrt(2.0 * pool.max_acceleration[held] * np.maximum(left, 0.0)), np.maximum(left, 0.0) / dt)
        pool.vel[held] = vel * np.where(along > cap, cap / np.maximum(along, 1e-9), 1.0)[:, None]
        rolling = self.back[held] & (left < 0.0)
        if rolling.any():
            rows = held[rolling]
            speed = np.minimum(REVERSE_SPEED, -left[rolling] / dt)
            # a row that moves along its heading reverses to its hold point; any other walks back against the route
            along = self.active[rows] & (self.kinematics[rows] == 1)
            way = at[rolling, 2:4].copy()
            if along.any():
                a_rows = rows[along]
                theta, factor = self._reverse_heading(pool, a_rows, at[rolling][along, :2], speed[along], dt)
                pool.theta[a_rows] = theta
                speed[along] *= factor
                way[along] = np.column_stack([np.cos(theta), np.sin(theta)])
            pool.vel[rows] = -speed[:, None] * way

    @staticmethod
    def _reverse_heading(pool: AgentPool, rows: np.ndarray, point: np.ndarray, speed: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """The heading of each `along_heading` row that reverses to `point`, and the share of its reverse `speed` it backs
        at. It steers its back at the point, as a driver who looks over the shoulder: it turns at most as any turn of
        this body allows (`pivot_angular_velocity` on the spot, `speed / min_turning_radius` rolling) and backs only as
        much as its back faces the point (the cosine; none while the point is beside or ahead of it, where it turns on
        the spot). So it backs along the line from where it stands to the point, the way it came in, rather than along
        whatever heading it had: a heading the local planner turned towards the route ahead would carry its back off
        the route and into the furniture beside the narrow stretch."""
        away = pool.pos[rows] - point
        target = np.arctan2(away[:, 1], away[:, 0])
        theta = pool.theta[rows]
        delta = np.arctan2(np.sin(target - theta), np.cos(target - theta))
        max_d = np.maximum(pool.pivot_angular_velocity[rows], speed / np.maximum(pool.min_turning_radius[rows], 1e-9)) * dt
        theta = theta + np.clip(delta, -max_d, max_d)
        return theta, np.maximum(np.cos(target - theta), 0.0)

    def constrain(self, pool: AgentPool, dt: float, provides_heading: np.ndarray) -> None:
        rows = self._rows()
        if rows.size == 0:
            if self._commanded:
                self._hold(pool, np.flatnonzero(self.hold[: pool.n]), dt)
            return
        theta = pool.theta[rows]
        vel = pool.vel[rows]
        along = self.kinematics[rows] == 1
        turning = along & ~provides_heading[rows] & ~pool.robot_halted[rows]  # held still for a robot, it keeps facing its way, not the drift walls and people push it at
        if turning.any():
            t_rows = rows[turning]
            v = pool.vel[t_rows]
            speed = np.hypot(v[:, 0], v[:, 1])
            moving = speed > 1e-9
            target = body_heading_target(pool, t_rows, np.arctan2(v[:, 1], v[:, 0]), steers=True)
            cur = pool.theta[t_rows]
            delta = np.arctan2(np.sin(target - cur), np.cos(target - cur))
            max_d = np.maximum(pool.pivot_angular_velocity[t_rows], speed / np.maximum(pool.min_turning_radius[t_rows], 1e-9)) * dt
            pool.theta[t_rows] = cur + np.where(moving, np.clip(delta, -max_d, max_d), 0.0)
            theta = pool.theta[rows]
        f = np.column_stack([np.cos(theta), np.sin(theta)])
        if along.any():
            a_rows = rows[along]
            forward = np.maximum(np.sum(vel[along] * f[along], axis=1), 0.0)
            pool.vel[a_rows] = forward[:, None] * f[along]
        if self._commanded:
            self._hold(pool, np.flatnonzero(self.hold[: pool.n]), dt)

    def overlay(self, pool: AgentPool, dt: float, standing: np.ndarray | None = None) -> None:
        """Advance the gait phase and lay the speed and sway profiles over pool.vel for this tick's integration only, `standing` rows gaiting as at rest and moved unprofiled."""
        rows = self._rows()
        if rows.size == 0:
            return
        vel = pool.vel[rows]
        speed = np.hypot(vel[:, 0], vel[:, 1])
        still = np.zeros(rows.size, dtype=np.bool_) if standing is None else standing[rows]
        cadence = np.clip(self.cadence_base[rows] + self.cadence_per_speed[rows] * np.where(still, 0.0, speed), self.cadence_min[rows], self.cadence_max[rows])
        self.cadence[rows] = cadence
        self.phase[rows] += _TWO_PI * cadence * dt
        normal = ~still
        factor = np.where(normal, np.maximum(1.0 + self.speed_scale[rows] * self._profile(rows, self.speed_amp, self.speed_phase, self.speed_bias), MIN_SPEED_FACTOR), 1.0)
        lateral = np.where(normal & (self.kinematics[rows] == 0), speed * self._profile(rows, self.lateral_amp, self.lateral_phase, self.lateral_bias), 0.0)
        theta = pool.theta[rows]
        sway = lateral[:, None] * np.column_stack([-np.sin(theta), np.cos(theta)])
        changed = (factor != 1.0) | np.any(sway != 0.0, axis=1)
        if not changed.any():
            return
        rows = rows[changed]
        out = vel[changed] * factor[changed][:, None] + sway[changed]
        pool.vel[rows] = out
        self.overlay_stored[rows] = True
        self.overlay_factor[rows] = factor[changed]
        self.overlay_sway[rows] = sway[changed]
        self.overlay_vel[rows] = out

    def frame_arrays(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        act = self.active[rows]
        return np.where(act, self.phase[rows], 0.0), np.where(act, self.cadence[rows], 0.0)
