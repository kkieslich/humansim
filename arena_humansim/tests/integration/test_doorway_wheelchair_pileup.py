"""Integration regression test for two-way narrow-doorway wheelchair pileups and velocity-flip damping (#228)."""

from __future__ import annotations

import math
from collections.abc import Callable

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import (
    AgentTemplateModel,
    FlowScenarioConfig,
    ModuleConfig,
    RateKeyframeModel,
    ScenarioConfig,
    ShapeModel,
    SimulationParams,
    SinkAffinityModel,
    SinkScenarioConfig,
    SourceScenarioConfig,
    WallConfig,
)
from arena_humansim.utils.types import Pose2D
from rclpy.parameter import Parameter

DT = 0.05
SECONDS = 240.0
CLEARS_S = 100.0


def test_short_office_room_120cm_door_with_wheelchairs_never_plugs_and_damps_flips(
    manager_factory: Callable[..., AgentManager],
) -> None:
    """Two 8 x 5.5 m rooms (library office_door depth) separated by a 1.2 m thin-wall door at y = 5.5, x = 4.0,
    with two-way mixed adults + manual wheelchairs + long-cane walkers."""
    top, wall_y, door_x, w = 11.0, 5.5, 4.0, 0.6
    segs = [
        ((0.0, 0.0), (8.0, 0.0)),
        ((8.0, 0.0), (8.0, top)),
        ((8.0, top), (0.0, top)),
        ((0.0, top), (0.0, 0.0)),
        ((0.0, wall_y), (door_x - w, wall_y)),
        ((door_x + w, wall_y), (8.0, wall_y)),
    ]
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(segs)]
    sinks = [
        SinkScenarioConfig(pose=Pose2D(x=door_x, y=top - 0.9), shape=ShapeModel(type="circle", radius=0.8), absorption_radius=0.8),
        SinkScenarioConfig(pose=Pose2D(x=door_x, y=0.9), shape=ShapeModel(type="circle", radius=0.8), absorption_radius=0.8),
    ]

    def source(y: float, sink: int, rate: float, kind: str) -> SourceScenarioConfig:
        return SourceScenarioConfig(
            pose=Pose2D(x=door_x, y=y),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=rate)],
            agent_template=AgentTemplateModel(
                agent_type=kind,
                desired_velocity_min=1.0 if kind == "adult" else 0.7,
                desired_velocity_max=1.3 if kind == "adult" else 0.9,
                agent_radius=0.25 if kind == "adult" else 0.0,
                sink_affinity=[SinkAffinityModel(sink_idx=sink, weight=1.0)],
            ),
        )

    sources = []
    for kind, rate in (("adult", 0.14), ("wheelchair_manual", 0.035), ("blind_white_cane", 0.025)):
        sources += [source(2.0, 0, rate, kind), source(top - 2.0, 1, rate, kind)]

    scenario = ScenarioConfig(
        name="office_door_pileup",
        simulation=SimulationParams(seed=2, dt=DT, max_ticks=int(SECONDS / DT)),
        modules=ModuleConfig(local_planner="sfm", global_planner="navmesh"),
        walls=walls,
        flow=FlowScenarioConfig(sources=sources, sinks=sinks),
    )
    mgr = manager_factory(
        scenario,
        node_name="test_office_door_pileup",
        extra_params=[
            Parameter("global_planner.lane_side", Parameter.Type.STRING, "left"),
            Parameter("global_planner.stall_time", Parameter.Type.DOUBLE, 8.0),
            Parameter("global_planner.congestion_interval", Parameter.Type.DOUBLE, 5.0),
        ],
    )

    pool = mgr._pool
    born: dict[int, tuple[float, bool, str]] = {}
    gone: dict[int, float] = {}
    prev_vel_angle: dict[int, float] = {}
    low_speed_flips = 0
    low_speed_samples = 0

    for k in range(int(SECONDS / DT)):
        mgr.tick()
        t = (k + 1) * DT
        for idx in range(pool.n):
            aid = int(pool.agent_ids[idx])
            py = float(pool.pos[idx, 1])
            vx, vy = float(pool.vel[idx, 0]), float(pool.vel[idx, 1])
            if aid not in born:
                born[aid] = (t, py < wall_y, mgr._agents[aid].params.name)
            # Sample at 10 Hz (every 2 ticks) as in diagnostic recordings
            if k % 2 == 0:
                sp = math.hypot(vx, vy)
                if 0.05 < sp < 0.25:
                    ang = math.atan2(vy, vx)
                    low_speed_samples += 1
                    if aid in prev_vel_angle and abs(math.remainder(ang - prev_vel_angle[aid], math.tau)) > 0.25 * math.pi:
                        low_speed_flips += 1
                    prev_vel_angle[aid] = ang
                elif sp >= 0.25:
                    prev_vel_angle[aid] = math.atan2(vy, vx)
                else:
                    prev_vel_angle.pop(aid, None)
        for aid in born:
            if aid not in gone and aid not in mgr._agents:
                gone[aid] = t

    due = [aid for aid, (t, _, _) in born.items() if t < SECONDS - CLEARS_S]
    late = sorted((born[a][2], "south" if born[a][1] else "north", round(born[a][0])) for a in due if a not in gone)
    assert late == [], f"plugged at 1.2 m office door (not through within {CLEARS_S} s): {late}"
    if low_speed_samples > 0:
        assert low_speed_flips / low_speed_samples < 0.15, f"excessive low-speed flips: {low_speed_flips}/{low_speed_samples}"
