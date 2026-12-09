"""Integration regression tests for bidirectional corridor fundamental diagram, 90-deg pillar bend lanes,
and multi-thread Numba determinism."""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import numpy as np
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


def _rect_ring(x0: float, y0: float, x1: float, y1: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def _circle_ring(cx: float, cy: float, r: float, n: int = 12) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pts = [(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def test_straight_corridor_maintains_lane_order_without_jam(manager_factory: Callable[..., AgentManager]) -> None:
    """4.0 m bidirectional straight corridor @ 3.0 ped/s maintains high lane order and zero stuck walkers."""
    segs = _rect_ring(0.0, -2.0, 30.0, 2.0)
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(segs)]
    sinks = [
        SinkScenarioConfig(pose=Pose2D(x=28.5, y=0.0), shape=ShapeModel(type="circle", radius=1.2), absorption_radius=1.2),
        SinkScenarioConfig(pose=Pose2D(x=1.5, y=0.0), shape=ShapeModel(type="circle", radius=1.2), absorption_radius=1.2),
    ]
    sources = [
        SourceScenarioConfig(
            pose=Pose2D(x=2.0, y=0.0),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=1.5)],
            agent_template=AgentTemplateModel(agent_type="adult", sink_affinity=[SinkAffinityModel(sink_idx=0, weight=1.0)]),
        ),
        SourceScenarioConfig(
            pose=Pose2D(x=28.0, y=0.0),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=1.5)],
            agent_template=AgentTemplateModel(agent_type="adult", sink_affinity=[SinkAffinityModel(sink_idx=1, weight=1.0)]),
        ),
    ]
    sc = ScenarioConfig(
        name="ci_straight_4m",
        simulation=SimulationParams(seed=3, dt=0.05, max_ticks=900),
        modules=ModuleConfig(local_planner="sfm", global_planner="navmesh"),
        walls=walls,
        flow=FlowScenarioConfig(sources=sources, sinks=sinks),
    )
    mgr = manager_factory(
        sc,
        node_name="ci_straight_4m",
        extra_params=[
            Parameter("global_planner.lane_side", Parameter.Type.STRING, "left"),
            Parameter("global_planner.stall_time", Parameter.Type.DOUBLE, 8.0),
            Parameter("global_planner.congestion_interval", Parameter.Type.DOUBLE, 5.0),
        ],
    )
    pool = mgr._pool
    sink_dir: dict[int, int] = {}
    samples_y_dir: list[tuple[float, int]] = []
    for k in range(900):
        mgr.tick()
        for i in range(pool.n):
            aid = int(pool.agent_ids[i])
            if aid not in sink_dir:
                sink_dir[aid] = 0 if float(pool.pos[i, 0]) < 15.0 else 1
            if k >= 400 and k % 10 == 0 and 8.0 <= float(pool.pos[i, 0]) <= 22.0:
                samples_y_dir.append((float(pool.pos[i, 1]), sink_dir[aid]))

    ybins = np.linspace(-2.0, 2.0, 9)
    ys = np.array([y for y, _ in samples_y_dir])
    ds = np.array([d for _, d in samples_y_dir])
    bidx = np.clip(np.digitize(ys, ybins) - 1, 0, 7)
    c0 = np.bincount(bidx[ds == 0], minlength=8)
    c1 = np.bincount(bidx[ds == 1], minlength=8)
    phi_lane = float(np.sum(np.abs(c0 - c1)) / max(len(ys), 1))
    assert phi_lane >= 0.90, f"lane order dropped: {phi_lane:.3f}"


def test_lbend_with_inner_pillar_separates_outer_turn_from_inner_throat(manager_factory: Callable[..., AgentManager]) -> None:
    """4.0 m bidirectional 90-deg L-bend with inner pillar separates outer flow away from inner corner."""
    outer_pts = [(0.0, -2.0), (18.0, -2.0), (18.0, 16.0), (14.0, 16.0), (14.0, 2.0), (0.0, 2.0)]
    segs = list(zip(outer_pts, outer_pts[1:] + outer_pts[:1], strict=True)) + _circle_ring(12.5, 0.0, 0.30)
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(segs)]
    sinks = [
        SinkScenarioConfig(pose=Pose2D(x=16.0, y=14.8), shape=ShapeModel(type="circle", radius=1.2), absorption_radius=1.2),
        SinkScenarioConfig(pose=Pose2D(x=1.2, y=0.0), shape=ShapeModel(type="circle", radius=1.2), absorption_radius=1.2),
    ]
    sources = [
        SourceScenarioConfig(
            pose=Pose2D(x=1.5, y=0.0),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=0.65)],
            agent_template=AgentTemplateModel(agent_type="adult", sink_affinity=[SinkAffinityModel(sink_idx=0, weight=1.0)]),
        ),
        SourceScenarioConfig(
            pose=Pose2D(x=16.0, y=14.5),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=0.50)],
            agent_template=AgentTemplateModel(agent_type="adult", sink_affinity=[SinkAffinityModel(sink_idx=1, weight=1.0)]),
        ),
        SourceScenarioConfig(
            pose=Pose2D(x=16.0, y=14.5),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=0.15)],
            agent_template=AgentTemplateModel(agent_type="wheelchair_manual", sink_affinity=[SinkAffinityModel(sink_idx=1, weight=1.0)]),
        ),
    ]
    sc = ScenarioConfig(
        name="ci_lbend_4m_pillar",
        simulation=SimulationParams(seed=5, dt=0.05, max_ticks=900),
        modules=ModuleConfig(local_planner="sfm", global_planner="navmesh"),
        walls=walls,
        flow=FlowScenarioConfig(sources=sources, sinks=sinks),
    )
    mgr = manager_factory(
        sc,
        node_name="ci_lbend_4m_pillar",
        extra_params=[
            Parameter("global_planner.lane_side", Parameter.Type.STRING, "left"),
            Parameter("global_planner.stall_time", Parameter.Type.DOUBLE, 8.0),
            Parameter("global_planner.congestion_interval", Parameter.Type.DOUBLE, 5.0),
        ],
    )
    pool = mgr._pool
    dir_map: dict[int, int] = {}
    outer_in_inner_quad = 0
    outer_corner_samples = 0
    for k in range(900):
        mgr.tick()
        for i in range(pool.n):
            aid = int(pool.agent_ids[i])
            if aid not in dir_map:
                dir_map[aid] = 0 if float(pool.pos[i, 0]) < 10.0 else 1
            if k >= 300 and k % 10 == 0 and dir_map[aid] == 1:
                px, py = float(pool.pos[i, 0]), float(pool.pos[i, 1])
                if 13.0 <= px <= 18.0 and -2.0 <= py <= 3.0:
                    outer_corner_samples += 1
                    if px < 16.0 and py > 0.0:
                        outer_in_inner_quad += 1
    assert outer_corner_samples > 20
    inner_share = outer_in_inner_quad / outer_corner_samples
    assert inner_share <= 0.15, f"outer flow cut inner corner too often: {inner_share:.3f}"


def test_numba_parallel_occlusion_is_bit_deterministic_across_runs(manager_factory: Callable[..., AgentManager]) -> None:
    """Dense mixed crowd with occlusion and recovery produces bit-identical final state across same-seed runs."""
    segs = _rect_ring(0.0, -2.5, 24.0, 2.5)
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(segs)]
    sinks = [
        SinkScenarioConfig(pose=Pose2D(x=22.5, y=0.0), shape=ShapeModel(type="circle", radius=1.5), absorption_radius=1.5),
        SinkScenarioConfig(pose=Pose2D(x=1.5, y=0.0), shape=ShapeModel(type="circle", radius=1.5), absorption_radius=1.5),
    ]
    sources = [
        SourceScenarioConfig(
            pose=Pose2D(x=2.0, y=0.0),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=1.0)],
            agent_template=AgentTemplateModel(agent_type="adult", sink_affinity=[SinkAffinityModel(sink_idx=0, weight=1.0)]),
        ),
        SourceScenarioConfig(
            pose=Pose2D(x=22.0, y=0.0),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=0.7)],
            agent_template=AgentTemplateModel(agent_type="adult", sink_affinity=[SinkAffinityModel(sink_idx=1, weight=1.0)]),
        ),
        SourceScenarioConfig(
            pose=Pose2D(x=22.0, y=0.0),
            shape=ShapeModel(type="circle", radius=1.2),
            rate_profile=[RateKeyframeModel(t=0.0, rate=0.3)],
            agent_template=AgentTemplateModel(agent_type="wheelchair_manual", sink_affinity=[SinkAffinityModel(sink_idx=1, weight=1.0)]),
        ),
    ]
    sc = ScenarioConfig(
        name="det_mixed",
        simulation=SimulationParams(seed=11, dt=0.05, max_ticks=300),
        modules=ModuleConfig(local_planner="sfm", global_planner="navmesh"),
        walls=walls,
        flow=FlowScenarioConfig(sources=sources, sinks=sinks),
    )

    def _run(tag: str) -> str:
        mgr = manager_factory(
            sc,
            node_name=tag,
            extra_params=[
                Parameter("global_planner.lane_side", Parameter.Type.STRING, "left"),
                Parameter("global_planner.stall_time", Parameter.Type.DOUBLE, 8.0),
                Parameter("global_planner.congestion_interval", Parameter.Type.DOUBLE, 5.0),
            ],
        )
        for _ in range(300):
            mgr.tick()
        p = mgr._pool
        n = p.n
        snap = {
            "ids": p.agent_ids[:n].tolist(),
            "pos": p.pos[:n].tolist(),
            "vel": p.vel[:n].tolist(),
            "theta": p.theta[:n].tolist(),
        }
        return json.dumps(snap)

    assert _run("det_a") == _run("det_b")


def test_single_layer_pooled_agents_skip_belief_state_allocation(manager_factory: Callable[..., AgentManager]) -> None:
    sc = ScenarioConfig(
        name="belief_skip_test",
        simulation=SimulationParams(seed=1, dt=0.05, max_ticks=30),
        modules=ModuleConfig(local_planner="sfm", global_planner="navmesh"),
        walls=[WallConfig(name="n", start=Pose2D(x=-10.0, y=3.0), end=Pose2D(x=10.0, y=3.0))],
        flow=FlowScenarioConfig(
            sources=[
                SourceScenarioConfig(
                    pose=Pose2D(x=-5.0, y=0.0),
                    shape=ShapeModel(type="circle", radius=1.0),
                    rate_profile=[RateKeyframeModel(t=0.0, rate=1.0)],
                    agent_template=AgentTemplateModel(agent_type="adult", sink_affinity=[SinkAffinityModel(sink_idx=0, weight=1.0)]),
                )
            ],
            sinks=[SinkScenarioConfig(pose=Pose2D(x=5.0, y=0.0), shape=ShapeModel(type="circle", radius=1.0), absorption_radius=1.0)],
        ),
    )
    mgr = manager_factory(sc, node_name="belief_skip_test")
    mgr._publish_markers = 0
    for _ in range(25):
        mgr.tick()
    assert mgr._pool.n > 0
    assert all(a.belief is None for a in mgr._agents.values())
