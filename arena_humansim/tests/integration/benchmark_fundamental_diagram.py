"""Full standalone HumanSim fundamental-diagram, 90-deg pillar bend, and 800-walker compute benchmark.

Self-contained inside `arena_humansim` (no external world generator dependencies).
Usage example:
  python3 -m tests.integration.benchmark_fundamental_diagram --world straight_8m --mix adults --rate 7.5 --seconds 420
  python3 -m tests.integration.benchmark_fundamental_diagram --world lbend_pillar --mix mixed --rate 2.5 --seconds 420
  python3 -m tests.integration.benchmark_fundamental_diagram --world straight_8m --mix adults --rate 9.0 --max-concurrent 400 --seconds 220
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("ROS_DOMAIN_ID", str(40 + (os.getpid() % 180)))

import numpy as np
import rclpy
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.params import MODE_SUBSYSTEM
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
from rclpy.node import Node
from rclpy.parameter import Parameter
from scipy.spatial import cKDTree

MIXES: dict[str, list[tuple[str, str, float]]] = {
    "adults": [("adult", "adult", 1.0)],
    "mixed": [("adult", "adult", 0.70), ("wheelchair", "wheelchair_manual", 0.15), ("long_cane", "blind_white_cane", 0.15)],
    "no_wc": [("adult", "adult", 0.85), ("long_cane", "blind_white_cane", 0.15)],
    "no_cane": [("adult", "adult", 0.85), ("wheelchair", "wheelchair_manual", 0.15)],
}


def _circle_ring(cx: float, cy: float, r: float, n: int = 16) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pts = [(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def _poly_edges(pts: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return list(zip(pts, pts[1:] + pts[:1], strict=True))


def build_scenario(world: str, mix_name: str, total_rate: float, seed: int, max_concurrent: int) -> tuple[ScenarioConfig, float]:
    """Construct `straight_8m`, `lbend_nopillar`, or `lbend_pillar` (matching 8 m concourse + 4 m outer fillet)."""
    if world == "straight_8m":
        segs = _poly_edges([(0.0, -4.0), (80.0, -4.0), (80.0, 4.0), (0.0, 4.0)])
        docks = [
            ("dock_start", (2.5, 0.0), (2.5, 0.0), 3.0),
            ("dock_end", (77.5, 0.0), (77.5, 0.0), 3.0),
        ]
        eff_w = 8.0
    else:
        # 8 m L-bend with 4 m outer fillet around inner corner (46, 4)
        th = np.linspace(-math.pi / 2.0, 0.0, 17)
        arc = [(46.0 + 8.0 * float(math.cos(t)), 4.0 + 8.0 * float(math.sin(t))) for t in th]
        outer = [(0.0, -4.0), (46.0, -4.0), *arc[1:], (54.0, 54.0), (46.0, 54.0), (46.0, 4.0), (0.0, 4.0)]
        segs = _poly_edges(outer)
        if world == "lbend_pillar":
            for px, py in [(12.0, 0.0), (20.0, 0.0), (28.0, 0.0), (36.0, 0.0), (44.0, 0.0), (49.98, 3.72), (50.0, 11.72), (50.0, 19.72), (50.0, 27.72), (50.0, 35.72), (50.0, 43.72)]:
                segs.extend(_circle_ring(px, py, 0.30, n=12))
            eff_w = 7.4
        else:
            eff_w = 8.0
        docks = [
            ("dock_start", (2.5, 0.0), (2.5, 0.0), 3.0),
            ("dock_end", (50.0, 51.5), (50.0, 51.5), 3.0),
        ]

    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(segs)]
    sinks = [SinkScenarioConfig(pose=Pose2D(x=sx, y=sy), shape=ShapeModel(type="circle", radius=sr), absorption_radius=sr) for _, _, (sx, sy), sr in docks]
    per_dock = total_rate / len(docks)
    sources: list[SourceScenarioConfig] = []
    for d_idx, (_, (sx, sy), _, sr) in enumerate(docks):
        other = 1 - d_idx
        for _, atype, share in MIXES[mix_name]:
            sources.append(
                SourceScenarioConfig(
                    pose=Pose2D(x=sx, y=sy),
                    shape=ShapeModel(type="circle", radius=sr),
                    rate_profile=[RateKeyframeModel(t=0.0, rate=float(per_dock * share))],
                    max_concurrent=max_concurrent,
                    agent_template=AgentTemplateModel(agent_type=atype, sink_affinity=[SinkAffinityModel(sink_idx=other, weight=1.0)]),
                )
            )
    sc = ScenarioConfig(
        name=f"fd_{world}",
        simulation=SimulationParams(seed=seed, dt=0.05),
        modules=ModuleConfig(local_planner="sfm", global_planner="navmesh"),
        walls=walls,
        flow=FlowScenarioConfig(sources=sources, sinks=sinks),
    )
    return sc, eff_w


def run_benchmark(world: str, mix: str, rate: float, seed: int, seconds: float, lane_side: str, max_concurrent: int) -> dict[str, object]:
    sc, eff_w = build_scenario(world, mix, rate, seed, max_concurrent)
    params = [
        Parameter("seed", Parameter.Type.INTEGER, seed),
        Parameter("dt", Parameter.Type.DOUBLE, 0.05),
        Parameter("global_planner", Parameter.Type.STRING, "navmesh"),
        Parameter("local_planner", Parameter.Type.STRING, "sfm"),
        Parameter("mode", Parameter.Type.STRING, MODE_SUBSYSTEM),
        Parameter("publish_markers", Parameter.Type.INTEGER, 0),
        Parameter("global_planner.lane_side", Parameter.Type.STRING, lane_side),
        Parameter("global_planner.stall_time", Parameter.Type.DOUBLE, 8.0),
        Parameter("global_planner.congestion_interval", Parameter.Type.DOUBLE, 5.0),
    ]
    rclpy.init()
    orig_init = Node.__init__

    def _patched_init(self: Node, _n: str, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("parameter_overrides", params)
        orig_init(self, f"fd_bench_{os.getpid()}", *args, **kwargs)

    Node.__init__ = _patched_init  # type: ignore[method-assign]
    try:
        mgr = AgentManager()
    finally:
        Node.__init__ = orig_init  # type: ignore[method-assign]

    mgr._apply_scenario(sc)
    pool = mgr._pool
    born: dict[int, float] = {}
    gone: dict[int, float] = {}
    dir_map: dict[int, int] = {}
    frames: list[tuple[float, int, float, float, float, int]] = []
    tick_ms: list[float] = []

    n_ticks = int(round(seconds / 0.05))
    for k in range(n_ticks):
        t0 = time.perf_counter()
        mgr.tick()
        tick_ms.append(1000.0 * (time.perf_counter() - t0))
        t = (k + 1) * 0.05
        ids = pool.agent_ids[: pool.n].tolist()
        for aid in ids:
            if aid not in born:
                born[aid] = t
                idx = pool._id_to_idx[aid]
                dir_map[aid] = 0 if float(pool.pos[idx, 0]) < 20.0 else 1
        live = set(ids)
        for aid in list(born):
            if aid not in gone and aid not in live:
                gone[aid] = t
        if k % 20 == 19:
            for i, aid in enumerate(ids):
                frames.append((t, aid, float(pool.pos[i, 0]), float(pool.pos[i, 1]), float(pool.vel[i, 0]), dir_map[aid]))

    w_start = min(150.0, 0.3 * seconds)
    dt_win = max(seconds - w_start, 1.0)
    q_in = sum(1 for tb in born.values() if w_start <= tb < seconds) / dt_win
    q_out = sum(1 for tg in gone.values() if w_start <= tg < seconds) / dt_win
    F = np.array(frames, dtype=np.float64) if frames else np.zeros((0, 6))
    Fw = F[F[:, 0] >= w_start] if len(F) else F

    stuck = 0
    if len(F):
        order = np.lexsort((F[:, 0], F[:, 1]))
        G = F[order]
        for r in np.split(G, np.flatnonzero(np.diff(G[:, 1])) + 1):
            best, i = 0.0, 0
            while i < len(r):
                dd = np.hypot(r[i:, 2] - r[i, 2], r[i:, 3] - r[i, 3])
                j = i + (int(np.argmax(dd > 1.5)) if (dd > 1.5).any() else len(dd))
                best = max(best, float(r[j - 1, 0] - r[i, 0]))
                i = j if j > i + 1 else i + 1
            if best >= 120.0:
                stuck += 1

    phi_lane = 0.0
    nw_inner = 0.0
    rho_mean = 0.0
    if world == "straight_8m" and len(Fw):
        ybins = np.linspace(-4.0, 4.0, 17)
        phis, rhos = [], []
        Fb = Fw[(Fw[:, 2] >= 20.0) & (Fw[:, 2] <= 60.0)]
        for tt in np.unique(Fw[:, 0]):
            sub = Fb[Fb[:, 0] == tt]
            rhos.append(len(sub) / (40.0 * eff_w))
            if len(sub):
                b = np.clip(np.digitize(sub[:, 3], ybins) - 1, 0, 15)
                c0 = np.bincount(b[sub[:, 5] == 0], minlength=16)
                c1 = np.bincount(b[sub[:, 5] == 1], minlength=16)
                phis.append(float(np.sum(np.abs(c0 - c1)) / len(sub)))
        phi_lane = float(np.mean(phis)) if phis else 0.0
        rho_mean = float(np.mean(rhos)) if rhos else 0.0
    elif len(Fw):
        Fc = Fw[(Fw[:, 2] >= 38.0) & (Fw[:, 2] <= 54.0) & (Fw[:, 3] >= -4.0) & (Fw[:, 3] <= 12.0)]
        nw = Fc[Fc[:, 5] == 1]
        if len(nw):
            nw_inner = float(np.mean((nw[:, 2] < 50.0) & (nw[:, 3] > 0.0)))
        if len(Fc):
            pts = Fc[Fc[:, 0] == Fc[-1, 0], 2:4]
            if len(pts):
                rho_mean = float(np.mean(cKDTree(pts).query_ball_point(pts, 1.5, return_length=True)) / (math.pi * 2.25))

    tk = np.array(tick_ms, dtype=np.float64)
    out: dict[str, object] = {
        "world": world,
        "mix": mix,
        "rate": rate,
        "q_in": round(q_in, 4),
        "q_out": round(q_out, 4),
        "throughput_ratio": round(q_out / max(q_in, 1e-6), 4),
        "js_throughput": round(q_out / eff_w, 4),
        "rho_mean": round(rho_mean, 4),
        "phi_lane": round(phi_lane, 4),
        "nw_inner_quad_share": round(nw_inner, 3),
        "present_end": int(pool.n),
        "stuck_120s": stuck,
        "tick_mean_ms": round(float(tk.mean()), 2),
        "tick_p99_ms": round(float(np.percentile(tk, 99)), 2),
    }
    mgr.destroy_node()
    rclpy.shutdown()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="lbend_pillar", choices=["straight_8m", "lbend_nopillar", "lbend_pillar"])
    ap.add_argument("--mix", default="mixed", choices=list(MIXES))
    ap.add_argument("--rate", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=420.0)
    ap.add_argument("--lane-side", default="left")
    ap.add_argument("--max-concurrent", type=int, default=-1)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    res = run_benchmark(args.world, args.mix, args.rate, args.seed, args.seconds, args.lane_side, args.max_concurrent)
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt)


if __name__ == "__main__":
    main()
