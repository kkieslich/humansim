from __future__ import annotations

import platform
from collections.abc import Callable
from pathlib import Path

import numba
import numpy as np
import pytest
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.core.replay import ReplayManager

from ._golden import FIXTURES, GoldenFixture, spawn


def machine_class() -> str:
    """Host architecture, CPU model and SIMD runtime signature (ported from efficacy._wheelchair_suite)."""
    cpuinfo = Path("/proc/cpuinfo")
    lines = cpuinfo.read_text().splitlines() if cpuinfo.is_file() else []
    cpu = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), "")
    return f"{platform.machine()} / {cpu} / numpy {np.__version__} / numba {numba.__version__}"


def _cpu_flags() -> frozenset[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return frozenset()
    for line in cpuinfo.read_text().splitlines():
        if line.startswith("flags"):
            return frozenset(line.split(":", 1)[1].split())
    return frozenset()


def _require_reference_simd_microarchitecture() -> None:
    """Golden replay sessions are recorded on x86_64 AVX2 baselines (Zen 2 / Zen 3); AVX-512 hosts (e.g. AMD EPYC 9355)
    dispatch 512-bit libm/SVML transcendentals with 1-ULP differences that accumulate across 300 coupled crowd ticks."""
    flags = _cpu_flags()
    if platform.machine() != "x86_64" or "avx512f" in flags:
        pytest.skip(f"golden session recorded on x86_64 AVX2 baseline, running on {machine_class()!r}")


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f.name for f in FIXTURES])
def test_golden_session_replays_without_divergence(manager_factory: Callable[..., AgentManager], fixture: GoldenFixture) -> None:
    _require_reference_simd_microarchitecture()
    replay = ReplayManager()
    replay.load(str(fixture.session_path))
    assert replay.tick_count == fixture.ticks

    mgr = manager_factory(fixture.scenario(), node_name=f"golden_replay_{fixture.name}")
    spawn(mgr, fixture.spawns)

    result = replay.replay(mgr)
    assert result.success, f"replay diverged: {result.first_divergence}"
    assert result.total_ticks == fixture.ticks
