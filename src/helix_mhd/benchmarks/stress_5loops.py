"""Hermetic 5-loop stress benchmark: zero-leakage 1:1 table + 10-puzzle GS-4 ablation."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from helix_mhd.benchmarks.stress_eval import (
    ControllerBenchmarkRow,
    StepFn,
    evaluate_controller_suite,
)
from helix_mhd.control.baselines import (
    LinearMPCController,
    PIDController,
    StraussFeedbackController,
    VanillaRLController,
)
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.registry import PuzzleConfig
from helix_mhd.sim.scenarios import ScenarioConfig, held_out_scenarios

ALL_PUZZLE_KEYS: tuple[str, ...] = (
    "ep_invariants",
    "local_helicity",
    "sensor_fusion",
    "fractional_wall",
    "hj_cbvf_aci",
    "nullspace_merge",
    "inline_ece_fadis",
    "burning_tae",
    "ufo_shield",
    "causal_adapter",
)


def _git_sha_or_unknown() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip() or "uncommitted"
    except Exception:
        return "uncommitted"


def _helix_factory(puzzles: PuzzleConfig) -> Callable[[ScenarioConfig], StepFn]:
    # ZERO scenario leakage + bit-exact offline determinism (L4, L5, GS-3)
    def _make(_sc: ScenarioConfig) -> StepFn:
        ctrl = HelixMHDController(puzzles=puzzles, deterministic_fuel=True)
        return lambda frame, dt: ctrl.step(frame, dt)[0]

    return _make


def run_stress_5loops(seed: int = 42, include_ablation: bool = True) -> dict[str, Any]:
    """Run zero-leakage 1:1 comparison vs fair baselines + full 10-puzzle GS-4 ablation."""
    t_start = time.perf_counter()
    scenarios = held_out_scenarios()
    full_cfg = PuzzleConfig()
    comparisons: list[ControllerBenchmarkRow] = [
        evaluate_controller_suite("HELIX-MHD (Full)", _helix_factory(full_cfg), scenarios, seed),
        evaluate_controller_suite("PID", lambda _sc: PIDController().step, scenarios, seed),
        evaluate_controller_suite("LinearMPC", lambda _sc: LinearMPCController().step, scenarios, seed),
        evaluate_controller_suite("StraussFeedback", lambda _sc: StraussFeedbackController().step, scenarios, seed),
        evaluate_controller_suite("VanillaRL", lambda _sc: VanillaRLController().step, scenarios, seed),
    ]
    ablations: list[ControllerBenchmarkRow] = []
    if include_ablation:
        for key in ALL_PUZZLE_KEYS:
            ablations.append(
                evaluate_controller_suite(f"no_{key}", _helix_factory(full_cfg.without(key)), scenarios, seed)
            )
    return {
        "benchmark": "stress_5loops",
        "seed": seed,
        "git_sha": _git_sha_or_unknown(),
        "wall_time_s": round(time.perf_counter() - t_start, 3),
        "n_held_out_scenarios": len(scenarios),
        "scenario_leakage": False,
        "simulation_disclaimer": "Hermetic 5-loop reduced MHD simulator; real Q>1 reactor requires hardware validation (GS-3).",
        "comparisons": [asdict(r) for r in comparisons],
        "ablation_gs4": [asdict(r) for r in ablations],
    }
