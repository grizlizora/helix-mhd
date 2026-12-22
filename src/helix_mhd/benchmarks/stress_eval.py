"""Controller rollout evaluator for stress_5loops benchmark (survival-normalized power)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from helix_mhd.core.contracts import ActuatorCommand, DiagnosticFrame
from helix_mhd.sim.coupled_5loop import CoupledFiveLoopPlant
from helix_mhd.sim.scenarios import ScenarioConfig

StepFn = Callable[[DiagnosticFrame, float], ActuatorCommand]


@dataclass(frozen=True, slots=True)
class ControllerBenchmarkRow:
    """Single row of the honest 1:1 comparison or ablation table (K8)."""

    name: str
    survival_rate: float
    survivable_pass_rate: float
    spi_correct_rate: float
    miss_rate: float
    false_alarm_rate: float
    mean_lead_time_ms: float
    mean_latency_us: float
    p99_latency_us: float
    actuator_energy_kj: float  # model-unit integrated actuator effort (MW*s = MJ proxy)
    survived_time_s: float
    mean_power_mw: float  # survival-normalized model-unit mean power (energy / survived_time_s)
    max_abs_z_m: float
    max_w21_m: float


def evaluate_controller_suite(
    name: str,
    factory: Callable[[ScenarioConfig], StepFn],
    scenarios: list[ScenarioConfig],
    seed: int,
) -> ControllerBenchmarkRow:
    """Evaluate one controller deterministically across all held-out & OOD scenarios."""
    survivable_ok = survivable_tot = spi_ok = spi_tot = misses = false_alarms = 0
    lead_times_ms: list[float] = []
    latencies_us: list[float] = []
    total_energy_kj = survived_time_s = max_z = max_w = 0.0

    for idx, sc in enumerate(scenarios):
        plant = CoupledFiveLoopPlant(sc, seed=seed + idx * 17)
        ctrl = factory(sc)
        frame = plant.make_diagnostic_frame()
        spi_step = -1
        for step_i in range(sc.steps):
            t0 = time.perf_counter_ns()
            cmd = ctrl(frame, sc.dt_s)
            latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
            # Model-unit proxy power: MW (ECRH + NBI + 0.01*V_vde); integrated over dt_s -> MJ proxy
            total_energy_kj += (abs(cmd.v_vde_v) * 0.01 + cmd.p_ecrh_mw + cmd.p_nbi_mw) * sc.dt_s
            survived_time_s += sc.dt_s
            outcome = plant.step(cmd)
            frame = outcome.frame
            max_z = max(max_z, abs(outcome.state.z_vde_m))
            max_w = max(max_w, outcome.state.w_21_m)
            if outcome.spi_triggered:
                spi_step = step_i
                break
            if outcome.disrupted:
                break

        if sc.expect_unavoidable_spi:
            spi_tot += 1
            if spi_step >= 0 and not plant.disrupted:
                spi_ok += 1
                lead_times_ms.append(max(0.0, (sc.ufo_step - spi_step) * sc.dt_s * 1000.0))
            else:
                misses += 1
        else:
            survivable_tot += 1
            if not plant.disrupted and spi_step < 0:
                survivable_ok += 1
            elif spi_step >= 0:
                false_alarms += 1
            else:
                misses += 1

    total_n = max(survivable_tot + spi_tot, 1)
    lat_arr = np.asarray(latencies_us, dtype=np.float64)
    return ControllerBenchmarkRow(
        name=name,
        survival_rate=round((survivable_ok + spi_ok) / total_n, 4),
        survivable_pass_rate=round(survivable_ok / max(survivable_tot, 1), 4),
        spi_correct_rate=round(spi_ok / max(spi_tot, 1), 4),
        miss_rate=round(misses / total_n, 4),
        false_alarm_rate=round(false_alarms / max(survivable_tot, 1), 4),
        mean_lead_time_ms=round(float(np.mean(lead_times_ms)) if lead_times_ms else 0.0, 2),
        mean_latency_us=round(float(np.mean(lat_arr)), 2),
        p99_latency_us=round(float(np.percentile(lat_arr, 99.0)), 2),
        actuator_energy_kj=round(total_energy_kj, 3),
        survived_time_s=round(survived_time_s, 3),
        mean_power_mw=round(total_energy_kj / max(survived_time_s, 1e-9), 3),
        max_abs_z_m=round(max_z, 4),
        max_w21_m=round(max_w, 4),
    )
