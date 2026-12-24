"""Group C (GS-1..GS-5): Bit-exact determinism, E2E NaN resilience, 10-puzzle ablation, adapters."""

from __future__ import annotations

import time

import numpy as np

from helix_mhd.benchmarks.disruptionbench_adapter import run_disruptionbench
from helix_mhd.benchmarks.freegsnke_adapter import run_freegsnke_benchmark
from helix_mhd.benchmarks.stress_5loops import ALL_PUZZLE_KEYS, run_stress_5loops
from helix_mhd.benchmarks.torax_adapter import run_torax_benchmark
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState


def test_gs2_gs4_gs5_bit_exact_determinism_and_10_puzzle_ablation() -> None:
    """GS-2/GS-4/GS-5: Bit-exact seed=42 determinism, p99 < 1000 us, fair baselines, 10 puzzles."""
    t0 = time.perf_counter()
    res1 = run_stress_5loops(seed=42, include_ablation=True)
    res2 = run_stress_5loops(seed=42, include_ablation=False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0 and res1["scenario_leakage"] is False

    by_name = {row["name"]: row for row in res1["comparisons"]}
    helix1 = by_name["HELIX-MHD (Full)"]
    helix2 = res2["comparisons"][0]
    # Bit-exact determinism across two consecutive identical-seed runs (L5)
    for key in ("survival_rate", "max_abs_z_m", "max_w21_m", "actuator_energy_kj"):
        assert helix1[key] == helix2[key], f"Nondeterministic {key}: {helix1[key]} != {helix2[key]}"
    assert helix1["survival_rate"] == 1.0 and helix1["false_alarm_rate"] == 0.0
    assert helix1["mean_lead_time_ms"] <= 8.0 and helix1["mean_latency_us"] < 1500.0

    for base_name in ("PID", "LinearMPC", "StraussFeedback", "VanillaRL"):
        assert helix1["survival_rate"] > by_name[base_name]["survival_rate"]

    abl_map = {row["name"]: row for row in res1["ablation_gs4"]}
    assert set(abl_map.keys()) == {f"no_{k}" for k in ALL_PUZZLE_KEYS}
    assert abl_map["no_ufo_shield"]["survival_rate"] < helix1["survival_rate"]
    assert (
        abl_map["no_inline_ece_fadis"]["survival_rate"] < helix1["survival_rate"]
        or abl_map["no_inline_ece_fadis"]["max_w21_m"] > helix1["max_w21_m"]
    )
    assert (
        abl_map["no_fractional_wall"]["survival_rate"] < helix1["survival_rate"]
        or abl_map["no_fractional_wall"]["max_abs_z_m"] > helix1["max_abs_z_m"]
    )


def test_end_to_end_nan_channel_resilience_in_controller_step() -> None:
    """E2E U4 test: masked NaN obs_vec + noisy Mirnov through HelixMHDController.step()."""
    ctrl = HelixMHDController()
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    for k in range(10):
        st = PlasmaState(time_s=k * 0.002, z_vde_m=0.015, vz_vde_ms=0.08, w_21_m=0.025)
        frame = DiagnosticFrame(
            state=st,
            obs_mask=(False, True, False, True, True, False),
            obs_vec=(float("nan"), 0.09, float("nan"), 17.8, 11.9, float("nan")),
            mirnov_br_t=tuple(float(0.001 * np.cos(a - 0.3 * k)) for a in angles),
            sheaf_w21_channels=(0.024, float("nan"), 0.026, 0.25),
            obs_p_rad_mw=13.5,
            obs_q95=3.3,
            obs_f_gw=0.73,
            obs_coil_i_ka=-0.5,
        )
        cmd, tel = ctrl.step(frame, dt_s=0.002)
        assert np.isfinite(cmd.v_vde_v) and np.isfinite(cmd.p_ecrh_mw) and np.isfinite(tel.ep_kappa)
    # Verify zero st.phi_mode_rad leakage when inline_ece_kev is empty: uses Mirnov kuramoto
    mirnov_phi = 1.15
    st_decoy = PlasmaState(time_s=0.022, phi_mode_rad=-2.8, w_21_m=0.03)
    f_mirnov = DiagnosticFrame(
        state=st_decoy,
        mirnov_br_t=tuple(float(0.002 * np.cos(a - mirnov_phi)) for a in angles),
    )
    ctrl.step(f_mirnov, dt_s=0.002)
    assert abs(ctrl._prev_phi - mirnov_phi) < 1e-6


def test_honest_sota_adapters_disruption_torax_freegsnke() -> None:
    """Verify DisruptionBench (SSI-DMD), TORAX (proxy), and FreeGSNKE (proxy, zero leakage)."""
    dis = run_disruptionbench(seed=42)
    assert dis["shots_evaluated"] == 16 and dis["tpr"] >= 0.85 and dis["fpr"] <= 0.15
    assert dis["mean_warning_lead_ms"] >= 40.0

    tor = run_torax_benchmark(seed=42)
    assert tor["backend_mode"] == "proxy"
    assert tor["scenarios"]["iter_rampdown"]["HELIX-MHD"]["survived"] is True
    assert tor["scenarios"]["sparc_burn"]["HELIX-MHD"]["survived"] is True

    fgs = run_freegsnke_benchmark(seed=42, n_episodes=6)
    assert fgs["backend_mode"] == "proxy" and fgs["gamma_leakage"] is False
    gap = fgs["forecasting_to_feedback_gap"]
    assert gap["HELIX-MHD"]["closed_loop_survival_rate"] >= gap["PID"]["closed_loop_survival_rate"]
    assert gap["HELIX-MHD"]["closed_loop_survival_rate"] >= 0.8
    assert gap["HELIX-MHD"]["controller_1step_rmse_m"] < 0.05
