"""Group B (Part 2): Quantitative Kuramoto sign, ASPC, fractional PID, UFO dims, Ratchet."""

from __future__ import annotations

import numpy as np

from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, PlasmaState
from helix_mhd.layer2.causal_adapter import (
    CausalBivectorSurgery,
    CoWFastLinear,
    SprtChannelMonitor,
    adaptive_knee_horizon,
    immune_regime_gate_c1,
)
from helix_mhd.layer2.fractional_wall import (
    AspcDelayPredictor,
    FractionalPID,
    OustaloupFractionalFilter,
)
from helix_mhd.layer2.island_locator import (
    InlineEceIslandLocator,
    fadis_pwm_duty,
    kuramoto_phase_lock,
    monopulse_discriminator,
)
from helix_mhd.layer34.rt_envelope import CoWSnapshot, RealTimeSafetyEnvelope
from helix_mhd.layer34.safety_shield import (
    ConformalCBFShield,
    nullspace_project_slow,
    quorum_replica_tail_risk,
    regret2_reallocate_sectors,
)
from helix_mhd.layer34.ufo_shield import compute_r_total_crit_mm, evaluate_ufo_reflex


def test_causal_do_surgery_nullspace_zero_anchor_drift_and_sprt() -> None:
    """Verify do_surgery, C^1 gate, EXACT zero drift on anchor regimes, and SPRT."""
    causal = CausalBivectorSurgery()
    base = np.array([15.0, 12.0, 18.0, 0.02, 5.0])
    intervened = causal.do_surgery(base, intervention_idx=0, target_val=20.0)
    assert intervened[0] == 20.0 and intervened[1] > base[1] and intervened[2] > base[2]
    assert immune_regime_gate_c1(0.1) == 0.0 and immune_regime_gate_c1(1.5) == 1.0

    anchor = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    adapter = CoWFastLinear(weights=np.eye(2, 4), anchor_basis=anchor)
    before = adapter.predict(anchor[0])
    for _ in range(10):
        adapter.adapt_nullspace(np.array([0.5, 0.3, 1.0, -0.8]), np.array([0.4, -0.2]), lr=0.1)
    assert np.allclose(before, adapter.predict(anchor[0]), atol=1e-13)

    sprt = SprtChannelMonitor()
    for _ in range(5):
        sprt.update(0.45)
    assert sprt.faulted and adaptive_knee_horizon(0.9) < adaptive_knee_horizon(0.05)


def test_fractional_pid_direct_error_and_exact_kolafa_aspc() -> None:
    """Verify Oustaloup D_t^(1/2) on direct error and exact Kolafa ASPC linear moment=1."""
    flt = OustaloupFractionalFilter(alpha=0.5, order=4)
    vals = [flt.step(1.0, 0.002) for _ in range(15)]
    assert vals[0] > vals[-1] > 0.0
    fpid = FractionalPID(kp=0.0, ki=0.0, kd=1.0)
    # Direct D_t^(1/2) on step error=1.0 must stay positive and O(1..50), not O(dt*D^(3/2))
    d_out = fpid.step(1.0, 0.002)
    assert 1.0 < d_out < 100.0
    # Verify Kolafa ASPC exact weights (2.8, -2.8, 1.2, -0.2) extrapolate linear ramp x=0,1,2,3 -> 4
    aspc = AspcDelayPredictor(n_delay_steps=1, gamma_unstable=0.0)
    for k in range(4):
        x_hat, _ = aspc.predict_unstable_state(float(k), 1.0, 1.0, b_gain=0.0)
    assert np.isclose(x_hat, 4.0, atol=1e-12)


def test_kuramoto_sign_sub_cm_monopulse_and_edge_modes() -> None:
    """Verify exact +phi recovery from cos(theta - phi), <0.2 cm monopulse, and edge modes."""
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    phi_true = 0.85
    phi_est, coh = kuramoto_phase_lock(np.cos(angles - phi_true), angles)
    assert abs(phi_est - phi_true) < 1e-12 and coh > 0.49

    r_ch = np.linspace(0.52, 0.72, 32)
    r_true = 0.6345
    iq = np.tanh((r_ch - r_true) / 0.015)
    r_est = monopulse_discriminator(r_ch, iq)
    assert abs(r_est - r_true) < 0.002
    duty = fadis_pwm_duty(r_est, 0.52, 0.72)
    assert abs(((1.0 - duty) * 0.52 + duty * 0.72) - r_est) < 1e-12

    loc = InlineEceIslandLocator(r_channels_m=r_ch)
    mirnov = np.cos(angles - phi_true)
    assert loc.locate(iq, mirnov, 0.002, 0.004, 15.0, 0.8, -0.1).mode == "subcritical_rmp_probe"
    assert loc.locate(iq, mirnov, 0.002, 0.03, 0.4, 0.8, -0.1).mode == "ivc_2omega_jog_locked"
    assert loc.locate(iq, mirnov, 0.002, 0.03, 12.0, 1.5, -0.1).mode == "ebw_reflectometry_cutoff"


def test_cbf_nullspace_ufo_dimensions_and_dual_clock_ratchet() -> None:
    """Verify CBF-QP, null-space merge, exact r_crit dimensions, observable UFO, and Ratchet."""
    limits = ActuatorLimits()
    shield = ConformalCBFShield()
    st_risk = PlasmaState(z_vde_m=0.09, vz_vde_ms=0.8, w_21_m=0.05)
    safe, v_hj, q_aci = shield.project_command(ActuatorCommand(v_vde_v=0.0, p_ecrh_mw=2.0), st_risk, 0.11, 1.0, 0.65, 0.25, limits)
    assert safe.v_vde_v < -100.0 and safe.p_ecrh_mw >= 10.0 and q_aci > 0.0 and np.isfinite(v_hj)

    m1 = np.array([[1.0, 0.5, 0.0]])
    merged = nullspace_project_slow(np.array([200.0, 0.0, 0.0]), np.array([50.0, -30.0, 12.0]), m1)
    assert np.allclose(m1 @ (merged - np.array([200.0, 0.0, 0.0])), 0.0, atol=1e-12)
    realloc = regret2_reallocate_sectors(np.array([150.0, 20.0, 20.0, 20.0]), np.array([100.0] * 4))
    assert np.all(np.abs(realloc) <= 100.0 + 1e-12) and realloc[1] > 20.0
    assert quorum_replica_tail_risk(np.array([0.1, 0.2, 0.3, 0.9, 1.0]), 0.2) == 1.0

    # Dimensionally exact r_total,crit in [0.25, 0.65] mm; zero-oracle SOL inference
    r_crit = compute_r_total_crit_mm(18.0, 120.0, 0.85, 12.0)
    assert 0.25 < r_crit < 0.65
    small = evaluate_ufo_reflex(ActuatorCommand(), PlasmaState(), limits, True, 0.75, 1.1, 20.0, 2950.0)
    assert not small.command.kill_switch_spi and small.neoclassical_pinch_reversed
    hyper = evaluate_ufo_reflex(ActuatorCommand(), PlasmaState(), limits, True, 28.0, 2.8, 300.0, 3150.0)
    assert hyper.command.kill_switch_spi and hyper.stage == "level3_kill_switch_spi"

    # Dual-Clock Ratchet must reject backward/huge time jump and trigger CoW rollback
    rt = RealTimeSafetyEnvelope(fuel_budget_us=1000.0, max_ptp_jump_s=0.05)
    assert rt.begin_step(0.10) is True
    assert rt.begin_step(0.05) is False  # backward clock jump!
    cow = CoWSnapshot(base={"v": 0.0})
    cow.write("v", 500.0)
    _, _, rolled_back = rt.finalize_command(ActuatorCommand(v_vde_v=500.0), limits, 0.5, 0.1, cow)
    assert rolled_back and cow.base["v"] == 0.0
