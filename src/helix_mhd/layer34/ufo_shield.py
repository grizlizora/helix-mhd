"""W-UFO Reflex Cascade: dimensionally exact r_total,crit, cross-channel quorum SOL inference."""

from __future__ import annotations

import math
from dataclasses import dataclass

from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, PlasmaState


@dataclass(frozen=True, slots=True)
class UfoReflexDecision:
    """Output of the 4-stage W-UFO Reflex Shield (zero oracle inputs, cross-channel quorum)."""

    stage: str
    r_est_mm: float
    r_total_crit_mm: float
    neoclassical_pinch_reversed: bool
    command: ActuatorCommand


def compute_r_total_crit_mm(
    delta_p_avail_mw: float, w_th_mj: float, ne_1e20: float, te_kev: float,
    tau_flush_s: float = 0.08, eta_buf: float = 0.12, r_sol_burn_mm: float = 0.12,
) -> float:
    """Dimensionally exact survival radius r_total,crit [mm]: ((3 m_W P) / (4 pi rho_W ne L_W))^(1/3)."""
    m_w_kg = 183.84 * 1.660539e-27
    rho_w_kg_m3 = 19250.0
    ne_m3 = max(ne_1e20, 0.1) * 1e20
    te_ratio = max(te_kev, 0.3) / 1.8
    l_w = 4.2e-31 * (1.0 + 1.4 / (1.0 + te_ratio * te_ratio))
    p_budget_w = max(delta_p_avail_mw + (eta_buf * w_th_mj / max(tau_flush_s, 1e-3)), 0.1) * 1e6
    num = 3.0 * m_w_kg * p_budget_w
    den = 4.0 * math.pi * rho_w_kg_m3 * ne_m3 * l_w
    r_core_m = float((num / max(den, 1e-30)) ** (1.0 / 3.0))
    return r_sol_burn_mm + r_core_m * 1000.0


def effective_deposited_radius_mm(r_p_mm: float, speed_ms: float) -> float:
    """Transit paradox (plant physics): high-speed grains (v > 500 m/s) ablate ~7% mass."""
    if r_p_mm <= 0.0:
        return 0.0
    v = max(abs(speed_ms), 5.0)
    ablation_frac = 0.35 if v <= 50.0 else (max(0.07, 35.0 / v) if v > 500.0 else 1.0)
    return float(r_p_mm * (ablation_frac ** (1.0 / 3.0)))


def sol_channel_quorum(
    w_i_400nm: float, rf_arc_burst: float, dp_rad_edge_mw_s: float, wall_temp_k: float
) -> bool:
    """Require >= 2 of 4 independent SOL channels active (or extreme W I > 3.5) to reject ELM/RF false alarms."""
    wi = w_i_400nm if math.isfinite(w_i_400nm) else 0.0
    if wi > 3.5:
        return True
    rf = rf_arc_burst if math.isfinite(rf_arc_burst) else 0.0
    dp = dp_rad_edge_mw_s if math.isfinite(dp_rad_edge_mw_s) else 0.0
    wt = wall_temp_k if math.isfinite(wall_temp_k) else 0.0
    active = (1 if wi > 0.45 else 0) + (1 if rf > 0.65 else 0) + (1 if dp > 45.0 else 0) + (1 if wt > 2400.0 else 0)
    return active >= 2


def infer_ufo_radius_from_sol(
    w_i_400nm: float, rf_arc_burst: float, dp_rad_edge_mw_s: float, wall_temp_k: float
) -> float:
    """Infer effective W grain radius [mm] strictly from quorum-gated SOL diagnostics (non-circular)."""
    if not sol_channel_quorum(w_i_400nm, rf_arc_burst, dp_rad_edge_mw_s, wall_temp_k):
        return 0.0
    wi = max(w_i_400nm, 0.0) if math.isfinite(w_i_400nm) else 0.0
    rf = max(rf_arc_burst, 0.0) if math.isfinite(rf_arc_burst) else 0.0
    dp = max(dp_rad_edge_mw_s, 0.0) if math.isfinite(dp_rad_edge_mw_s) else 0.0
    # Calibration-robust multi-channel estimator (zero circular inverse of plant formula)
    r_wi = math.sqrt(max(wi - 0.08, 0.0) / 11.2) * (1.0 + 0.05 * math.tanh(max(wi - 2.0, 0.0) / 5.0))
    r_aux = 0.07 * math.tanh(dp / 200.0) + 0.04 * math.tanh(max(rf - 0.65, 0.0) / 1.5)
    return max(0.0, r_wi + r_aux)


def evaluate_ufo_reflex(
    cmd: ActuatorCommand, state: PlasmaState, limits: ActuatorLimits,
    sol_detected: bool, w_i_400nm: float, rf_arc_burst: float,
    dp_rad_edge_mw_s: float, wall_temp_k: float,
) -> UfoReflexDecision:
    """4-stage W-UFO Reflex Cascade using quorum-gated observable SOL/radiative measurements."""
    w_th_mj = max(state.te_kev * state.ne_1e20 * 12.0, 5.0)
    delta_p_mw = max(limits.p_ecrh_max_mw - cmd.p_ecrh_mw, 2.0)
    r_crit = compute_r_total_crit_mm(delta_p_mw, w_th_mj, state.ne_1e20, state.te_kev)
    quorum = sol_channel_quorum(w_i_400nm, rf_arc_burst, dp_rad_edge_mw_s, wall_temp_k)
    r_est = infer_ufo_radius_from_sol(w_i_400nm, rf_arc_burst, dp_rad_edge_mw_s, wall_temp_k) if quorum else 0.0
    if not quorum and state.p_rad_mw < 35.0:
        return UfoReflexDecision("nominal", 0.0, r_crit, False, cmd)
    if ((sol_detected or quorum) and r_est > r_crit) or state.p_rad_mw > 95.0:
        kill_cmd = ActuatorCommand(
            v_vde_v=cmd.v_vde_v, v_rwm_v=cmd.v_rwm_v, p_ecrh_mw=limits.p_ecrh_max_mw,
            ecrh_fadis_duty=cmd.ecrh_fadis_duty, p_nbi_mw=0.0, nbi_torque_frac=cmd.nbi_torque_frac,
            delta_f_t=limits.delta_f_t_max, pellet_rate=0.0,
            trigger_hl_screen=True, kill_switch_spi=True,
        ).clamp(limits)
        return UfoReflexDecision("level3_kill_switch_spi", r_est, r_crit, False, kill_cmd)
    severe = (r_est > 0.55 * r_crit) or (state.p_rad_mw > 45.0)
    p_ecrh_boost = limits.p_ecrh_max_mw if severe else max(cmd.p_ecrh_mw, 0.78 * limits.p_ecrh_max_mw)
    reflex_cmd = ActuatorCommand(
        v_vde_v=cmd.v_vde_v, v_rwm_v=cmd.v_rwm_v, p_ecrh_mw=p_ecrh_boost,
        ecrh_fadis_duty=cmd.ecrh_fadis_duty, p_nbi_mw=cmd.p_nbi_mw * (0.75 if severe else 0.90),
        nbi_torque_frac=max(cmd.nbi_torque_frac, 0.80), delta_f_t=cmd.delta_f_t,
        pellet_rate=cmd.pellet_rate * (0.4 if severe else 0.75),
        trigger_hl_screen=severe, kill_switch_spi=False,
    ).clamp(limits)
    stage = "hl_edge_screen_q2_soft_landing" if severe else "hot_standby_ecrh_pinch_reversal"
    return UfoReflexDecision(stage, r_est, r_crit, True, reflex_cmd)
