"""Layer 0 diagnostic pipeline: Rust hot-path, VCP-Boozer, SPRT, zero state leakage."""

from __future__ import annotations

import math
from dataclasses import dataclass

from helix_mhd.control.layer0_workspace import Layer0Workspace
from helix_mhd.core.contracts import DiagnosticFrame
from helix_mhd.core.registry import PuzzleConfig
from helix_mhd.layer0.confounder_danger import DangerTheoryDDCA, detect_sol_pre_horizon
from helix_mhd.layer0.local_helicity import (
    VcpBoozerTransfer,
    compute_ece_flattening,
    compute_local_helicity,
)
from helix_mhd.layer2.causal_adapter import SprtChannelMonitor


@dataclass(frozen=True, slots=True)
class Layer0Output:
    """Fused Layer 0 state estimates from noisy/masked sensors only (zero state leakage)."""

    z_est: float
    vz_est: float
    w21_est: float
    omega_est: float
    te_est: float
    beta_est: float
    p_rad_obs: float
    ep_k: float
    ep_kappa: float
    ep3_proximity: float
    h_loc_21: float
    chirikov: float
    sheaf_energy: float
    mcav: float
    sol_detected: bool
    confounder_detected: bool
    dw_dt: float
    dprad_dt: float


def _finite_or(val: float | None, fallback: float) -> float:
    return float(val) if (val is not None and math.isfinite(val)) else float(fallback)


def run_layer0_stage(
    frame: DiagnosticFrame,
    dt_s: float,
    puzzles: PuzzleConfig,
    ws: Layer0Workspace,
    vcp: VcpBoozerTransfer,
    sprt: SprtChannelMonitor,
    ddca: DangerTheoryDDCA,
    prev_w21: float,
    prev_prad: float,
    prev_dprad_ema: float,
    prev_coil_i: float,
    r_s_prev: float,
    last_z_pred: float,
    gamma_vde_sq: float = 256.0,
) -> Layer0Output:
    """Execute Layer 0 strictly from noisy/masked observations and Rust/NumPy observers."""
    dt_s = float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002
    coil_i_obs = _finite_or(frame.obs_coil_i_ka, prev_coil_i)
    z_est, vz_est, w21_ukf, omega_est, te_est, beta_est = ws.ukf_step(
        frame.obs_vec, frame.obs_mask, dt_s, coil_i_obs, puzzles.sensor_fusion, gamma_vde_sq
    )
    sh_val, sh_energy, sh_ok = ws.sheaf_fuse4(frame.sheaf_w21_channels, w21_ukf, 0.008)
    w21_est = max(0.65 * w21_ukf + 0.35 * sh_val if (puzzles.sensor_fusion and sh_ok) else w21_ukf, 0.0)

    inv_dt = 1.0 / max(dt_s, 1e-6)
    dw_dt = (w21_est - prev_w21) * inv_dt
    if prev_prad < 0.0:
        p_rad_obs = max(_finite_or(frame.obs_p_rad_mw, 12.0), 0.0)
        raw_dprad = 0.0
    else:
        p_rad_raw = max(_finite_or(frame.obs_p_rad_mw, prev_prad), 0.0)
        p_rad_obs = 0.85 * prev_prad + 0.15 * p_rad_raw
        raw_dprad = (p_rad_obs - prev_prad) * inv_dt
    # Smooth P_rad & dP_rad/dt so high sensor noise never false-trips UFO quorum
    dprad_dt = 0.80 * prev_dprad_ema + 0.20 * raw_dprad

    mir = frame.mirnov_br_t
    m0 = _finite_or(mir[0] if len(mir) >= 2 else None, w21_est * 0.04)
    m1 = _finite_or(mir[2] if len(mir) >= 4 else None, w21_est * 0.02)
    ep_kappa, ep_k, ep3_prox = ws.ssi_ep3_step(m0, m1, z_est, dt_s, puzzles.ep_invariants)

    if puzzles.local_helicity:
        br_vcp = max(abs(vcp.invert_mode0(mir, 1.7, beta_est)), 1e-4) if len(mir) >= 8 else max(w21_est, 0.005) * 0.04
        h_loc_21 = compute_local_helicity(r_s_prev, 6.2, 2.0, 1.1, 2, br_vcp)
        f_ece = compute_ece_flattening(frame.te_window_kev) if len(frame.te_window_kev) >= 5 else 0.85
        chirikov = ((1.65 * w21_est) / 0.22) * f_ece
    else:
        h_loc_21, chirikov = 0.0, 0.0

    sprt_fault = sprt.update(z_est - last_z_pred)
    sol = detect_sol_pre_horizon(frame.w_i_400nm, frame.rf_arc_burst, dprad_dt, frame.wall_temp_k)
    wi_safe = _finite_or(frame.w_i_400nm, 0.0)
    conf_det = ws.confounder_step(dw_dt, dprad_dt * 0.01, vz_est, wi_safe)
    mcav = ddca.step(
        1.0 if (sol.pre_horizon_detected or conf_det or sprt_fault) else 0.0,
        max(chirikov - 0.3, 0.0) + (1.0 - ep_kappa) + 0.4 * ep3_prox,
        max(0.4 - abs(z_est) * 3.0, 0.0),
    )
    return Layer0Output(
        z_est, vz_est, w21_est, omega_est, te_est, beta_est, p_rad_obs,
        ep_k, ep_kappa, ep3_prox, h_loc_21, chirikov,
        sh_energy, mcav, sol.pre_horizon_detected, conf_det, dw_dt, dprad_dt,
    )
