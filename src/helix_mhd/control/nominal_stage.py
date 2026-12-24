"""Layer 2-3 nominal command synthesis: zero-alloc fast paths, helicity, nullspace."""

from __future__ import annotations

import math

import numpy as np

from helix_mhd.control.layer0_stage import Layer0Output
from helix_mhd.core.adaptive_stats import AdaptiveKneeGovernor
from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, PlasmaState
from helix_mhd.core.registry import PuzzleConfig
from helix_mhd.layer1.burning_plasma import BurnDiagnostics
from helix_mhd.layer2.causal_adapter import CausalBivectorSurgery, adaptive_knee_horizon

# Exact null-space projector (I - M1^+ M1) for coupled normalized M1 = [[1,0,0.08],[0,1,-0.05]]
_M1_FAST = np.array([[1.0, 0.0, 0.08], [0.0, 1.0, -0.05]], dtype=np.float64)
_P_NULL = np.eye(3, dtype=np.float64) - np.linalg.pinv(_M1_FAST) @ _M1_FAST
_P00, _P01, _P02 = float(_P_NULL[0, 0]), float(_P_NULL[0, 1]), float(_P_NULL[0, 2])
_P10, _P11, _P12 = float(_P_NULL[1, 0]), float(_P_NULL[1, 1]), float(_P_NULL[1, 2])
_P20, _P21, _P22 = float(_P_NULL[2, 0]), float(_P_NULL[2, 1]), float(_P_NULL[2, 2])
_SECTOR_OFFSETS: tuple[float, ...] = (0.0, 0.15, 0.30, 0.45)


def _regret2_mean4(d0: float, d1: float, d2: float, d3: float, cap: float) -> float:
    """Zero-alloc 4-sector Regret-2 toroidal coil reallocation returning mean voltage."""
    a0 = -cap if d0 < -cap else (cap if d0 > cap else d0)
    a1 = -cap if d1 < -cap else (cap if d1 > cap else d1)
    a2 = -cap if d2 < -cap else (cap if d2 > cap else d2)
    a3 = -cap if d3 < -cap else (cap if d3 > cap else d3)
    o0, o1, o2, o3 = d0 - a0, d1 - a1, d2 - a2, d3 - a3
    if abs(o0) > 1e-9 or abs(o1) > 1e-9 or abs(o2) > 1e-9 or abs(o3) > 1e-9:
        s0, s1 = max(cap - abs(a0), 0.0), max(cap - abs(a1), 0.0)
        s2, s3 = max(cap - abs(a2), 0.0), max(cap - abs(a3), 0.0)
        tot = s0 + s1 + s2 + s3
        if tot > 1e-9:
            inv_t = 1.0 / tot
            a0 = max(-cap, min(cap, a0 + (0.55 * o3 + 0.45 * o1) * s0 * inv_t))
            a1 = max(-cap, min(cap, a1 + (0.55 * o0 + 0.45 * o2) * s1 * inv_t))
            a2 = max(-cap, min(cap, a2 + (0.55 * o1 + 0.45 * o3) * s2 * inv_t))
            a3 = max(-cap, min(cap, a3 + (0.55 * o2 + 0.45 * o0) * s3 * inv_t))
    return 0.25 * (a0 + a1 + a2 + a3)


def build_nominal_command(
    st: PlasmaState, l0: Layer0Output, burn: BurnDiagnostics, puzzles: PuzzleConfig,
    limits: ActuatorLimits, causal: CausalBivectorSurgery, knee: AdaptiveKneeGovernor,
    v_vde_raw: float, fadis_duty: float, phi_pred: float,
    p_nbi_prev: float = 15.0, phase_damp: float = 1.0,
) -> tuple[ActuatorCommand, int]:
    """Synthesize causal, phase-damped Regret-2, helicity-boosted, nullspace-merged command."""
    horizon = adaptive_knee_horizon(1.0 - l0.ep_kappa) if puzzles.causal_adapter else 10
    hel_rwm_boost = 1.0 + 0.35 * min(l0.chirikov / 0.35, 1.0) if puzzles.local_helicity else 1.0
    pd = 0.0 if phase_damp < 0.0 else (1.0 if phase_damp > 1.0 else phase_damp)
    w_sc = l0.w21_est / 0.025
    scale = (0.25 if w_sc < 0.25 else (1.0 if w_sc > 1.0 else w_sc)) * hel_rwm_boost * pd
    amp = -660.0 * scale
    v_rwm = _regret2_mean4(
        amp * math.sin(phi_pred), amp * math.sin(phi_pred + 0.15),
        amp * math.sin(phi_pred + 0.30), amp * math.sin(phi_pred + 0.45), limits.v_rwm_max_v,
    )

    hel_ecrh_boost = (16.0 * max(l0.chirikov - 0.10, 0.0) + 1.0e8 * l0.h_loc_21) if puzzles.local_helicity else 0.0
    p_ecrh_raw = 5.0 + 260.0 * l0.w21_est + 10.0 * (1.0 - l0.ep_kappa) + hel_ecrh_boost + (3.0 if l0.confounder_detected else 0.0)
    p_ecrh = 2.0 if p_ecrh_raw < 2.0 else (limits.p_ecrh_max_mw if p_ecrh_raw > limits.p_ecrh_max_mw else p_ecrh_raw)

    is_burning = puzzles.burning_tae and (
        (burn.p_alpha_dep_mw > 38.0 and burn.k_burn > 0.50)
        or burn.p_alpha_dep_mw > 55.0
        or (burn.p_alpha_dep_mw > 20.0 and st.beta_n > 2.95)
    )
    if is_burning:
        df_raw = 0.35 * max(burn.k_burn - 0.45, 0.0) + 0.005 * max(burn.p_alpha_dep_mw - 35.0, 0.0) + 0.22 * max(st.beta_n - 2.85, 0.0)
        delta_f_t = 0.0 if df_raw < 0.0 else (limits.delta_f_t_max if df_raw > limits.delta_f_t_max else df_raw)
        p_nbi = max(6.0, 14.0 - 8.0 * max(burn.k_burn - 0.50, 0.0) - 0.05 * max(burn.p_alpha_dep_mw - 42.0, 0.0))
    else:
        p_nbi, delta_f_t = 14.0, 0.0

    nbi_torque = 0.96 if (puzzles.local_helicity and l0.chirikov > 0.18) else 0.62
    if puzzles.causal_adapter:
        # Exact scalar projection of causal.do_surgery([p_nbi_prev, ...], 0, p_nbi)[2]
        omega_do = st.omega_rot_krad + causal._prop.item(2) * (p_nbi - p_nbi_prev)
        nbi_torque = max(nbi_torque, 0.94 if omega_do < 16.5 else 0.74)

    if l0.dw_dt <= 0.0 and l0.w21_est < 0.025 and l0.chirikov < 0.20:
        p_ecrh_gov = knee.step(p_ecrh, max(-l0.dw_dt, 0.25), limits.p_ecrh_max_mw)
    else:
        p_ecrh_gov = p_ecrh

    s_vde, s_rwm, s_ecrh = limits.v_vde_max_v, limits.v_rwm_max_v, limits.p_ecrh_max_mw
    uf0, uf1 = v_vde_raw / s_vde, v_rwm / s_rwm
    us0, us1, us2 = 0.43 * (st.beta_n - 2.2), 0.40 * (st.q95 - 3.4), p_ecrh_gov / s_ecrh
    if puzzles.nullspace_merge:
        m0 = uf0 + _P00 * us0 + _P01 * us1 + _P02 * us2
        m1 = uf1 + _P10 * us0 + _P11 * us1 + _P12 * us2
        m2 = _P20 * us0 + _P21 * us1 + _P22 * us2
    else:
        m0, m1, m2 = uf0 + us0, uf1 + us1, us2
    pellet = 0.55 if (puzzles.burning_tae and burn.he_ash_frac > 0.05 and st.f_gw < 0.88) else (0.45 if st.f_gw < 0.85 else 0.1)
    vde_c = max(-s_vde, min(s_vde, m0 * s_vde))
    rwm_c = max(-s_rwm, min(s_rwm, m1 * s_rwm))
    ecrh_c = max(0.0, min(s_ecrh, m2 * s_ecrh))
    return ActuatorCommand(
        v_vde_v=vde_c, v_rwm_v=rwm_c, p_ecrh_mw=ecrh_c,
        ecrh_fadis_duty=max(0.0, min(1.0, fadis_duty)),
        p_nbi_mw=max(0.0, min(limits.p_nbi_max_mw, p_nbi)),
        nbi_torque_frac=max(0.0, min(1.0, nbi_torque)),
        delta_f_t=max(-limits.delta_f_t_max, min(limits.delta_f_t_max, delta_f_t)),
        pellet_rate=max(0.0, min(limits.pellet_max_rate, pellet)),
    ), horizon
