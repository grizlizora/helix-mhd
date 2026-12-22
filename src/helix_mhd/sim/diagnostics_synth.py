"""Noisy/dropout-masked diagnostic frame generator with calibration drift & false-alarm stress."""

from __future__ import annotations

import math

import numpy as np

from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState
from helix_mhd.layer1.burning_plasma import bosch_hale_dt_reactivity
from helix_mhd.layer34.ufo_shield import effective_deposited_radius_mm
from helix_mhd.sim.scenarios import ScenarioConfig

_MIRNOV_ANGLES = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
_RHO_WIN = np.linspace(-0.08, 0.08, 9)


def build_diagnostic_frame(
    state: PlasmaState,
    scenario: ScenarioConfig,
    step_idx: int,
    r_channels: np.ndarray,
    rng: np.random.Generator,
) -> DiagnosticFrame:
    """Synthesize noisy/NaN-masked sensors, drifting SOL emission, and non-fatal ELM/RF/SXR spikes."""
    ns = scenario.sensor_noise_scale
    br_amp = max(state.w_21_m, 0.005) * 0.04
    mirnov = br_amp * np.cos(_MIRNOV_ANGLES - state.phi_mode_rad) + rng.normal(0.0, 4e-4 * ns, 8)
    iq = np.tanh((r_channels - (state.r_s_m + scenario.r_rel_shift_m)) / 0.015) + rng.normal(
        0.0, 0.03 * ns, r_channels.size
    )
    flat_half = max(0.5 * state.w_21_m, 0.003)
    te_slope = np.where(np.abs(_RHO_WIN) < flat_half, 0.08 * _RHO_WIN, _RHO_WIN - np.sign(_RHO_WIN) * 0.92 * flat_half)
    te_window = np.maximum(0.3, state.te_kev - 28.0 * te_slope + rng.normal(0.0, 0.04 * ns, 9))

    raw_obs = (
        state.z_vde_m + float(rng.normal(0.0, 0.0012 * ns)),
        state.vz_vde_ms + float(rng.normal(0.0, 0.018 * ns)),
        max(0.0, state.w_21_m + float(rng.normal(0.0, 0.0015 * ns))),
        max(0.1, state.omega_rot_krad + float(rng.normal(0.0, 0.25 * ns))),
        max(0.2, state.te_kev + float(rng.normal(0.0, 0.12 * ns))),
        max(0.1, state.beta_n + float(rng.normal(0.0, 0.04 * ns))),
    )
    mask = tuple(bool(rng.random() >= scenario.dropout_prob) for _ in range(6))
    obs_vec = tuple(raw_obs[i] if mask[i] else float("nan") for i in range(6))

    # Periodic SXR spike + noisy bursts stress Sheaf Laplacian outlier quarantine
    sxr_spike = 0.14 if (step_idx % 25 == 7 or (ns > 1.5 and rng.random() < 0.08)) else 0.0
    sheaf_ch = (
        max(0.0, state.w_21_m + float(rng.normal(0.0, 0.0015 * ns))),
        max(0.0, state.w_21_m + float(rng.normal(0.0, 0.0020 * ns))),
        max(0.0, state.w_21_m + float(rng.normal(0.0, 0.0025 * ns))),
        max(0.0, state.w_21_m + sxr_spike + float(rng.normal(0.0, 0.0030 * ns))),
    )

    # Non-circular SOL emission (±25% calibration drift + saturation) & non-fatal ELM / RF-arc spikes
    ufo_pre = scenario.ufo_step >= 0 and (scenario.ufo_step - 3 <= step_idx <= scenario.ufo_step + 1)
    r_eff = effective_deposited_radius_mm(scenario.ufo_radius_mm, scenario.ufo_speed_ms) if ufo_pre else 0.0
    drift = 1.0 + 0.25 * math.sin(0.07 * step_idx + 1.7 * scenario.gamma_vde)
    w_i_sig = 11.8 * drift * (r_eff * r_eff) / (1.0 + 0.12 * r_eff) if ufo_pre else 0.0
    w_i = 0.06 + w_i_sig + abs(float(rng.normal(0.0, 0.03 * ns)))
    rf_arc = (0.8 + 1.4 * r_eff if ufo_pre else 0.02) + abs(float(rng.normal(0.0, 0.02 * ns)))
    wall_t = (2920.0 + 180.0 * min(r_eff, 1.5) if ufo_pre else 1250.0) + float(rng.normal(0.0, 15.0 * ns))
    if not ufo_pre:
        if step_idx > 0 and step_idx % 29 == 11:  # non-fatal 1-step ELM spike (wall < 2200 K, low RF)
            w_i += 0.65
            wall_t = min(2150.0, wall_t + 420.0)
        elif step_idx > 0 and step_idx % 37 == 17:  # single-channel RF arc burst
            rf_arc += 1.35

    if scenario.burn_q_drive <= 0.0:
        y_n_1e17 = 0.0
    else:
        sv = bosch_hale_dt_reactivity(state.ti_kev)
        n_fuel_m3 = state.ne_1e20 * 1e20
        y_n_1e17 = max(0.0, 0.25 * (n_fuel_m3 * n_fuel_m3) * sv * 800.0 * scenario.burn_q_drive / 1e17)
    return DiagnosticFrame(
        state=state,
        obs_mask=mask,
        obs_vec=obs_vec,
        mirnov_br_t=tuple(float(v) for v in mirnov),
        inline_ece_kev=tuple(float(v) for v in iq),
        te_window_kev=tuple(float(v) for v in te_window),
        sheaf_w21_channels=sheaf_ch,
        w_i_400nm=w_i,
        rf_arc_burst=rf_arc,
        wall_temp_k=wall_t,
        neutron_rate_1e17=y_n_1e17,
        obs_p_rad_mw=max(0.5, state.p_rad_mw + float(rng.normal(0.0, 0.4 * ns))),
        obs_q95=max(1.0, state.q95 + float(rng.normal(0.0, 0.03 * ns))),
        obs_f_gw=max(0.1, state.f_gw + float(rng.normal(0.0, 0.015 * ns))),
        obs_coil_i_ka=state.coil_i_ka + float(rng.normal(0.0, 0.05 * ns)),
    )
