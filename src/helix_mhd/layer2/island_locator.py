"""Sub-cm r_s & O-point locator: quadrature HPF PDH-ESC, edge modes, FADIS-PWM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from helix_mhd.layer2.island_math import (
    detonate_bisect_zero_crossing,
    fadis_pwm_duty,
    kuramoto_phase_lock,
    monopulse_discriminator,
)


@dataclass(frozen=True, slots=True)
class IslandLocationEstimate:
    """Sub-cm rational surface estimate with O-point phase and FADIS-PWM duty."""

    r_s_m: float
    phi_o_point_rad: float
    omega_mode_rad_s: float
    fadis_duty: float
    mode: str
    rel_bias_m: float


@dataclass(slots=True)
class InlineEceIslandLocator:
    """Inline-ECE + Kuramoto + HPF quadrature PDH-ESC dither + edge modes."""

    r_channels_m: Sequence[float] | np.ndarray
    rel_bias_m: float = 0.008
    dither_amp_m: float = 0.0025
    _prev_phi: float = 0.0
    _step_idx: int = 0
    _prev_dither: float = 1.0
    _ema_j: float = 0.0
    _grad_ema: float = 0.0
    _ema_init: bool = False
    _r_est_ema: float = 0.62

    def locate(
        self, iq_profile: Sequence[float] | np.ndarray, mirnov_br: Sequence[float] | np.ndarray,
        dt_s: float, w_island_m: float, omega_rot_krad: float, ne_1e20: float, dw_dt: float, tau_lat_s: float = 0.0005,
    ) -> IslandLocationEstimate:
        self._step_idx += 1
        dt = float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002
        phi, _ = kuramoto_phase_lock(mirnov_br if len(mirnov_br) >= 4 else (1.0, 1.0, 1.0, 1.0))
        omega_m = max(-600.0, min(600.0, math.atan2(math.sin(phi - self._prev_phi), math.cos(phi - self._prev_phi)) / max(dt, 1e-6)))
        self._prev_phi, raw_r = phi, monopulse_discriminator(self.r_channels_m, iq_profile)
        # 8-step quadrature dither (45 deg/step) preserves positive phase margin (>22 deg) under ~1.5-step UKF lag
        dither_sign = 1.0 if ((self._step_idx - 1) // 4) % 2 == 0 else -1.0
        if ne_1e20 > 1.35:
            mode, raw_r, pdh_gain = "ebw_reflectometry_cutoff", raw_r - 0.003, 0.0009
        elif w_island_m < 0.008:
            mode, pdh_gain = "subcritical_rmp_probe", 0.0005
        elif abs(omega_rot_krad) < 1.5:
            mode, omega_m, pdh_gain = "ivc_2omega_jog_locked", 0.0, 0.0016
        else:
            mode, pdh_gain = "inline_ece_monopulse", 0.0012
        if self._step_idx >= 2 and w_island_m >= 0.0045:
            j_val = -(float(dw_dt) if math.isfinite(dw_dt) else 0.0)
            if not self._ema_init:
                self._ema_j, self._ema_init = j_val, True
            dj = j_val - self._ema_j
            self._ema_j = 0.75 * self._ema_j + 0.25 * j_val
            self._grad_ema = 0.80 * self._grad_ema + 0.20 * math.tanh((dj * self._prev_dither) / 0.45)
            # Symmetric [-0.025, +0.025] relativistic bias clip with gentle HPF PDH-ESC step
            nb = self.rel_bias_m - pdh_gain * self._grad_ema
            self.rel_bias_m = -0.025 if nb < -0.025 else (0.025 if nb > 0.025 else nb)
        raw_est = raw_r - self.rel_bias_m
        r_est = raw_est if self._step_idx == 1 else (0.50 * raw_est + 0.50 * self._r_est_ema)
        self._r_est_ema, self._prev_dither = r_est, dither_sign
        tau_lat = float(tau_lat_s) if math.isfinite(tau_lat_s) else 0.0005
        phi_pred = ((phi + omega_m * tau_lat + math.pi) % (2.0 * math.pi)) - math.pi
        return IslandLocationEstimate(r_est, phi_pred, omega_m, fadis_pwm_duty(r_est + self.dither_amp_m * dither_sign), mode, self.rel_bias_m)


__all__ = [
    "InlineEceIslandLocator",
    "IslandLocationEstimate",
    "detonate_bisect_zero_crossing",
    "fadis_pwm_duty",
    "kuramoto_phase_lock",
    "monopulse_discriminator",
]
