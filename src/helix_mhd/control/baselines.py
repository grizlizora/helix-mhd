"""Fair, zero-leakage SOTA baseline controllers: PID, cached Linear MPC, Strauss, Vanilla RL."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, DiagnosticFrame
from helix_mhd.layer2.island_locator import kuramoto_phase_lock


def _read_noisy_obs(
    frame: DiagnosticFrame, last: list[float]
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Read noisy/dropout-masked sensors (zero frame.state leakage) with last-value hold."""
    src = frame.obs_vec if len(frame.obs_vec) >= 6 else last[:6]
    has_mask = len(frame.obs_mask) >= 6
    for i in range(6):
        val = float(src[i])
        if (not has_mask or frame.obs_mask[i]) and math.isfinite(val):
            last[i] = val
    coil_i = frame.obs_coil_i_ka if (frame.obs_coil_i_ka is not None and math.isfinite(frame.obs_coil_i_ka)) else last[6]
    p_rad = frame.obs_p_rad_mw if (frame.obs_p_rad_mw is not None and math.isfinite(frame.obs_p_rad_mw)) else last[7]
    phi = kuramoto_phase_lock(frame.mirnov_br_t)[0] if len(frame.mirnov_br_t) >= 4 else last[8]
    last[6], last[7], last[8] = float(coil_i), float(p_rad), float(phi)
    return last[0], last[1], last[2], last[3], last[4], last[5], last[6], last[7], last[8]


@dataclass(slots=True)
class PIDController:
    """Well-tuned classical multi-loop PID operating strictly on noisy observations."""

    limits: ActuatorLimits = field(default_factory=ActuatorLimits)
    _z_int: float = 0.0
    _last: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.015, 18.0, 12.0, 2.2, 0.0, 12.0, 0.0])

    def step(self, frame: DiagnosticFrame, dt_s: float = 0.002) -> ActuatorCommand:
        dt = float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002
        z, vz, w21, _, te, beta, coil_i, p_rad, phi = _read_noisy_obs(frame, self._last)
        zi = self._z_int + z * dt
        self._z_int = -0.4 if zi < -0.4 else (0.4 if zi > 0.4 else zi)
        v_vde = -21000.0 * z - 1050.0 * vz - 2800.0 * self._z_int - 220.0 * coil_i
        v_rwm = -420.0 * math.sin(phi)
        p_ecrh = 3.0 + 240.0 * max(w21 - 0.012, 0.0)
        p_nbi = 15.0 - 5.0 * max(beta - 2.6, 0.0)
        spi = (te < 1.35) or (abs(z) > 0.132) or (p_rad > 130.0)
        return ActuatorCommand(
            v_vde_v=v_vde, v_rwm_v=v_rwm, p_ecrh_mw=p_ecrh, ecrh_fadis_duty=0.50,
            p_nbi_mw=p_nbi, nbi_torque_frac=0.60, delta_f_t=0.0, pellet_rate=0.45,
            kill_switch_spi=spi,
        ).clamp(self.limits)


@dataclass(slots=True)
class LinearMPCController:
    """Receding-horizon linear quadratic MPC with cached Riccati gain per dt_s."""

    limits: ActuatorLimits = field(default_factory=ActuatorLimits)
    horizon: int = 8
    _last: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.015, 18.0, 12.0, 2.2, 0.0, 12.0, 0.0])
    _cached_dt: float = -1.0
    _k_gain: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def _gain_for_dt(self, dt_s: float) -> np.ndarray:
        if dt_s != self._cached_dt:
            a_mat = np.array([[1.0, dt_s, 0.0], [256.0 * dt_s, 1.0, 18.0 * dt_s], [0.0, 0.0, 1.0 - (12.0 / 28.0) * dt_s]])
            b_vec = np.array([0.0, 0.0, dt_s / 28.0], dtype=np.float64)
            p_ric = np.diag([5.0e6, 2.0e4, 2.0e2])
            q_ric = np.diag([3.0e6, 1.0e4, 1.0e2])
            k_gain = np.zeros(3, dtype=np.float64)
            for _ in range(self.horizon):
                s_val = 1.0e-3 + float(b_vec @ p_ric @ b_vec)
                k_gain = (b_vec @ p_ric @ a_mat) / s_val
                p_ric = q_ric + a_mat.T @ p_ric @ (a_mat - np.outer(b_vec, k_gain))
            self._k_gain, self._cached_dt = k_gain, dt_s
        return self._k_gain

    def step(self, frame: DiagnosticFrame, dt_s: float = 0.002) -> ActuatorCommand:
        dt = float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002
        z, vz, w21, _, te, beta, coil_i, p_rad, phi = _read_noisy_obs(frame, self._last)
        k_g = self._gain_for_dt(dt)
        v_vde = -float(k_g[0] * z + k_g[1] * vz + k_g[2] * coil_i)
        v_rwm = -450.0 * math.sin(phi)
        p_ecrh = 4.0 + 250.0 * max(w21 - 0.012, 0.0)
        p_nbi = 14.5 - 6.0 * max(beta - 2.5, 0.0)
        spi = (te < 1.35) or (abs(z) > 0.132) or (p_rad > 130.0)
        return ActuatorCommand(
            v_vde_v=v_vde, v_rwm_v=v_rwm, p_ecrh_mw=p_ecrh, ecrh_fadis_duty=0.50,
            p_nbi_mw=p_nbi, nbi_torque_frac=0.62, delta_f_t=0.06 if beta > 3.1 else 0.0,
            pellet_rate=0.45, kill_switch_spi=spi,
        ).clamp(self.limits)


@dataclass(slots=True)
class StraussFeedbackController:
    """Honest proportional negative magnetic feedback (damps low-lag; C_fbk<0 under lag)."""

    limits: ActuatorLimits = field(default_factory=ActuatorLimits)
    _last: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.015, 18.0, 12.0, 2.2, 0.0, 12.0, 0.0])

    def step(self, frame: DiagnosticFrame, dt_s: float = 0.002) -> ActuatorCommand:
        _ = dt_s
        z, vz, w21, _, te, _, coil_i, p_rad, phi = _read_noisy_obs(frame, self._last)
        v_vde = -18000.0 * z - 850.0 * vz - 180.0 * coil_i
        v_rwm = -480.0 * math.sin(phi)
        return ActuatorCommand(
            v_vde_v=v_vde, v_rwm_v=v_rwm, p_ecrh_mw=3.5 + 160.0 * w21, ecrh_fadis_duty=0.50,
            p_nbi_mw=15.0, nbi_torque_frac=0.55, delta_f_t=0.0, pellet_rate=0.50,
            kill_switch_spi=(te < 1.35) or (p_rad > 130.0),
        ).clamp(self.limits)


@dataclass(slots=True)
class VanillaRLController:
    """Static-threshold offline RL policy (no causal torque decoupling, no CBF shield)."""

    limits: ActuatorLimits = field(default_factory=ActuatorLimits)
    _last: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.015, 18.0, 12.0, 2.2, 0.0, 12.0, 0.0])

    def step(self, frame: DiagnosticFrame, dt_s: float = 0.002) -> ActuatorCommand:
        _ = dt_s
        z, vz, w21, omega, te, beta, coil_i, _, phi = _read_noisy_obs(frame, self._last)
        v_vde = math.tanh(-14.0 * z - 0.75 * vz - 0.15 * coil_i) * self.limits.v_vde_max_v
        logit = 38.0 * (w21 - 0.028) + 0.9 * (beta - 2.3) - 0.04 * (omega - 16.0)
        tearing_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        p_nbi = 6.0 if tearing_prob > 0.5 else 15.5
        p_ecrh = 13.0 if tearing_prob > 0.5 else 3.0
        return ActuatorCommand(
            v_vde_v=v_vde, v_rwm_v=-360.0 * math.sin(phi), p_ecrh_mw=p_ecrh,
            ecrh_fadis_duty=0.50, p_nbi_mw=p_nbi, nbi_torque_frac=0.45, delta_f_t=0.0,
            pellet_rate=0.45, kill_switch_spi=(tearing_prob > 0.96) or (te < 1.30),
        ).clamp(self.limits)
