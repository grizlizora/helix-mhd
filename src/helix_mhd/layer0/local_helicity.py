"""Zero-3D-integral local magnetic helicity, analytic O(k) ECE flattening, and VCP-Boozer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class HelicityMetrics:
    """Local topological reconnection metrics near q=2 and q=3/2 rational surfaces."""

    h_loc_21: float; h_loc_32: float; gamma_h_21: float  # noqa: E702
    chirikov_raw: float; chirikov_gated: float; ece_flattening: float  # noqa: E702


def compute_local_helicity(
    r_s: float, r0: float, q_s: float, shear_s: float, m_poloidal: int, br_amp_t: float
) -> float:
    """Zero-3D-integral local helicity h_loc = ((2 - s)/(R0 q)) * (r_s / m)^2 * |B_r|^2."""
    if r0 <= 0.0 or q_s <= 0.0 or m_poloidal <= 0:
        raise ValueError("r0, q_s, and m_poloidal must be positive")
    rm = r_s / m_poloidal
    return ((2.0 - shear_s) / (r0 * q_s)) * (rm * rm) * (br_amp_t * br_amp_t)


def compute_reconnection_rate(
    b0_t: float, psi_amp: float, dpsi_dt: float, omega_slip_rad: float
) -> float:
    """Magnetic reconnection flux rate Gamma_h = 2 B0 |d|psi|/dt + i d_omega |psi||."""
    return 2.0 * abs(b0_t) * math.hypot(dpsi_dt, omega_slip_rad * abs(psi_amp))


def _ols_abs_slope(vals: Sequence[float] | np.ndarray, start: int, end: int) -> float:
    k = end - start
    if k < 2:
        return 0.0
    xm, y_mean = 0.5 * (k - 1), sum(float(vals[i]) for i in range(start, end)) / k
    num = sum((j - xm) * (float(vals[start + j]) - y_mean) for j in range(k))
    denom = k * (k * k - 1) / 12.0
    return abs(num / denom) if denom > 1e-12 else 0.0


def compute_ece_flattening(te_profile_kev: Sequence[float] | np.ndarray) -> float:
    """Estimate ECE flattening F_ECE in [0, 1] via exact O(k) OLS window slope ratio."""
    if len(te_profile_kev) == 9:
        v0, v1, v2, v3, v4, v5, v6, v7, v8 = te_profile_kev
        if math.isfinite(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8):
            outer = 0.25 * (abs(v2 - v0) + abs(v8 - v6))
            if outer <= 1e-6:
                return 0.0
            f = 1.0 - (abs(2.0 * (v6 - v2) + (v5 - v3)) * 0.1) / outer
            return 0.0 if f < 0.0 else (1.0 if f > 1.0 else f)
    seq = [float(v) for v in te_profile_kev if math.isfinite(float(v))]
    n = len(seq)
    if n < 5:
        return 0.5
    q = max(2, n // 3)
    outer_slope = 0.5 * (_ols_abs_slope(seq, 0, q) + _ols_abs_slope(seq, n - q, n))
    if outer_slope <= 1e-6:
        return 0.0
    f = 1.0 - _ols_abs_slope(seq, q - 1, n - q + 1) / outer_slope
    return 0.0 if f < 0.0 else (1.0 if f > 1.0 else f)


def evaluate_helicity_state(
    w_21_m: float, w_32_m: float, r_q2_m: float, r_q32_m: float, r0_m: float, b0_t: float,
    shear_q2: float, br_21_t: float, br_32_t: float, dpsi_dt: float, omega_slip_rad: float,
    te_window_kev: Sequence[float] | np.ndarray | None = None,
) -> HelicityMetrics:
    """Compute local helicity, reconnection rate, and ECE-gated Chirikov overlap."""
    h_21 = compute_local_helicity(r_q2_m, r0_m, 2.0, shear_q2, 2, br_21_t)
    h_32 = compute_local_helicity(r_q32_m, r0_m, 1.5, shear_q2 * 0.85, 3, br_32_t)
    gamma_21 = compute_reconnection_rate(b0_t, abs(br_21_t) * r_q2_m * 0.5, dpsi_dt, omega_slip_rad)
    sep = max(abs(r_q2_m - r_q32_m), 1e-3)
    chirikov_raw = (w_21_m + w_32_m) / (2.0 * sep)
    f_ece = 0.85 if te_window_kev is None else compute_ece_flattening(te_window_kev)
    return HelicityMetrics(h_21, h_32, gamma_21, chirikov_raw, chirikov_raw * f_ece, f_ece)


_VCP_PINV0_CACHE: dict[tuple[int, int, int, int, int, int], tuple[float, ...]] = {}


class VcpBoozerTransfer:
    """Virtual Casing Principle (psi_VC=0.96) + POD Boozer transfer T_n(p) (< 1 us cached)."""

    def __init__(self, n_sensors: int = 8, n_modes: int = 4, psi_vc: float = 0.96) -> None:
        self.psi_vc = psi_vc
        self._dims = (n_sensors, n_modes, round(psi_vc * 1000.0))
        theta = np.linspace(0.0, 2.0 * np.pi, n_sensors, endpoint=False)
        modes = np.arange(1, n_modes + 1, dtype=np.float64)
        self._t0 = np.cos(np.outer(theta, modes)) * (psi_vc**modes[None, :])
        self._t_kappa = np.sin(np.outer(theta, modes)) * 0.18
        self._t_beta = np.cos(np.outer(theta, modes + 1.0)) * 0.12
        self._eye_m = np.eye(n_modes, dtype=np.float64)
        if (*self._dims, 17, 11, 1000) not in _VCP_PINV0_CACHE:
            for b_q in range(4, 23):
                t_m = self.transfer_matrix(1.7, b_q * 0.2)
                _VCP_PINV0_CACHE[(*self._dims, 17, b_q, 1000)] = tuple(float(v) for v in np.linalg.solve(t_m.T @ t_m + 1e-3 * self._eye_m, t_m.T)[0])

    def transfer_matrix(self, elongation: float, beta_n: float) -> np.ndarray:
        """Assemble POD-parametrized Boozer transfer matrix T_n(kappa, beta_N)."""
        return np.asarray(self._t0 + (elongation - 1.7) * self._t_kappa + (beta_n - 2.0) * self._t_beta, dtype=np.float64)

    def invert_mode0(self, sensor_b: Sequence[float], elongation: float, beta_n: float, reg: float = 1e-3) -> float:
        """Fast cached dominant m=1 mode inversion (< 1 us) via quantized POD pinv row 0."""
        el, bn = (max(0.5, min(elongation, 4.0)) if math.isfinite(elongation) else 1.7), (max(0.0, min(beta_n, 10.0)) if math.isfinite(beta_n) else 2.0)
        rg = reg if (math.isfinite(reg) and reg >= 0.0) else 1e-3
        key = (*self._dims, round(el * 10.0), round(bn * 5.0), round(rg * 1e6))
        row0 = _VCP_PINV0_CACHE.get(key)
        if row0 is None:
            t_mat = self.transfer_matrix(key[3] * 0.1, key[4] * 0.2)
            pinv = np.linalg.solve(t_mat.T @ t_mat + rg * self._eye_m, t_mat.T)
            row0 = tuple(float(v) for v in pinv[0])
            if len(_VCP_PINV0_CACHE) < 512:
                _VCP_PINV0_CACHE[key] = row0
        if len(sensor_b) == 8 and len(row0) == 8:
            b0, b1, b2, b3, b4, b5, b6, b7 = sensor_b
            if math.isfinite(b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7):
                return b0 * row0[0] + b1 * row0[1] + b2 * row0[2] + b3 * row0[3] + b4 * row0[4] + b5 * row0[5] + b6 * row0[6] + b7 * row0[7]
        return sum(wv * bv for bv, wv in zip(sensor_b, row0, strict=False) if math.isfinite(bv))

    def invert_modes(
        self, sensor_b: Sequence[float] | np.ndarray, elongation: float, beta_n: float, reg: float = 1e-3
    ) -> np.ndarray:
        """Estimate internal (m,n) Fourier mode amplitudes on the virtual casing surface."""
        b = np.asarray(sensor_b, dtype=np.float64)
        if not np.all(np.isfinite(b)):
            b = np.where(np.isfinite(b), b, 0.0)
        t_mat = self.transfer_matrix(elongation, beta_n)
        gram = t_mat.T @ t_mat + reg * self._eye_m
        return np.asarray(np.linalg.solve(gram, t_mat.T @ b), dtype=np.float64)
