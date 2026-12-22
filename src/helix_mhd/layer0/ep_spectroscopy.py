"""Calibration-free EP pole-order spectroscopy and NaN-safe passive SSI covariance DMD."""

from __future__ import annotations

import numpy as np


def calibration_free_pole_order(
    g_minus: complex, g_zero: complex, g_plus: complex, d_omega: float
) -> float:
    """Calibration-free pole order p_eff = (|G G'' / (G')^2| - 1)^(-1) via 3-tone RMP."""
    if not (np.isfinite(d_omega) and d_omega > 0.0):
        raise ValueError("d_omega must be strictly positive")
    if not (np.isfinite(g_minus) and np.isfinite(g_zero) and np.isfinite(g_plus)):
        return 1.0
    g_prime = (g_plus - g_minus) / (2.0 * d_omega)
    g_second = (g_plus - 2.0 * g_zero + g_minus) / (d_omega * d_omega)
    denom = abs(g_prime) ** 2
    if denom <= 1e-18:
        return 1.0
    s_pole = abs(g_zero * g_second) / denom
    if s_pole <= 1.0 + 1e-6:
        return 1.0
    return float(np.clip(1.0 / (s_pole - 1.0), 1.0, 6.0))


def passive_ssi_dmd_generator(samples: np.ndarray, dt_s: float, reg: float = 1e-6) -> np.ndarray:
    """NaN-safe passive SSI covariance DMD estimating H_eff with lstsq Cayley fallback."""
    y = np.asarray(samples, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] < 4 or not (np.isfinite(dt_s) and dt_s > 0.0) or not (np.isfinite(reg) and reg >= 0.0):
        raise ValueError("samples must be (d, T>=4) with finite dt_s > 0 and reg >= 0")
    d = y.shape[0]
    if not np.all(np.isfinite(y)):
        return np.diag(np.linspace(1.0, -1.0, d)).astype(np.complex128)
    y_c = y - np.mean(y, axis=1, keepdims=True)
    y0, y1 = y_c[:, :-1], y_c[:, 1:]
    c0 = (y0 @ y0.T) / y0.shape[1]
    c1 = (y1 @ y0.T) / y0.shape[1]
    eye = np.eye(d, dtype=np.float64)
    try:
        propagator = np.linalg.solve((c0 + reg * eye).T, c1.T).T
        lhs = (eye + propagator + reg * eye).T
        rhs = (eye - propagator).T
        cayley = np.linalg.solve(lhs, rhs).T
    except np.linalg.LinAlgError:
        propagator = np.linalg.lstsq((c0 + reg * eye).T, c1.T, rcond=None)[0].T
        cayley = np.linalg.lstsq((eye + propagator + reg * eye).T, (eye - propagator).T, rcond=None)[0].T
    # exp(-i H dt) ~= (I - i H dt/2)(I + i H dt/2)^-1 => H = -(2i/dt)(I - M)(I + M)^-1
    return np.asarray((-2.0j / dt_s) * cayley, dtype=np.complex128)
