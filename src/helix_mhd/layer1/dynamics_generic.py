"""Tao 5-stage symplectic gauge step (with Lorentz force), GENERIC, and BAOAB-rRESPA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class GenericStepResult:
    """Result of one GENERIC metriplectic step verifying dE ~= 0 and dS >= 0."""

    state: np.ndarray
    delta_energy: float
    delta_entropy: float


def _gauge_jacobian(
    q: np.ndarray,
    gauge_a: Callable[[np.ndarray], np.ndarray],
    eps: float = 1e-6,
) -> np.ndarray:
    """Central-difference Jacobian J_ij = dA_i / dq_j for magnetic Lorentz force."""
    n = q.size
    jac = np.empty((n, n), dtype=np.float64)
    for j in range(n):
        dq = np.zeros(n, dtype=np.float64)
        dq[j] = eps
        jac[:, j] = (gauge_a(q + dq) - gauge_a(q - dq)) / (2.0 * eps)
    return jac


def tao_symplectic_gauge_step(
    q: np.ndarray,
    p: np.ndarray,
    dt: float,
    grad_v: Callable[[np.ndarray], np.ndarray],
    gauge_a: Callable[[np.ndarray], np.ndarray],
    omega_bind: float = 20.0,
    jacobian_a: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tao (2016) explicit 5-stage symplectic step for H=0.5|p-A(q)|^2 + V(q) with Lorentz force."""
    x = np.asarray(q, dtype=np.float64).copy()
    y = np.asarray(p, dtype=np.float64).copy()
    xc, yc = x.copy(), y.copy()
    half = 0.5 * dt

    def _grad_h(qa: np.ndarray, pa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vel = pa - gauge_a(qa)
        j_a = _gauge_jacobian(qa, gauge_a) if jacobian_a is None else jacobian_a(qa)
        # dH/dq = grad_V(q) - J_A(q)^T * (p - A(q)); dH/dp = p - A(q)
        return grad_v(qa) - j_a.T @ vel, vel

    def _phi_a(qa: np.ndarray, pa: np.ndarray, xb: np.ndarray, yb: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        dq_h, dp_h = _grad_h(qa, yb)
        return pa - h * dq_h, xb + h * dp_h

    def _phi_b(qa: np.ndarray, pa: np.ndarray, xb: np.ndarray, yb: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        dq_h, dp_h = _grad_h(xb, pa)
        return qa + h * dp_h, yb - h * dq_h

    # Symmetric Strang composition: phi_A(dt/2) o phi_B(dt/2) o phi_C(dt) o phi_B(dt/2) o phi_A(dt/2)
    y, xc = _phi_a(x, y, xc, yc, half)
    x, yc = _phi_b(x, y, xc, yc, half)
    ang = 2.0 * omega_bind * dt
    c_a, s_a = float(np.cos(ang)), float(np.sin(ang))
    dx, dy = 0.5 * (x - xc), 0.5 * (y - yc)
    mx, my = 0.5 * (x + xc), 0.5 * (y + yc)
    x, y = mx + c_a * dx + s_a * dy, my - s_a * dx + c_a * dy
    xc, yc = mx - c_a * dx - s_a * dy, my + s_a * dx - c_a * dy
    x, yc = _phi_b(x, y, xc, yc, half)
    y, xc = _phi_a(x, y, xc, yc, half)
    return 0.5 * (x + xc), 0.5 * (y + yc)


def generic_metriplectic_step(
    state: np.ndarray, dt: float, gamma_diss: float = 0.08, omega_ham: float = 1.5
) -> GenericStepResult:
    """Implicit-midpoint GENERIC step on (q_mag, p_mag, s_th) with exact dE=0, dS>=0."""
    x0 = np.asarray(state, dtype=np.float64)
    if x0.shape != (3,):
        raise ValueError("GENERIC state must be 3D: [q_mag, p_mag, s_th]")
    t0 = 1.0

    def _energy(x: np.ndarray) -> float:
        return float(0.5 * (x[0] * x[0] + x[1] * x[1]) + t0 * np.exp(np.clip(x[2], -20.0, 20.0)))

    def _rhs(x: np.ndarray) -> np.ndarray:
        q_m, p_m, s_th = float(x[0]), float(x[1]), float(x[2])
        temp = float(t0 * np.exp(np.clip(s_th, -20.0, 20.0)))
        ham = np.array([omega_ham * p_m, -omega_ham * q_m, 0.0], dtype=np.float64)
        diss = np.array(
            [-gamma_diss * q_m, -gamma_diss * p_m, gamma_diss * (q_m * q_m + p_m * p_m) / temp],
            dtype=np.float64,
        )
        return ham + diss

    x_next = x0 + dt * _rhs(x0)
    for _ in range(8):
        x_next = x0 + dt * _rhs(0.5 * (x0 + x_next))
    e0 = _energy(x0)
    rem_th = max(e0 - 0.5 * (x_next[0] * x_next[0] + x_next[1] * x_next[1]), 1e-12)
    x_next[2] = float(np.log(rem_th / t0))
    return GenericStepResult(x_next, _energy(x_next) - e0, float(x_next[2] - x0[2]))


def baoab_rrespa_step(
    slow_state: np.ndarray,
    fast_q: np.ndarray,
    fast_p: np.ndarray,
    dt_slow: float,
    n_fast: int,
    slow_drift: Callable[[np.ndarray, np.ndarray], np.ndarray],
    fast_force: Callable[[np.ndarray, np.ndarray], np.ndarray],
    damping: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-timescale BAOAB-rRESPA splitting slow transport from fast MHD modes."""
    if n_fast < 1:
        raise ValueError("n_fast must be >= 1")
    dt_f = dt_slow / n_fast
    decay = float(np.exp(-damping * dt_f))
    s = np.asarray(slow_state, dtype=np.float64).copy()
    q = np.asarray(fast_q, dtype=np.float64).copy()
    p = np.asarray(fast_p, dtype=np.float64).copy()
    s = s + 0.5 * dt_slow * slow_drift(s, q)
    for _ in range(n_fast):
        p = p + 0.5 * dt_f * fast_force(q, s)
        q = q + 0.5 * dt_f * p
        p = decay * p
        q = q + 0.5 * dt_f * p
        p = p + 0.5 * dt_f * fast_force(q, s)
    s = s + 0.5 * dt_slow * slow_drift(s, q)
    return s, q, p
