"""Vector-free Exceptional Point (EP2/EP3/EP4) invariants and Faddeev-LeVerrier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from helix_mhd.layer0.ep_spectroscopy import (
    calibration_free_pole_order,
    passive_ssi_dmd_generator,
)


@dataclass(frozen=True, slots=True)
class EP2Metrics:
    """Exact vector-free 2x2 Petermann factor and normalized EP proximity."""

    petermann_k: float
    kappa_ep: float
    tr_a2_abs: float
    tr_ah_a: float


@dataclass(frozen=True, slots=True)
class EPHighOrderMetrics:
    """Vector-free Faddeev-LeVerrier invariants for 3x3 and 4x4 mode couplings."""

    dim: int
    discriminant: float
    non_normality: float
    nilpotency_ratio: float
    ep_proximity: float


def ep2_trace_invariants(h_eff: np.ndarray, sigma_delta: float = 1e-4) -> EP2Metrics:
    """Exact 2x2 trace identity (~20 FLOPs): K(t) and bounded kappa_EP in [0, 1]."""
    h = np.asarray(h_eff, dtype=np.complex128)
    if h.shape != (2, 2):
        raise ValueError(f"Expected 2x2 matrix, got {h.shape}")
    if not (np.all(np.isfinite(h)) and np.isfinite(sigma_delta)):
        return EP2Metrics(1.0, 1.0, 0.0, 0.0)
    tr_h = h[0, 0] + h[1, 1]
    a = h - (0.5 * tr_h) * np.eye(2, dtype=np.complex128)
    tr_a2 = complex(a[0, 0] * a[0, 0] + a[1, 1] * a[1, 1] + 2.0 * a[0, 1] * a[1, 0])
    tr_a2_abs = float(abs(tr_a2))
    tr_ah_a = float(np.real(np.sum(np.conj(a) * a)))
    # At degenerate scalar H (A == 0), matrix is normal -> Petermann K == 1.0, kappa_EP == 1.0
    if not (np.isfinite(tr_a2_abs) and np.isfinite(tr_ah_a)) or tr_ah_a <= 1e-15:
        return EP2Metrics(1.0, 1.0, 0.0, 0.0)
    petermann_k = max(1.0, 0.5 + tr_ah_a / (2.0 * max(tr_a2_abs, 1e-12)))
    reg = float(np.hypot(tr_a2_abs, sigma_delta))
    kappa_ep = float(np.clip((2.0 * reg) / max(reg + tr_ah_a, 1e-12), 0.0, 1.0))
    return EP2Metrics(petermann_k, kappa_ep, tr_a2_abs, tr_ah_a)


def eberlein_non_normality(mat: np.ndarray) -> float:
    """Vector-free Eberlein departure from normality: ||[A, A^H]||_F / ||A||_F^2."""
    a = np.asarray(mat, dtype=np.complex128)
    if not np.all(np.isfinite(a)):
        return 0.0
    frob = float(np.linalg.norm(a, "fro"))
    if not np.isfinite(frob) or frob <= 1e-15:
        return 0.0
    au = a / frob
    comm = au @ au.conj().T - au.conj().T @ au
    val = float(np.linalg.norm(comm, "fro"))
    return val if np.isfinite(val) else 0.0


def nilpotency_ratio(mat: np.ndarray, order: int | None = None) -> float:
    """Nilpotency ratio kappa_m(A) = ||(A / ||A||_F)^m||_F -> 0 at m-th order EP."""
    a = np.asarray(mat, dtype=np.complex128)
    if not np.all(np.isfinite(a)):
        return 0.0
    m = a.shape[0] if order is None else order
    frob = float(np.linalg.norm(a, "fro"))
    if not np.isfinite(frob) or frob <= 1e-15:
        return 0.0
    val = float(np.linalg.norm(np.linalg.matrix_power(a / frob, m), "fro"))
    return val if np.isfinite(val) else 0.0


def ep_faddeev_leverrier(h_eff: np.ndarray) -> EPHighOrderMetrics:
    """Vector-free 3x3 and 4x4 Faddeev-LeVerrier EP invariants (< 5 us)."""
    h = np.asarray(h_eff, dtype=np.complex128)
    n = h.shape[0]
    if h.ndim != 2 or h.shape[1] != n or n not in (3, 4):
        raise ValueError(f"Expected 3x3 or 4x4 matrix, got {h.shape}")
    if not np.all(np.isfinite(h)):
        return EPHighOrderMetrics(n, 0.0, 0.0, 0.0, 0.0)
    a = h - (np.trace(h) / n) * np.eye(n, dtype=np.complex128)
    frob = float(np.linalg.norm(a, "fro"))
    if not np.isfinite(frob) or frob <= 1e-15:
        return EPHighOrderMetrics(n, 0.0, 0.0, 0.0, 0.0)
    a_norm = a / max(frob, 1e-12)
    a2 = a_norm @ a_norm
    p2 = complex(np.trace(a2))
    a3 = a2 @ a_norm
    p3 = complex(np.trace(a3))
    c2, c1 = -0.5 * p2, -(p3 / 3.0)
    if n == 3:
        disc = float(abs(-4.0 * (c2**3) - 27.0 * (c1**2)))
    else:
        p4 = complex(np.trace(a3 @ a_norm))
        c0 = 0.25 * (0.5 * (p2**2) - p4)
        inv_i = 12.0 * c0 + c2 * c2
        inv_j = 72.0 * c0 * c2 - 2.0 * (c2**3) - 27.0 * (c1**2)
        disc = float(abs((4.0 * (inv_i**3) - (inv_j**2)) / 27.0))
    eta_nn = eberlein_non_normality(a_norm)
    kappa_m = nilpotency_ratio(a_norm, n)
    # Normal degenerate matrix (diabolic point, eta_nn == 0) is NOT an Exceptional Point!
    if eta_nn <= 1e-9:
        ep_prox = 0.0
    else:
        non_norm_gate = eta_nn / (eta_nn + 0.05)
        ep_prox = float(np.clip(non_norm_gate * (1.0 - disc / (disc + 0.05 + 0.5 * eta_nn)), 0.0, 1.0))
    return EPHighOrderMetrics(n, disc, eta_nn, kappa_m, ep_prox)


__all__ = [
    "EP2Metrics",
    "EPHighOrderMetrics",
    "calibration_free_pole_order",
    "eberlein_non_normality",
    "ep2_trace_invariants",
    "ep_faddeev_leverrier",
    "nilpotency_ratio",
    "passive_ssi_dmd_generator",
]
