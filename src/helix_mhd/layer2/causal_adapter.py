"""Signed CausalBivectorSurgery, C1 ImmuneRegimeGate, SVD CoWFastLinear, NaN-safe SPRT."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from helix_mhd.core.regime_gate_np import binary_context_mi, tikhonov_projector


class CausalBivectorSurgery:
    """Signed directed structural causal graph separating NBI heating from rotation torque."""

    def __init__(self, adjacency: np.ndarray | None = None) -> None:
        if adjacency is None:
            w_mat = np.array(
                [
                    [0.0, 0.45, 0.55, 0.0, 0.0], [0.0, 0.0, -0.10, 0.002, 0.0],
                    [0.0, 0.0, 0.0, -0.0035, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -0.003, 0.0],
                ],
                dtype=np.float64,
            )
        else:
            w_mat = np.asarray(adjacency, dtype=np.float64)
        if w_mat.ndim != 2 or w_mat.shape[0] != w_mat.shape[1]:
            raise ValueError("Causal adjacency matrix must be square")
        self.adjacency = w_mat.copy()
        self.bivector = 0.5 * (w_mat - w_mat.T)
        # Precompute exact interventional propagation vectors (I - W_surg^T)^+ e_i
        n = w_mat.shape[0]
        eye = np.eye(n, dtype=np.float64)
        self._prop = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            w_surg = w_mat.copy()
            w_surg[:, i] = 0.0
            self._prop[i] = np.linalg.lstsq(eye - w_surg.T, eye[:, i], rcond=None)[0]

    def do_surgery(
        self, state_vec: np.ndarray, intervention_idx: int, target_val: float
    ) -> np.ndarray:
        """Graph surgery do(X_i = v): zero incoming column W[:, i] and solve (I - W^T) dx = e_i dv."""
        x = np.asarray(state_vec, dtype=np.float64)
        n = self.adjacency.shape[0]
        if x.size != n or not (0 <= intervention_idx < n):
            raise ValueError("Invalid state dimension or intervention index")
        if not (np.all(np.isfinite(x)) and math.isfinite(target_val)):
            raise ValueError("Non-finite input to do_surgery")
        out = x + self._prop[intervention_idx] * (target_val - float(x[intervention_idx]))
        out[intervention_idx] = target_val
        return np.asarray(out, dtype=np.float64)


def immune_regime_gate_c1(distance: float, d_safe: float = 0.25, d_novel: float = 1.0) -> float:
    """Smooth C^1 Hermite ImmuneRegimeGate in [0, 1] (NaN returns conservative 0.0)."""
    if d_novel <= d_safe:
        raise ValueError("d_novel must exceed d_safe")
    if not math.isfinite(distance):
        return 0.0
    if distance <= d_safe:
        return 0.0
    if distance >= d_novel:
        return 1.0
    t = (distance - d_safe) / (d_novel - d_safe)
    return float(t * t * (3.0 - 2.0 * t))


class CoWFastLinear:
    """Nullspace-projected online linear adapter via rank-revealing SVD (zero anchor drift)."""

    def __init__(
        self, weights: np.ndarray, anchor_basis: np.ndarray, tol: float = 1e-10, tikhonov_mu: float = 0.0
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64).copy()
        basis = np.asarray(anchor_basis, dtype=np.float64)
        _, svals, vt = np.linalg.svd(basis, full_matrices=False)
        rank = int(np.sum(svals > tol * max(float(svals[0]) if svals.size else 1.0, 1.0)))
        self._v_r = vt[:rank]  # orthonormal rows spanning exact anchor row-space
        self._tikh = tikhonov_projector(basis, mu=tikhonov_mu) if (tikhonov_mu > 0.0 and rank >= basis.shape[1]) else None

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.weights @ np.asarray(x, dtype=np.float64), dtype=np.float64)

    def adapt_nullspace(self, x: np.ndarray, error: np.ndarray, lr: float = 0.05) -> np.ndarray:
        """Apply Copy-on-Write orthogonal (or Tikhonov full-rank rescue) gradient step."""
        x_vec = np.asarray(x, dtype=np.float64)
        e_vec = np.asarray(error, dtype=np.float64)
        if not (np.all(np.isfinite(x_vec)) and np.all(np.isfinite(e_vec))):
            return np.zeros_like(self.weights)
        grad = np.outer(e_vec, x_vec)
        grad_perp = np.asarray(
            grad @ self._tikh if self._tikh is not None else (grad - (grad @ self._v_r.T) @ self._v_r if self._v_r.size else grad),
            dtype=np.float64,
        )
        self.weights = self.weights + lr * grad_perp
        return grad_perp


@dataclass(slots=True)
class SprtChannelMonitor:
    """Sequential Probability Ratio Test (SPRT) flagging non-finite residuals as faulted."""

    sigma0: float = 0.05
    mu_fault: float = 0.25
    threshold: float = 4.5
    llr: float = 0.0
    faulted: bool = False

    def update(self, residual: float) -> bool:
        if not math.isfinite(residual):
            self.llr = self.threshold
            self.faulted = True
            return True
        inc = (self.mu_fault / (self.sigma0**2)) * (abs(residual) - 0.5 * self.mu_fault)
        self.llr = max(0.0, self.llr + inc)
        self.faulted = self.llr >= self.threshold
        return self.faulted

    def is_regime_shift(
        self, errors: np.ndarray, contexts: np.ndarray, err_thresh: float | None = None
    ) -> tuple[float, bool]:
        """Distinguish true context-correlated regime shifts from random spikes via binary MI."""
        return binary_context_mi(errors, contexts, self.mu_fault if err_thresh is None else err_thresh)


def adaptive_knee_horizon(
    chaos_score: float, h_min: int = 3, h_max: int = 20, knee: float = 0.35
) -> int:
    """Dynamically contract lookahead horizon in chaotic zones (NaN -> conservative h_min)."""
    if not math.isfinite(chaos_score):
        return int(h_min)
    c = 0.0 if chaos_score < 0.0 else (2.0 if chaos_score > 2.0 else float(chaos_score))
    ratio = 1.0 / (1.0 + (c / max(knee, 1e-3)) ** 2)
    return int(round(h_min + (h_max - h_min) * ratio))
