"""SPD-guaranteed UKF-Joseph filter (jepa/jsp_core) and 50/50-safe Sheaf Laplacian quorum."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SheafFusionResult:
    """Multi-sensor sheaf consistency score, fused estimate, and quarantined indices."""

    fused_value: float
    sheaf_energy: float
    quarantined: tuple[int, ...]
    quorum_valid: bool


class UKFJosephFilter:
    """Positive-weight UKF with SPD eigenvalue-floor fallback, exact Joseph update, obs_mask."""

    def __init__(
        self, x0: np.ndarray, p0: np.ndarray, q_cov: np.ndarray, r_cov: np.ndarray,
        alpha: float = 1.0, beta: float = 0.0,
    ) -> None:
        self.x = np.asarray(x0, dtype=np.float64).copy()
        self.p = np.asarray(p0, dtype=np.float64).copy()
        self.q = np.asarray(q_cov, dtype=np.float64).copy()
        self.r = np.asarray(r_cov, dtype=np.float64).copy()
        self._n = self.x.size
        self._eye_n = np.eye(self._n, dtype=np.float64)
        kappa = 1.0  # Guarantees wc[0] >= 0 => predicted covariance always PSD
        self._lam = alpha * alpha * (self._n + kappa) - self._n
        denom = max(self._n + self._lam, 1e-6)
        self._gamma = float(np.sqrt(denom))
        self._wm = np.full(2 * self._n + 1, 0.5 / denom, dtype=np.float64)
        self._wc = self._wm.copy()
        self._wm[0] = self._lam / denom
        self._wc[0] = max(0.0, self._lam / denom + (1.0 - alpha * alpha + beta))

    def _sigma_points(self) -> np.ndarray:
        sym_p = 0.5 * (self.p + self.p.T) + 1e-9 * self._eye_n
        try:
            chol = np.linalg.cholesky(sym_p)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(sym_p)
            safe_eigs = np.maximum(eigvals, 1e-9)
            self.p = (eigvecs * safe_eigs[None, :]) @ eigvecs.T
            chol = eigvecs * np.sqrt(safe_eigs)[None, :]
        scaled = (self._gamma * chol).T
        pts = np.empty((2 * self._n + 1, self._n), dtype=np.float64)
        pts[0] = self.x
        pts[1 : self._n + 1] = self.x[None, :] + scaled
        pts[self._n + 1 :] = self.x[None, :] - scaled
        return pts

    def predict(self, f_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self.predict_batch(lambda pts: np.vstack([f_fn(pt) for pt in pts]))

    def predict_batch(self, f_batch: Callable[[np.ndarray], np.ndarray]) -> None:
        """Vectorized batch sigma-point prediction keeping P strictly symmetric PSD."""
        prop = f_batch(self._sigma_points())
        if not np.all(np.isfinite(prop)):
            return
        x_pred = self._wm @ prop
        diff = prop - x_pred[None, :]
        p_pred = (diff.T * self._wc[None, :]) @ diff + self.q
        self.x, self.p = x_pred, 0.5 * (p_pred + p_pred.T)

    def update(
        self, z: np.ndarray, h_mat: np.ndarray, obs_mask: np.ndarray | None = None, adapt_rate: float = 0.12,
    ) -> np.ndarray:
        """Exact Joseph form P_new = (I-KH)P(I-KH)^T + K R_eff K^T with obs_mask & NaN guard."""
        z_arr = np.asarray(z, dtype=np.float64)
        base_mask = np.ones(z_arr.size, dtype=bool) if obs_mask is None else np.asarray(obs_mask, bool)
        mask = base_mask & np.isfinite(z_arr)
        if not np.any(mask):
            return np.zeros(0, dtype=np.float64)
        hm, zm, rm = np.asarray(h_mat, dtype=np.float64)[mask], z_arr[mask], self.r[np.ix_(mask, mask)]
        innov = zm - hm @ self.x
        eye_m = np.eye(zm.size, dtype=np.float64)
        s_nom = hm @ self.p @ hm.T + rm
        nis = float(innov @ np.linalg.solve(s_nom + 1e-9 * eye_m, innov)) / zm.size
        r_eff = rm * float(np.clip(1.0 + adapt_rate * max(nis - 1.0, 0.0), 1.0, 12.0))
        s_mat = hm @ self.p @ hm.T + r_eff
        k_gain = np.linalg.solve(s_mat + 1e-9 * eye_m, hm @ self.p).T
        self.x = self.x + k_gain @ innov
        i_kh = self._eye_n - k_gain @ hm
        p_new = i_kh @ self.p @ i_kh.T + k_gain @ r_eff @ k_gain.T
        self.p = 0.5 * (p_new + p_new.T)
        return np.asarray(innov, dtype=np.float64)


class SheafLaplacianFuser:
    """Sheaf Laplacian x^T L_F x consistency check rejecting 50/50 split attacks."""

    def __init__(self, weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)) -> None:
        self._weights = np.asarray(weights, dtype=np.float64)
        n = self._weights.size
        if n <= 1:
            self._laplacian = np.zeros((n, n), dtype=np.float64)
        else:
            lap = np.full((n, n), -1.0 / (n - 1), dtype=np.float64)
            np.fill_diagonal(lap, 1.0)
            self._laplacian = lap

    def fuse(self, readings: np.ndarray, expected_scale: float = 0.05) -> SheafFusionResult:
        x = np.asarray(readings, dtype=np.float64)
        if x.size != self._weights.size:
            raise ValueError(f"Expected {self._weights.size} sensors, got {x.size}")
        finite_mask = np.isfinite(x)
        if not np.any(finite_mask):
            return SheafFusionResult(0.0, 0.0, tuple(range(x.size)), False)
        med = float(np.nanmedian(x))
        x_clean = np.where(finite_mask, x, med)
        sheaf_energy = float(x_clean @ self._laplacian @ x_clean)
        scale = float(expected_scale) if (np.isfinite(expected_scale) and expected_scale > 0.0) else 0.05
        mad = max(float(np.nanmedian(np.abs(x[finite_mask] - med))) * 1.4826, scale)
        quarantined = tuple(int(i) for i in range(x.size) if (not finite_mask[i]) or (abs(x[i] - med) / mad > 3.5))
        valid_idx = [i for i in range(x.size) if i not in quarantined]
        min_quorum = 1 if x.size == 1 else max(2, (x.size + 1) // 2)
        if len(valid_idx) >= min_quorum:
            valid_vals = x[valid_idx]
            spread = float(np.max(valid_vals) - np.min(valid_vals))
            quorum_valid = spread <= max(6.0 * scale, 0.35 * max(abs(med), 1e-6))
            w_sub = self._weights[valid_idx]
            fused = float(np.sum(w_sub * valid_vals) / np.sum(w_sub))
        else:
            quorum_valid, fused = False, med
        return SheafFusionResult(fused, sheaf_energy, quarantined, quorum_valid)
