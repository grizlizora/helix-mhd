"""Pure-NumPy mathematical guards: quintic C^2 switch, Marchenko-Pastur, MondrianHTACI & Schur."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def quintic_c2_switch(x: float, x_max: float) -> float:
    """C^2 quintic switch s(u) = 1 - 10 u^3 + 15 u^4 - 6 u^5 in [0, 1] with s'=s''=0 at 0, 1."""
    if not (math.isfinite(x) and math.isfinite(x_max)):
        return 0.0
    denom = max(abs(float(x_max)), 1e-12)
    u = abs(float(x)) / denom
    if u <= 0.0:
        return 1.0
    if u >= 1.0:
        return 0.0
    s = 1.0 - (u * u * u) * (10.0 - u * (15.0 - 6.0 * u))
    return 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)


def marchenko_pastur_spike(evals: np.ndarray, n_samples: int, margin: float = 1.25) -> tuple[bool, float]:
    """Scale-free RMT spike test: lambda_0 > margin * sigma^2 * (1 + sqrt(d / n))^2."""
    ev = np.asarray(evals, dtype=np.float64).ravel()
    if ev.size < 2 or n_samples <= 0 or not np.all(np.isfinite(ev)):
        return False, 0.0
    s = np.sort(np.maximum(ev, 0.0))[::-1]
    d = s.size
    sigma2 = max(float(np.median(s[1:])), 1e-12)
    edge = 1.0 + math.sqrt(float(d) / float(max(n_samples, 1)))
    lambda_mp = sigma2 * edge * edge
    ratio = float(s[0]) / max(lambda_mp, 1e-12)
    m_val = float(margin) if (math.isfinite(margin) and margin > 0.0) else 1.25
    return bool(s[0] > m_val * lambda_mp), ratio


@dataclass(slots=True)
class MondrianHTACI:
    """Unbiased Horvitz-Thompson Mondrian Adaptive Conformal Inference with O(n) partition quantiles."""

    alpha_target: float = 0.08
    gamma0: float = 0.04
    maxlen: int = 32
    init_q: float = 0.02
    _alphas: dict[str, float] = field(default_factory=dict)
    _scores: dict[str, deque[float]] = field(default_factory=dict)
    _weights: dict[str, deque[float]] = field(default_factory=dict)
    _w_sums: dict[str, list[float]] = field(default_factory=dict)
    _last_q: dict[str, float] = field(default_factory=dict)

    def _ensure_group(self, group: str) -> None:
        if group not in self._scores:
            n_seed = min(16, max(1, self.maxlen))
            self._alphas[group] = self.alpha_target
            self._scores[group] = deque([self.init_q] * n_seed, maxlen=self.maxlen)
            self._weights[group] = deque([1.0] * n_seed, maxlen=self.maxlen)
            self._w_sums[group] = [float(n_seed), float(n_seed)]
            self._last_q[group] = self.init_q

    def alpha(self, group: str = "default") -> float:
        return self._alphas.get(group, self.alpha_target)

    def last_q(self, group: str = "default") -> float:
        return self._last_q.get(group, self.init_q)

    def quantile(self, group: str = "default") -> float:
        """Exact finite-sample conformal quantile (O(n) np.partition for n > 24, fast scalar sort for tiny n)."""
        buf = self._scores.get(group)
        if not buf:
            return self.init_q
        n = len(buf)
        a_t = self._alphas.get(group, self.alpha_target)
        k = min(n, max(1, math.ceil((n + 1) * (1.0 - a_t))))
        if n <= 24:
            return sorted(buf)[k - 1]
        arr = np.fromiter(buf, dtype=np.float64, count=n)
        return float(np.partition(arr, k - 1)[k - 1])

    def update(
        self, residual: float, group: str = "default", observed: bool = True, propensity: float = 1.0
    ) -> float:
        """Unbiased HT-weighted Mondrian ACI step with O(1) ESS-adaptive step size."""
        scores = self._scores.get(group)
        if scores is None:
            self._ensure_group(group)
            scores = self._scores[group]
        obs = bool(observed) and math.isfinite(residual)
        w_ht = (1.0 / max(float(propensity) if math.isfinite(propensity) else 1.0, 0.05)) if obs else 0.0
        w_buf, ws = self._weights[group], self._w_sums[group]
        if len(w_buf) == self.maxlen:
            old = w_buf[0]
            ws[0], ws[1] = max(0.0, ws[0] - old), max(0.0, ws[1] - old * old)
        w_buf.append(w_ht)
        ws[0], ws[1] = ws[0] + w_ht, ws[1] + w_ht * w_ht
        ess_r = (ws[0] * ws[0]) / (len(w_buf) * ws[1]) if ws[1] > 1e-12 else 0.1
        gamma_t = min(0.15, max(0.008, self.gamma0 * math.sqrt(max(ess_r, 0.1))))
        err_t = (1.0 if abs(float(residual)) > self._last_q[group] else 0.0) if obs else 0.0
        a_t = min(0.999, max(0.001, self._alphas[group] + gamma_t * (self.alpha_target - w_ht * err_t)))
        self._alphas[group] = a_t
        if obs:
            scores.append(abs(float(residual)))
        n = len(scores)
        k = min(n, max(1, math.ceil((n + 1) * (1.0 - a_t))))
        q_new = sorted(scores)[k - 1] if n <= 24 else float(np.partition(np.fromiter(scores, dtype=np.float64, count=n), k - 1)[k - 1])
        self._last_q[group] = q_new
        return q_new


def _gauss_entropy(mat: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(mat)
    s_val, ld_val = float(sign), float(logdet)
    return float(0.5 * (int(mat.shape[0]) * math.log(2.0 * math.pi * math.e) + ld_val)) if (s_val > 0.0 and math.isfinite(ld_val)) else 0.0


def schur_residual_entropy(cov: np.ndarray, inv_dim: int) -> tuple[float, float]:
    """Conditional Gaussian entropy H(P|R) via Schur complement S = S_pp - S_pr S_rr^-1 S_rp."""
    c = np.asarray(cov, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.all(np.isfinite(c)):
        return 0.0, 0.0
    d = c.shape[0]
    if inv_dim <= 0 or inv_dim >= d:
        raise ValueError(f"inv_dim must satisfy 1 <= inv_dim < {d}, got {inv_dim}")
    c_sym = 0.5 * (c + c.T) + 1e-9 * np.eye(d, dtype=np.float64)
    s_rr, s_rp, s_pp = c_sym[:inv_dim, :inv_dim], c_sym[:inv_dim, inv_dim:], c_sym[inv_dim:, inv_dim:]
    s_cond = s_pp - s_rp.T @ np.linalg.solve(s_rr, s_rp)
    s_cond = 0.5 * (s_cond + s_cond.T)
    h_tot, h_inv, h_cond = _gauss_entropy(c_sym), _gauss_entropy(s_rr), _gauss_entropy(s_cond)
    return h_cond, abs(h_tot - (h_inv + h_cond))
