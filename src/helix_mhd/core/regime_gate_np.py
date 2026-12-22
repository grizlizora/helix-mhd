"""Pure-NumPy multi-prototype C^1 immune gate, Tikhonov full-rank rescue & context MI."""

from __future__ import annotations

import math

import numpy as np


def _adaptive_coreset(x: np.ndarray, max_proto: int) -> np.ndarray:
    """Deterministic farthest-point sampling starting from point closest to sample mean."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[None, :] if arr.ndim == 1 else arr
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, arr.shape[1] if arr.ndim == 2 else 0), dtype=np.float64)
    fin = arr[np.all(np.isfinite(arr), axis=1)]
    n, cap = fin.shape[0], max(int(max_proto), 1)
    if n <= cap:
        return fin.copy()
    first = int(np.argmin(np.einsum("ij,ij->i", fin - np.mean(fin, axis=0), fin - np.mean(fin, axis=0))))
    chosen, diff = [first], fin - fin[first]
    min_d2 = np.einsum("ij,ij->i", diff, diff)
    min_d2[first] = -1.0
    for _ in range(1, cap):
        nxt = int(np.argmax(min_d2))
        if min_d2[nxt] <= 0.0:
            break
        chosen.append(nxt)
        diff = fin - fin[nxt]
        np.minimum(min_d2, np.einsum("ij,ij->i", diff, diff), out=min_d2)
        min_d2[nxt] = -1.0
    return fin[chosen].copy()


def _loo_ratios(anchors: np.ndarray, support: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Leave-one-out relative energy ratios d_A_loo / (d_A_loo + d_S + eps)."""
    n_a = anchors.shape[0]
    if n_a <= 1 or support.shape[0] == 0:
        return np.zeros(n_a, dtype=np.float64)
    daa = anchors[:, None, :] - anchors[None, :, :]
    d_aa = np.sqrt(np.einsum("ijk,ijk->ij", daa, daa))
    np.fill_diagonal(d_aa, np.inf)
    d_a_loo = np.min(d_aa, axis=1)
    das = anchors[:, None, :] - support[None, :, :]
    d_s = np.min(np.sqrt(np.einsum("ijk,ijk->ij", das, das)), axis=1)
    return np.asarray(d_a_loo / (d_a_loo + d_s + eps), dtype=np.float64)


class MultiProtoImmuneGate:
    """Multi-prototype LOO/MAD-calibrated C^1 smoothstep immune gate (exact 0 on anchors)."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps, self.tau_self, self.tau_novel = float(eps), 0.5, 0.75
        self._anchors = np.zeros((0, 0), dtype=np.float64)
        self._support = np.zeros((0, 0), dtype=np.float64)

    def fit_self_boundary(
        self, anchors: np.ndarray, support: np.ndarray, max_proto: int = 64, k_mad: float = 2.5
    ) -> MultiProtoImmuneGate:
        """Fit anchor/support coresets and calibrate (tau_self, tau_novel) via LOO + MAD."""
        self._anchors = _adaptive_coreset(anchors, max_proto=max_proto)
        self._support = _adaptive_coreset(support, max_proto=max_proto)
        if self._anchors.shape[0] == 0 or self._support.shape[0] == 0:
            self.tau_self, self.tau_novel = 0.5, 0.75
            return self
        r = _loo_ratios(self._anchors, self._support, eps=self.eps)
        med = float(np.median(r))
        mad = float(np.median(np.abs(r - med)))
        self.tau_self = min(0.95, max(med + float(k_mad) * 1.4826 * mad, float(np.max(r))))
        self.tau_novel = max(self.tau_self + 0.05, 0.5 * (self.tau_self + 1.0))
        return self

    def alpha(self, x: np.ndarray) -> np.ndarray:
        """Evaluate C^1 smoothstep gate in [0, 1]; exact 0.0 on anchors and non-finite inputs."""
        arr = np.asarray(x, dtype=np.float64)
        is_1d = arr.ndim == 1
        pts = arr[None, :] if is_1d else arr
        if pts.ndim != 2 or pts.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        out = np.zeros(pts.shape[0], dtype=np.float64)
        fin = np.all(np.isfinite(pts), axis=1)
        if self._anchors.shape[0] == 0 or self._support.shape[0] == 0 or not np.any(fin):
            return np.asarray(out[0], dtype=np.float64) if is_1d else out
        p_ok = pts[fin]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if p_ok.shape[0] == 1:
                da_v, ds_v = self._anchors - p_ok[0], self._support - p_ok[0]
                d_a = math.sqrt(float(np.min(np.einsum("ij,ij->i", da_v, da_v))))
                d_s = math.sqrt(float(np.min(np.einsum("ij,ij->i", ds_v, ds_v))))
                denom = d_a + d_s + self.eps
                rv = (d_a / denom) if (d_a > 1e-12 and math.isfinite(denom) and denom > 0.0) else 0.0
                if math.isfinite(rv) and rv > self.tau_self:
                    u = min(1.0, (rv - self.tau_self) / max(self.tau_novel - self.tau_self, 1e-12))
                    out[fin] = 1.0 if rv >= self.tau_novel else u * u * (3.0 - 2.0 * u)
            else:
                da, ds = p_ok[:, None, :] - self._anchors[None, :, :], p_ok[:, None, :] - self._support[None, :, :]
                d_a_arr = np.sqrt(np.min(np.einsum("ijk,ijk->ij", da, da), axis=1))
                d_s_arr = np.sqrt(np.min(np.einsum("ijk,ijk->ij", ds, ds), axis=1))
                r_arr = d_a_arr / (d_a_arr + d_s_arr + self.eps)
                u_arr = np.clip((r_arr - self.tau_self) / max(self.tau_novel - self.tau_self, 1e-12), 0.0, 1.0)
                vals = np.where(r_arr >= self.tau_novel, 1.0, u_arr * u_arr * (3.0 - 2.0 * u_arr))
                out[fin] = np.where((d_a_arr <= 1e-12) | (~np.isfinite(r_arr)) | (r_arr <= self.tau_self), 0.0, vals)
        return np.asarray(out[0], dtype=np.float64) if is_1d else out


def tikhonov_projector(anchor_basis: np.ndarray, mu: float = 1e-3) -> np.ndarray:
    """Full-rank Tikhonov nullspace rescue projector (I_d + (mu / scale) H^T H)^-1."""
    h = np.asarray(anchor_basis, dtype=np.float64)
    h = h[None, :] if h.ndim == 1 else h
    d = int(h.shape[1]) if h.ndim == 2 else 0
    eye = np.eye(d, dtype=np.float64)
    if d == 0 or not (math.isfinite(mu) and mu > 0.0) or not np.all(np.isfinite(h)):
        return eye
    gram = h.T @ h
    scale = max(float(np.trace(gram)) / max(d, 1), 1e-12)
    return np.asarray(np.linalg.solve(eye + (float(mu) / scale) * gram, eye), dtype=np.float64)


def binary_context_mi(
    errors: np.ndarray, contexts: np.ndarray, err_thresh: float = 0.0, eps: float = 1e-12
) -> tuple[float, bool]:
    """Binary mutual information I(E; C) in nats separating regime shifts from random spikes."""
    e, c = np.asarray(errors, dtype=np.float64).ravel(), np.asarray(contexts, dtype=np.float64).ravel()
    if e.size != c.size or e.size == 0 or not math.isfinite(err_thresh):
        return 0.0, False
    fin = np.isfinite(e) & np.isfinite(c)
    n = int(np.sum(fin))
    if n == 0:
        return 0.0, False
    eb, cb = e[fin] > err_thresh, c[fin] > 0.5
    p_ec = np.array([[np.sum((~eb) & (~cb)), np.sum((~eb) & cb)], [np.sum(eb & (~cb)), np.sum(eb & cb)]], dtype=np.float64) / float(n)
    p_prod = p_ec.sum(axis=1, keepdims=True) @ p_ec.sum(axis=0, keepdims=True)
    nz = p_ec > 0.0
    mi = max(0.0, float(np.sum(p_ec[nz] * np.log(p_ec[nz] / np.maximum(p_prod[nz], eps)))))
    return mi, bool(n >= 4 and mi > 0.15 / max(1.0, math.log(n + 1.0)))
