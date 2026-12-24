"""Pure-NumPy FP64 2D IR optical-ambiguity guards (Gram tau, WFR, 2D PGA, quorum, T^2 origin)."""

from __future__ import annotations

import math

import numpy as np


def single_gram_tau_mat(patch_2d: np.ndarray) -> float:
    """Single-Gram matrix structure score tau_mat in [0, 1] (zero on glare/fog/diagonal noise)."""
    m = np.asarray(patch_2d, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] < 2 or m.shape[1] < 2:
        return 0.0
    mc = np.where(np.isfinite(m), m, 0.0)
    s_max = float(np.max(np.abs(mc)))
    if not math.isfinite(s_max) or s_max <= 1e-300:
        return 0.0
    a0 = (mc / s_max) @ (mc / s_max).T
    tr1, frob2 = float(np.trace(a0)), float(np.sum(a0 * a0))
    if not (math.isfinite(tr1) and math.isfinite(frob2)) or tr1 <= 1e-15 or frob2 <= 1e-30:
        return 0.0
    n, r_eff = float(a0.shape[0]), (tr1 * tr1) / frob2
    off2 = max(0.0, frob2 - float(np.sum(np.diag(a0) ** 2)))
    phi_r = 0.0 if (r_eff - 1.0) <= 1e-12 else min(1.0, (r_eff - 1.0) / 1.5)
    phi_a = 0.0 if (1.0 - r_eff / n) <= 1e-12 else min(1.0, (1.0 - r_eff / n) * 1.5)
    phi_c = 0.0 if (off2 / frob2) <= 1e-12 else min(1.0, off2 / frob2)
    return float((phi_r * phi_a * phi_c) ** (1.0 / 3.0))


def _lse(mat: np.ndarray, axis: int) -> np.ndarray:
    ms = np.where(np.isfinite(m := np.max(mat, axis=axis, keepdims=True)), m, 0.0)
    return np.asarray(ms.squeeze(axis) + np.log(np.maximum(np.sum(np.exp(mat - ms), axis=axis), 1e-300)), dtype=np.float64)


def _unbalanced_ot(a: np.ndarray, b: np.ndarray, cost: np.ndarray, eps: float, n_iter: int) -> float:
    rho, inv_eps = 1.0 / (1.0 + eps), 1.0 / eps
    la, lb = np.log(np.maximum(a, 1e-300)), np.log(np.maximum(b, 1e-300))
    f, g = np.zeros_like(a), np.zeros_like(b)
    for _ in range(max(int(n_iter), 1)):
        f = -rho * eps * _lse((g[None, :] - cost) * inv_eps + lb[None, :], axis=1)
        g = -rho * eps * _lse((f[:, None] - cost) * inv_eps + la[:, None], axis=0)
    pi = np.exp(np.clip((f[:, None] + g[None, :] - cost) * inv_eps, -60.0, 40.0)) * (a[:, None] * b[None, :])
    pa, pb = np.sum(pi, axis=1), np.sum(pi, axis=0)
    kl_a = float(np.sum(pa * np.log(np.maximum(pa, 1e-300) / np.maximum(a, 1e-300)) - pa + a))
    kl_b = float(np.sum(pb * np.log(np.maximum(pb, 1e-300) / np.maximum(b, 1e-300)) - pb + b))
    return float(np.sum(pi * cost) + kl_a + kl_b)


def unbalanced_wfr_patches(
    a_grid: np.ndarray, b_grid: np.ndarray, eps: float = 0.1, n_iter: int = 6
) -> float:
    """Pure-NumPy log-domain Sinkhorn-debiased Unbalanced WFR distance with exact WFR(a,a)==0."""
    ag, bg = np.asarray(a_grid, dtype=np.float64), np.asarray(b_grid, dtype=np.float64)
    if ag.shape != bg.shape or ag.ndim != 2 or ag.size == 0:
        return 0.0
    a = np.maximum(np.where(np.isfinite(ag), ag, 0.0), 0.0).ravel()
    b = np.maximum(np.where(np.isfinite(bg), bg, 0.0), 0.0).ravel()
    if np.array_equal(a, b) or not math.isfinite(g_max := max(float(np.max(a)), float(np.max(b)))) or g_max <= 1e-300:
        return 0.0
    a, b = a / g_max, b / g_max
    ys, xs = np.meshgrid(np.linspace(0.0, 1.0, ag.shape[0]), np.linspace(0.0, 1.0, ag.shape[1]), indexing="ij")
    pts = np.column_stack([ys.ravel(), xs.ravel()])
    cost = np.einsum("ijk,ijk->ij", pts[:, None, :] - pts[None, :, :], pts[:, None, :] - pts[None, :, :])
    e = max(float(eps), 1e-3) if math.isfinite(eps) else 0.1
    val = _unbalanced_ot(a, b, cost, e, n_iter) - 0.5 * (_unbalanced_ot(a, a, cost, e, n_iter) + _unbalanced_ot(b, b, cost, e, n_iter))
    return float(max(0.0, val)) if math.isfinite(val) else 0.0


def _pose_to_motor(pose: tuple[float, float, float]) -> tuple[float, float, float, float]:
    x, y, th = pose
    c, s = math.cos(0.5 * th), math.sin(0.5 * th)
    m0, m1, m2, m3 = c, s, -0.5 * (x * c + y * s), -0.5 * (y * c - x * s)
    nrm = math.hypot(m0, m1)
    if nrm <= 1e-15:
        return 1.0, 0.0, 0.0, 0.0
    m0, m1, m2, m3 = m0 / nrm, m1 / nrm, m2 / nrm, m3 / nrm
    return (-m0, -m1, -m2, -m3) if m0 < 0.0 else (m0, m1, m2, m3)


def pga2d_motor_lie_residual(
    pose_obs: tuple[float, float, float], pose_pred: tuple[float, float, float]
) -> float:
    """Exact 2D PGA Cl(2,0,1) left-invariant Lie residual ||log(M_obs~ M_pred)||_2^2."""
    if not all(math.isfinite(v) for v in (*pose_obs, *pose_pred)):
        return 0.0
    (sa, ba, xa, ya), (sb, bb, xb, yb) = _pose_to_motor(pose_obs), _pose_to_motor(pose_pred)
    ba, xa, ya = -ba, -xa, -ya
    s, b, rx, ry = sa * sb - ba * bb, sa * bb + ba * sb, sa * xb + xa * sb + ba * yb - ya * bb, sa * yb + ya * sb - ba * xb + xa * bb
    if (nrm := math.hypot(s, b)) <= 1e-15:
        return 0.0
    s, b, rx, ry = (s / nrm, b / nrm, rx / nrm, ry / nrm)
    s, b, rx, ry = (-s, -b, -rx, -ry) if s < 0.0 else (s, b, rx, ry)
    phi = math.atan2(b, s)
    ratio = 1.0 if abs(phi) < 1e-6 else phi / math.sin(phi)
    d_t = math.hypot(ratio * rx, ratio * ry)
    if not (math.isfinite(phi) and math.isfinite(d_t)):
        return 0.0
    val = 1e300 if d_t > 1e150 else (phi * phi + d_t * d_t)
    return float(val) if math.isfinite(val) else 1e300


def boundary_split_quorum(score_a: float, score_b: float, delta: float = 0.10) -> tuple[bool, bool]:
    """Sign-safe +/-delta additive boundary quorum flagging 50/50 and zero/negative ties."""
    if not all(math.isfinite(v) for v in (score_a, score_b, delta)):
        return False, False
    margin = max(0.0, min(0.5, float(delta))) * max(abs(score_a), abs(score_b), 1e-12)
    return bool(score_a >= score_b), bool(((score_a - margin) > score_b) == ((score_a + margin) > score_b))


def circular_floating_origin_t2(
    phi: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float]:
    """k=1 circular-mean floating origin on T^2 with deterministic lex-min fallback at R<=1e-6."""
    p, t = np.asarray(phi, dtype=np.float64).ravel(), np.asarray(theta, dtype=np.float64).ravel()
    w = np.ones(p.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if p.size != t.size or w.size != p.size or p.size == 0:
        return 0.0, 0.0
    fin = np.isfinite(p) & np.isfinite(t) & np.isfinite(w) & (w >= 0.0)
    if not np.any(fin):
        return 0.0, 0.0
    pf, tf, wf = p[fin], t[fin], w[fin]
    w_sum = float(np.sum(wf))
    if w_sum <= 1e-15:
        wf, w_sum = np.ones_like(pf), float(pf.size)
    two_pi = 2.0 * math.pi
    pw, tw = np.mod(pf, two_pi), np.mod(tf, two_pi)
    lex_idx = int(np.lexsort((tw, pw))[0])
    cp, sp = float(np.sum(wf * np.cos(pw))), float(np.sum(wf * np.sin(pw)))
    ct, st = float(np.sum(wf * np.cos(tw))), float(np.sum(wf * np.sin(tw)))
    phi0 = (math.atan2(sp, cp) % two_pi) if (math.hypot(cp, sp) / w_sum > 1e-6) else float(pw[lex_idx])
    th0 = (math.atan2(st, ct) % two_pi) if (math.hypot(ct, st) / w_sum > 1e-6) else float(tw[lex_idx])
    return float(phi0), float(th0)
