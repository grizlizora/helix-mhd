"""Pure-NumPy FP64 hybrid precursor guards (ELM split, collapse triad, CUSUM, Landau, Frenet)."""

from __future__ import annotations

import math

import numpy as np


def probe_outlier_split(
    x: np.ndarray, kappa: float = 12.0, alpha_max: float = 0.02
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Dual-condition heavy-tail gate returning exact energy-preserving (x_smooth, x_out, active)."""
    clean = np.where(np.isfinite(x := np.asarray(x, dtype=np.float64)), x, 0.0)
    if clean.size == 0:
        return clean.copy(), np.zeros_like(clean), False
    abs_x = np.abs(clean)
    q95, q_max = float(np.percentile(abs_x, 95.0)), float(np.max(abs_x))
    alpha_hat = float(np.mean(abs_x > (2.0 * q95 if q95 > 0.0 else 0.0)))
    if ((q_max > float(kappa) * q95) if q95 > 0.0 else (q_max > 0.0)) and alpha_hat <= float(alpha_max):
        xs = np.clip(clean, -2.0 * q95, 2.0 * q95)
        return np.asarray(xs, dtype=np.float64), np.asarray(clean - xs, dtype=np.float64), True
    return clean.copy(), np.zeros_like(clean), False


def global_collapse_triad(window_2d: np.ndarray, dt_s: float = 0.002) -> dict[str, float]:
    """Scale-free global collapse index combining IPR, centered RankMe, and detrended lag-1 CSD."""
    dt = float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002
    x = np.asarray(window_2d, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 2:
        return {"ipr": 1.0, "rank_eff": 1.0, "rho1": 1e-4, "tau_csd": -dt / math.log(1e-4), "c_global": 0.0}
    xc = np.where(np.isfinite(x), x, 0.0)
    s_raw = float(np.max(np.abs(xc)))
    xc = (xc / s_raw) if (math.isfinite(s_raw) and s_raw > 1e-300) else np.zeros_like(xc)
    xc = xc - np.mean(xc, axis=0, keepdims=True)
    s_max = float(np.max(np.abs(xc)))
    if not math.isfinite(s_max) or s_max <= 1e-15:
        return {"ipr": 1.0, "rank_eff": 1.0, "rho1": 1e-4, "tau_csd": -dt / math.log(1e-4), "c_global": 0.0}
    u, s, vt = np.linalg.svd(xc / s_max, full_matrices=False)
    s_sum = float(np.sum(s))
    if s.size == 0 or not math.isfinite(s_sum) or s_sum <= 1e-15:
        return {"ipr": 1.0, "rank_eff": 1.0, "rho1": 1e-4, "tau_csd": -dt / math.log(1e-4), "c_global": 0.0}
    t_len, m = int(xc.shape[0]), int(xc.shape[1])
    ipr = float(np.clip(float(np.sum(vt[0] ** 4)), 1.0 / m, 1.0))
    p_pos = (s / s_sum)[(s / s_sum) > 1e-15]
    rank_eff = float(np.clip(math.exp(-float(np.sum(p_pos * np.log(p_pos)))), 1.0, float(min(t_len, m))))
    pc, t_ax = u[:, 0] * float(s[0]), np.arange(t_len, dtype=np.float64) - 0.5 * (t_len - 1)
    if not (math.isfinite(tr := float(np.dot(t_ax, t_ax))) and tr > 0.0):
        tr = 1.0
    det = pc - ((float(np.dot(t_ax, pc)) / tr) * t_ax + float(np.mean(pc)))
    a, b = det[:-1] - float(np.mean(det[:-1])), det[1:] - float(np.mean(det[1:]))
    nrm = float(np.linalg.norm(a) * np.linalg.norm(b))
    rho1 = float(np.clip(float(np.dot(a, b)) / nrm if nrm > 1e-15 else 1e-4, 1e-4, 0.9999))
    return {"ipr": ipr, "rank_eff": rank_eff, "rho1": rho1, "tau_csd": float(-dt / math.log(rho1)), "c_global": float(np.clip((1.0 - ipr) * (1.0 / rank_eff) * rho1, 0.0, 1.0))}


def anti_latch_cusum_step(
    x: float, mu: float, mad: float, s_prev: float, k: float = 0.5, h: float = 5.0
) -> tuple[float, bool]:
    """Scale-relative MAD CUSUM with asymmetric decay eliminating post-ELM latch-up."""
    sp = float(s_prev) if math.isfinite(s_prev) else 0.0
    if not all(math.isfinite(v) for v in (x, mu, mad, s_prev, k, h)) or h <= 0.0:
        return sp, False
    z = max(-20.0, min(20.0, (x - mu) / max(1.4826 * abs(mad), 1e-9)))
    s_new = max(0.0, 0.5 * sp + (z - k)) if z <= k else min(1.5 * h, max(0.0, sp) + (z - k))
    return float(s_new), bool(s_new >= h)


def landau_cusp_hysteresis(h_val: float, q_prev: float) -> tuple[float, float]:
    """Zero-magic Schmitt hysteresis on V(q;h) = q^4/4 - q^2/2 - (2/(3*sqrt(3))) h q."""
    hv = max(-1e6, min(1e6, float(h_val))) if math.isfinite(h_val) else 0.0
    qp = float(q_prev) if math.isfinite(q_prev) else -1.0
    if abs(hv) < 1.0:
        ang, sc = math.acos(hv), 2.0 / math.sqrt(3.0)
        q_pos, q_neg = sc * math.cos(ang / 3.0), sc * math.cos((ang - 4.0 * math.pi) / 3.0)
        q_new = q_pos if abs(q_pos - qp) <= abs(q_neg - qp) else q_neg
    else:
        rh, rad = hv / (3.0 * math.sqrt(3.0)), math.sqrt(max(0.0, (hv * hv - 1.0) / 27.0))
        q_new = math.copysign(abs(rh + rad) ** (1.0 / 3.0), rh + rad) + math.copysign(abs(rh - rad) ** (1.0 / 3.0), rh - rad)
    return float(q_new), float(0.5 * (q_new + 1.0))


def _safe_unit(v: np.ndarray) -> tuple[np.ndarray, float]:
    vmax = float(np.max(np.abs(v))) if v.size else 0.0
    if not math.isfinite(vmax) or vmax <= 1e-300:
        return np.zeros_like(v), 0.0
    nrm = float(np.linalg.norm(vs := v / vmax))
    return (vs / nrm, nrm * vmax) if (math.isfinite(nrm) and nrm > 1e-12) else (np.zeros_like(v), 0.0)


def frenet_coherence_step(
    t_prev: np.ndarray, n_prev: np.ndarray, s_cur: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact O(d) parallel-transport coherence tau_t = <t_t, n_{t-1}> / sqrt(1 - c^2) in [-1, 1]."""
    tp, np_, sc = np.asarray(t_prev, dtype=np.float64).ravel(), np.asarray(n_prev, dtype=np.float64).ravel(), np.asarray(s_cur, dtype=np.float64).ravel()
    if not (tp.size == np_.size == sc.size and tp.size > 0 and np.all(np.isfinite(tp)) and np.all(np.isfinite(np_)) and np.all(np.isfinite(sc))):
        return 0.0, np.zeros(max(tp.size, 1), dtype=np.float64), np.zeros(max(tp.size, 1), dtype=np.float64)
    (t0, nt_p), (t1, ns_c), (n0, nn_p) = _safe_unit(tp), _safe_unit(sc), _safe_unit(np_)
    if nt_p <= 1e-12 or ns_c <= 1e-12:
        return 0.0, t0, n0
    c = float(np.clip(float(np.dot(t1, t0)), -1.0, 1.0))
    sin_th = math.sqrt(max(1.0 - c * c, 0.0))
    if sin_th <= 1e-9:
        return (1.0 if c >= 0.0 else -1.0), t1, n0
    tau = float(np.clip(float(np.dot(t1, n0)) / sin_th, -1.0, 1.0)) if nn_p > 1e-12 else 1.0
    n1, vn_nrm = _safe_unit(c * t1 - t0)
    return tau, t1, (n1 if vn_nrm > 1e-12 else n0)


def log_iqr_normalize(scores: np.ndarray) -> np.ndarray:
    """Scale-invariant signed log-IQR normalization."""
    clean = np.where(np.isfinite(arr := np.asarray(scores, dtype=np.float64)), arr, 0.0)
    if clean.size == 0:
        return clean.copy()
    z = np.sign(clean) * np.log1p(np.abs(clean))
    iqr = float(np.percentile(z, 75.0) - np.percentile(z, 25.0))
    return np.asarray((z - float(np.median(z))) / (iqr if iqr > 1e-9 else max(float(np.std(z)), 1e-9)), dtype=np.float64)


def mse_optimal_e_clip(propensities: np.ndarray, losses: np.ndarray) -> float:
    """Analytical MSE-optimal Horvitz-Thompson clip floor c* in [1e-3, 0.5] over 32-pt geomspace."""
    p, lv = np.asarray(propensities, dtype=np.float64).ravel(), np.asarray(losses, dtype=np.float64).ravel()
    fin = (p.size == lv.size and p.size > 0) and (np.isfinite(p) & np.isfinite(lv) & (p > 0.0) & (lv >= 0.0))
    if isinstance(fin, bool) or not np.any(fin):
        return 0.05
    pf, lf = np.clip(p[fin], 1e-6, 1.0), lv[fin]
    l_max = float(np.max(np.abs(lf)))
    lf, inv_p, n = ((lf / l_max) if (math.isfinite(l_max) and l_max > 0.0) else lf), 1.0 / pf, float(pf.size)
    best_c, best_mse = 1e-3, float("inf")
    for c in np.geomspace(1e-3, 0.5, 32):
        w = 1.0 / np.maximum(pf, float(c))
        mse = float(np.mean(lf * (w - inv_p))) ** 2 + float(np.var(lf * w)) / n
        if mse < best_mse:
            best_mse, best_c = mse, float(c)
    return best_c
