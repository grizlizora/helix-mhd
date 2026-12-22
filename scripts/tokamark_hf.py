"""Causal HF Mirnov (dB_pol/B_pol & clean ratio), 50 kHz SXR & optional 1D Thomson T_e."""

from __future__ import annotations

import math

import numpy as np
import zarr


def _causal_ema(t: np.ndarray, x: np.ndarray, tau_s: float) -> np.ndarray:
    """Strictly causal continuous-time EMA with dt-invariant exp(-dt / tau)."""
    out = np.empty_like(x, dtype=np.float64)
    if x.size == 0:
        return out
    cur = float(x[0]) if math.isfinite(float(x[0])) else 0.0
    out[0] = cur
    for i in range(1, x.size):
        dt = max(float(t[i] - t[i - 1]), 1e-5)
        a = math.exp(-dt / max(tau_s, 1e-4))
        v = float(x[i])
        if math.isfinite(v):
            cur = a * cur + (1.0 - a) * v
        out[i] = cur
    return out


def _interp_clean(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Strictly causal zero-order hold (ZOH): never reads any sample with t_src > t_dst[i]."""
    if t_src.size == 0 or y_src.size != t_src.size or t_dst.size == 0:
        return np.zeros(t_dst.size, dtype=np.float64)
    m = np.isfinite(t_src) & np.isfinite(y_src) & (t_src <= float(t_dst[-1]))
    if not np.any(m):
        return np.zeros(t_dst.size, dtype=np.float64)
    t_ok, y_ok = t_src[m], y_src[m]
    idx = np.searchsorted(t_ok, t_dst, side="right") - 1
    return np.where(idx >= 0, y_ok[np.maximum(idx, 0)], 0.0).astype(np.float64)


def _orient_2d(arr: np.ndarray, t_len: int) -> np.ndarray | None:
    if arr.ndim != 2 or t_len < 4:
        return None
    return arr if arr.shape[1] == t_len else (arr.T if arr.shape[0] == t_len else None)


def extract_hf_1d_features(g: zarr.Group, t_g: np.ndarray) -> np.ndarray:
    """Extract causal (T, 6) [mirnov_hf, mirnov_ac, sxr_col, sxr_hf, te_drop, te_hollow] on t_g."""
    out = np.zeros((t_g.size, 6), dtype=np.float64)
    if t_g.size == 0:
        return out

    # 1. Mirnov obr poloidal probe array (100% MAST coverage -> clean HF ratio & dB_pol/B_pol)
    if "magnetics" in g and "b_field_pol_probe_obr_field" in g["magnetics"] and "time" in g["magnetics"]:
        t_m = np.asarray(g["magnetics/time"][:], dtype=np.float64)
        raw = _orient_2d(np.asarray(g["magnetics/b_field_pol_probe_obr_field"][:], dtype=np.float64), t_m.size)
        if raw is not None:
            mask = (t_m >= float(t_g[0])) & (t_m <= float(t_g[-1]))
            sub = raw[:, mask] if np.count_nonzero(mask) >= 10 else None
            fin = np.any(np.isfinite(sub), axis=1) if sub is not None else np.zeros(0, dtype=bool)
            if sub is not None and np.any(fin):
                ts, ys = t_m[mask], np.where(np.isfinite(sub[fin]), sub[fin], 0.0)
                dt_m = max(float(np.median(np.diff(ts))), 1e-4)
                a15 = math.exp(-dt_m / 0.015)
                ema_y = np.empty_like(ys)
                ema_y[:, 0] = ys[:, 0]
                for i in range(1, ts.size):
                    ema_y[:, i] = a15 * ema_y[:, i - 1] + (1.0 - a15) * ys[:, i]
                hp_rms = np.sqrt(np.mean((ys - ema_y) ** 2, axis=0))
                bpol_rms = np.sqrt(np.mean(ema_y * ema_y, axis=0))
                db_b = np.clip(hp_rms / np.maximum(bpol_rms, 0.02) - 0.06, 0.0, 0.60)
                k0 = min(max(3, int(0.015 / dt_m)), hp_rms.size - 1)
                rat = np.zeros_like(hp_rms)
                hp_s = _causal_ema(ts[k0:], hp_rms[k0:], 0.150)
                rat[k0:] = _causal_ema(ts[k0:], np.clip(hp_rms[k0:] / np.maximum(hp_s, 0.0015) - 1.0, 0.0, 10.0), 0.025)
                out[:, 0] = _interp_clean(ts, rat, t_g)
                out[:, 1] = _interp_clean(ts, db_b, t_g)

    # 2. 50 kHz Soft X-rays (core collapse & causal HF surge; strictly causal <= t_g[-1])
    if "soft_x_rays" in g and "time" in g["soft_x_rays"]:
        sxr = g["soft_x_rays"]
        t_x = np.asarray(sxr["time"][:], dtype=np.float64)
        cam_key = next((k for k in ("horizontal_cam_lower", "horizontal_cam_upper") if k in sxr), None)
        if cam_key is not None and t_x.size >= 20:
            step = max(1, int(round(0.0005 / max(float(np.median(np.diff(t_x[:200]))), 1e-6))))
            t_xs = t_x[::step]
            idx = np.where((t_xs >= float(t_g[0])) & (t_xs <= float(t_g[-1])))[0]
            mat = _orient_2d(np.asarray(sxr[cam_key][:], dtype=np.float64), t_x.size) if idx.size >= 10 else None
            if mat is not None:
                sub_x = mat[:, ::step][:, idx]
                nc = sub_x.shape[0]
                c0, c1 = max(0, nc // 3), max(nc // 3 + 1, (2 * nc) // 3)
                core_s = sub_x[c0:c1]
                with np.errstate(all="ignore"):
                    core = np.nanmean(np.maximum(core_s, 0.0), axis=0)
                    dx = np.diff(core_s, axis=1, prepend=core_s[:, :1])
                    xhf = np.sqrt(np.nanmean(dx * dx, axis=0))
                core = np.where(np.isfinite(core), core, 0.0)
                xhf = np.where(np.isfinite(xhf), xhf, 0.0)
                ts_x = t_xs[idx]
                cf, cs = _causal_ema(ts_x, core, 0.015), _causal_ema(ts_x, core, 0.150)
                xf, xs = _causal_ema(ts_x, xhf, 0.012), _causal_ema(ts_x, xhf, 0.150)
                out[:, 2] = _interp_clean(ts_x, np.clip((cs - cf) / np.maximum(cs, 1e-3), 0.0, 2.0), t_g)
                out[:, 3] = _interp_clean(ts_x, np.clip(xf / np.maximum(xs, 1e-5) - 1.0, 0.0, 10.0), t_g)

    # 3. Optional 1D Thomson Scattering T_e core drop & profile hollowness (strictly <= t_g[-1])
    if "thomson_scattering" in g and "t_e" in g["thomson_scattering"] and "time" in g["thomson_scattering"]:
        ts_g = g["thomson_scattering"]
        t_te = np.asarray(ts_g["time"][:], dtype=np.float64)
        te_m = _orient_2d(np.asarray(ts_g["t_e"][:], dtype=np.float64), t_te.size)
        mask_te = (t_te >= float(t_g[0])) & (t_te <= float(t_g[-1]))
        if te_m is not None and np.count_nonzero(mask_te) >= 4:
            t_ts, te_s = t_te[mask_te], te_m[:, mask_te]
            nc = te_s.shape[0]
            c0, c1 = max(0, nc // 3), max(nc // 3 + 1, (2 * nc) // 3)
            core_blk = te_s[c0:c1]
            edge_blk = np.vstack([te_s[: max(1, c0)], te_s[min(nc - 1, c1) :]])
            if np.any(np.isfinite(core_blk)) and np.any(np.isfinite(edge_blk)):
                c_ok, e_ok = np.isfinite(core_blk), np.isfinite(edge_blk)
                te_core = np.where(c_ok, np.maximum(core_blk, 0.0), 0.0).sum(axis=0) / np.maximum(c_ok.sum(axis=0), 1)
                te_edge = np.where(e_ok, np.maximum(edge_blk, 0.0), 0.0).sum(axis=0) / np.maximum(e_ok.sum(axis=0), 1)
                cf, cs = _causal_ema(t_ts, te_core, 0.020), _causal_ema(t_ts, te_core, 0.150)
                out[:, 4] = _interp_clean(t_ts, np.clip((cs - cf) / np.maximum(cs, 50.0), 0.0, 2.0), t_g)
                out[:, 5] = _interp_clean(t_ts, np.clip(te_edge / np.maximum(te_core, 50.0) - 0.60, 0.0, 2.0), t_g)
    return out
