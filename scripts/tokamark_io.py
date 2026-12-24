"""Streaming Zarr loader for real MAST shots from UKAEA-IBM-STFC/tokamark-v1 (CC BY 4.0)."""

from __future__ import annotations

import tarfile
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr
from tokamark_hf import extract_hf_1d_features

from helix_mhd.benchmarks.disruption_data import DisruptionShotRow

DATASET_ID = "UKAEA-IBM-STFC/tokamark-v1"
DATASET_REV = "5de1dd5c72266b190f9e170cb8453c1b46386863"
ShotTuple = tuple[bool, float, list[DisruptionShotRow], np.ndarray]


def _interp(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray, default: float) -> np.ndarray:
    """Strictly causal zero-order hold (ZOH): never reads t_src > t_dst[i]."""
    if t_src.size == 0 or y_src.size != t_src.size or t_dst.size == 0:
        return np.full(t_dst.size, default, dtype=np.float64)
    m = np.isfinite(t_src) & np.isfinite(y_src) & (t_src <= float(t_dst[-1]))
    if not np.any(m):
        return np.full(t_dst.size, default, dtype=np.float64)
    t_ok, y_ok = t_src[m], y_src[m]
    idx = np.searchsorted(t_ok, t_dst, side="right") - 1
    return np.where(idx >= 0, y_ok[np.maximum(idx, 0)], default).astype(np.float64)


def _eq_arr(eq: zarr.Group, key: str, sel: np.ndarray, default: float) -> np.ndarray:
    return np.asarray(eq[key][:], dtype=np.float64)[sel] if key in eq else np.full(sel.size, default, dtype=np.float64)


def extract_tokamark_shot(shot: int, raw_zip: bytes, pre_quench_guard_s: float = 0.010) -> ShotTuple | None:
    """Decode one real MAST Zarr shot with symmetric pre-termination window & NaN-safe saddle."""
    with tempfile.NamedTemporaryFile(suffix=".zip") as f:
        f.write(raw_zip); f.flush()  # noqa: E702
        with zarr.ZipStore(f.name, mode="r") as store:
            g = zarr.open_group(store, path=f"{shot}.zarr", mode="r")
            if "magnetics" not in g or "equilibrium" not in g:
                return None
            t_m, ip_m = np.asarray(g["magnetics/time"][:], dtype=np.float64), np.asarray(g["magnetics/ip"][:], dtype=np.float64)
            t_eq = np.asarray(g["equilibrium/time"][:], dtype=np.float64)
            if t_m.size < 40 or t_eq.size < 12:
                return None
            dt_m = max(float(np.median(np.diff(t_m))), 1e-5)
            k2, k10 = max(1, int(round(0.002 / dt_m))), max(1, int(round(0.010 / dt_m)))
            dip_dt = (ip_m[k2:] - ip_m[:-k2]) / np.maximum(t_m[k2:] - t_m[:-k2], 1e-5)
            ip_max = float(np.nanmax(np.abs(ip_m)))
            act = (np.abs(ip_m[:-k2]) > 1.5e5) & (t_m[:-k2] > 0.08) & np.isfinite(dip_dt)
            if ip_max < 2.0e5 or not np.any(act):
                return None
            idx_cq = int(np.where(act)[0][int(np.argmin(dip_dt[act]))])
            min_dip, t_cq = float(dip_dt[idx_cq]), float(t_m[idx_cq])
            drop10 = float((ip_m[idx_cq] - ip_m[min(idx_cq + k10, ip_m.size - 1)]) / max(ip_max, 1e4))
            has_sum = "summary" in g
            t_s = np.asarray(g["summary/time"][:], dtype=np.float64) if has_sum else np.zeros(0)
            ne_raw = np.asarray(g["summary/line_average_n_e"][:], dtype=np.float64) if (has_sum and "line_average_n_e" in g["summary"]) else np.zeros(0)
            t_ne = t_s
            if (ne_raw.size == 0 or not np.any(np.isfinite(ne_raw))) and "interferometer" in g and "n_e_line" in g["interferometer"]:
                t_ne, ne_raw = np.asarray(g["interferometer/time"][:], dtype=np.float64), np.asarray(g["interferometer/n_e_line"][:], dtype=np.float64) / 5.45
            ngw_raw = np.asarray(g["summary/greenwald_density"][:], dtype=np.float64) if (has_sum and "greenwald_density" in g["summary"]) else np.zeros(0)
            ne_on_s = _interp(t_ne, ne_raw, t_s, 0.0) if (ne_raw.size and t_s.size) else np.zeros(0)
            rat = (ne_on_s / np.maximum(ngw_raw, 1e18)) if (ne_on_s.size and ne_on_s.size == ngw_raw.size) else np.zeros(0)
            fgw_peak = float(np.nanmax(rat)) if np.any(np.isfinite(rat)) else 0.0
            is_dis = ((min_dip < -8.5e7) and (drop10 > 0.40)) or ((min_dip < -2.0e7) and (drop10 > 0.30) and (fgw_peak > 0.90))
            ip_eq = _interp(t_m, ip_m, t_eq, 0.0)
            hi_idx = np.where(np.abs(ip_m) >= 0.80 * ip_max)[0]
            t_start = max(0.06, float(t_m[int(hi_idx[0])]) if hi_idx.size else 0.06)
            t_term = t_cq if is_dis else float(t_m[int(hi_idx[-1])]) if hi_idx.size else float(t_eq[-1])
            sel = np.where((t_eq >= t_start) & (t_eq <= t_term - pre_quench_guard_s) & (np.abs(ip_eq) >= 0.50 * ip_max))[0]
            if sel.size < 8:
                return None
            t_g, ip_g, eq = t_eq[sel], ip_eq[sel], g["equilibrium"]
            z_g, q95_g = _eq_arr(eq, "magnetic_axis_z", sel, 0.0), _eq_arr(eq, "q95", sel, 4.0)
            bn_g, li_g = _eq_arr(eq, "beta_normal", sel, 1.5), _eq_arr(eq, "li", sel, 0.95)
            bt_g, kap_g, vl_g = np.abs(_eq_arr(eq, "bphi_rmag", sel, 0.5)), _eq_arr(eq, "elongation", sel, 1.65), _eq_arr(eq, "vloop_dynamic", sel, 1.2)
            ip_ref_g = _interp(np.asarray(g["pulse_schedule/time"][:], dtype=np.float64), np.asarray(g["pulse_schedule/i_plasma"][:], dtype=np.float64), t_g, 0.0) if ("pulse_schedule" in g and "i_plasma" in g["pulse_schedule"]) else ip_g
            ne_g, ngw_g = (_interp(t_ne, ne_raw, t_g, 3e19) if ne_raw.size else np.full(t_g.size, 3e19)), (_interp(t_s, ngw_raw, t_g, 6e19) if ngw_raw.size else np.full(t_g.size, 6e19))
            pr_g = _interp(t_s, np.asarray(g["summary/power_radiated"][:], dtype=np.float64), t_g, 1e6) if (has_sum and "power_radiated" in g["summary"]) else np.full(t_g.size, 1e6)
            mag, sad_v = g["magnetics"], np.zeros(0)
            if "b_field_tor_probe_saddle_voltage" in mag:
                raw_sad = np.asarray(mag["b_field_tor_probe_saddle_voltage"][:], dtype=np.float64)
                fin_ch = np.any(np.isfinite(raw_sad), axis=1) if raw_sad.ndim == 2 else np.zeros(0, dtype=bool)
                if np.any(fin_ch):
                    vs = raw_sad[fin_ch]
                    with np.errstate(all="ignore"):
                        sad_v = np.nanstd(vs - np.nanmean(vs, axis=0, keepdims=True), axis=0)
            t_sad = np.asarray(mag["time_saddle"][:], dtype=np.float64) if "time_saddle" in mag else np.zeros(0)
            n1_g = _interp(t_sad, sad_v, t_g, 0.003) * 0.05
            rows = [DisruptionShotRow(
                shot=shot, time=float(t_g[i]), ip=float(ip_g[i]), ip_error=float(ip_g[i] - ip_ref_g[i]), z_error=float(z_g[i]),
                v_loop=float(vl_g[i]), n_e=float(ne_g[i]), greenwald_fraction=float(ne_g[i] / max(ngw_g[i], 1e18)),
                bt=max(float(bt_g[i]), 0.3), beta_n=float(bn_g[i]), li=float(li_g[i]), q95=float(q95_g[i]),
                n1rms=float(min(max(n1_g[i], 0.0), 0.25)), prad_peaking=float(max(pr_g[i] * 1e-6, 0.0)),
                v_0=15.0, kappa_area=float(kap_g[i]), time_until_disrupt=max(0.0, t_cq - float(t_g[i])) if is_dis else 999.0,
            ) for i in range(t_g.size)]
            return is_dis, t_cq, rows, extract_hf_1d_features(g, t_g)


def _stream_batch(batch_name: str, limit: int, max_scan: int = 200) -> list[ShotTuple]:
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REV}/{batch_name}"
    req = urllib.request.Request(url, headers={"User-Agent": "helix-mhd/0.2"})
    out: list[ShotTuple] = []
    scanned = 0
    with urllib.request.urlopen(req, timeout=45) as resp, tarfile.open(fileobj=resp, mode="r|") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".zip"):
                continue
            scanned += 1
            fp = tf.extractfile(member)
            if fp is not None:
                try:
                    item = extract_tokamark_shot(int(member.name.split(".")[0]), fp.read())
                except Exception:
                    item = None
                if item is not None:
                    out.append(item)
            if len(out) >= limit or scanned >= max_scan:
                break
    print(f"  [{batch_name}] extracted {len(out)} valid shots (scanned {scanned})", flush=True)
    return out


def stream_tokamark_subset(batches: tuple[str, ...], per_batch: int) -> list[ShotTuple]:
    """Stream deterministic subset of real MAST shots across selected HF tar batches."""
    with ThreadPoolExecutor(max_workers=len(batches)) as ex:
        chunks = list(ex.map(lambda b: _stream_batch(b, per_batch), batches))
    return [s for ch in chunks for s in ch]
