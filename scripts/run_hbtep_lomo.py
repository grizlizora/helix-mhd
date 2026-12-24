"""Zero-shot multi-tokamak LOMO evaluation on real HBT-EP shots (Figshare 10.6084/m9.figshare.30020116)."""

from __future__ import annotations

import json
import math
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from helix_mhd.layer0.precursor_manifold import PrecursorManifold

HBTEP_URL = "https://ndownloader.figshare.com/files/57551800"
HBTEP_DOI = "10.6084/m9.figshare.30020116"


def _causal_ema_arr(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    cur = float(x[0]) if x.size else 0.0
    for i in range(x.size):
        cur = alpha * cur + (1.0 - alpha) * float(x[i])
        out[i] = cur
    return out


def _eval_hbtep_shot(shot_name: str, raw_nc: bytes) -> dict[str, Any] | None:
    """Decode one real HBT-EP NetCDF4/HDF5 shot and run zero-shot PrecursorManifold v0.3.0."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as f:
        f.write(raw_nc); f.flush()  # noqa: E702
        with h5py.File(f.name, "r") as hf:
            if "time" not in hf or "ip" not in hf or "q" not in hf:
                return None
            t_raw, ip, q = np.asarray(hf["time"][:], dtype=np.float64), np.asarray(hf["ip"][:], dtype=np.float64), np.asarray(hf["q"][:], dtype=np.float64)
            # HBT-EP time is in ms or s (~10 ms shot at 500 kHz -> 5000 pts); normalize to seconds
            t_s = t_raw * 1e-3 if (t_raw[-1] - t_raw[0]) > 1.0 else t_raw
            with np.errstate(all="ignore"):
                ip_pk = float(np.nanmax(np.abs(ip))) if ip.size else float("nan")
            if t_s.size < 200 or not math.isfinite(ip_pk) or ip_pk < 1e-3:
                return None
            # Decimate 500 kHz -> 10 kHz (dt = 0.1 ms, 100 steps over 10 ms shot)
            stride = max(1, t_s.size // 100)
            fb = np.asarray(hf["fb-mirnovs"][:], dtype=np.float64) if "fb-mirnovs" in hf else np.zeros((1, t_s.size))
            euv = np.asarray(hf["pEUV"][:], dtype=np.float64) if "pEUV" in hf else np.zeros((1, t_s.size, 1))
            with np.errstate(all="ignore"):
                dfb = np.diff(fb, axis=1, prepend=fb[:, :1])
                m_rms_full = np.sqrt(np.nanmean(dfb * dfb, axis=0))
                m_sp_full = np.nanstd(fb - np.nanmean(fb, axis=0, keepdims=True), axis=0)
                euv_2d = np.nanmean(euv, axis=2) if euv.ndim == 3 else euv
                euv_core_full = np.nanmean(np.maximum(euv_2d, 0.0), axis=0)
                deuv = np.diff(euv_2d, axis=1, prepend=euv_2d[:, :1])
                euv_hf_full = np.sqrt(np.nanmean(deuv * deuv, axis=0))
            ts, ips, qs = t_s[::stride], ip[::stride], q[::stride]
            m_rms, m_sp = np.nan_to_num(m_rms_full[::stride], nan=0.0), np.nan_to_num(m_sp_full[::stride], nan=0.0)
            euv_c, euv_hf = np.nan_to_num(euv_core_full[::stride], nan=0.0), np.nan_to_num(euv_hf_full[::stride], nan=0.0)
            # Causal fast (~0.4 ms) vs slow (~2.5 ms) EMAs on HBT-EP 10 ms timescale
            mf_s, ms_s = _causal_ema_arr(m_rms, 0.78), _causal_ema_arr(m_rms, 0.96)
            af_s, as_s = _causal_ema_arr(m_sp, 0.78), _causal_ema_arr(m_sp, 0.96)
            ef_s, es_s = _causal_ema_arr(euv_c, 0.78), _causal_ema_arr(euv_c, 0.96)
            ehf_f, ehf_s = _causal_ema_arr(euv_hf, 0.78), _causal_ema_arr(euv_hf, 0.96)
            m_hf, m_ac = np.clip(mf_s / np.maximum(ms_s, 1e-6) - 1.0, 0.0, 12.0), np.clip(af_s / np.maximum(as_s, 1e-6) - 1.0, 0.0, 6.0)
            s_col, s_hf = np.clip((es_s - ef_s) / np.maximum(es_s, 1e-6), 0.0, 2.0), np.clip(ehf_f / np.maximum(ehf_s, 1e-6) - 1.0, 0.0, 10.0)

            mf = PrecursorManifold()
            pk_r = pk_mhf = pk_svn = 0.0
            n_alarms = 0
            t_step_us: list[float] = []
            for i in range(1, ts.size):
                dt = max(float(ts[i] - ts[i - 1]), 1e-4)
                qv = float(qs[i]) if np.isfinite(qs[i]) and 1.2 < qs[i] < 12.0 else 3.5
                t0 = time.perf_counter_ns()
                sig = mf.step(
                    v_loop=1.2, beta_n=1.2, z_m=0.0, n1_std=float(m_sp[i]),
                    prad=float(max(euv_c[i], 0.1)), dt_s=dt, f_gw=0.5, q95=qv,
                    mirnov_hf=float(m_hf[i]), mirnov_ac=float(m_ac[i]),
                    sxr_col=float(s_col[i]), sxr_hf=float(s_hf[i]),
                )
                t_step_us.append((time.perf_counter_ns() - t0) * 1e-3)
                pk_r = max(pk_r, sig.risk_score)
                pk_mhf = max(pk_mhf, float(m_hf[i]))
                pk_svn = max(pk_svn, sig.svn_collapse)
                n_alarms += int(sig.alarm_triggered)
            return {
                "shot": Path(shot_name).stem, "duration_ms": round(float((ts[-1] - ts[0]) * 1e3), 2),
                "n_steps": int(ts.size - 1), "ip_peak": round(float(np.nanmax(np.abs(ips))), 3),
                "q_min": round(float(np.nanmin(np.where((qs > 1.2) & (qs < 12.0), qs, 4.0))), 3),
                "peak_mirnov_hf": round(pk_mhf, 3), "peak_svn_collapse": round(pk_svn, 3),
                "peak_risk_score": round(pk_r, 4), "alarm_steps": n_alarms,
                "mean_step_us": round(float(np.mean(t_step_us)), 2),
            }


def main(n_shots: int = 12) -> None:
    t0 = time.perf_counter()
    req = urllib.request.Request(HBTEP_URL, headers={"User-Agent": "helix-mhd/0.3"})
    shots: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=45) as resp, tarfile.open(fileobj=resp, mode="r|bz2") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".nc"):
                continue
            fp = tf.extractfile(member)
            if fp is not None:
                res = _eval_hbtep_shot(member.name, fp.read())
                if res is not None:
                    shots.append(res)
                    print(f"  [HBT-EP] {res['shot']}: peak_risk={res['peak_risk_score']:.3f}, peak_mhf={res['peak_mirnov_hf']:.2f}, q_min={res['q_min']:.2f}", flush=True)
            if len(shots) >= n_shots:
                break
    report: dict[str, Any] = {
        "benchmark": "hbtep_lomo_cpu", "model_version": "v0.3.0_precursor_manifold",
        "dataset_doi": HBTEP_DOI, "machine": "HBT-EP (Columbia Univ., ~10 ms tearing/sawtooth shots)",
        "zero_posthoc_offset": True, "zero_hbtep_training": True,
        "honest_scope_note": "Short ~10 ms tearing-mode/sawtooth research discharges (not full ITER-scale CQ disruptions); evaluates cross-tokamak LOMO numerical stability, latency & Mirnov/pEUV sensitivity.",
        "n_shots": len(shots), "wall_time_s": round(time.perf_counter() - t0, 2),
        "median_peak_risk": round(float(np.median([s["peak_risk_score"] for s in shots])), 4) if shots else 0.0,
        "median_peak_mirnov_hf": round(float(np.median([s["peak_mirnov_hf"] for s in shots])), 3) if shots else 0.0,
        "mean_step_us": round(float(np.mean([s["mean_step_us"] for s in shots])), 2) if shots else 0.0,
        "shots_crossing_072": sum(1 for s in shots if s["peak_risk_score"] >= 0.72),
        "shots": shots,
    }
    out = Path(__file__).resolve().parents[1] / "docs" / "external_results" / "hbtep_lomo_cpu.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "shots"}, indent=2))


if __name__ == "__main__":
    main()
