"""Real external Alcator C-Mod event feasibility & zero-knowledge shot replay harness."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from helix_mhd.benchmarks import disruption_data as _dd
from helix_mhd.benchmarks.disruption_loaders import is_cmod_event_catalog, parse_cmod_event_records
from helix_mhd.benchmarks.disruptionbench_adapter import compute_roc_auc, run_disruptionbench
from helix_mhd.control.baselines import LinearMPCController, PIDController
from helix_mhd.core.contracts import DiagnosticFrame
from helix_mhd.core.device import make_rng
from helix_mhd.protocols.tabular_io import read_tabular_records


def discover_cmod_data_dir(explicit_dir: Path | None = None) -> Path | None:
    """Locate real MIT PSFC disruption-py Alcator C-Mod data directory if present locally."""
    if explicit_dir is not None:
        return explicit_dir if explicit_dir.is_dir() else None
    rel = Path("дослідження_mhd_плазма") / "код_github" / "disruption-py" / "disruption_py" / "data"
    for parent in Path(__file__).resolve().parents:
        cand = parent / rel
        if (cand / "cmod_ufo.csv").is_file() or (cand / "cmod_vde.csv").is_file():
            return cand
    return None


def _summarize_ttq(vals_ms: list[float]) -> dict[str, Any]:
    if not vals_ms:
        return {"count": 0}
    arr = np.asarray(vals_ms, dtype=np.float64)
    return {
        "count": int(arr.size), "min_ms": round(float(np.min(arr)), 3),
        "p25_ms": round(float(np.percentile(arr, 25.0)), 3), "median_ms": round(float(np.median(arr)), 3),
        "p75_ms": round(float(np.percentile(arr, 75.0)), 3), "max_ms": round(float(np.max(arr)), 3),
        "frac_ge_4ms": round(float(np.mean(arr >= 4.0)), 4), "frac_ge_6ms": round(float(np.mean(arr >= 6.0)), 4),
        "frac_ge_10ms": round(float(np.mean(arr >= 10.0)), 4),
    }


def _summarize_cmod_file(path: Path) -> dict[str, Any]:
    events, mode = parse_cmod_event_records(path)
    is_vde = bool(events) and all("vde" in str(e["kind"]) for e in events)
    if is_vde:
        arr = np.asarray([float(e["onset_time"]) for e in events if math.isfinite(float(e["onset_time"]))], dtype=np.float64)
        return {
            "data_mode": mode, "synthetic_trajectories": False, "total_shots": len(events),
            "onset_time_s": {"min": round(float(np.min(arr)), 4), "median": round(float(np.median(arr)), 4), "max": round(float(np.max(arr)), 4)} if arr.size else {},
        }
    all_ttq = [float(e["time_to_tq_ms"]) for e in events if math.isfinite(float(e["time_to_tq_ms"]))]
    vet_ttq = [float(e["time_to_tq_ms"]) for e in events if e["vetted"] and math.isfinite(float(e["time_to_tq_ms"]))]
    return {
        "data_mode": mode, "synthetic_trajectories": False, "total_shots": len(events),
        "vetted_shots": sum(1 for e in events if e["vetted"]),
        "all_time_to_tq": _summarize_ttq(all_ttq), "vetted_time_to_tq": _summarize_ttq(vet_ttq),
    }


def evaluate_real_cmod_catalogs(cmod_dir: Path | None = None) -> dict[str, Any]:
    """Compute honest real-world feasibility stats directly from MIT PSFC C-Mod CSVs (zero synthesis)."""
    data_dir = discover_cmod_data_dir(cmod_dir)
    if data_dir is None:
        return {"available": False, "reason": "MIT PSFC cmod_ufo.csv / cmod_vde.csv not found locally"}
    out: dict[str, Any] = {"available": True, "data_dir": str(data_dir), "synthetic_trajectories": False}
    if (data_dir / "cmod_ufo.csv").is_file():
        s = _summarize_cmod_file(data_dir / "cmod_ufo.csv")
        out["cmod_ufo"] = {k: s[k] for k in ("total_shots", "vetted_shots", "all_time_to_tq", "vetted_time_to_tq")}
    if (data_dir / "cmod_vde.csv").is_file():
        s = _summarize_cmod_file(data_dir / "cmod_vde.csv")
        out["cmod_vde"] = {"total_shots": s["total_shots"], "onset_time_s": s["onset_time_s"]}
    return out


def _eval_baseline_replay(name: str, by_shot: dict[int, list[_dd.DisruptionShotRow]], warn_s: float) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    labels, scores, leads = [], [], []
    for rows in by_shot.values():
        rows.sort(key=lambda r: r.time)
        is_dis, ctrl = rows[-1].time_until_disrupt < 10.0, (PIDController() if name == "PID" else LinearMPCController())
        peak, lead_ms, prev_t = 0.0, None, rows[0].time
        for r in rows:
            st = _dd.row_to_plasma_state(r)
            dt_s, prev_t = max(r.time - prev_t, 0.002), r.time
            fr = DiagnosticFrame(
                state=st, obs_mask=(True,) * 6, obs_p_rad_mw=st.p_rad_mw, obs_q95=st.q95, obs_f_gw=st.f_gw, obs_coil_i_ka=0.0,
                obs_vec=(st.z_vde_m, 0.0, st.w_21_m, st.omega_rot_krad, st.te_kev, st.beta_n),
            )
            cmd = ctrl.step(fr, dt_s=dt_s)
            peak = max(peak, (1.0 if cmd.kill_switch_spi else 0.0) + max(0.0, st.f_gw - 0.75) + abs(st.z_vde_m) * 4.0)
            if cmd.kill_switch_spi and lead_ms is None:
                lead_ms = r.time_until_disrupt * 1000.0
        labels.append(1 if is_dis else 0)
        scores.append(peak)
        if is_dis and lead_ms is not None and lead_ms >= warn_s * 1000.0:
            tp += 1
            leads.append(lead_ms)
        else:
            fn += int(is_dis)
            fp += int(not is_dis and lead_ms is not None)
            tn += int(not is_dis and lead_ms is None)
    auc = compute_roc_auc(labels, scores)
    return {"tpr": round(tp / max(tp + fn, 1), 4), "fpr": round(fp / max(fp + tn, 1), 4), "roc_auc": round(auc, 4) if math.isfinite(auc) else None, "mean_lead_ms": round(float(np.mean(leads)) if leads else 0.0, 2)}


def run_external_validation(seed: int = 42, data_path: Path | None = None, cmod_dir: Path | None = None) -> dict[str, Any]:
    """Run real Alcator C-Mod catalog feasibility + optional black-box external shot replay (no silent ramps)."""
    report: dict[str, Any] = {"benchmark": "external_validation", "seed": seed, "real_cmod_catalogs": evaluate_real_cmod_catalogs(cmod_dir)}
    if data_path is not None:
        if is_cmod_event_catalog(read_tabular_records(data_path)):
            report["external_event_catalog"] = {"data_path": str(data_path), **_summarize_cmod_file(data_path)}
            return report
        helix_res = run_disruptionbench(seed=seed, data_path=data_path)
        rows, data_mode = _dd.load_disruption_rows_with_mode(data_path)
        by_shot: dict[int, list[_dd.DisruptionShotRow]] = {}
        for r in rows:
            by_shot.setdefault(r.shot, []).append(r)
        rng = make_rng(seed + 991)
        shot_ids = list(by_shot.keys())
        shuf = [1 if by_shot[s][-1].time_until_disrupt < 10.0 else 0 for s in shot_ids]
        rng.shuffle(shuf)
        canary_auc = compute_roc_auc(shuf, [float(max(r.prad_peaking for r in by_shot[s])) for s in shot_ids])
        report["external_shot_replay"] = {
            "data_path": str(data_path), "data_mode": data_mode, "shots": len(by_shot),
            "HELIX-MHD": {k: helix_res[k] for k in ("tpr", "fpr", "roc_auc", "mean_lead_ms")},
            "PID": _eval_baseline_replay("PID", by_shot, 0.04),
            "LinearMPC": _eval_baseline_replay("LinearMPC", by_shot, 0.04),
            "label_shuffle_canary_auc": round(canary_auc, 4) if math.isfinite(canary_auc) else None,
        }
    return report
