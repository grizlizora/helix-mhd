"""Zero-shot v0.3.0 PrecursorManifold evaluation on real MAST shots (CC BY 4.0)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from tokamark_io import DATASET_ID, DATASET_REV, ShotTuple, stream_tokamark_subset

from helix_mhd.benchmarks.disruption_data import row_to_plasma_state
from helix_mhd.benchmarks.disruptionbench_adapter import compute_roc_auc
from helix_mhd.control.baselines import LinearMPCController, PIDController
from helix_mhd.core.calibration import BASELINE_MANIFOLD_PARAMS
from helix_mhd.core.contracts import DiagnosticFrame
from helix_mhd.core.device import make_rng
from helix_mhd.layer0.precursor_manifold import PrecursorManifold

BATCHES = ("batch_00000.tar", "batch_00001.tar")


def _metrics(labels: list[int], scores: list[float], leads_ms: list[float]) -> dict[str, Any]:
    auc = compute_roc_auc(labels, scores)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    tp = fp = 0
    ap, prev_r, tpr_at_5, fpr_at_90 = 0.0, 0.0, 0.0, 1.0
    for idx in order:
        tp += int(labels[idx] == 1)
        fp += int(labels[idx] == 0)
        r, f = tp / max(n_pos, 1), fp / max(n_neg, 1)
        ap += (tp / max(tp + fp, 1)) * (r - prev_r)
        prev_r = r
        if f <= 0.05:
            tpr_at_5 = max(tpr_at_5, r)
        if r >= 0.90:
            fpr_at_90 = min(fpr_at_90, f)
    arr = np.asarray(leads_ms, dtype=np.float64)
    return {
        "roc_auc": round(auc, 4) if math.isfinite(auc) else None, "pr_auc": round(ap, 4),
        "tpr_at_fpr_5pct": round(tpr_at_5, 4), "fpr_at_tpr_90pct": round(fpr_at_90, 4),
        "median_lead_ms": round(float(np.median(arr)), 2) if arr.size else 0.0,
        "p25_lead_ms": round(float(np.percentile(arr, 25.0)), 2) if arr.size else 0.0,
    }


def _score_shots(shots: list[ShotTuple]) -> dict[str, Any]:
    labels = [1 if is_d else 0 for is_d, _, _, _ in shots]
    h_scores, p_scores, m_scores = [], [], []
    h_leads, p_leads, m_leads = [], [], []
    for is_d, _, rows, hf in shots:
        mf = PrecursorManifold(params=BASELINE_MANIFOLD_PARAMS)
        pid, mpc = PIDController(), LinearMPCController()
        pk_h = pk_p = pk_m = 0.0
        ld_h = ld_p = ld_m = None
        prev_t = rows[0].time
        for idx_r, r in enumerate(rows):
            st = row_to_plasma_state(r)
            dt_s, prev_t = max(r.time - prev_t, 0.002), r.time
            h = hf[idx_r]
            sig = mf.step(
                r.v_loop, r.beta_n, r.z_error, r.n1rms, r.prad_peaking, dt_s,
                r.greenwald_fraction, r.q95, float(h[0]), float(h[1]), float(h[2]), float(h[3]), float(h[4]), float(h[5]),
            )
            pk_h = max(pk_h, sig.risk_score)
            if sig.alarm_triggered and ld_h is None and is_d:
                ld_h = r.time_until_disrupt * 1000.0
            fr = DiagnosticFrame(state=st, obs_mask=(True,) * 6, obs_vec=(st.z_vde_m, 0.0, st.w_21_m, st.omega_rot_krad, st.te_kev, st.beta_n), obs_p_rad_mw=st.p_rad_mw, obs_q95=st.q95, obs_f_gw=st.f_gw, obs_coil_i_ka=0.0)
            cp, cm = pid.step(fr, dt_s), mpc.step(fr, dt_s)
            pk_p = max(pk_p, (1.0 if cp.kill_switch_spi else 0.0) + max(0.0, st.f_gw - 0.75) + abs(st.z_vde_m) * 4.0)
            pk_m = max(pk_m, (1.0 if cm.kill_switch_spi else 0.0) + max(0.0, st.f_gw - 0.75) + abs(st.z_vde_m) * 4.0)
            if cp.kill_switch_spi and ld_p is None and is_d:
                ld_p = r.time_until_disrupt * 1000.0
            if cm.kill_switch_spi and ld_m is None and is_d:
                ld_m = r.time_until_disrupt * 1000.0
        h_scores.append(pk_h); p_scores.append(pk_p); m_scores.append(pk_m)  # noqa: E702
        if ld_h is not None:
            h_leads.append(ld_h)
        if ld_p is not None:
            p_leads.append(ld_p)
        if ld_m is not None:
            m_leads.append(ld_m)
    canaries = [compute_roc_auc(list(make_rng(900 + k).permutation(labels)), h_scores) for k in range(10)]
    return {
        "HELIX-MHD": _metrics(labels, h_scores, h_leads),
        "PID": _metrics(labels, p_scores, p_leads),
        "LinearMPC": _metrics(labels, m_scores, m_leads),
        "label_shuffle_canary_auc": round(float(np.mean(canaries)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    shots = stream_tokamark_subset(BATCHES, per_batch=52)
    n_dis = sum(1 for d, _, _, _ in shots if d)
    res = {
        "benchmark": "tokamark_v1_zero_shot", "model_version": "v0.3.0_precursor_manifold_hf1d",
        "dataset_id": DATASET_ID, "dataset_revision": DATASET_REV, "license": "CC BY 4.0",
        "zero_posthoc_offset": True, "pre_quench_guard_ms": 10.0,
        "active_plasma_domain": "flattop-start |Ip|>=80% Ip_max, active |Ip|>=50% Ip_max, t<=t_term-10ms",
        "cq_label_criterion": "(min_dIp/dt<-85MA/s & d10>40%) OR (min_dIp/dt<-20MA/s & d10>30% & f_gw>0.90)",
        "saddle_channel_handling": "spatial non-axisymmetric std_c(V_c - mean_c(V_c)) over finite channels",
        "n_shots": len(shots), "n_disruptive": n_dis, "n_non_disruptive": len(shots) - n_dis,
        "wall_time_s": round(time.perf_counter() - t0, 2), **_score_shots(shots),
    }
    out = Path(__file__).resolve().parents[1] / "docs" / "external_results" / "tokamark_v1_zero_shot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
