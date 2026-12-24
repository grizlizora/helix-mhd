"""Zero-leakage offline evaluation of MultiProtoImmuneGate on TokaMark-v1 temporal split."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from helix_mhd.benchmarks.disruptionbench_adapter import compute_roc_auc
from helix_mhd.core.calibration import BASELINE_MANIFOLD_PARAMS, MANIFOLD_KEYS
from helix_mhd.core.regime_gate_np import MultiProtoImmuneGate

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / ".hf_cache" / "tokamark_v1_manifold_cache.npz"
OUT_PATH = ROOT / "benchmarks" / "results" / "multiproto_mast_eval.json"
CAL_PATH = ROOT / "docs" / "external_results" / "calibrated_params.json"
TRAIN_BATCHES, TEST_BATCHES, _N_FEAT = ("batch_00000.tar", "batch_00001.tar"), ("batch_00002.tar", "batch_00003.tar"), 16


def _report(labels: list[int], scores: list[float], leads: list[float]) -> dict[str, Any]:
    auc, order = compute_roc_auc(labels, scores), sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    n_pos, n_neg, tp, fp = sum(labels), len(labels) - sum(labels), 0, 0
    ap, prev_r, tpr5, fpr90 = 0.0, 0.0, 0.0, 1.0
    for idx in order:
        tp, fp = tp + int(labels[idx] == 1), fp + int(labels[idx] == 0)
        r, f = tp / max(n_pos, 1), fp / max(n_neg, 1)
        ap, prev_r = ap + (tp / max(tp + fp, 1)) * (r - prev_r), r
        tpr5, fpr90 = max(tpr5, r) if f <= 0.05 else tpr5, min(fpr90, f) if r >= 0.90 else fpr90
    tp0 = sum(y == 1 and s >= 0.72 for y, s in zip(labels, scores, strict=True))
    fp0 = sum(y == 0 and s >= 0.72 for y, s in zip(labels, scores, strict=True))
    fn0 = sum(y == 1 and s < 0.72 for y, s in zip(labels, scores, strict=True))
    tn0 = sum(y == 0 and s < 0.72 for y, s in zip(labels, scores, strict=True))
    arr = np.asarray(leads, dtype=np.float64)
    return {
        "roc_auc": round(auc, 4) if math.isfinite(auc) else None, "pr_auc": round(ap, 4),
        "tpr_at_fpr_5pct": round(tpr5, 4), "fpr_at_tpr_90pct": round(fpr90, 4),
        "f1_at_072": round((2.0 * tp0) / max(2 * tp0 + fp0 + fn0, 1), 4),
        "fpr_at_072": round(fp0 / max(fp0 + tn0, 1), 4),
        "median_lead_ms": round(float(np.median(arr)), 2) if arr.size else 0.0,
    }


def _load_or_stream() -> tuple[list[int], list[int], list[tuple[int, np.ndarray]], list[tuple[int, np.ndarray]]]:
    if CACHE_PATH.exists():
        d = np.load(CACHE_PATH, allow_pickle=False)
        tr_y, te_y = [int(x) for x in d["tr_y"]], [int(x) for x in d["te_y"]]
        return ([int(x) for x in d["tr_ids"]], [int(x) for x in d["te_ids"]], [(tr_y[i], np.asarray(d[f"tr_{i}"], dtype=np.float64)) for i in range(len(tr_y))], [(te_y[i], np.asarray(d[f"te_{i}"], dtype=np.float64)) for i in range(len(te_y))])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from calib_math import extract_shot_features
    from tokamark_io import stream_tokamark_subset

    tr_raw, te_raw = stream_tokamark_subset(TRAIN_BATCHES, per_batch=52), stream_tokamark_subset(TEST_BATCHES, per_batch=52)
    tr_ids, te_ids = [r[0].shot for _, _, r, _ in tr_raw], [r[0].shot for _, _, r, _ in te_raw]
    tr_s = [(it[0], it[1]) for it in extract_shot_features(tr_raw)]
    te_s = [(it[0], it[1]) for it in extract_shot_features(te_raw)]
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "tr_ids": np.asarray(tr_ids, dtype=np.int64), "te_ids": np.asarray(te_ids, dtype=np.int64),
        "tr_y": np.asarray([y for y, _ in tr_s], dtype=np.int64), "te_y": np.asarray([y for y, _ in te_s], dtype=np.int64),
        **{f"tr_{i}": arr for i, (_, arr) in enumerate(tr_s)}, **{f"te_{i}": arr for i, (_, arr) in enumerate(te_s)},
    }
    np.savez_compressed(CACHE_PATH, **payload)
    return tr_ids, te_ids, tr_s, te_s


def _eval_manifold(v: np.ndarray, shots: list[tuple[int, np.ndarray]]) -> tuple[list[float], list[float]]:
    w, tau, scores, leads = v[:_N_FEAT], max(float(v[_N_FEAT]), 1e-4), [], []
    for y, arr in shots:
        inst, alphas = arr[:, :_N_FEAT] @ w, np.exp(-arr[:, _N_FEAT] / tau)
        ema, pk, pers, ld = 0.0, 0.0, 0, None
        for i in range(inst.size):
            ema = float(alphas[i]) * ema + (1.0 - float(alphas[i])) * (float(inst[i]) if i >= 2 else 0.0)
            pk, pers = max(pk, ema), (pers + 1) if ema >= 0.72 else 0
            if y == 1 and ld is None and pers >= 2:
                ld = float(arr[i, _N_FEAT + 1])
        scores.append(pk)
        if ld is not None:
            leads.append(ld)
    return scores, leads


def main() -> None:
    t0 = time.perf_counter()
    tr_ids, te_ids, tr_s, te_s = _load_or_stream()
    assert set(tr_ids).isdisjoint(te_ids) and max(tr_ids) < min(te_ids), "Temporal split violated"
    anc = np.vstack([arr[2:, :_N_FEAT] for y, arr in tr_s if y == 0 and arr.shape[0] > 2])
    sup = np.vstack([arr[max(2, int(0.8 * arr.shape[0])) :, :_N_FEAT] for y, arr in tr_s if y == 1 and arr.shape[0] > 2])
    mu, iqr = np.median(anc, axis=0), np.percentile(anc, 75.0, axis=0) - np.percentile(anc, 25.0, axis=0)
    scale = np.where(iqr > 1e-3, iqr, np.maximum(np.std(anc, axis=0), 1e-3))
    gate = MultiProtoImmuneGate().fit_self_boundary((anc - mu) / scale, (sup - mu) / scale, max_proto=64, k_mad=2.5)
    te_y = [y for y, _ in te_s]
    v0 = np.array([float(getattr(BASELINE_MANIFOLD_PARAMS, k)) for k in MANIFOLD_KEYS], dtype=np.float64)
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8")) if CAL_PATH.exists() else {}
    vc = np.array([float(cal["after_params"][k]) for k in MANIFOLD_KEYS], dtype=np.float64) if "after_params" in cal else v0
    (sc_base, ld_base), (sc_cal, ld_cal) = _eval_manifold(v0, te_s), _eval_manifold(vc, te_s)
    g_scores, g_leads, n_steps, t_gate = [], [], 0, 0.0
    for y, arr in te_s:
        xs, alphas = (arr[:, :_N_FEAT] - mu) / scale, np.exp(-arr[:, _N_FEAT] / float(BASELINE_MANIFOLD_PARAMS.tau_ema_s))
        ema, pk, pers, ld = 0.0, 0.0, 0, None
        for i in range(xs.shape[0]):
            ts = time.perf_counter()
            av = float(gate.alpha(xs[i]))
            t_gate, n_steps = t_gate + (time.perf_counter() - ts), n_steps + 1
            ema = float(alphas[i]) * ema + (1.0 - float(alphas[i])) * (av if i >= 2 else 0.0)
            pk, pers = max(pk, ema), (pers + 1) if ema >= 0.72 else 0
            if y == 1 and ld is None and pers >= 2:
                ld = float(arr[i, _N_FEAT + 1])
        g_scores.append(pk)
        if ld is not None:
            g_leads.append(ld)
    rep_b, rep_c, rep_g = _report(te_y, sc_base, ld_base), _report(te_y, sc_cal, ld_cal), _report(te_y, g_scores, g_leads)
    promoted = bool(rep_g["roc_auc"] is not None and rep_c["roc_auc"] is not None and rep_g["roc_auc"] > rep_c["roc_auc"] and rep_g["pr_auc"] >= rep_c["pr_auc"] and rep_g["fpr_at_072"] <= rep_c["fpr_at_072"])
    out = {
        "benchmark": "multiproto_immune_gate_tokamark_v1", "zero_overlap": True, "zero_posthoc_offset": True,
        "train_shot_range": [min(tr_ids), max(tr_ids)], "test_shot_range": [min(te_ids), max(te_ids)],
        "n_train": len(tr_s), "n_test": len(te_s), "tau_self": round(gate.tau_self, 4), "tau_novel": round(gate.tau_novel, 4),
        "gate_mean_latency_us": round((t_gate / max(n_steps, 1)) * 1e6, 2),
        "baseline_precursor_prior": rep_b, "baseline_precursor_calibrated": rep_c,
        "multiproto_immune_gate": rep_g, "promoted_to_production": promoted, "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
