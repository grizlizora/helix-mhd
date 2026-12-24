"""Zero-leakage offline TokaMark-v1 audit of ELM/Collapse Triad + Anti-Latch CUSUM hybrid."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from helix_mhd.benchmarks.disruptionbench_adapter import compute_roc_auc
from helix_mhd.core.calibration import BASELINE_MANIFOLD_PARAMS, MANIFOLD_KEYS
from helix_mhd.core.hybrid_precursor_guards import (
    anti_latch_cusum_step,
    global_collapse_triad,
    probe_outlier_split,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / ".hf_cache" / "tokamark_v1_manifold_cache.npz"
CAL_PATH = ROOT / "docs" / "external_results" / "calibrated_params.json"
OUT_PATH = ROOT / "benchmarks" / "results" / "hybrid_mast_eval.json"
_N_FEAT, _TRIAD_COLS = 16, [0, 1, 3, 7, 8, 9]


def _mw_top15_loss(labels: list[int], scores: list[float]) -> float:
    pos = np.array([s for y, s in zip(labels, scores, strict=True) if y == 1], dtype=np.float64)
    neg = np.array([s for y, s in zip(labels, scores, strict=True) if y == 0], dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 1.0
    sc, neg_top = max(float(np.std(scores)), 0.15) * 0.45, np.sort(neg)[-max(2, int(0.15 * neg.size)) :]
    full_mw = float(np.mean(1.0 / (1.0 + np.exp(np.clip((pos[:, None] - neg[None, :]) / sc, -30.0, 30.0)))))
    top_mw = float(np.mean(1.0 / (1.0 + np.exp(np.clip((pos[:, None] - neg_top[None, :]) / sc, -30.0, 30.0)))))
    return round(0.60 * full_mw + 0.40 * top_mw, 4)


def _report(labels: list[int], scores: list[float], leads: list[float]) -> dict[str, Any]:
    auc, order = compute_roc_auc(labels, scores), sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    n_pos, n_neg, tp, fp = sum(labels), len(labels) - sum(labels), 0, 0
    ap, prev_r, tpr5, fpr90 = 0.0, 0.0, 0.0, 1.0
    for idx in order:
        tp, fp = tp + int(labels[idx] == 1), fp + int(labels[idx] == 0)
        r, f = tp / max(n_pos, 1), fp / max(n_neg, 1)
        ap, prev_r = ap + (tp / max(tp + fp, 1)) * (r - prev_r), r
        tpr5, fpr90 = max(tpr5, r) if f <= 0.05 else tpr5, min(fpr90, f) if r >= 0.90 else fpr90
    tp0, fp0 = sum(y == 1 and s >= 0.72 for y, s in zip(labels, scores, strict=True)), sum(y == 0 and s >= 0.72 for y, s in zip(labels, scores, strict=True))
    fn0, tn0 = sum(y == 1 and s < 0.72 for y, s in zip(labels, scores, strict=True)), sum(y == 0 and s < 0.72 for y, s in zip(labels, scores, strict=True))
    arr = np.asarray(leads, dtype=np.float64)
    return {
        "roc_auc": round(auc, 4) if math.isfinite(auc) else None, "pr_auc": round(ap, 4),
        "tpr_at_fpr_5pct": round(tpr5, 4), "fpr_at_tpr_90pct": round(fpr90, 4),
        "f1_at_072": round((2.0 * tp0) / max(2 * tp0 + fp0 + fn0, 1), 4),
        "fpr_at_072": round(fp0 / max(fp0 + tn0, 1), 4),
        "median_lead_ms": round(float(np.median(arr)), 2) if arr.size else 0.0, "mw_top15_loss": _mw_top15_loss(labels, scores),
    }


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


def _shot_triad(arr: np.ndarray) -> np.ndarray:
    sub, out = arr[:, _TRIAD_COLS].copy(), np.zeros(arr.shape[0], dtype=np.float64)
    for i in range(3, sub.shape[0]):
        win = sub[max(0, i - 9) : i + 1].copy()
        win[:, 1], _, _ = probe_outlier_split(win[:, 1])
        out[i] = global_collapse_triad(win, dt_s=float(arr[i, _N_FEAT]))["c_global"]
    return out


def _eval_cusum(shots: list[tuple[int, np.ndarray]], mu: float, mad: float) -> tuple[list[float], list[float]]:
    scores, leads = [], []
    for y, arr in shots:
        tri, s_val, pk, ld = _shot_triad(arr), 0.0, 0.0, None
        for i in range(tri.size):
            s_val, trig = anti_latch_cusum_step(float(tri[i]), mu, mad, s_val, k=0.5, h=5.0)
            pk = max(pk, s_val / 5.0)
            if y == 1 and ld is None and trig:
                ld = float(arr[i, _N_FEAT + 1])
        scores.append(pk)
        if ld is not None:
            leads.append(ld)
    return scores, leads


def main() -> None:
    t0 = time.perf_counter()
    assert CACHE_PATH.exists(), f"Missing TokaMark-v1 cache: {CACHE_PATH}"
    d = np.load(CACHE_PATH, allow_pickle=False)
    tr_ids, te_ids = [int(x) for x in d["tr_ids"]], [int(x) for x in d["te_ids"]]
    assert set(tr_ids).isdisjoint(te_ids) and max(tr_ids) < min(te_ids), "Temporal split violated"
    tr_y, te_y = [int(x) for x in d["tr_y"]], [int(x) for x in d["te_y"]]
    tr_s = [(tr_y[i], np.asarray(d[f"tr_{i}"], dtype=np.float64)) for i in range(len(tr_y))]
    te_s = [(te_y[i], np.asarray(d[f"te_{i}"], dtype=np.float64)) for i in range(len(te_y))]
    h_tri = np.concatenate([_shot_triad(arr)[3:] for y, arr in tr_s if y == 0 and arr.shape[0] > 3])
    mu_tr, mad_tr = float(np.median(h_tri)), max(float(np.median(np.abs(h_tri - float(np.median(h_tri))))), 1e-4)
    v0 = np.array([float(getattr(BASELINE_MANIFOLD_PARAMS, k)) for k in MANIFOLD_KEYS], dtype=np.float64)
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8")) if CAL_PATH.exists() else {}
    vc = np.array([float(cal["after_params"][k]) for k in MANIFOLD_KEYS], dtype=np.float64) if "after_params" in cal else v0
    (tr_cal, _), (tr_hyb, _) = _eval_manifold(vc, tr_s), _eval_cusum(tr_s, mu_tr, mad_tr)
    best_w = min((0.0, 0.05, 0.10, 0.20, 0.35), key=lambda w: _mw_top15_loss(tr_y, [c + w * h for c, h in zip(tr_cal, tr_hyb, strict=True)]))
    (sc_b, ld_b), (sc_c, ld_c), (sc_h, ld_h) = _eval_manifold(v0, te_s), _eval_manifold(vc, te_s), _eval_cusum(te_s, mu_tr, mad_tr)
    rep_b, rep_c, rep_h = _report(te_y, sc_b, ld_b), _report(te_y, sc_c, ld_c), _report(te_y, sc_h, ld_h)
    rep_bl = _report(te_y, [c + best_w * h for c, h in zip(sc_c, sc_h, strict=True)], ld_c)
    promoted = bool(best_w > 0.0 and rep_bl["roc_auc"] is not None and rep_c["roc_auc"] is not None and rep_bl["roc_auc"] > rep_c["roc_auc"] and rep_bl["tpr_at_fpr_5pct"] > rep_c["tpr_at_fpr_5pct"] and rep_bl["pr_auc"] >= rep_c["pr_auc"] and rep_bl["fpr_at_072"] <= rep_c["fpr_at_072"])
    out = {
        "benchmark": "hybrid_triad_cusum_tokamark_v1", "zero_overlap": True, "zero_posthoc_offset": True,
        "train_shot_range": [min(tr_ids), max(tr_ids)], "test_shot_range": [min(te_ids), max(te_ids)],
        "train_mu_triad": round(mu_tr, 4), "train_mad_triad": round(mad_tr, 4), "train_selected_w_hybrid": best_w,
        "baseline_precursor_prior": rep_b, "baseline_precursor_calibrated": rep_c,
        "hybrid_triad_cusum_standalone": rep_h, "hybrid_train_selected_blend": rep_bl,
        "promoted_to_production": promoted, "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
