"""Zero-leakage temporal v0.3.0 PrecursorManifold calibration on TokaMark-v1 (CC BY 4.0)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from calib_math import eval_vec, extract_shot_features, fit_coord, full_report, vec_to_params
from tokamark_io import DATASET_ID, DATASET_REV, stream_tokamark_subset

from helix_mhd.benchmarks.disruptionbench_adapter import compute_roc_auc
from helix_mhd.core.calibration import (
    BASELINE_MANIFOLD_PARAMS,
    MANIFOLD_BOUNDS,
    MANIFOLD_KEYS,
    RELIABILITY_WEIGHTS,
    CalibratedManifoldConfig,
)
from helix_mhd.core.device import make_rng

TRAIN_BATCHES = ("batch_00000.tar", "batch_00001.tar")
TEST_BATCHES = ("batch_00002.tar", "batch_00003.tar")


def main() -> None:
    t0 = time.perf_counter()
    train_raw = stream_tokamark_subset(TRAIN_BATCHES, per_batch=52)
    test_raw = stream_tokamark_subset(TEST_BATCHES, per_batch=52)
    tr_ids, te_ids = [r[0].shot for _, _, r, _ in train_raw], [r[0].shot for _, _, r, _ in test_raw]
    assert set(tr_ids).isdisjoint(te_ids) and max(tr_ids) < min(te_ids), "Temporal split violated!"
    tr_feat, te_feat = extract_shot_features(train_raw), extract_shot_features(test_raw)

    # Stratified 3-fold OOF CV strictly inside Train to select L2 prior regularization lambda
    pos_idx = [i for i, d in enumerate(tr_feat) if d[0] == 1]
    neg_idx = [i for i, d in enumerate(tr_feat) if d[0] == 0]
    best_lam, best_cv = 0.05, -1.0
    for lam in (0.01, 0.05, 0.20, 0.80):
        oof_y, oof_s = [], []
        for fold in range(3):
            va_set = {pos_idx[i] for i in range(fold, len(pos_idx), 3)} | {neg_idx[i] for i in range(fold, len(neg_idx), 3)}
            tr_f = [tr_feat[i] for i in range(len(tr_feat)) if i not in va_set]
            va_f = [tr_feat[i] for i in range(len(tr_feat)) if i in va_set]
            sc_f, _ = eval_vec(fit_coord(tr_f, lam), va_f)
            oof_y.extend(d[0] for d in va_f)
            oof_s.extend(sc_f)
        auc_cv = compute_roc_auc(oof_y, oof_s)
        if math.isfinite(auc_cv) and auc_cv > best_cv:
            best_cv, best_lam = auc_cv, lam

    v0 = np.array([float(getattr(BASELINE_MANIFOLD_PARAMS, k)) for k in MANIFOLD_KEYS], dtype=np.float64)
    v_cal = fit_coord(tr_feat, best_lam)
    te_y = [d[0] for d in te_feat]
    sc_b, ld_b = eval_vec(v0, te_feat)
    sc_a, ld_a = eval_vec(v_cal, te_feat)
    rep_v010 = full_report(te_y, [d[2] for d in te_feat], [d[3] for d in te_feat if d[3] is not None])
    rep_b, rep_a = full_report(te_y, sc_b, ld_b), full_report(te_y, sc_a, ld_a)
    rep_pid = full_report(te_y, [d[4] for d in te_feat], [d[6] for d in te_feat if d[6] is not None])
    rep_mpc = full_report(te_y, [d[5] for d in te_feat], [d[7] for d in te_feat if d[7] is not None])
    canaries = [compute_roc_auc(list(make_rng(900 + k).permutation(te_y)), sc_a) for k in range(10)]
    canary_auc = round(float(np.mean(canaries)), 4)
    after_p = vec_to_params(v_cal)
    promoted = bool(
        rep_a["roc_auc"] is not None and rep_b["roc_auc"] is not None
        and rep_a["roc_auc"] > rep_b["roc_auc"] and 0.35 <= canary_auc <= 0.65 and after_p.within_bounds()
    )
    active_cfg = CalibratedManifoldConfig(
        risk=after_p if promoted else BASELINE_MANIFOLD_PARAMS,
        reliability_weights=dict(RELIABILITY_WEIGHTS),
    )
    artifact: dict[str, Any] = {
        "schema_version": "3.0", "model_version": "v0.3.0_precursor_manifold_hf1d",
        "dataset_id": DATASET_ID, "dataset_revision": DATASET_REV,
        "license": "CC BY 4.0", "zero_overlap": True, "zero_posthoc_offset": True,
        "train_batches": list(TRAIN_BATCHES), "test_batches": list(TEST_BATCHES),
        "train_shot_range": [min(tr_ids), max(tr_ids)], "test_shot_range": [min(te_ids), max(te_ids)],
        "n_train": len(tr_feat), "n_train_dis": sum(d[0] for d in tr_feat), "n_train_non_dis": len(tr_feat) - sum(d[0] for d in tr_feat),
        "n_test": len(te_feat), "n_test_dis": sum(te_y), "n_test_non_dis": len(te_y) - sum(te_y),
        "selected_l2_lambda": best_lam, "train_oof_cv_auc": round(best_cv, 4),
        "reliability_weights": dict(RELIABILITY_WEIGHTS),
        "prior_bounds": {k: [float(b[0]), float(b[1])] for k, b in MANIFOLD_BOUNDS.items()},
        "before_params": asdict(BASELINE_MANIFOLD_PARAMS), "after_params": asdict(after_p),
        "promoted": promoted, "sha256": active_cfg.sha256(),
        "blind_test_v010_baseline": rep_v010,
        "blind_test_before": rep_b, "blind_test_after": rep_a,
        "blind_test_pid": rep_pid, "blind_test_mpc": rep_mpc,
        "canary_auc": canary_auc, "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    out = Path(__file__).resolve().parents[1] / "docs" / "external_results" / "calibrated_params.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
