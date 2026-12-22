"""disruption-py schema-exact benchmark adapter: ZOH dropouts, persistence, pure-NumPy ROC-AUC."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from helix_mhd.benchmarks.disruption_data import (
    DISRUPTION_PY_COLUMNS,
    DisruptionShotRow,
    generate_schema_exact_held_out_shots,
    load_disruption_rows,
    load_disruption_rows_with_mode,
    row_to_plasma_state,
)
from helix_mhd.core.calibration import BASELINE_PRIOR_CONFIG, RiskCalibrationParams
from helix_mhd.layer0.ep_invariants import ep2_trace_invariants, passive_ssi_dmd_generator
from helix_mhd.layer0.local_helicity import evaluate_helicity_state


def compute_roc_auc(labels: list[int], scores: list[float]) -> float:
    """Exact pure-NumPy Mann-Whitney U ROC-AUC with tie handling (NaN on single-class)."""
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            wins += 1.0 if sp > sn else (0.5 if sp == sn else 0.0)
    return wins / (len(pos) * len(neg))


def _zoh_row(r: DisruptionShotRow, held: dict[str, float]) -> DisruptionShotRow:
    def _u(k: str, val: float) -> float:
        if math.isfinite(val):
            held[k] = val
        return held[k]
    return DisruptionShotRow(
        shot=r.shot, time=r.time, ip=_u("ip", r.ip), ip_error=_u("ip_error", r.ip_error),
        z_error=_u("z_error", r.z_error), v_loop=_u("v_loop", r.v_loop), n_e=_u("n_e", r.n_e),
        greenwald_fraction=_u("fgw", r.greenwald_fraction), bt=_u("bt", r.bt),
        beta_n=_u("bn", r.beta_n), li=_u("li", r.li), q95=_u("q95", r.q95),
        n1rms=_u("n1", r.n1rms), prad_peaking=_u("prad", r.prad_peaking),
        v_0=_u("v0", r.v_0), kappa_area=_u("kap", r.kappa_area), time_until_disrupt=r.time_until_disrupt,
    )


def run_disruptionbench(
    seed: int = 42,
    data_path: Path | None = None,
    warning_horizon_s: float = 0.04,
    calibration: RiskCalibrationParams | None = None,
) -> dict[str, Any]:
    """Evaluate ZOH-dropout, persistence-gated SSI-DMD EP2 + helicity alarm with ROC-AUC."""
    cal = BASELINE_PRIOR_CONFIG.risk if calibration is None else calibration
    if data_path is not None:
        rows, data_mode = load_disruption_rows_with_mode(data_path)
    else:
        rows, data_mode = generate_schema_exact_held_out_shots(seed), "schema_exact_multi_rate_synthetic"
    by_shot: dict[int, list[DisruptionShotRow]] = {}
    for r in rows:
        by_shot.setdefault(r.shot, []).append(r)
    tp = fp = fn = tn = 0
    lead_times_ms: list[float] = []
    labels: list[int] = []
    max_scores: list[float] = []

    for shot_rows in by_shot.values():
        shot_rows.sort(key=lambda r: r.time)
        is_disruptive = shot_rows[-1].time_until_disrupt < 10.0
        alarm_lead_ms: float | None = None
        win: deque[np.ndarray] = deque(maxlen=8)
        held = {"ip": 1e6, "ip_error": 0.0, "z_error": 0.0, "v_loop": 1.2, "n_e": 0.8e20, "fgw": 0.65, "bt": 5.3, "bn": 2.0, "li": 0.95, "q95": 3.5, "n1": 0.003, "prad": 1.1, "v0": 15.0, "kap": 1.65}
        prev_t, risk_ema, persist, shot_peak = shot_rows[0].time, 0.0, 0, 0.0
        for raw_r in shot_rows:
            r = _zoh_row(raw_r, held)
            st = row_to_plasma_state(r)
            dt_s = max(r.time - prev_t, 0.002)
            prev_t = r.time
            win.append(np.array([r.z_error, r.n1rms, r.prad_peaking * 0.01], dtype=np.float64))
            if len(win) >= 5:
                h_eff = passive_ssi_dmd_generator(np.column_stack(list(win)), dt_s=dt_s, reg=1e-4)
                ep_k = ep2_trace_invariants(h_eff[:2, :2]).kappa_ep
            else:
                ep_k = 1.0
            hel = evaluate_helicity_state(
                st.w_21_m, st.w_32_m, 0.62, 0.51, 0.68, st.bt_t, 1.1,
                st.w_21_m * 0.04, st.w_32_m * 0.03, 0.0, st.omega_rot_krad * 1000.0,
            )
            risk = cal.score_step(ep_k, hel.chirikov_gated, st.f_gw, st.q95, r.z_error, r.prad_peaking, st.beta_n)
            alpha = cal.ema_alpha(dt_s)
            risk_ema = alpha * risk_ema + (1.0 - alpha) * risk
            if risk_ema > shot_peak:
                shot_peak = risk_ema
            if risk_ema >= cal.alarm_thr:
                persist += 1
                if persist >= 2 and alarm_lead_ms is None:
                    alarm_lead_ms = r.time_until_disrupt * 1000.0
            else:
                persist = 0
        labels.append(1 if is_disruptive else 0)
        max_scores.append(shot_peak)
        if is_disruptive:
            if alarm_lead_ms is not None and alarm_lead_ms >= warning_horizon_s * 1000.0:
                tp += 1
                lead_times_ms.append(alarm_lead_ms)
            else:
                fn += 1
        else:
            if alarm_lead_ms is not None:
                fp += 1
            else:
                tn += 1
    mean_lead = round(float(np.mean(lead_times_ms)) if lead_times_ms else 0.0, 2)
    auc = compute_roc_auc(labels, max_scores)
    return {
        "benchmark": "disruptionbench_adapter", "schema_source": "disruption-py (C-Mod/DIII-D/EAST)",
        "data_source": str(data_path) if data_path else "schema_exact_held_out_synthetic",
        "data_mode": data_mode, "seed": seed, "shots_evaluated": len(by_shot),
        "tpr": round(tp / max(tp + fn, 1), 4), "fpr": round(fp / max(fp + tn, 1), 4),
        "roc_auc": round(auc, 4) if math.isfinite(auc) else None,
        "mean_warning_lead_ms": mean_lead, "mean_lead_ms": mean_lead,
    }


__all__ = [
    "DISRUPTION_PY_COLUMNS", "DisruptionShotRow", "compute_roc_auc",
    "generate_schema_exact_held_out_shots", "load_disruption_rows",
    "row_to_plasma_state", "run_disruptionbench",
]
