"""Pure-NumPy v0.3.0 PrecursorManifold feature extraction & L2 Mann-Whitney optimizer."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from run_tokamark_zero_shot import _metrics
from tokamark_io import ShotTuple

from helix_mhd.benchmarks.disruption_data import row_to_plasma_state
from helix_mhd.control.baselines import LinearMPCController, PIDController
from helix_mhd.core.calibration import (
    BASELINE_MANIFOLD_PARAMS,
    BASELINE_PRIOR_CONFIG,
    MANIFOLD_BOUNDS,
    MANIFOLD_KEYS,
    ManifoldRiskParams,
)
from helix_mhd.core.contracts import DiagnosticFrame
from helix_mhd.layer0.ep_invariants import ep2_trace_invariants, passive_ssi_dmd_generator
from helix_mhd.layer0.local_helicity import evaluate_helicity_state
from helix_mhd.layer0.precursor_manifold import PrecursorManifold

# (label, manifold_feats(T,18), v010_pk, v010_ld, pid_pk, mpc_pk, pid_ld, mpc_ld)
ShotFeature = tuple[int, np.ndarray, float, float | None, float, float, float | None, float | None]
_N_FEAT = 16


def extract_shot_features(shots: list[ShotTuple]) -> list[ShotFeature]:
    """Precompute v0.3.0 PrecursorManifold channels + v0.1.0/PID/MPC baselines per shot."""
    out: list[ShotFeature] = []
    cal0 = BASELINE_PRIOR_CONFIG.risk
    for is_d, _, rows, hf in shots:
        mf = PrecursorManifold(params=BASELINE_MANIFOLD_PARAMS)
        pid, mpc = PIDController(), LinearMPCController()
        win: list[np.ndarray] = []
        feats: list[list[float]] = []
        ema0 = pk0 = pk_p = pk_m = 0.0
        ld0 = ld_p = ld_m = None
        prev_t = rows[0].time
        for idx_r, r in enumerate(rows):
            st = row_to_plasma_state(r)
            dt_s, prev_t = max(r.time - prev_t, 0.002), r.time
            h = hf[idx_r]
            s = mf.step(
                r.v_loop, r.beta_n, r.z_error, r.n1rms, r.prad_peaking, dt_s,
                r.greenwald_fraction, r.q95, float(h[0]), float(h[1]), float(h[2]), float(h[3]), float(h[4]), float(h[5]),
            )
            basis = ManifoldRiskParams.feature_basis(s.b_phys, float(h[0]), float(h[1]), float(h[2]), float(h[3]), float(h[4]), float(h[5]), s.dvloop, s.dbetan, s.dzdt, s.n1_asym, s.prad_rel, s.svn_collapse, s.chi_f, s.pe_csd, s.allostatic_load)
            feats.append([*basis, dt_s, r.time_until_disrupt * 1000.0])
            win.append(np.array([r.z_error if math.isfinite(r.z_error) else 0.0, r.n1rms, r.prad_peaking * 0.01]))
            if len(win) > 8:
                win.pop(0)
            ep_k = ep2_trace_invariants(passive_ssi_dmd_generator(np.column_stack(win), dt_s, 1e-4)[:2, :2]).kappa_ep if len(win) >= 5 else 1.0
            hel = evaluate_helicity_state(st.w_21_m, st.w_32_m, 0.62, 0.51, 0.68, st.bt_t, 1.1, st.w_21_m * 0.04, st.w_32_m * 0.03, 0.0, st.omega_rot_krad * 1000.0)
            r0 = cal0.score_step(ep_k, hel.chirikov_gated, st.f_gw, st.q95, r.z_error, r.prad_peaking, st.beta_n)
            a0 = cal0.ema_alpha(dt_s)
            ema0 = a0 * ema0 + (1.0 - a0) * r0
            pk0 = max(pk0, ema0)
            if ema0 >= cal0.alarm_thr and ld0 is None and is_d:
                ld0 = r.time_until_disrupt * 1000.0
            fr = DiagnosticFrame(state=st, obs_mask=(True,) * 6, obs_vec=(st.z_vde_m, 0.0, st.w_21_m, st.omega_rot_krad, st.te_kev, st.beta_n), obs_p_rad_mw=st.p_rad_mw, obs_q95=st.q95, obs_f_gw=st.f_gw, obs_coil_i_ka=0.0)
            cp, cm = pid.step(fr, dt_s), mpc.step(fr, dt_s)
            pk_p = max(pk_p, (1.0 if cp.kill_switch_spi else 0.0) + max(0.0, st.f_gw - 0.75) + abs(st.z_vde_m) * 4.0)
            pk_m = max(pk_m, (1.0 if cm.kill_switch_spi else 0.0) + max(0.0, st.f_gw - 0.75) + abs(st.z_vde_m) * 4.0)
            if cp.kill_switch_spi and ld_p is None and is_d:
                ld_p = r.time_until_disrupt * 1000.0
            if cm.kill_switch_spi and ld_m is None and is_d:
                ld_m = r.time_until_disrupt * 1000.0
        out.append((1 if is_d else 0, np.asarray(feats, dtype=np.float64), pk0, ld0, pk_p, pk_m, ld_p, ld_m))
    return out


def vec_to_params(v: np.ndarray) -> ManifoldRiskParams:
    return ManifoldRiskParams(**{k: float(v[i]) for i, k in enumerate(MANIFOLD_KEYS)})


def eval_vec(v: np.ndarray, data: list[ShotFeature]) -> tuple[list[float], list[float]]:
    w, tau = v[:_N_FEAT], max(float(v[_N_FEAT]), 1e-4)
    scores, leads = [], []
    for y, arr, *_ in data:
        inst = arr[:, :_N_FEAT] @ w
        alphas = np.exp(-arr[:, _N_FEAT] / tau)
        ema, pk, pers, ld = 0.0, 0.0, 0, None
        for i in range(inst.size):
            ema = float(alphas[i]) * ema + (1.0 - float(alphas[i])) * (float(inst[i]) if i >= 2 else 0.0)
            if ema > pk:
                pk = ema
            pers = (pers + 1) if ema >= 0.72 else 0
            if y == 1 and ld is None and pers >= 2:
                ld = float(arr[i, _N_FEAT + 1])
        scores.append(pk)
        if ld is not None:
            leads.append(ld)
    return scores, leads


def _loss(v: np.ndarray, data: list[ShotFeature], v0: np.ndarray, scales: np.ndarray, lam: float) -> float:
    scores, _ = eval_vec(v, data)
    pos = np.array([s for d, s in zip(data, scores, strict=True) if d[0] == 1], dtype=np.float64)
    neg = np.array([s for d, s in zip(data, scores, strict=True) if d[0] == 0], dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 1.0
    sc, neg_top = max(float(np.std(scores)), 0.15) * 0.45, np.sort(neg)[-max(2, int(0.15 * neg.size)) :]
    full_mw = float(np.mean(1.0 / (1.0 + np.exp(np.clip((pos[:, None] - neg[None, :]) / sc, -30.0, 30.0)))))
    top_mw = float(np.mean(1.0 / (1.0 + np.exp(np.clip((pos[:, None] - neg_top[None, :]) / sc, -30.0, 30.0)))))
    return 0.60 * full_mw + 0.40 * top_mw + lam * float(np.sum(((v - v0) / scales) ** 2))


def fit_coord(data: list[ShotFeature], lam: float) -> np.ndarray:
    v0 = np.array([float(getattr(BASELINE_MANIFOLD_PARAMS, k)) for k in MANIFOLD_KEYS], dtype=np.float64)
    lo = np.array([MANIFOLD_BOUNDS[k][0] for k in MANIFOLD_KEYS], dtype=np.float64)
    hi = np.array([MANIFOLD_BOUNDS[k][1] for k in MANIFOLD_KEYS], dtype=np.float64)
    scales, best = hi - lo, v0.copy()
    best_l = _loss(v0, data, v0, scales, lam)
    for frac in (0.15, 0.06, 0.02):
        for i in range(v0.size):
            for sgn in (-1.0, 1.0):
                cand = best.copy()
                cand[i] = float(np.clip(cand[i] + sgn * frac * scales[i], lo[i], hi[i]))
                val = _loss(cand, data, v0, scales, lam)
                if val + 1e-9 < best_l:
                    best, best_l = cand, val
    return best


def full_report(labels: list[int], scores: list[float], leads: list[float]) -> dict[str, Any]:
    m = _metrics(labels, scores, leads)
    tp = sum(y == 1 and s >= 0.72 for y, s in zip(labels, scores, strict=True))
    fp = sum(y == 0 and s >= 0.72 for y, s in zip(labels, scores, strict=True))
    fn = sum(y == 1 and s < 0.72 for y, s in zip(labels, scores, strict=True))
    tn = sum(y == 0 and s < 0.72 for y, s in zip(labels, scores, strict=True))
    return {**m, "f1_at_072": round((2.0 * tp) / max(2 * tp + fp + fn, 1), 4), "fpr_at_072": round(fp / max(fp + tn, 1), 4)}
