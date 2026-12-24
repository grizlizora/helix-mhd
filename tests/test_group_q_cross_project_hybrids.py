"""Group Q: 9-project cross-synthesis hybrids, 2D IR guards & Z3 T7-T10 anti-vacuity."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.core.hybrid_precursor_guards import (
    anti_latch_cusum_step,
    frenet_coherence_step,
    global_collapse_triad,
    landau_cusp_hysteresis,
    log_iqr_normalize,
    mse_optimal_e_clip,
    probe_outlier_split,
)
from helix_mhd.layer0.camera_hybrid_guards import (
    boundary_split_quorum,
    circular_floating_origin_t2,
    pga2d_motor_lie_residual,
    single_gram_tau_mat,
    unbalanced_wfr_patches,
)


def test_pillar1_precursor_hybrids_elm_triad_cusum_landau_frenet_clip() -> None:
    """Verify Pillar 1: ELM split, collapse triad, anti-latch CUSUM, Landau fold, Frenet, norm/clip."""
    rng = np.random.default_rng(22)
    sig = rng.normal(0.0, 0.2, size=100)
    sig[42] = 18.0  # 1% heavy-tail ELM spike (> 12 * Q95)
    xs, xo, active = probe_outlier_split(sig)
    assert active is True and float(np.max(np.abs((xs + xo) - sig))) < 1e-12 and float(np.max(np.abs(xo))) > 15.0
    _, xo_calm, act_calm = probe_outlier_split(rng.normal(0.0, 0.2, size=100))
    assert act_calm is False and float(np.max(np.abs(xo_calm))) == 0.0

    # Global coherent slow collapse vs localized 1-channel spike
    t = np.linspace(0.0, 1.0, 24)
    drift = np.exp(2.2 * t)[:, None]
    win_global = drift @ np.ones((1, 8)) + rng.normal(0.0, 0.01, size=(24, 8))
    win_local = rng.normal(0.0, 0.01, size=(24, 8))
    win_local[:, 0] += 15.0 * np.exp(2.2 * t)
    tr_g, tr_l = global_collapse_triad(win_global), global_collapse_triad(win_local)
    assert tr_g["c_global"] > 0.60 and tr_l["c_global"] < 0.05 and tr_g["ipr"] < 0.20 and tr_l["ipr"] > 0.95

    # Anti-latch CUSUM decays fast after isolated ELM spike
    s_spike, trig = anti_latch_cusum_step(15.0, 0.0, 0.2, 0.0, k=0.5, h=5.0)
    assert trig is True and s_spike <= 7.5
    s_calm, trig_calm = anti_latch_cusum_step(0.0, 0.0, 0.2, s_spike, k=0.5, h=5.0)
    assert s_calm < 0.5 * s_spike and trig_calm is False
    assert anti_latch_cusum_step(float("nan"), 0.0, 0.2, 2.0) == (2.0, False)

    # Landau-Cusp Schmitt hysteresis exact fold at |h| = 1
    q_lo, _ = landau_cusp_hysteresis(0.5, -1.0)
    q_hi, _ = landau_cusp_hysteresis(0.5, 1.0)
    assert q_lo < 0.0 < q_hi
    q_fold_p, g_p = landau_cusp_hysteresis(1.05, -1.0)
    q_fold_n, _ = landau_cusp_hysteresis(-1.05, 1.0)
    assert q_fold_p > 1.0 and g_p > 1.0 and q_fold_n < -1.0

    # Frenet parallel-transport coherence: +1.0 on circular arc vs <= 0 on zigzag
    d = 0.2
    t0 = np.array([1.0, 0.0])
    n0 = np.array([0.0, 1.0])
    _, t1, n1 = frenet_coherence_step(t0, n0, np.array([math.cos(d), math.sin(d)]))
    tau_arc, _, _ = frenet_coherence_step(t1, n1, np.array([math.cos(2.0 * d), math.sin(2.0 * d)]))
    tau_zig, _, _ = frenet_coherence_step(t1, n1, np.array([1.0, 0.0]))
    assert tau_arc > 0.999 and tau_zig <= 0.0

    # Log-IQR normalization & MSE-optimal e_clip
    z = log_iqr_normalize(np.array([0.0, 1.0, 2.0, 100.0, float("nan")]))
    assert np.all(np.isfinite(z)) and abs(float(np.median(z))) < 1e-9
    c_opt = mse_optimal_e_clip(np.linspace(0.02, 0.9, 64), rng.uniform(0.1, 1.0, size=64))
    assert 1e-3 <= c_opt <= 0.5
    # 1e155 overflow hardening across Pillar 1
    assert math.isfinite(global_collapse_triad(win_global * 1e155)["c_global"])
    assert all(math.isfinite(v) for v in landau_cusp_hysteresis(1e155, -1.0))
    tau_big, tb, nb = frenet_coherence_step(t0 * 1e155, n0 * 1e155, np.array([math.cos(d), math.sin(d)]) * 1e155)
    assert math.isfinite(tau_big) and np.all(np.isfinite(tb)) and abs(float(np.linalg.norm(tb)) - 1.0) < 1e-9 and np.all(np.isfinite(nb))
    assert 1e-3 <= mse_optimal_e_clip(np.linspace(0.02, 0.9, 16), np.full(16, 1e155)) <= 0.5


def test_pillar2_camera_hybrid_guards() -> None:
    """Verify Pillar 2: single-Gram tau_mat, WFR self-distance, 2D PGA residual, quorum, T^2 origin."""
    glare = np.outer(np.linspace(1.0, 4.0, 8), np.linspace(0.5, 2.0, 8))
    fog = np.full((8, 8), 500.0)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 8), np.linspace(-1.0, 1.0, 8), indexing="ij")
    filament = np.exp(-((yy - 0.5 * xx) ** 2) / 0.08) + 0.6 * np.exp(-((xx + 0.4 * yy) ** 2) / 0.12)
    assert single_gram_tau_mat(glare) < 1e-9 and single_gram_tau_mat(fog) == 0.0
    assert single_gram_tau_mat(filament) > 0.25

    a_g = np.exp(-((yy + 0.3) ** 2 + (xx + 0.3) ** 2) / 0.2)[:4, :4]
    b_g = np.exp(-((yy - 0.3) ** 2 + (xx - 0.3) ** 2) / 0.2)[:4, :4]
    assert unbalanced_wfr_patches(a_g, a_g) == 0.0 and unbalanced_wfr_patches(a_g, b_g) > 0.01

    assert pga2d_motor_lie_residual((1.2, -0.5, 0.7), (1.2, -0.5, 0.7)) < 1e-12
    assert pga2d_motor_lie_residual((0.0, 0.0, 0.0), (0.0, 0.0, 1e-8)) > 0.0
    r1 = pga2d_motor_lie_residual((0.2, 0.3, 0.4), (0.5, -0.1, 0.9))
    assert r1 > 0.05

    win, stab = boundary_split_quorum(0.50, 0.50, delta=0.10)
    assert win is True and stab is False and boundary_split_quorum(0.90, 0.40, delta=0.10) == (True, True)
    assert boundary_split_quorum(0.0, 0.0)[1] is False and boundary_split_quorum(-1.0, -1.0)[1] is False
    # 1e155 overflow hardening across Pillar 2
    assert single_gram_tau_mat(filament * 1e155) > 0.25
    assert math.isfinite(unbalanced_wfr_patches(a_g * 1e155, b_g * 1e155)) and unbalanced_wfr_patches(a_g * 1e155, a_g * 1e155) == 0.0
    assert math.isfinite(pga2d_motor_lie_residual((0.0, 0.0, 0.0), (1e155, 1e155, 0.2)))

    phi_wrap = np.array([0.05, 2.0 * math.pi - 0.05])
    th_wrap = np.array([0.02, 2.0 * math.pi - 0.02])
    p0, t0 = circular_floating_origin_t2(phi_wrap, th_wrap)
    assert min(p0, 2.0 * math.pi - p0) < 1e-9 and min(t0, 2.0 * math.pi - t0) < 1e-9
    # Antipodal zero-resultant triggers deterministic lex-min fallback
    p_anti, _ = circular_floating_origin_t2(np.array([0.2, 0.2 + math.pi]), np.array([0.5, 0.5]))
    assert abs(p_anti - 0.2) < 1e-9


def test_z3_hybrid_invariants_t7_to_t10_and_anti_vacuity() -> None:
    """Verify Z3 returns 4 x unsat on T7-T10 and sat on mutated negative theorems (anti-vacuity)."""
    z3_bin = shutil.which("z3")
    if z3_bin is None:
        pytest.skip("z3 solver binary not installed in PATH")
    smt = Path(__file__).resolve().parents[1] / "formal" / "helix_mhd_hybrid_invariants.smt2"
    txt = smt.read_text(encoding="utf-8")
    proc = subprocess.run([z3_bin, str(smt)], capture_output=True, text=True, check=True, timeout=30)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines == ["unsat"] * 4, f"Expected 4 x unsat from Z3, got: {lines}"

    # Anti-vacuity: mutate one bound/sign per theorem T7-T10 and prove Z3 finds counterexample (sat)
    mutants = [
        txt.replace("(- (+ (* xl y) (* x yl)) (* xl yl))", "(+ (+ (* xl y) (* x yl)) (* xl yl))", 1),
        txt.replace("(assert (> c1 0.0))", "(assert (< c1 0.0))", 1),
        txt.replace("(assert (> r0 0.0))", "(assert (< r0 0.0))", 1),
        txt.replace("(define-fun j2 () Real (- i2 p1))", "(define-fun j2 () Real (+ i2 p1))", 1),
    ]
    for idx, mut in enumerate(mutants):
        mp = subprocess.run([z3_bin, "-in"], input=mut, capture_output=True, text=True, check=True, timeout=30)
        res = [ln.strip() for ln in mp.stdout.splitlines() if ln.strip()]
        assert res[idx] == "sat", f"Theorem T{7 + idx} mutant did not produce sat (vacuity risk): {res}"
