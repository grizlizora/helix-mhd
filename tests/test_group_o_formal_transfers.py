"""Group O: Transferable math & formal proofs (Z3 SMT-LIB2, MondrianHTACI, MP, quintic, Schur, BAR)."""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.core.math_guards import (
    MondrianHTACI,
    marchenko_pastur_spike,
    quintic_c2_switch,
    schur_residual_entropy,
)
from helix_mhd.layer0.confounder_danger import LatentConfounderSynthesizer
from helix_mhd.layer0.precursor_manifold import PrecursorManifold
from helix_mhd.layer34.actuator_merge import quintic_blend
from helix_mhd.layer34.safety_shield import ConformalCBFShield


def test_quintic_c2_switch_bounds_symmetry_and_derivatives() -> None:
    """Verify quintic C^2 switch bounds [0,1], symmetry s(u)+s(1-u)=1, zero 1st/2nd derivatives."""
    assert quintic_c2_switch(0.0, 1.0) == 1.0 and quintic_c2_switch(1.0, 1.0) == 0.0
    assert quintic_c2_switch(float("nan"), 1.0) == 0.0 and quintic_c2_switch(2.5, 1.0) == 0.0
    for u in np.linspace(0.0, 1.0, 41):
        su = quintic_c2_switch(float(u), 1.0)
        assert 0.0 <= su <= 1.0 and abs(su + quintic_c2_switch(float(1.0 - u), 1.0) - 1.0) < 1e-12
    eps = 1e-4
    # Numerical 1st & 2nd derivatives vanish at u=0 and u=1
    d1_0 = (quintic_c2_switch(eps, 1.0) - quintic_c2_switch(0.0, 1.0)) / eps
    d1_1 = (quintic_c2_switch(1.0, 1.0) - quintic_c2_switch(1.0 - eps, 1.0)) / eps
    d2_0 = (quintic_c2_switch(2.0 * eps, 1.0) - 2.0 * quintic_c2_switch(eps, 1.0) + quintic_c2_switch(0.0, 1.0)) / (eps * eps)
    d2_1 = (quintic_c2_switch(1.0, 1.0) - 2.0 * quintic_c2_switch(1.0 - eps, 1.0) + quintic_c2_switch(1.0 - 2.0 * eps, 1.0)) / (eps * eps)
    assert abs(d1_0) < 1e-7 and abs(d1_1) < 1e-7 and abs(d2_0) < 1e-2 and abs(d2_1) < 1e-2
    assert quintic_blend(10.0, 2.0, 0.0, 1.0) == 2.0 and quintic_blend(10.0, 2.0, 1.0, 1.0) == 10.0


def test_marchenko_pastur_spike_white_noise_vs_rank1() -> None:
    """Verify Marchenko-Pastur rejects isotropic white noise and detects rank-1 coherent spikes."""
    rng = np.random.default_rng(42)
    for d, n in ((4, 64), (8, 120)):
        white = rng.normal(0.0, 1.0, size=(n, d))
        ev_w = np.linalg.eigvalsh((white.T @ white) / n)
        det_w, _ = marchenko_pastur_spike(ev_w, n)
        assert det_w is False
        latent = rng.normal(0.0, 4.5, size=(n, 1))
        spiked = white + latent @ np.ones((1, d))
        ev_s = np.linalg.eigvalsh((spiked.T @ spiked) / n)
        det_s, ratio_s = marchenko_pastur_spike(ev_s, n)
        assert det_s is True and ratio_s > 2.0

    # LatentConfounderSynthesizer with use_mp_gate=True catches coherent spike
    synth = LatentConfounderSynthesizer(window=16, n_channels=4, use_mp_gate=True)
    for _ in range(12):
        synth.update(rng.normal(0.0, 0.02, size=4))
    res = synth.update(np.array([3.5, 3.6, 3.4, 3.7]))
    assert res.mp_spike is True and res.mp_ratio > 1.25 and res.detected is True


def test_mondrian_ht_aci_strata_dropouts_and_partition_parity() -> None:
    """Verify MondrianHTACI per-stratum coverage under 30% missingness & O(n) partition parity."""
    aci = MondrianHTACI(alpha_target=0.10, gamma0=0.05, maxlen=64, init_q=0.02)
    rng = np.random.default_rng(19)
    cov_calm, cov_mhd = [], []
    for _ in range(250):
        obs_c = bool(rng.random() > 0.30)
        rc = abs(float(rng.normal(0.0, 0.02)))
        qc = aci.last_q("calm")
        if obs_c:
            cov_calm.append(rc <= qc)
        aci.update(rc if obs_c else float("nan"), group="calm", observed=obs_c, propensity=0.70)
        obs_m = bool(rng.random() > 0.30)
        rm = abs(float(rng.normal(0.0, 0.12)))
        qm = aci.last_q("high_mhd")
        if obs_m:
            cov_mhd.append(rm <= qm)
        aci.update(rm if obs_m else float("nan"), group="high_mhd", observed=obs_m, propensity=0.70)
    assert aci.quantile("high_mhd") > aci.quantile("calm") * 2.5
    assert 0.72 <= float(np.mean(cov_calm[-100:])) <= 0.99 and 0.72 <= float(np.mean(cov_mhd[-100:])) <= 0.99
    # Exact O(n) np.partition parity vs sorted() for n > 24
    for g in ("calm", "high_mhd"):
        buf = list(aci._scores[g])
        k = min(len(buf), max(1, math.ceil((len(buf) + 1) * (1.0 - aci.alpha(g)))))
        assert abs(aci.quantile(g) - sorted(buf)[k - 1]) < 1e-15
    shield = ConformalCBFShield()
    assert shield.update_aci(0.05, group="mhd", observed=True, propensity=0.8) >= 0.02


def test_schur_residual_entropy_exact_chain_rule() -> None:
    """Verify Schur complement conditional Gaussian entropy satisfies chain rule < 1e-10."""
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, size=(5, 5))
    cov = a @ a.T + 0.25 * np.eye(5)
    h_cond, err = schur_residual_entropy(cov, inv_dim=2)
    assert math.isfinite(h_cond) and err < 1e-10
    mf = PrecursorManifold()
    for k in range(10):
        mf.step(1.2 + 0.05 * k, 1.8 - 0.02 * k, 0.003 * math.sin(k), 0.004, 1.0 + 0.02 * k, 0.005)
    hc_m, err_m = mf.residual_entropy(inv_dim=2)
    assert math.isfinite(hc_m) and err_m < 1e-9


def test_z3_smtlib2_formal_invariants_all_unsat() -> None:
    """Machine-verify all 6 QF_NRA safety/math theorems in formal/helix_mhd_invariants.smt2."""
    z3_bin = shutil.which("z3")
    if z3_bin is None:
        pytest.skip("z3 solver binary not installed in PATH")
    smt = Path(__file__).resolve().parents[1] / "formal" / "helix_mhd_invariants.smt2"
    proc = subprocess.run([z3_bin, str(smt)], capture_output=True, text=True, check=True, timeout=30)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines == ["unsat"] * 6, f"Expected 6 x unsat from Z3, got: {lines}"


def test_bar_domain_shift_overlap_and_sar_nnpnu() -> None:
    """Verify BAR overlap ~1.0 on identical distributions, <0.25 on shifted, and SAR-nnPNU ESS."""
    script_p = Path(__file__).resolve().parents[1] / "scripts" / "bar_domain_shift.py"
    spec = importlib.util.spec_from_file_location("bar_domain_shift", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(11)
    x0, x1 = rng.normal(0.0, 1.0, 400), rng.normal(0.0, 1.0, 400)
    dg_id, ov_id = mod.bennett_acceptance_ratio(np.zeros(400), np.zeros(400), beta=1.0)
    assert abs(dg_id) < 1e-9 and abs(ov_id - 1.0) < 1e-6
    # Shifted Gaussians N(0,1) vs N(4.0,1) -> overlap < 0.25
    y1 = rng.normal(4.0, 1.0, 400)
    df_sh = 0.5 * ((x0 - 4.0) ** 2 - x0 ** 2)
    db_sh = 0.5 * (y1 ** 2 - (y1 - 4.0) ** 2)
    _, ov_sh = mod.bennett_acceptance_ratio(df_sh, db_sh, beta=1.0)
    assert 0.0 <= ov_sh < 0.25
    sar = mod.sar_nnpnu_diagnostic(np.abs(x1) * 0.2, np.clip(0.5 + 0.3 * np.sin(x1), 0.1, 0.95))
    assert 0.02 <= sar["e_clip_opt"] <= 0.90 and 0.0 < sar["gamma_ess"] <= 1.0
