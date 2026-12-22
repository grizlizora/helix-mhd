"""Group P: Pure-NumPy Causal-Sheaf transfers (MultiProtoImmuneGate, Tikhonov, MI, Z3 T6)."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.core.regime_gate_np import (
    MultiProtoImmuneGate,
    binary_context_mi,
    tikhonov_projector,
)
from helix_mhd.layer2.causal_adapter import CoWFastLinear, SprtChannelMonitor


def test_multiproto_immune_gate_exact_anchor_zero_novel_response_and_speed() -> None:
    """Verify exact 0.0 on anchors, >0.85 on novel support, NaN safety, and CPU latency."""
    rng = np.random.default_rng(20)
    anchors = np.vstack([rng.normal(-2.5, 0.20, size=(24, 8)), rng.normal(2.5, 0.20, size=(24, 8))])
    support = rng.normal(0.0, 0.15, size=(32, 8)) + np.array([0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gate = MultiProtoImmuneGate().fit_self_boundary(anchors, support, max_proto=64, k_mad=2.5)

    # Exact 0.0 on all anchor points
    a_anc = gate.alpha(anchors)
    assert a_anc.shape == (anchors.shape[0],) and float(np.max(np.abs(a_anc))) <= 1e-12
    for row in anchors[:8]:
        assert abs(float(gate.alpha(row))) <= 1e-12

    # Strong response > 0.85 on novel support cluster
    a_sup = gate.alpha(support)
    assert float(np.mean(a_sup)) > 0.85 and float(np.min(a_sup)) > 0.85

    # NaN / Inf / finite 1e155 overflow rows return conservative 0.0
    bad = np.array([[float("nan")] * 8, [float("inf")] * 8, [-float("inf")] * 8], dtype=np.float64)
    assert float(np.max(np.abs(gate.alpha(bad)))) == 0.0 and float(gate.alpha(bad[0])) == 0.0
    ovf_batch = np.vstack([np.full((1, 8), 1e155, dtype=np.float64), support[:1]])
    ovf_res = gate.alpha(ovf_batch)
    assert np.all(np.isfinite(ovf_res)) and float(ovf_res[0]) == 0.0 and float(ovf_res[1]) > 0.85
    assert float(gate.alpha(ovf_batch[0])) == 0.0

    # Zero-eps gate preserves exact 0.0 when anchor coincides with support (d_a == d_s == 0)
    coinc_sup = np.vstack([anchors[:1], support])
    g_zero = MultiProtoImmuneGate(eps=0.0).fit_self_boundary(anchors, coinc_sup, max_proto=64, k_mad=2.5)
    assert float(g_zero.alpha(anchors[:2])[0]) == 0.0 and float(g_zero.alpha(anchors[0])) == 0.0

    # Latency benchmark on 1D vector (< 50 us local, < 150 us in CI)
    probe = support[0].copy()
    for _ in range(30):
        gate.alpha(probe)
    n_iter = 400
    t0 = time.perf_counter()
    for _ in range(n_iter):
        gate.alpha(probe)
    us_per_call = ((time.perf_counter() - t0) / n_iter) * 1e6
    budget_us = 150.0 if os.environ.get("CI") else 50.0
    assert us_per_call < budget_us, f"MultiProtoImmuneGate.alpha took {us_per_call:.2f} us > {budget_us} us"


def test_cow_fast_linear_tikhonov_full_rank_rescue() -> None:
    """Verify full-rank SVD freezes adaptation while Tikhonov mu=1e-3 rescues with bounded drift."""
    rng = np.random.default_rng(21)
    d_in, d_out = 6, 3
    w0 = rng.normal(0.0, 0.5, size=(d_out, d_in))
    basis = np.eye(d_in, dtype=np.float64) + 0.05 * rng.normal(0.0, 1.0, size=(d_in, d_in))
    x_new = rng.normal(0.0, 1.0, size=d_in)
    err = np.array([0.8, -0.5, 0.3], dtype=np.float64)

    # Default SVD (tikhonov_mu=0.0): frozen gradient at full column rank
    cow_svd = CoWFastLinear(w0, basis, tikhonov_mu=0.0)
    gp_svd = cow_svd.adapt_nullspace(x_new, err, lr=0.05)
    assert float(np.linalg.norm(gp_svd)) < 1e-12
    assert float(np.max(np.abs(cow_svd.weights - w0))) < 1e-12

    # Tikhonov rescue (mu=1e-3): non-zero adaptation and strictly bounded anchor perturbation
    p_tikh = tikhonov_projector(basis, mu=1e-3)
    assert p_tikh.shape == (d_in, d_in) and np.all(np.isfinite(p_tikh))
    cow_tikh = CoWFastLinear(w0, basis, tikhonov_mu=1e-3)
    y_anc_before = basis @ cow_tikh.weights.T
    gp_tikh = cow_tikh.adapt_nullspace(x_new, err, lr=0.05)
    y_anc_after = basis @ cow_tikh.weights.T
    assert float(np.linalg.norm(gp_tikh)) > 0.1
    assert float(np.linalg.norm(gp_tikh)) < float(np.linalg.norm(np.outer(err, x_new)))
    assert float(np.max(np.abs(y_anc_after - y_anc_before))) < 0.25

    # Underdetermined basis (rank < d_in): tikhonov_mu>0 still preserves exact SVD nullspace
    sub_basis = basis[:3]
    cow_sub = CoWFastLinear(w0, sub_basis, tikhonov_mu=1e-3)
    y_sub_before = sub_basis @ cow_sub.weights.T
    cow_sub.adapt_nullspace(x_new, err, lr=0.05)
    assert float(np.max(np.abs(sub_basis @ cow_sub.weights.T - y_sub_before))) < 1e-12


def test_binary_context_mi_and_sprt_regime_shift_vs_noise() -> None:
    """Verify binary_context_mi and SprtChannelMonitor detect regime shifts and reject random noise."""
    mon = SprtChannelMonitor(mu_fault=0.25)
    # Correlated regime shift (e.g. L-mode -> H-mode transition)
    ctx_shift = np.array([0.0] * 24 + [1.0] * 24, dtype=np.float64)
    err_shift = np.array([0.05] * 24 + [0.65] * 24, dtype=np.float64)
    mi_s, is_s = mon.is_regime_shift(err_shift, ctx_shift)
    assert mi_s > 0.50 and is_s is True

    # Uncorrelated random noise / isolated ELM spikes
    rng = np.random.default_rng(22)
    ctx_rand = np.array([0.0, 1.0] * 30, dtype=np.float64)
    err_noise = rng.uniform(0.0, 0.20, size=60)
    err_noise[10] = 0.90  # single isolated ELM spike
    err_noise[41] = 0.85  # balanced isolated spike across opposite context
    mi_n, is_n = mon.is_regime_shift(err_noise, ctx_rand)
    assert math.isfinite(mi_n) and mi_n < 0.02 and is_n is False

    # Direct NaN / empty safety
    assert binary_context_mi(np.array([float("nan")]), np.array([1.0])) == (0.0, False)
    assert binary_context_mi(np.zeros(0), np.zeros(0)) == (0.0, False)


def test_z3_theorem_t6_smoothstep_and_six_unsat() -> None:
    """Verify T6 c1_smoothstep_bounds_and_monotonicity is present and Z3 returns 6 x unsat."""
    smt = Path(__file__).resolve().parents[1] / "formal" / "helix_mhd_invariants.smt2"
    txt = smt.read_text(encoding="utf-8")
    assert "T6: c1_smoothstep_bounds_and_monotonicity" in txt
    z3_bin = shutil.which("z3")
    if z3_bin is None:
        pytest.skip("z3 solver binary not installed in PATH")
    proc = subprocess.run([z3_bin, str(smt)], capture_output=True, text=True, check=True, timeout=30)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines == ["unsat"] * 6, f"Expected 6 x unsat from Z3, got: {lines}"
