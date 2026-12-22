"""Group K: SHA-256 calibration checkpoint, dt-invariant EMA, prior bounds & blind-test audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from helix_mhd.benchmarks.disruptionbench_adapter import run_disruptionbench
from helix_mhd.core.calibration import (
    BASELINE_PRIOR_CONFIG,
    PRIOR_BOUNDS,
    RELIABILITY_WEIGHTS,
    CalibratedPhysicsConfig,
    RiskCalibrationParams,
    load_calibrated_config,
)


def test_calibration_sha256_determinism_and_tamper_rejection(tmp_path: Path) -> None:
    """Verify canonical SHA-256 determinism, constant-time verify, and tamper detection."""
    c1 = CalibratedPhysicsConfig()
    c2 = CalibratedPhysicsConfig(risk=RiskCalibrationParams())
    h1 = c1.sha256()
    assert len(h1) == 64 and h1 == c2.sha256() and c1.verify_sha256(h1)
    assert not c1.verify_sha256("0" * 64)
    assert c1.reliability_weights == RELIABILITY_WEIGHTS
    assert c1.risk.within_bounds(PRIOR_BOUNDS)

    # Save valid checkpoint and verify load_calibrated_config round-trip
    ckpt = {**c1.to_canonical_dict(), "sha256": h1}
    p_ok = tmp_path / "ok.json"
    p_ok.write_text(json.dumps(ckpt), encoding="utf-8")
    loaded = load_calibrated_config(p_ok, verify=True)
    assert loaded.sha256() == h1

    # Tampering a single parameter MUST fail SHA-256 verification
    ckpt_bad = json.loads(p_ok.read_text(encoding="utf-8"))
    ckpt_bad["risk"]["w_ep"] = 0.29
    p_bad = tmp_path / "tampered.json"
    p_bad.write_text(json.dumps(ckpt_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_calibrated_config(p_bad, verify=True)
    assert load_calibrated_config(None) == BASELINE_PRIOR_CONFIG


def test_dt_invariant_ema_and_prior_bounds_validation() -> None:
    """Prove exp(-dt/tau) is time-scale invariant across sampling rates & bounds catch violations."""
    p = BASELINE_PRIOR_CONFIG.risk
    # Two half-steps of dt=0.005s must match one full step of dt=0.010s in continuous-time decay
    a_half = p.ema_alpha(0.005)
    a_full = p.ema_alpha(0.010)
    assert abs((a_half * a_half) - a_full) < 1e-12
    assert abs(a_half - math.exp(-0.005 / p.tau_ema_s)) < 1e-12

    # Out-of-bounds physical prior MUST fail within_bounds()
    assert not RiskCalibrationParams(fgw_0=0.20).within_bounds()
    assert not RiskCalibrationParams(q95_0=6.50).within_bounds()
    assert not RiskCalibrationParams(tau_ema_s=0.0005).within_bounds()
    assert not RiskCalibrationParams(w_ep=-0.1).within_bounds()

    # Custom calibration params work cleanly in disruptionbench_adapter
    res = run_disruptionbench(seed=42, calibration=p)
    assert res["roc_auc"] == 1.0 and res["fpr"] == 0.0


def test_external_calibrated_params_artifact_invariants() -> None:
    """If calibrated_params.json exists, prove SHA-256, zero-overlap temporal split & clean canary."""
    art_path = Path(__file__).resolve().parents[1] / "docs" / "external_results" / "calibrated_params.json"
    if not art_path.is_file():
        pytest.skip("docs/external_results/calibrated_params.json not present")
    raw = json.loads(art_path.read_text(encoding="utf-8"))
    cfg = load_calibrated_config(art_path, verify=True)
    assert cfg.verify_sha256(str(raw["sha256"]))
    assert cfg.risk.within_bounds(cfg.prior_bounds)
    assert raw["zero_overlap"] is True and raw["zero_posthoc_offset"] is True
    tr_rng, te_rng = raw["train_shot_range"], raw["test_shot_range"]
    assert int(tr_rng[1]) < int(te_rng[0]), f"Temporal overlap: train={tr_rng}, test={te_rng}"
    assert 0.35 <= float(raw["canary_auc"]) <= 0.65
