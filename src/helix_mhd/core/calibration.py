"""SHA-256 verified first-principles disruption calibration config & reliability weights."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from helix_mhd.core.manifold_calibration import (
    BASELINE_MANIFOLD_PARAMS,
    MANIFOLD_BOUNDS,
    MANIFOLD_KEYS,
    CalibratedManifoldConfig,
    ManifoldRiskParams,
)

RELIABILITY_WEIGHTS: dict[str, float] = {
    "tokamark_v1": 1.00, "freegsnke_live": 0.85, "torax_live": 0.85,
    "peer_reviewed_priors": 0.65, "cmod_catalogs": 0.60, "internal_proxies": 0.25,
}

PRIOR_BOUNDS: dict[str, tuple[float, float]] = {
    "w_ep": (0.0, 2.0), "w_chi": (0.0, 4.0), "w_fgw": (0.0, 6.0), "w_q95": (0.0, 4.0),
    "w_z": (0.0, 12.0), "w_prad": (0.0, 2.0), "w_bn": (0.0, 2.0),
    "fgw_0": (0.40, 0.95), "q95_0": (2.00, 5.50), "tau_ema_s": (0.003, 0.050),
}

GROUP_A_KEYS: tuple[str, ...] = tuple(PRIOR_BOUNDS.keys())


@dataclass(frozen=True, slots=True)
class RiskCalibrationParams:
    """10 Group A physical disruption risk parameters + fixed alarm/position thresholds."""

    w_ep: float = 0.28; w_chi: float = 0.95; w_fgw: float = 1.80; w_q95: float = 0.95  # noqa: E702
    w_z: float = 3.00; w_prad: float = 0.00; w_bn: float = 0.00  # noqa: E702
    fgw_0: float = 0.85; q95_0: float = 2.65; tau_ema_s: float = 0.0040  # noqa: E702
    alarm_thr: float = 0.72; z_0_m: float = 0.030; prad_0: float = 2.00; bn_0: float = 2.50  # noqa: E702

    def ema_alpha(self, dt_s: float) -> float:
        """Continuous-time dt-invariant EMA decay factor exp(-dt_s / tau_ema_s)."""
        return math.exp(-max(float(dt_s), 1e-5) / max(float(self.tau_ema_s), 1e-4))

    def score_step(self, ep_k: float, chirikov: float, f_gw: float, q95: float, z_err_m: float, prad_peaking: float = 0.0, beta_n: float = 0.0) -> float:
        """Evaluate first-principles instantaneous disruption risk score."""
        return (
            self.w_ep * (1.0 - ep_k) + self.w_chi * chirikov + self.w_fgw * max(0.0, f_gw - self.fgw_0)
            + self.w_q95 * max(0.0, self.q95_0 - q95) + self.w_z * max(0.0, abs(z_err_m) - self.z_0_m)
            + self.w_prad * max(0.0, prad_peaking - self.prad_0) + self.w_bn * max(0.0, beta_n - self.bn_0)
        )

    def within_bounds(self, bounds: dict[str, tuple[float, float]] | None = None) -> bool:
        """Check all 10 Group A parameters & fixed thresholds lie within finite physical bounds."""
        if not all(math.isfinite(x) and x >= 0.0 for x in (self.alarm_thr, self.z_0_m, self.prad_0, self.bn_0)) or self.alarm_thr < 0.05:
            return False
        bmap = PRIOR_BOUNDS if bounds is None else bounds
        for k, (lo, hi) in bmap.items():
            v = float(getattr(self, k))
            if not math.isfinite(v) or v < lo - 1e-12 or v > hi + 1e-12:
                return False
        return True


@dataclass(frozen=True, slots=True)
class CalibratedPhysicsConfig:
    """Immutable SHA-256 checksummed calibration checkpoint with reliability metadata."""

    risk: RiskCalibrationParams = field(default_factory=RiskCalibrationParams)
    reliability_weights: dict[str, float] = field(default_factory=lambda: dict(RELIABILITY_WEIGHTS))
    prior_bounds: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(PRIOR_BOUNDS))
    schema_version: str = "1.0"

    def to_canonical_dict(self) -> dict[str, Any]:
        """Deterministic JSON-safe dict used for canonical SHA-256 hashing."""
        return {
            "schema_version": self.schema_version,
            "risk": asdict(self.risk),
            "reliability_weights": dict(sorted(self.reliability_weights.items())),
            "prior_bounds": {k: [float(v[0]), float(v[1])] for k, v in sorted(self.prior_bounds.items())},
        }

    def sha256(self) -> str:
        """Canonical sorted-JSON SHA-256 hex digest of this calibration configuration."""
        blob = json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def verify_sha256(self, expected: str) -> bool:
        """Constant-time verification against an expected SHA-256 hex digest."""
        return hmac.compare_digest(self.sha256(), expected.strip().lower())


BASELINE_PRIOR_CONFIG = CalibratedPhysicsConfig()


def load_calibrated_config(path: Path | None = None, verify: bool = True) -> CalibratedPhysicsConfig | CalibratedManifoldConfig:
    """Load and SHA-256 verify v1.0 RiskCalibration or v2.0 ManifoldRisk checkpoint JSON."""
    if path is None:
        return BASELINE_PRIOR_CONFIG
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Calibration checkpoint must be a JSON object")
    ver = str(raw.get("schema_version", "1.0"))
    risk_raw = raw.get("after_params") if ("after_params" in raw and raw.get("promoted", False)) else raw.get("risk", raw.get("before_params"))
    if not isinstance(risk_raw, dict):
        raise ValueError("Calibration JSON missing 'risk' / 'after_params' block")
    rel_raw, pb_raw = raw.get("reliability_weights"), raw.get("prior_bounds")
    rel = {str(k): float(v) for k, v in (rel_raw if isinstance(rel_raw, dict) else RELIABILITY_WEIGHTS).items()}
    if ver.startswith(("2.", "3.")) or "w_dvloop" in risk_raw:
        pb = {str(k): (float(v[0]), float(v[1])) for k, v in (pb_raw if isinstance(pb_raw, dict) else MANIFOLD_BOUNDS).items()}
        mf = set(ManifoldRiskParams.__dataclass_fields__.keys())
        cfg: CalibratedPhysicsConfig | CalibratedManifoldConfig = CalibratedManifoldConfig(
            risk=ManifoldRiskParams(**{k: float(v) for k, v in risk_raw.items() if k in mf}), reliability_weights=rel, prior_bounds=pb, schema_version=ver,
        )
    else:
        vf = set(RiskCalibrationParams.__dataclass_fields__.keys())
        pb = {str(k): (float(v[0]), float(v[1])) for k, v in (pb_raw if isinstance(pb_raw, dict) else PRIOR_BOUNDS).items()}
        cfg = CalibratedPhysicsConfig(risk=RiskCalibrationParams(**{k: float(v) for k, v in risk_raw.items() if k in vf}), reliability_weights=rel, prior_bounds=pb, schema_version=ver)
    if not cfg.risk.within_bounds(cfg.prior_bounds):
        raise ValueError("Calibration checkpoint parameters out of physical bounds")
    if verify and "sha256" not in raw:
        raise ValueError("Calibration checkpoint missing 'sha256'")
    if verify and not cfg.verify_sha256(str(raw["sha256"])):
        raise ValueError("Calibration checkpoint SHA-256 checksum mismatch")
    return cfg


__all__ = [
    "BASELINE_MANIFOLD_PARAMS", "BASELINE_PRIOR_CONFIG", "CalibratedManifoldConfig", "CalibratedPhysicsConfig",
    "GROUP_A_KEYS", "MANIFOLD_BOUNDS", "MANIFOLD_KEYS", "ManifoldRiskParams",
    "PRIOR_BOUNDS", "RELIABILITY_WEIGHTS", "RiskCalibrationParams", "load_calibrated_config",
]
