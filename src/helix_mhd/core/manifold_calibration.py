"""Scale-free ManifoldRiskParams v0.1.0 (physical boundaries + HF/1D + quantum/bio) with SHA-256."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

MANIFOLD_BOUNDS: dict[str, tuple[float, float]] = {
    "w_bphys": (0.0, 4.0), "w_mirnov_hf": (0.0, 4.0), "w_mirnov_ac": (0.0, 4.0),
    "w_sxr_col": (0.0, 4.0), "w_sxr_hf": (0.0, 4.0), "w_te_drop": (0.0, 4.0),
    "w_te_hollow": (0.0, 4.0), "w_dvloop": (0.0, 4.0), "w_dbetan": (0.0, 4.0),
    "w_dzdt": (0.0, 4.0), "w_n1": (0.0, 4.0), "w_prad_rel": (0.0, 4.0),
    "w_svn": (0.0, 4.0), "w_chif": (0.0, 4.0), "w_pe_csd": (0.0, 4.0),
    "w_allo": (0.0, 4.0), "tau_ema_s": (0.003, 0.080),
}

MANIFOLD_KEYS: tuple[str, ...] = tuple(MANIFOLD_BOUNDS.keys())


@dataclass(frozen=True, slots=True)
class ManifoldRiskParams:
    """Dimensionless O(1) physical prior weights for PrecursorManifold v0.1.0."""

    w_bphys: float = 1.00; w_mirnov_hf: float = 0.85; w_mirnov_ac: float = 0.55  # noqa: E702
    w_sxr_col: float = 0.14; w_sxr_hf: float = 0.00; w_te_drop: float = 0.14  # noqa: E702
    w_te_hollow: float = 0.04; w_dvloop: float = 0.06; w_dbetan: float = 0.04  # noqa: E702
    w_dzdt: float = 0.00; w_n1: float = 0.00; w_prad_rel: float = 0.04  # noqa: E702
    w_svn: float = 0.05; w_chif: float = 0.04; w_pe_csd: float = 0.00  # noqa: E702
    w_allo: float = 0.04; tau_ema_s: float = 0.014; alarm_thr: float = 0.72  # noqa: E702

    def ema_alpha(self, dt_s: float) -> float:
        return math.exp(-max(float(dt_s), 1e-5) / max(float(self.tau_ema_s), 1e-4))

    @staticmethod
    def feature_basis(
        b_phys: float, mirnov_hf: float, mirnov_ac: float, sxr_col: float, sxr_hf: float,
        te_drop: float, te_hollow: float, dvloop: float, dbetan: float, dzdt: float,
        n1_asym: float, prad_rel: float, svn_collapse: float, chi_f: float, pe_csd: float, allo: float,
    ) -> tuple[float, ...]:
        """Dimensionless feature basis shared verbatim by zero-shot & temporal calibration."""
        return (
            max(0.0, b_phys),
            math.tanh(max(0.0, mirnov_hf) / 3.5),
            min(max(0.0, mirnov_ac) / 0.12, 3.0),
            math.tanh(max(0.0, sxr_col) / 0.65),
            math.tanh(max(0.0, sxr_hf) / 2.0),
            math.tanh(max(0.0, te_drop) / 0.60),
            math.tanh(max(0.0, te_hollow) / 0.50),
            math.tanh(max(0.0, dvloop) / 1.5),
            math.tanh(max(0.0, dbetan) / 0.55),
            math.tanh(max(0.0, dzdt) / 3.0),
            math.tanh(max(0.0, n1_asym) / 0.025),
            math.tanh(max(0.0, prad_rel) / 1.5),
            max(0.0, min(1.0, svn_collapse)),
            max(0.0, min(1.0, chi_f)),
            math.tanh(max(0.0, pe_csd) / 1.5),
            max(0.0, min(1.0, allo)),
        )

    def score_features(
        self, b_phys: float, mirnov_hf: float, mirnov_ac: float, sxr_col: float, sxr_hf: float,
        te_drop: float, te_hollow: float, dvloop: float, dbetan: float, dzdt: float,
        n1_asym: float, prad_rel: float, svn_collapse: float, chi_f: float, pe_csd: float, allo: float,
    ) -> float:
        """Combine unsaturated physical boundaries, HF/1D precursors & quantum/bio invariants."""
        b = self.feature_basis(
            b_phys, mirnov_hf, mirnov_ac, sxr_col, sxr_hf, te_drop, te_hollow,
            dvloop, dbetan, dzdt, n1_asym, prad_rel, svn_collapse, chi_f, pe_csd, allo,
        )
        return (
            self.w_bphys * b[0] + self.w_mirnov_hf * b[1] + self.w_mirnov_ac * b[2]
            + self.w_sxr_col * b[3] + self.w_sxr_hf * b[4] + self.w_te_drop * b[5]
            + self.w_te_hollow * b[6] + self.w_dvloop * b[7] + self.w_dbetan * b[8]
            + self.w_dzdt * b[9] + self.w_n1 * b[10] + self.w_prad_rel * b[11]
            + self.w_svn * b[12] + self.w_chif * b[13] + self.w_pe_csd * b[14] + self.w_allo * b[15]
        )

    def within_bounds(self, bounds: dict[str, tuple[float, float]] | None = None) -> bool:
        bmap = MANIFOLD_BOUNDS if bounds is None else bounds
        if not math.isfinite(self.alarm_thr) or not (0.05 <= self.alarm_thr <= 5.0):
            return False
        for k, (lo, hi) in bmap.items():
            v = float(getattr(self, k))
            if not math.isfinite(v) or v < lo - 1e-12 or v > hi + 1e-12:
                return False
        return True

    def sha256(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def verify_sha256(self, expected: str) -> bool:
        return hmac.compare_digest(self.sha256(), expected.strip().lower())


@dataclass(frozen=True, slots=True)
class CalibratedManifoldConfig:
    """Immutable SHA-256 checkpoint for v0.1.0 PrecursorManifold parameters."""

    risk: ManifoldRiskParams = field(default_factory=ManifoldRiskParams)
    reliability_weights: dict[str, float] = field(default_factory=dict)
    prior_bounds: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(MANIFOLD_BOUNDS))
    schema_version: str = "3.0"

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "risk": asdict(self.risk),
            "reliability_weights": dict(sorted(self.reliability_weights.items())),
            "prior_bounds": {k: [float(v[0]), float(v[1])] for k, v in sorted(self.prior_bounds.items())},
        }

    def sha256(self) -> str:
        blob = json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def verify_sha256(self, expected: str) -> bool:
        return hmac.compare_digest(self.sha256(), expected.strip().lower())


BASELINE_MANIFOLD_PARAMS = ManifoldRiskParams()
