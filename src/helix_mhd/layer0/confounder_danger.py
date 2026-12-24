"""SVD LatentConfounderSynthesizer, biological dDCA danger theory, and SOL W-UFO pre-horizon."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from helix_mhd.core.math_guards import marchenko_pastur_spike


@dataclass(frozen=True, slots=True)
class ConfounderResult:
    """Output of SVD confounder synthesizer with Marchenko-Pastur RMT spike guard."""

    detected: bool; dominant_ratio: float; mad_z: float; latent_loading: float  # noqa: E702
    mp_spike: bool = False; mp_ratio: float = 0.0  # noqa: E702


class LatentConfounderSynthesizer:
    """Truncated SVD residual detector with MAD/ratio & scale-free Marchenko-Pastur guards."""

    def __init__(self, window: int = 16, n_channels: int = 4, use_mp_gate: bool = False) -> None:
        self._buf = np.zeros((window, n_channels), dtype=np.float64)
        self._win, self._count, self._idx, self._n_channels, self._use_mp = window, 0, 0, n_channels, use_mp_gate

    def update(self, residual_vec: np.ndarray) -> ConfounderResult:
        vec = np.asarray(residual_vec, dtype=np.float64)
        if vec.size != self._n_channels:
            raise ValueError(f"Expected residual length {self._n_channels}, got {vec.size}")
        if not np.all(np.isfinite(vec)):
            return ConfounderResult(False, 0.0, 0.0, 0.0)
        self._buf[self._idx] = vec
        self._idx, self._count = (self._idx + 1) % self._win, min(self._count + 1, self._win)
        if self._count < 4:
            return ConfounderResult(False, 0.0, 0.0, 0.0)
        mat = self._buf[: self._count]
        centered = mat - np.median(mat, axis=0, keepdims=True)
        evals, evecs = np.linalg.eigh(centered.T @ centered)
        s2 = np.maximum(evals[::-1], 0.0)
        energy = float(np.sum(s2))
        if energy <= 1e-12:
            return ConfounderResult(False, 0.0, 0.0, 0.0)
        dom_ratio = float(s2[0] / energy)
        s0, s1 = float(np.sqrt(s2[0])), (float(np.sqrt(s2[1])) if s2.size > 1 else 1e-6)
        gap_ratio = s0 / max(s1, 1e-6)
        v0 = evecs[:, -1]
        proj = centered @ v0
        last_pos = (self._idx - 1) % self._count
        med = float(np.median(proj))
        mad = max(float(np.median(np.abs(proj - med))) * 1.4826, 1e-5)
        mad_z, coherence = abs(float(proj[last_pos]) - med) / mad, float(np.max(np.abs(v0)))
        mp_ok, mp_ratio = marchenko_pastur_spike(s2 / self._count, self._count) if self._n_channels >= 3 else (False, 0.0)
        base_ok = (dom_ratio > 0.62) and (gap_ratio > 1.8) and (mad_z > 2.5) and (coherence < 0.96)
        detected = (mp_ok and (mad_z > 2.5) and (coherence < 0.96)) if (self._use_mp and self._n_channels >= 3) else base_ok
        return ConfounderResult(detected, dom_ratio, mad_z, float(proj[last_pos]), mp_ok, mp_ratio)


@dataclass(slots=True)
class DangerTheoryDDCA:
    """Biological deterministic Dendritic Cell Algorithm (MCAV in [0, 1], clamped _mature >= 0)."""

    csm_threshold: float = 1.2
    _csm: float = 0.0
    _semi: float = 0.0
    _mature: float = 0.0
    _last_mcav: float = 0.0

    def step(self, pamp: float, danger: float, safe: float) -> float:
        p = max(0.0, float(pamp)) if math.isfinite(pamp) else 0.0
        d = max(0.0, float(danger)) if math.isfinite(danger) else 0.0
        s = max(0.0, float(safe)) if math.isfinite(safe) else 0.0
        self._csm += 0.6 * p + 0.4 * d + 0.2 * s
        self._semi += 0.1 * p + 0.1 * d + 0.9 * s
        self._mature = max(0.0, self._mature + 1.2 * p + 0.8 * d - 0.9 * s)
        if self._csm >= self.csm_threshold:
            raw = self._mature - self._semi
            raw_c = -12.0 if raw < -12.0 else (12.0 if raw > 12.0 else raw)
            self._last_mcav = 1.0 / (1.0 + math.exp(-raw_c))
            self._csm *= 0.25
            self._semi *= 0.25
            self._mature *= 0.25
        else:
            net_r = p + d - 0.8 * s
            net = 0.0 if net_r < 0.0 else (1.0 if net_r > 1.0 else net_r)
            mc = 0.85 * self._last_mcav + 0.15 * net
            self._last_mcav = 0.0 if mc < 0.0 else (1.0 if mc > 1.0 else mc)
        return self._last_mcav


@dataclass(frozen=True, slots=True)
class SolPreHorizonAlert:
    """SOL pre-horizon tungsten UFO detection and flight-time margin."""

    pre_horizon_detected: bool
    thermionic_j_a_cm2: float
    flight_time_ms: float
    score: float


def thermionic_precursor_j(surface_temp_k: float, work_fn_ev: float = 4.55) -> float:
    """Richardson-Dushman tungsten pre-melt thermionic emission J_TE (A/cm^2)."""
    if not math.isfinite(surface_temp_k):
        return 0.0
    t = max(float(surface_temp_k), 300.0)
    exponent = -work_fn_ev / (8.617333262e-5 * t)
    if exponent < -80.0:
        return 0.0
    return 60.0 * (t * t) * math.exp(exponent)


def detect_sol_pre_horizon(
    w_i_400nm: float,
    rf_arc_burst: float,
    dp_rad_edge_mw_s: float,
    wall_temp_k: float,
    delta_r_sol_m: float = 0.08,
    particle_speed_ms: float = 80.0,
) -> SolPreHorizonAlert:
    """Fuse W I 400.9 nm, RF arc, edge radiation rate, and thermionic precursor (NaN-safe)."""
    wi = max(float(w_i_400nm), 0.0) if math.isfinite(w_i_400nm) else 0.0
    rf = max(float(rf_arc_burst), 0.0) if math.isfinite(rf_arc_burst) else 0.0
    dprad = max(float(dp_rad_edge_mw_s), 0.0) if math.isfinite(dp_rad_edge_mw_s) else 0.0
    j_te = thermionic_precursor_j(wall_temp_k)
    score = (
        0.38 * math.tanh(wi / 1.5)
        + 0.24 * math.tanh(rf / 1.0)
        + 0.20 * math.tanh(dprad / 80.0)
        + 0.18 * math.tanh(j_te / 1.5)
    )
    spd = abs(particle_speed_ms) if math.isfinite(particle_speed_ms) else 80.0
    flight_ms = 1000.0 * delta_r_sol_m / max(spd, 5.0)
    return SolPreHorizonAlert(score >= 0.32 or j_te >= 0.8, j_te, flight_ms, score)
