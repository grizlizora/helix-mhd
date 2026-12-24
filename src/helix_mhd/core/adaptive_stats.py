"""Scale-free adaptive statistics, knee governor, and 3-factor hysteresis (K7, NaN-safe)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


class RobustWindowStats:
    """Online scale-free MAD/IQR normalizer replacing static magic thresholds."""

    def __init__(self, maxlen: int = 64, floor: float = 1e-6) -> None:
        if maxlen < 4:
            raise ValueError("maxlen must be >= 4")
        self._buf: deque[float] = deque(maxlen=maxlen)
        self._floor = float(floor)

    def push(self, value: float) -> None:
        v = float(value)
        if math.isfinite(v):
            self._buf.append(v)

    def update(self, value: float) -> float:
        v = float(value)
        if not math.isfinite(v):
            return 0.0
        self._buf.append(v)
        return self.z_score(v)

    def median_and_mad(self) -> tuple[float, float]:
        buf = self._buf
        n = len(buf)
        if n == 0:
            return 0.0, self._floor
        s = sorted(buf)
        mid = n >> 1
        med = s[mid] if (n & 1) else 0.5 * (s[mid - 1] + s[mid])
        devs = sorted([abs(v - med) for v in s])
        mad = (devs[mid] if (n & 1) else 0.5 * (devs[mid - 1] + devs[mid])) * 1.4826
        return med, mad if mad > self._floor else self._floor

    def iqr(self) -> float:
        if len(self._buf) < 4:
            return self._floor
        arr = np.asarray(self._buf, dtype=np.float64)
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        return max(float(q75 - q25), self._floor)

    def z_score(self, value: float) -> float:
        v = float(value)
        if not math.isfinite(v):
            return 0.0
        med, scale = self.median_and_mad()
        return (v - med) / scale


@dataclass(slots=True)
class AdaptiveKneeGovernor:
    """u_opt = u_knee - delta_guard governor (jsp_core.xml) preventing wasteful saturation."""

    u_knee: float = 0.85
    delta_guard: float = 0.08
    ewma_alpha: float = 0.15
    _gain_ema: float = 1.0

    def step(self, raw_u: float, observed_effect: float, u_limit: float) -> float:
        if not math.isfinite(u_limit) or u_limit <= 0.0:
            raise ValueError("u_limit must be finite and strictly positive")
        if not math.isfinite(raw_u):
            return 0.0
        eff = float(observed_effect) if math.isfinite(observed_effect) else 0.0
        norm_u = abs(raw_u) / u_limit
        eff_ratio = abs(eff) / max(norm_u, 1e-4)
        self._gain_ema = (1.0 - self.ewma_alpha) * self._gain_ema + self.ewma_alpha * min(eff_ratio, 2.0)
        dk = self.u_knee * (0.75 + 0.25 * self._gain_ema)
        dynamic_knee = 0.55 if dk < 0.55 else (0.96 if dk > 0.96 else dk)
        u_opt_frac = max(0.25, dynamic_knee - self.delta_guard)
        if norm_u <= u_opt_frac:
            return raw_u
        excess = norm_u - u_opt_frac
        compressed = u_opt_frac + (1.0 - u_opt_frac) * math.tanh(excess / (1.0 - u_opt_frac))
        sgn = -1.0 if raw_u < 0.0 else (1.0 if raw_u > 0.0 else 0.0)
        return sgn * compressed * u_limit


@dataclass(slots=True)
class ThreeFactorHysteresis:
    """Chatter-free 3-factor hysteresis latch (QARZITE.xml): magnitude, dwell, margin."""

    dwell_enter: int = 2
    dwell_exit: int = 4
    margin_ratio: float = 0.72
    active: bool = False
    _enter_count: int = 0
    _exit_count: int = 0

    def update(self, score: float, threshold: float) -> bool:
        if not (math.isfinite(score) and math.isfinite(threshold)):
            return self.active
        if not self.active:
            if score >= threshold:
                self._enter_count += 1
                if self._enter_count >= self.dwell_enter:
                    self.active, self._exit_count = True, 0
            else:
                self._enter_count = 0
        else:
            if score <= threshold * self.margin_ratio:
                self._exit_count += 1
                if self._exit_count >= self.dwell_exit:
                    self.active, self._enter_count = False, 0
            else:
                self._exit_count = 0
        return self.active
