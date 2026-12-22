"""Fractional wall memory D_t^(1/2) (cached list Oustaloup), PI^l D^m, and Kolafa ASPC."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


class OustaloupFractionalFilter:
    """Recursive Oustaloup rational approximation of D_t^alpha with cached list Tustin coeffs."""

    def __init__(
        self, alpha: float = 0.5, omega_b: float = 1.0, omega_h: float = 2000.0, order: int = 4
    ) -> None:
        if not (0.0 < alpha < 1.0) or order < 1:
            raise ValueError("alpha must be in (0,1) and order >= 1")
        self.alpha = alpha
        self.order = order
        k_idx = np.arange(-order, order + 1, dtype=np.float64)
        n_tot = 2 * order + 1
        ratio = omega_h / omega_b
        self._wz = [float(v) for v in (omega_b * (ratio ** ((k_idx + order + 0.5 - 0.5 * alpha) / n_tot)))]
        self._wp = [float(v) for v in (omega_b * (ratio ** ((k_idx + order + 0.5 + 0.5 * alpha) / n_tot)))]
        self._gain = float(omega_h**alpha)
        self._n = n_tot
        self._states = [0.0] * n_tot
        self._cached_dt: float = -1.0
        self._b0 = [0.0] * n_tot
        self._b1 = [0.0] * n_tot
        self._a1 = [0.0] * n_tot

    def _update_coeffs(self, dt_s: float) -> None:
        a_z = 2.0 / max(dt_s, 1e-6)
        for i in range(self._n):
            wz, wp = self._wz[i], self._wp[i]
            inv_den = 1.0 / (a_z + wp)
            self._b0[i] = (a_z + wz) * inv_den
            self._b1[i] = (wz - a_z) * inv_den
            self._a1[i] = (wp - a_z) * inv_den
        self._cached_dt = dt_s

    def step(self, u: float, dt_s: float) -> float:
        """Advance cascaded first-order Tustin sections approximating D_t^alpha u (NaN-safe)."""
        if not (math.isfinite(u) and math.isfinite(dt_s) and dt_s > 0.0):
            return 0.0
        if dt_s != self._cached_dt:
            self._update_coeffs(dt_s)
        y = float(u)
        b0, b1, a1, st = self._b0, self._b1, self._a1, self._states
        for i in range(self._n):
            s_i = st[i]
            x_new = y - a1[i] * s_i
            y = b0[i] * x_new + b1[i] * s_i
            st[i] = x_new
        return self._gain * y


@dataclass(slots=True)
class FractionalPID:
    """Fractional-order PI^lambda D^mu controller passing error directly into D_t^(1/2)."""

    kp: float = 1.0
    ki: float = 0.4
    kd: float = 0.08
    _integral: float = 0.0
    _frac_d: OustaloupFractionalFilter = field(init=False)

    def __post_init__(self) -> None:
        self._frac_d = OustaloupFractionalFilter(alpha=0.5, order=3)

    def step(self, error: float, dt_s: float) -> float:
        if not (math.isfinite(error) and math.isfinite(dt_s) and dt_s > 0.0):
            return 0.0
        integ = self._integral + error * dt_s
        self._integral = -5.0 if integ < -5.0 else (5.0 if integ > 5.0 else integ)
        return self.kp * error + self.ki * self._integral + self.kd * self._frac_d.step(error, dt_s)


class AspcDelayPredictor:
    """Kolafa ASPC predictor (2.8,-2.8,1.2,-0.2) + variable-delay State-Space Observer."""

    def __init__(
        self, n_delay_steps: int = 3, gamma_unstable: float = 16.0, r_ohm: float = 12.0, l_mh: float = 28.0
    ) -> None:
        self.n_delay = max(1, int(n_delay_steps))
        self.gamma_unstable = float(gamma_unstable)
        self.r_ohm = float(r_ohm)
        self.l_mh = max(float(l_mh), 1e-3)
        self._cap = max(6, self.n_delay)
        self._x_hist: deque[float] = deque(maxlen=4)
        self._u_buf: deque[float] = deque([0.0] * self._cap, maxlen=self._cap)

    def predict_unstable_state(
        self, x_now: float, v_now: float, dt_s: float, b_gain: float, coil_i_now: float = 0.0,
        delay_steps: int | None = None,
    ) -> tuple[float, float]:
        """Exact state-space forward rollout over adaptive coil RL lag tau_a."""
        if not (math.isfinite(x_now) and math.isfinite(v_now) and math.isfinite(dt_s) and math.isfinite(b_gain) and math.isfinite(coil_i_now)) or dt_s <= 0.0:
            return (0.0, 0.0)
        d_use = self.n_delay if delay_steps is None else max(1, min(self._cap, int(delay_steps)))
        tau_a = d_use * dt_s
        x_hat, v_hat, i_hat = float(x_now), float(v_now), float(coil_i_now)
        g2 = self.gamma_unstable * self.gamma_unstable
        inv_l = dt_s / self.l_mh
        r_ohm = self.r_ohm
        u_buf = self._u_buf
        for idx in range(self._cap - d_use, self._cap):
            i_nxt = i_hat + (u_buf[idx] - r_ohm * i_hat) * inv_l
            i_hat = -45.0 if i_nxt < -45.0 else (45.0 if i_nxt > 45.0 else i_nxt)
            v_hat = v_hat + (g2 * x_hat + b_gain * i_hat) * dt_s
            x_hat = x_hat + v_hat * dt_s
        self._x_hist.append(x_now)
        if len(self._x_hist) == 4:
            h = self._x_hist
            aspc = 2.8 * h[3] - 2.8 * h[2] + 1.2 * h[1] - 0.2 * h[0]
            x_hat = 0.90 * x_hat + 0.10 * (aspc + v_now * max(tau_a - dt_s, 0.0))
        return x_hat, v_hat

    def push_command(self, u_cmd: float) -> float:
        """Push new voltage command into coil delay line and return oldest queued value."""
        active = self._u_buf[self._cap - self.n_delay]
        self._u_buf.append(float(u_cmd) if math.isfinite(u_cmd) else 0.0)
        return float(active)
