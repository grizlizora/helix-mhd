"""Online Multiple-Model Adaptive Estimator (MMAE) for coil-delay lag (zero oracle)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

_CANDIDATES: tuple[int, ...] = (1, 2, 3, 4, 5)


@dataclass(slots=True)
class CoilDelayMMAE:
    """Zero-leakage MMAE coil-delay estimator over d in {1..5} from (v_vde, coil_i_obs)."""

    nominal_delay: int = 3
    r_ohm: float = 12.0
    l_mh: float = 28.0
    d_est: float = 3.0
    sigma_d_eff: float = 0.75
    _v_hist: deque[float] = field(init=False)
    _i_d: list[float] = field(init=False)
    _e_d: list[float] = field(init=False)

    def __post_init__(self) -> None:
        nom = max(1, min(5, int(self.nominal_delay)))
        self.d_est = float(nom)
        self._v_hist = deque([0.0] * 8, maxlen=8)
        self._i_d = [0.0] * len(_CANDIDATES)
        self._e_d = [0.04 * ((d - nom) ** 2) for d in _CANDIDATES]

    def update(self, coil_i_obs: float, dt_s: float) -> tuple[float, float]:
        """Advance parallel RL models and update posterior (d_est, sigma_d_eff)."""
        dt = dt_s if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002
        vh = self._v_hist
        inv_l = dt / self.l_mh
        r_ohm = self.r_ohm
        id_l, ed_l = self._i_d, self._e_d
        i0 = id_l[0] + (vh[-2] - r_ohm * id_l[0]) * inv_l
        i1 = id_l[1] + (vh[-3] - r_ohm * id_l[1]) * inv_l
        i2 = id_l[2] + (vh[-4] - r_ohm * id_l[2]) * inv_l
        i3 = id_l[3] + (vh[-5] - r_ohm * id_l[3]) * inv_l
        i4 = id_l[4] + (vh[-6] - r_ohm * id_l[4]) * inv_l
        id_l[0] = -45.0 if i0 < -45.0 else (45.0 if i0 > 45.0 else i0)
        id_l[1] = -45.0 if i1 < -45.0 else (45.0 if i1 > 45.0 else i1)
        id_l[2] = -45.0 if i2 < -45.0 else (45.0 if i2 > 45.0 else i2)
        id_l[3] = -45.0 if i3 < -45.0 else (45.0 if i3 > 45.0 else i3)
        id_l[4] = -45.0 if i4 < -45.0 else (45.0 if i4 > 45.0 else i4)

        v_lo = min(vh[-6], vh[-5], vh[-4], vh[-3], vh[-2])
        v_hi = max(vh[-6], vh[-5], vh[-4], vh[-3], vh[-2])
        excited = 1.0 if ((v_hi - v_lo) > 60.0 and math.isfinite(coil_i_obs)) else 0.0
        if excited > 0.0:
            for idx in range(5):
                err = coil_i_obs - id_l[idx]
                ed_l[idx] = 0.85 * ed_l[idx] + 0.15 * (err * err)

        e_min = min(ed_l[0], ed_l[1], ed_l[2], ed_l[3], ed_l[4])
        exp = math.exp
        a0, a1, a2, a3, a4 = (ed_l[0] - e_min) * 250.0, (ed_l[1] - e_min) * 250.0, (ed_l[2] - e_min) * 250.0, (ed_l[3] - e_min) * 250.0, (ed_l[4] - e_min) * 250.0
        w0 = exp(-a0) if a0 < 50.0 else 0.0
        w1 = exp(-a1) if a1 < 50.0 else 0.0
        w2 = exp(-a2) if a2 < 50.0 else 0.0
        w3 = exp(-a3) if a3 < 50.0 else 0.0
        w4 = exp(-a4) if a4 < 50.0 else 0.0
        w_sum = w0 + w1 + w2 + w3 + w4
        inv_w = 1.0 / w_sum if w_sum > 1e-30 else 0.2
        w0 *= inv_w; w1 *= inv_w; w2 *= inv_w; w3 *= inv_w; w4 *= inv_w  # noqa: E702
        d_est = w0 + 2.0 * w1 + 3.0 * w2 + 4.0 * w3 + 5.0 * w4
        var_d = w0 * (1.0 - d_est) ** 2 + w1 * (2.0 - d_est) ** 2 + w2 * (3.0 - d_est) ** 2 + w3 * (4.0 - d_est) ** 2 + w4 * (5.0 - d_est) ** 2
        sigma_d = math.sqrt(var_d) if var_d > 0.0 else 0.0
        self.d_est = d_est
        self.sigma_d_eff = max(sigma_d, 0.75 * (1.0 - excited))
        return self.d_est, self.sigma_d_eff

    def push_command(self, v_vde_v: float) -> None:
        """Record latest commanded VDE voltage into 8-slot history ring."""
        self._v_hist.append(float(v_vde_v) if math.isfinite(v_vde_v) else 0.0)
