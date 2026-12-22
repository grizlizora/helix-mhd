"""Fast O(M) Kuramoto phase lock, O(log N) zero-crossing bisect, monopulse, FADIS-PWM."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

_TRIG_CACHE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    8: (tuple(math.cos(i * math.pi * 0.25) for i in range(8)), tuple(math.sin(i * math.pi * 0.25) for i in range(8))),
}


_INV_SQRT2 = math.sqrt(0.5)


def kuramoto_phase_lock(
    mirnov_signals: Sequence[float] | np.ndarray, coil_angles: Sequence[float] | np.ndarray | None = None
) -> tuple[float, float]:
    """O(M) NaN-safe Kuramoto order parameter recovering +phi from cos(theta_k - phi)."""
    n = len(mirnov_signals)
    if n == 0:
        raise ValueError("Mirnov signals must be non-empty")
    if n == 8 and coil_angles is None:
        s0, s1, s2, s3, s4, s5, s6, s7 = mirnov_signals
        if math.isfinite(s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7):
            re = ((s0 - s4) + _INV_SQRT2 * (s1 - s3 - s5 + s7)) * 0.125
            im = ((s2 - s6) + _INV_SQRT2 * (s1 + s3 - s5 - s7)) * 0.125
            return math.atan2(im, re), math.hypot(re, im)
    if coil_angles is None:
        trig = _TRIG_CACHE.get(n)
        if trig is None:
            step = (2.0 * math.pi) / n
            trig = (tuple(math.cos(i * step) for i in range(n)), tuple(math.sin(i * step) for i in range(n)))
            _TRIG_CACHE[n] = trig
        cos_t, sin_t = trig
    else:
        if len(coil_angles) != n:
            raise ValueError("Mirnov signals and angles must have equal length")
        cos_t = tuple(math.cos(float(a)) for a in coil_angles)
        sin_t = tuple(math.sin(float(a)) for a in coil_angles)
    re_sum = im_sum = 0.0
    cnt = 0
    isfin = math.isfinite
    if coil_angles is None:
        for sv, ct, st in zip(mirnov_signals, cos_t, sin_t, strict=False):
            if isfin(sv):
                re_sum += sv * ct; im_sum += sv * st; cnt += 1  # noqa: E702
    else:
        for sv, ct, st in zip(mirnov_signals, cos_t, sin_t, strict=False):
            if isfin(sv) and isfin(ct) and isfin(st):
                re_sum += sv * ct; im_sum += sv * st; cnt += 1  # noqa: E702
    if cnt == 0:
        return 0.0, 0.0
    inv_c = 1.0 / cnt
    return math.atan2(im_sum * inv_c, re_sum * inv_c), math.hypot(re_sum * inv_c, im_sum * inv_c)


def detonate_bisect_zero_crossing(iq_profile: Sequence[float] | np.ndarray) -> int:
    """O(log N) NaN-safe binary search locating Delta-phi=pi sign flip in Inline-ECE I/Q."""
    n = len(iq_profile)
    if n < 2:
        raise ValueError("Need at least 2 Inline-ECE channels")
    s_lo, s_hi = float(iq_profile[0]), float(iq_profile[n - 1])
    if math.isfinite(s_lo) and math.isfinite(s_hi):
        if s_lo == 0.0:
            return 0
        if s_lo * s_hi < 0.0:
            lo, hi = 0, n - 1
            while hi - lo > 1:
                mid = (lo + hi) >> 1
                sm = float(iq_profile[mid])
                if not math.isfinite(sm):
                    break
                lo, hi = (lo, mid) if s_lo * sm <= 0.0 else (mid, hi)
            else:
                return lo
    isfin = math.isfinite
    best_i, best_jump = -1, -1.0
    min_i, min_abs = 0, float("inf")
    prev = iq_profile[0]
    p_v = prev if isfin(prev) else 0.0
    if abs(p_v) < min_abs:
        min_abs = abs(p_v)
    for i in range(1, n):
        cur = iq_profile[i]
        c_v = cur if isfin(cur) else 0.0
        ac = abs(c_v)
        if ac < min_abs:
            min_abs, min_i = ac, i
        if p_v * c_v <= 0.0:
            jmp = abs(p_v - c_v)
            if jmp > best_jump:
                best_jump, best_i = jmp, i - 1
        p_v = c_v
    return best_i if best_i >= 0 else min_i


def monopulse_discriminator(channel_r_m: Sequence[float] | np.ndarray, iq_profile: Sequence[float] | np.ndarray) -> float:
    """Sub-channel monopulse interpolation: r_s = r_k + (r_{k+1}-r_k)|S_k|/(|S_k|+|S_{k+1}|)."""
    idx = min(detonate_bisect_zero_crossing(iq_profile), len(channel_r_m) - 2)
    s0, s1 = float(iq_profile[idx]), float(iq_profile[idx + 1])
    a0, a1 = (abs(s0) if math.isfinite(s0) else 0.0), (abs(s1) if math.isfinite(s1) else 0.0)
    r0, r1 = float(channel_r_m[idx]), float(channel_r_m[idx + 1])
    return r0 + (r1 - r0) * (a0 / max(a0 + a1, 1e-12))


def fadis_pwm_duty(r_target_m: float, r_launcher_1_m: float = 0.52, r_launcher_2_m: float = 0.72) -> float:
    """Virtual continuous beam steering via FADIS-PWM: R_eff(D) = (1-D)R1 + D R2."""
    rt = float(r_target_m) if math.isfinite(r_target_m) else 0.5 * (r_launcher_1_m + r_launcher_2_m)
    d = (rt - r_launcher_1_m) / max(r_launcher_2_m - r_launcher_1_m, 1e-4)
    return 0.0 if d < 0.0 else (1.0 if d > 1.0 else d)
