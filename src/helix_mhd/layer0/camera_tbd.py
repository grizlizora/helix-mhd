"""3D specular wall reflection rejection & vectorized 32x32 12-direction DP-TBD for CameraPde."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from helix_mhd.layer0.camera_rust import run_rust_tbd

# 12 velocity/curvature cone directions on the 2x2-maxpooled grid (30-deg spacing)
_DIRS_12: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (1, 1), (1, 0), (1, -1), (1, -2),
    (0, -1), (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
)


def apply_view_factor(theta: np.ndarray, view_factor: np.ndarray | None) -> np.ndarray:
    """Subtract optional static CAD view-factor reflected flux V @ p_theta."""
    if view_factor is None:
        return theta
    vf = np.asarray(view_factor, dtype=np.float64)
    h, w = theta.shape
    if vf.shape == (h * w, h * w):
        refl = (vf @ theta.ravel()).reshape(h, w)
    elif vf.shape == (h, h):
        refl = vf @ theta
    else:
        raise ValueError(f"Incompatible view_factor shape {vf.shape} for frame {(h, w)}")
    return np.asarray(np.maximum(theta - refl, 1.0), dtype=np.float64)


@dataclass(slots=True)
class ReflectionTracker:
    """M=12 detrended correlation & quadrature phase-lag rejector for 3D specular reflections."""

    win_len: int = 12
    _hot: list[float] = field(default_factory=list)
    _ref: list[float] = field(default_factory=list)

    def reset(self) -> None:
        self._hot.clear()
        self._ref.clear()

    def update(self, hot_val: float, ref_val: float) -> tuple[bool, float, float]:
        """Push (hot_val, ref_val); return (is_reflection, rho0, abs_dphi_rad)."""
        if not (math.isfinite(hot_val) and math.isfinite(ref_val)):
            return False, 0.0, math.pi
        self._hot.append(float(hot_val))
        self._ref.append(float(ref_val))
        if len(self._hot) > self.win_len:
            self._hot.pop(0)
            self._ref.pop(0)
        n = len(self._hot)
        if n < 10:
            return False, 0.0, math.pi
        t = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
        tt = float(np.dot(t, t))
        h, r = np.asarray(self._hot, dtype=np.float64), np.asarray(self._ref, dtype=np.float64)
        h = h - float(np.mean(h)) - (float(np.dot(h, t)) / tt) * t
        r = r - float(np.mean(r)) - (float(np.dot(r, t)) / tt) * t
        nh, nr = float(np.linalg.norm(h)), float(np.linalg.norm(r))
        if nh < 1e-6 or nr < 1e-6:
            return False, 0.0, math.pi
        hu, ru = h / nh, r / nr
        rho0 = float(np.dot(hu, ru))
        n1_h, n1_r = float(np.linalg.norm(h[1:])), float(np.linalg.norm(r[:-1]))
        rho1 = float(np.dot(h[1:], r[:-1])) / (n1_h * n1_r) if (n1_h > 1e-6 and n1_r > 1e-6) else 0.0
        rq = np.gradient(ru)
        rq = rq - float(np.dot(rq, ru)) * ru
        nrq = float(np.linalg.norm(rq))
        if nrq < 1e-6:
            return False, rho0, math.pi
        dphi = abs(math.atan2(float(np.dot(hu, -(rq / nrq))), rho0))
        return (rho0 > 0.88) and (rho1 <= rho0 - 0.005) and (dphi < 0.22), rho0, dphi


def _shift2d(src: np.ndarray, dy: int, dx: int, out: np.ndarray) -> None:
    """Zero-padded 2D array shift into preallocated output (no wrap-around)."""
    out.fill(0.0)
    h, w = src.shape
    y0_d, y1_d, x0_d, x1_d = max(0, dy), h + min(0, dy), max(0, dx), w + min(0, dx)
    y0_s, y1_s, x0_s, x1_s = max(0, -dy), h + min(0, -dy), max(0, -dx), w + min(0, -dx)
    if y1_d > y0_d and x1_d > x0_d:
        out[y0_d:y1_d, x0_d:x1_d] = src[y0_s:y1_s, x0_s:x1_s]


@dataclass(slots=True)
class SubSnrTrackBeforeDetect:
    """Vectorized 32x32 12-direction cone DP-TBD (Rust C ABI <20 us or exact NumPy fallback)."""

    gamma: float = 2.0 / 3.0; tau_tbd: float = 5.85; use_rust: bool = True  # noqa: E702
    _dp: np.ndarray | None = None; _dp_next: np.ndarray | None = None  # noqa: E702
    _tmp: np.ndarray | None = None; _frames: int = 0  # noqa: E702

    def reset(self) -> None:
        if self._dp is not None:
            self._dp.fill(0.0)
        self._frames = 0

    def step(self, res_2d: np.ndarray) -> tuple[bool, float, tuple[float, float]]:
        """Accumulate one residual frame; return (detected, peak_score, centroid_yx_full)."""
        h, w = res_2d.shape
        if h < 8 or w < 8:
            return False, 0.0, (0.5 * h, 0.5 * w)
        h2, w2 = h // 2, w // 2
        if self._dp is None or self._dp.shape != (12, h2, w2):
            self._dp = np.zeros((12, h2, w2), dtype=np.float64)
            self._dp_next = np.zeros((12, h2, w2), dtype=np.float64)
            self._tmp = np.zeros((h2, w2), dtype=np.float64)
        dp, dpn, tmp, g = self._dp, self._dp_next, self._tmp, self.gamma
        assert dpn is not None and tmp is not None
        if self.use_rust:
            r_out = run_rust_tbd(res_2d, g, dp, dpn)
            if r_out is not None:
                self._dp, self._dp_next, self._frames = dpn, dp, self._frames + 1
                return (self._frames >= 4 and r_out[0] >= self.tau_tbd), r_out[0], (r_out[1], r_out[2])
        p = np.pad(res_2d, 1, mode="edge")
        bh = 0.25 * p[:, :-2] + 0.50 * p[:, 1:-1] + 0.25 * p[:, 2:]
        bf = 0.25 * bh[:-2, :] + 0.50 * bh[1:-1, :] + 0.25 * bh[2:, :]
        mp = bf[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2).max(axis=(1, 3))
        ms = mp[::2, ::2] if min(h2, w2) >= 16 else mp
        med = float(np.median(ms))
        mad = max(float(np.median(np.abs(ms - med))) * 1.4826, 0.06)
        z = np.clip((mp - med) / mad - 1.03, -1.5, 6.0)
        for d, (dy, dx) in enumerate(_DIRS_12):
            cone = np.maximum(dp[(d - 1) % 12], np.maximum(dp[d], dp[(d + 1) % 12]))
            _shift2d(cone, dy, dx, tmp)
            np.maximum(0.0, z + g * tmp, out=dpn[d])
        self._dp, self._dp_next, self._frames = dpn, dp, self._frames + 1
        pk_flat = int(np.argmax(self._dp))
        _, py, px = np.unravel_index(pk_flat, (12, h2, w2))
        score = float(self._dp.flat[pk_flat])
        return (self._frames >= 4 and score >= self.tau_tbd), score, (2.0 * float(py) + 0.5, 2.0 * float(px) + 0.5)
