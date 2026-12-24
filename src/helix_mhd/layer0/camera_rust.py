"""Preallocated zero-copy Rust C ABI & exact NumPy fallback for 2D CameraPde & DP-TBD."""

from __future__ import annotations

import ctypes
import math

import numpy as np

from helix_mhd.layer34.rust_ffi import rust_lib

_D6, _D18, _D3 = ctypes.c_double * 6, ctypes.c_double * 18, ctypes.c_double * 3
_TBD_OUT = _D3()
_TBD_OUT_P = ctypes.c_void_p(ctypes.addressof(_TBD_OUT))


def clean_dead_pixels_np(frame: np.ndarray, prev_frame: np.ndarray | None, t0_k: float) -> np.ndarray:
    """Sanitize NaN/Inf and isolated 1-pixel spikes (including borders via reflect pad)."""
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(f"Expected 2D frame >= 8x8, got {arr.shape}")
    bad_nf = ~np.isfinite(arr)
    arr = np.where(bad_nf, float(np.nanmedian(arr)) if np.any(~bad_nf) else t0_k, arr) if np.any(bad_nf) else arr.copy()
    pad = np.pad(arr, 1, mode="reflect")
    n0, n1, n2, n3 = pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]
    nbr4, diff = 0.25 * (n0 + n1 + n2 + n3), np.abs(arr - 0.25 * (n0 + n1 + n2 + n3))
    mad = max(float(np.median(diff[::2, ::2])) * 1.4826, 1.0)
    nbr_hi, nbr_lo = np.maximum(np.maximum(n0, n1), np.maximum(n2, n3)), np.minimum(np.minimum(n0, n1), np.minimum(n2, n3))
    iso = ((arr - nbr_hi) > 0.65 * np.maximum(arr - nbr4, 0.0)) | ((nbr_lo - arr) > 0.65 * np.maximum(nbr4 - arr, 0.0))
    stuck = bad_nf | ((diff > 6.0 * mad) & iso)
    if prev_frame is not None and prev_frame.shape == arr.shape:
        stuck = stuck | ((np.abs(arr - prev_frame) < 1e-9) & (diff > 4.0 * mad) & iso)
    if np.any(stuck):
        arr[stuck] = nbr4[stuck]
    return arr


def numpy_pde_stats(
    t_raw: np.ndarray, theta: np.ndarray, prev_f: np.ndarray, prev_th: np.ndarray,
    dt: float, t_bg: float, th_min: float, alpha_th: float, inv_dx2: float, rad_c: float,
) -> tuple[tuple[float, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-NumPy 2D fog-invariant PDE & patch EVT statistics (<1e-12 parity with Rust)."""
    h, w = t_raw.shape
    dt_f = t_raw - prev_f
    ds = dt_f[::2, ::2] if min(h, w) >= 32 else dt_f
    hy, hx = ds.shape[0] // 2, ds.shape[1] // 2
    q0, q1, q2, q3 = float(np.median(ds[:hy, :hx])), float(np.median(ds[:hy, hx:])), float(np.median(ds[hy:, :hx])), float(np.median(ds[hy:, hx:]))
    s_th, sx = max(float(np.max(theta)) - th_min, th_min), (2 if w >= 32 else 1)
    dt_norm = (theta - prev_th) / (dt * s_th)
    pad = np.pad(theta, 1, mode="edge")
    lap_norm = (alpha_th * inv_dx2 / s_th) * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:] - 4.0 * theta)
    rad_norm = (rad_c / s_th) * (np.maximum(t_raw, 0.0) ** 4 - max(t_bg, 0.0) ** 4)
    q_dim = dt_norm - lap_norm + rad_norm
    q_tor, th_tor = q_dim - np.median(q_dim[:, ::sx], axis=1, keepdims=True), theta - np.median(theta[:, ::sx], axis=1, keepdims=True)
    ps = 8 if min(h, w) >= 16 else 2
    ph, pw = (ps - h % ps) % ps, (ps - w % ps) % ps
    qt_pad = np.pad(q_tor, ((0, ph), (0, pw)), mode="edge") if (ph or pw) else q_tor
    py, px = qt_pad.shape[0] // ps, qt_pad.shape[1] // ps
    patches = qt_pad.reshape(py, ps, px, ps).max(axis=(1, 3))
    p_med = float(np.median(patches))
    p_mad = max(float(np.median(np.abs(patches - p_med))) * 1.4826, 0.06)
    z_grid = (patches - p_med) / p_mad
    z_evt, tau_evt = float(np.max(z_grid)), math.sqrt(2.0 * math.log(max(py * px, 2)))
    z_thr = tau_evt + (3.2 if (p_mad > 1.8 and min(h, w) >= 16) else 0.0)
    act_f, row_med = float(np.mean(z_grid > z_thr)), np.median(dt_norm[:, ::sx], axis=1)
    r_med0 = float(np.median(row_med))
    r_mad0 = max(float(np.median(np.abs(row_med - r_med0))) * 1.4826, 0.06)
    m_cnt, m_max = float(np.sum((row_med - r_med0) / r_mad0 > z_thr)), float(np.max(row_med))
    iy_q, ix_q = divmod(int(np.argmax(q_tor)), w)
    return (t_bg, q0, q1, q2, q3, s_th, p_med, p_mad, r_med0, r_mad0, z_evt, act_f, tau_evt, z_thr, m_cnt, m_max, float(iy_q), float(ix_q)), q_tor, th_tor, dt_norm, lap_norm, rad_norm, row_med


class CameraRustBuffers:
    """Zero-allocation reusable ping-pong contiguous buffers for Rust helix_camera_pde_step."""

    __slots__ = (
        "_shape", "_fn", "_params", "_scalars", "clean", "theta", "_clean_alt", "_theta_alt",
        "q_tor", "th_tor", "dt_norm", "lap_norm", "rad_norm", "row_med", "_p_prm", "_p_sc",
    )

    def __init__(self) -> None:
        lib = rust_lib()
        self._fn = lib.helix_camera_pde_step if lib is not None else None
        self._shape: tuple[int, int] = (0, 0)
        self._params, self._scalars = _D6(), _D18()
        self._p_prm, self._p_sc = ctypes.c_void_p(ctypes.addressof(self._params)), ctypes.c_void_p(ctypes.addressof(self._scalars))
        z = np.zeros((0, 0), dtype=np.float64)
        self.clean = self.theta = self._clean_alt = self._theta_alt = self.q_tor = self.th_tor = self.dt_norm = self.lap_norm = self.rad_norm = z
        self.row_med = np.zeros(0, dtype=np.float64)

    def _ensure(self, h: int, w: int) -> None:
        if self._shape != (h, w):
            self._shape = (h, w)
            self.clean, self.theta, self._clean_alt, self._theta_alt = (np.empty((h, w), dtype=np.float64) for _ in range(4))
            self.q_tor, self.th_tor, self.dt_norm, self.lap_norm, self.rad_norm = (np.empty((h, w), dtype=np.float64) for _ in range(5))
            self.row_med = np.empty(h, dtype=np.float64)

    def run(
        self, frame: np.ndarray, prev_frame: np.ndarray | None, prev_theta: np.ndarray | None,
        dt: float, t0_k: float, theta_min_k: float, alpha_th: float, inv_dx2: float, rad_coeff: float,
    ) -> tuple[float, ...] | None:
        if self._fn is None:
            return None
        raw = frame if (frame.dtype == np.float64 and frame.flags.c_contiguous) else np.ascontiguousarray(frame, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] < 8 or raw.shape[1] < 8 or raw.shape[0] > 512 or raw.shape[1] > 512:
            return None
        h, w = raw.shape
        self._ensure(h, w)
        if prev_frame is self.clean:
            self.clean, self._clean_alt = self._clean_alt, self.clean
        if prev_theta is self.theta:
            self.theta, self._theta_alt = self._theta_alt, self.theta
        has_prev = 1 if (prev_frame is not None and prev_theta is not None and prev_frame.shape == (h, w)) else 0
        pf = prev_frame if (has_prev and prev_frame is not None and prev_frame.flags.c_contiguous) else (np.ascontiguousarray(prev_frame, dtype=np.float64) if has_prev else raw)
        pt = prev_theta if (has_prev and prev_theta is not None and prev_theta.flags.c_contiguous) else (np.ascontiguousarray(prev_theta, dtype=np.float64) if has_prev else raw)
        self._params[:] = [dt, t0_k, theta_min_k, alpha_th, inv_dx2, rad_coeff]
        rc = self._fn(
            raw.ctypes.data, pf.ctypes.data if has_prev else 0, pt.ctypes.data if has_prev else 0,
            h, w, has_prev, self._p_prm,
            self.clean.ctypes.data, self.theta.ctypes.data, self.q_tor.ctypes.data, self.th_tor.ctypes.data,
            self.dt_norm.ctypes.data, self.lap_norm.ctypes.data, self.rad_norm.ctypes.data,
            self.row_med.ctypes.data, self._p_sc,
        )
        return tuple(float(self._scalars[i]) for i in range(18)) if rc == 0 else None


def run_rust_tbd(res_2d: np.ndarray, gamma: float, dp: np.ndarray, dp_next: np.ndarray) -> tuple[float, float, float] | None:
    """Execute Rust helix_camera_tbd_step on preallocated (12, h//2, w//2) DP buffers."""
    lib = rust_lib()
    if lib is None or res_2d.ndim != 2 or not (8 <= res_2d.shape[0] <= 512 and 8 <= res_2d.shape[1] <= 512):
        return None
    raw = res_2d if (res_2d.dtype == np.float64 and res_2d.flags.c_contiguous) else np.ascontiguousarray(res_2d, dtype=np.float64)
    rc = lib.helix_camera_tbd_step(raw.ctypes.data, raw.shape[0], raw.shape[1], float(gamma), dp.ctypes.data, dp_next.ctypes.data, _TBD_OUT_P)
    return (_TBD_OUT[0], _TBD_OUT[1], _TBD_OUT[2]) if rc == 0 else None
