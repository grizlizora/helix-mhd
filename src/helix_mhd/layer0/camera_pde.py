"""Zero-dataset 2D IR/fast-camera fog-invariant PDE, 3D reflection & DP-TBD detector (v0.1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from helix_mhd.layer0 import camera_tbd as _tbd_mod
from helix_mhd.layer0.camera_rust import CameraRustBuffers, clean_dead_pixels_np, numpy_pde_stats

_SIGMA_SB, _C2_WIEN = 5.670374419e-8, 1.438776877e-2


@dataclass(frozen=True, slots=True)
class CameraAnomalyReport:
    """Typed 2D camera physics anomaly verdict (zero CNN/ViT, zero training images)."""

    label: str; peak_q_ext: float; r_inert: float; z_evt: float; active_frac: float  # noqa: E702
    tau_ttc_s: float; centroid_yx: tuple[float, float]; speed_px_s: float; uniform_flash: bool  # noqa: E702


@dataclass(slots=True)
class CameraPdeDetector:
    """Fog-invariant 2D heat-PDE + 2-color pyrometry + 3D reflection + DP-TBD (Rust <80 us)."""

    rho_cp: float = 2.55e6; k_th: float = 130.0; emissivity: float = 0.25  # noqa: E702
    d_eff_m: float = 5.0e-4; dx_m: float = 1.5e-3; t0_k: float = 500.0; eta0_ks: float = 50.0  # noqa: E702
    lam1_m: float = 1.55e-6; lam2_m: float = 1.05e-6; theta_min_k: float = 1.0; use_rust: bool = True  # noqa: E702
    _prev_frame: np.ndarray | None = None; _prev_theta: np.ndarray | None = None  # noqa: E702
    _prev_centroid: tuple[float, float] | None = None; _prev_r_eff: float | None = None  # noqa: E702
    _spot_streak: int = 0
    _refl: _tbd_mod.ReflectionTracker = field(default_factory=_tbd_mod.ReflectionTracker)
    _tbd: _tbd_mod.SubSnrTrackBeforeDetect = field(init=False)
    _rbuf: CameraRustBuffers = field(default_factory=CameraRustBuffers)

    def __post_init__(self) -> None:
        self._tbd = _tbd_mod.SubSnrTrackBeforeDetect(use_rust=self.use_rust)

    def _two_color_temp(self, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        """Wien 2-color pyrometry T_2c cancelling window transmission tau_win identically."""
        c_lam = _C2_WIEN * (1.0 / self.lam2_m - 1.0 / self.lam1_m)
        denom = np.log((np.maximum(b1, 1e-9) / np.maximum(b2, 1e-9)) * ((self.lam1_m / self.lam2_m) ** 5))
        return np.asarray(np.clip(c_lam / np.maximum(denom, 1e-3), 300.0, 4500.0), dtype=np.float64)

    def _clear_spot(self) -> None:
        self._prev_centroid, self._prev_r_eff, self._spot_streak = None, None, 0
        self._refl.reset()

    def step(
        self, frame_k: np.ndarray, dt_s: float = 0.005,
        frame_k_band2: np.ndarray | None = None, view_factor: np.ndarray | None = None,
    ) -> CameraAnomalyReport:
        """Analyze one 2D thermal frame (<80 us Rust on 64x64 CPU) with fog, 3D & DP-TBD guards."""
        arr_in = frame_k if (isinstance(frame_k, np.ndarray) and frame_k.dtype == np.float64) else np.asarray(frame_k, dtype=np.float64)
        if arr_in.ndim != 2 or arr_in.shape[0] < 8 or arr_in.shape[1] < 8:
            raise ValueError(f"Expected 2D frame >= 8x8, got {arr_in.shape}")
        h, w = arr_in.shape
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            return CameraAnomalyReport("normal", 0.0, 0.0, 0.0, 0.0, float("inf"), (0.5 * h, 0.5 * w), 0.0, False)
        dt = max(float(dt_s), 1e-4)
        alpha_th, inv_dx2, rad_c = self.k_th / self.rho_cp, 1.0 / (self.dx_m * self.dx_m), (self.emissivity * _SIGMA_SB) / (self.rho_cp * self.d_eff_m)
        has_prev = self._prev_frame is not None and self._prev_frame.shape == (h, w) and self._prev_theta is not None
        sc = self._rbuf.run(arr_in, self._prev_frame, self._prev_theta, dt, self.t0_k, self.theta_min_k, alpha_th, inv_dx2, rad_c) if (self.use_rust and frame_k_band2 is None and view_factor is None) else None
        if sc is not None:
            t_raw, theta = self._rbuf.clean, self._rbuf.theta
            if not has_prev:
                self._prev_frame, self._prev_theta = t_raw, theta
                return CameraAnomalyReport("normal", 0.0, 0.0, 0.0, 0.0, float("inf"), (0.5 * h, 0.5 * w), 0.0, False)
            q_tor, th_tor, dt_norm, lap_norm, rad_norm = self._rbuf.q_tor, self._rbuf.th_tor, self._rbuf.dt_norm, self._rbuf.lap_norm, self._rbuf.rad_norm
        else:
            c1 = clean_dead_pixels_np(arr_in, self._prev_frame, self.t0_k)
            t_raw = self._two_color_temp(c1, clean_dead_pixels_np(frame_k_band2, self._prev_frame, self.t0_k)) if frame_k_band2 is not None else c1
            t_bg = min(self.t0_k, float(np.percentile(t_raw, 2.0)))
            theta = _tbd_mod.apply_view_factor(np.maximum(t_raw - t_bg, self.theta_min_k), view_factor)
            if not has_prev:
                self._prev_frame, self._prev_theta = t_raw, theta
                return CameraAnomalyReport("normal", 0.0, 0.0, 0.0, 0.0, float("inf"), (0.5 * h, 0.5 * w), 0.0, False)
            assert self._prev_frame is not None and self._prev_theta is not None
            sc, q_tor, th_tor, dt_norm, lap_norm, rad_norm, _ = numpy_pde_stats(t_raw, theta, self._prev_frame, self._prev_theta, dt, t_bg, self.theta_min_k, alpha_th, inv_dx2, rad_c)

        q_meds, p_med, p_mad, r_med0, r_mad0, z_evt, active_frac, tau_evt, z_thr = sc[1:5], sc[6], sc[7], sc[8], sc[9], sc[10], sc[11], sc[12], sc[13]
        q_abs = [abs(q) for q in q_meds]
        if (all(q > 0.0 for q in q_meds) or all(q < 0.0 for q in q_meds)) and (min(q_abs) / dt > 4000.0 or min(q_abs) > 15.0) and max(q_abs) / max(min(q_abs), 1e-6) < 2.2:
            self._clear_spot()
            return CameraAnomalyReport("glare_or_flash", 0.0, 99.0, 0.0, 1.0, float("inf"), (0.5 * h, 0.5 * w), 0.0, True)
        self._prev_frame, self._prev_theta = t_raw, theta
        marfe_cnt, marfe_max = int(sc[14]), sc[15]
        is_marfe = 0 < marfe_cnt <= max(2, int(0.35 * h)) and (marfe_max - r_med0) > 2.0
        if is_marfe and z_evt <= z_thr:
            iy, ix = divmod(int(np.argmax(dt_norm - r_med0)), w)
            peak_q, r_inert = float(dt_norm[iy, ix] - r_med0), abs(float(dt_norm[iy, ix])) / (abs(float(lap_norm[iy, ix])) + abs(float(rad_norm[iy, ix])) + 0.16)
            self._clear_spot()
            lbl = "normal" if r_inert < 0.20 else ("glare_or_flash" if r_inert > 5.0 else "marfe")
            return CameraAnomalyReport(lbl, peak_q, r_inert, (marfe_max - r_med0) / r_mad0, marfe_cnt / float(h), float("inf"), (float(iy), float(ix)), 0.0, False)
        iy, ix = int(sc[16]), int(sc[17])
        peak_q, r_inert = float(q_tor[iy, ix]), abs(float(dt_norm[iy, ix])) / (abs(float(lap_norm[iy, ix])) + abs(float(rad_norm[iy, ix])) + 0.16)
        tbd_hit, tbd_score, tbd_cyx = self._tbd.step(th_tor)
        if z_evt <= z_thr or peak_q <= 0.5 or r_inert < 0.20:
            self._clear_spot()
            return CameraAnomalyReport("ufo_dust", peak_q, r_inert, tbd_score, active_frac, float("inf"), tbd_cyx, 160.0, False) if tbd_hit else CameraAnomalyReport("normal", peak_q, r_inert, z_evt, active_frac, float("inf"), (float(iy), float(ix)), 0.0, False)
        ys, xs = np.nonzero(q_tor > (p_med + tau_evt * p_mad))
        cy, cx = (float(np.mean(ys)), float(np.mean(xs))) if ys.size else (float(iy), float(ix))
        r_eff = math.sqrt(max(float(ys.size), 1.0) / math.pi)
        jump = math.hypot(cy - self._prev_centroid[0], cx - self._prev_centroid[1]) if self._prev_centroid is not None else 0.0
        if jump > 6.0:
            self._refl.reset()
        speed, dr_dt = (jump / dt if self._prev_centroid is not None else 0.0), ((r_eff - self._prev_r_eff) / dt if self._prev_r_eff is not None else 0.0)
        self._prev_centroid, self._prev_r_eff, self._spot_streak = (cy, cx), r_eff, self._spot_streak + 1
        ref_row = int(np.argmax(np.median(theta, axis=1)))
        is_refl, _, _ = self._refl.update(float(theta[iy, ix]), float(np.median(theta[ref_row, :]))) if abs(iy - ref_row) > 5 else (False, 0.0, math.pi)
        lbl = "glare_or_flash" if (r_inert > 5.0 and speed < 150.0) else ("ufo_dust" if (speed >= 150.0 or (r_eff <= 3.5 and self._spot_streak >= 2 and speed >= 80.0)) else ("reflection" if is_refl else "hot_spot"))
        return CameraAnomalyReport(lbl, peak_q, r_inert, z_evt, active_frac, (r_eff / dr_dt if dr_dt > 1e-3 else float("inf")), (cy, cx), speed, False)
