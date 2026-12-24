"""Pre-allocated zero-copy ctypes C-array Layer 0 workspace (Rust C ABI <-> exact NumPy)."""

from __future__ import annotations

import ctypes
import math
from collections import deque
from collections.abc import Sequence

import numpy as np

from helix_mhd.layer0.confounder_danger import LatentConfounderSynthesizer
from helix_mhd.layer0.ep_invariants import ep_faddeev_leverrier, passive_ssi_dmd_generator
from helix_mhd.layer0.sensor_fusion import SheafLaplacianFuser, UKFJosephFilter
from helix_mhd.layer34.rust_ffi import fast_ep2_kappa, rust_lib

_EYE6 = np.eye(6, dtype=np.float64)
_D6, _D36, _D4, _U6 = ctypes.c_double * 6, ctypes.c_double * 36, ctypes.c_double * 4, ctypes.c_uint8 * 6
_D36R, _D64R = ctypes.c_double * 36, ctypes.c_double * 64


class Layer0Workspace:
    """Zero-allocation pre-bound C-array workspace (< 20 us Layer 0 in Rust, exact NumPy fallback)."""

    def __init__(self, use_rust: bool = True) -> None:
        self._lib = rust_lib() if use_rust else None
        self._x = _D6(0.0, 0.0, 0.015, 18.0, 12.0, 2.2)
        self._p = _D36()
        for i, v in enumerate((1e-3, 1e-2, 1e-4, 1.0, 0.5, 0.05)):
            self._p[i * 6 + i] = v
        self._q_diag = _D6(2e-5, 2e-3, 1e-5, 0.1, 0.05, 0.01)
        self._r_diag = _D6(4e-5, 4e-3, 2e-5, 0.2, 0.1, 0.02)
        self._obs = _D6()
        self._mask = _U6()
        self._sheaf_in = _D4()
        self._ssi_ring = _D36R()
        self._ssi_cnt, self._ssi_head = ctypes.c_int(0), ctypes.c_int(0)
        self._conf_ring = _D64R()
        self._conf_cnt, self._conf_idx = ctypes.c_int(0), ctypes.c_int(0)
        self._o_f1, self._o_f2, self._o_f3 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        self._o_i1 = ctypes.c_int()
        self._p_x, self._p_p = ctypes.c_void_p(ctypes.addressof(self._x)), ctypes.c_void_p(ctypes.addressof(self._p))
        self._p_q, self._p_r = ctypes.c_void_p(ctypes.addressof(self._q_diag)), ctypes.c_void_p(ctypes.addressof(self._r_diag))
        self._p_obs, self._p_msk = ctypes.c_void_p(ctypes.addressof(self._obs)), ctypes.c_void_p(ctypes.addressof(self._mask))
        self._p_sh = ctypes.c_void_p(ctypes.addressof(self._sheaf_in))
        self._p_ssi, self._p_cnf = ctypes.c_void_p(ctypes.addressof(self._ssi_ring)), ctypes.c_void_p(ctypes.addressof(self._conf_ring))
        self._p_sc, self._p_shd = ctypes.c_void_p(ctypes.addressof(self._ssi_cnt)), ctypes.c_void_p(ctypes.addressof(self._ssi_head))
        self._p_cc, self._p_ci = ctypes.c_void_p(ctypes.addressof(self._conf_cnt)), ctypes.c_void_p(ctypes.addressof(self._conf_idx))
        self._p_f1, self._p_f2, self._p_f3 = ctypes.c_void_p(ctypes.addressof(self._o_f1)), ctypes.c_void_p(ctypes.addressof(self._o_f2)), ctypes.c_void_p(ctypes.addressof(self._o_f3))
        self._p_i1 = ctypes.c_void_p(ctypes.addressof(self._o_i1))
        if self._lib is not None:
            self._fn_ukf, self._fn_sh = self._lib.helix_ukf6_vde_step, self._lib.helix_sheaf_fuse4
            self._fn_ssi, self._fn_cnf = self._lib.helix_ssi_ring_ep3, self._lib.helix_confounder_push_update
            self._py_ukf: UKFJosephFilter | None = None
            self._py_sheaf: SheafLaplacianFuser | None = None
            self._py_conf: LatentConfounderSynthesizer | None = None
        else:
            x0 = np.array([0.0, 0.0, 0.015, 18.0, 12.0, 2.2], dtype=np.float64)
            p0 = np.diag([1e-3, 1e-2, 1e-4, 1.0, 0.5, 0.05])
            self._py_ukf = UKFJosephFilter(x0, p0, np.diag([2e-5, 2e-3, 1e-5, 0.1, 0.05, 0.01]), np.diag([4e-5, 4e-3, 2e-5, 0.2, 0.1, 0.02]))
            self._py_sheaf, self._py_conf = SheafLaplacianFuser(), LatentConfounderSynthesizer()
        self._py_ssi: deque[np.ndarray] = deque(maxlen=12)

    def ukf_step(
        self, obs_vec: Sequence[float], obs_mask: Sequence[bool], dt_s: float, coil_i: float, fusion_on: bool, gamma_vde_sq: float = 256.0
    ) -> tuple[float, float, float, float, float, float]:
        obs, msk, isfin = self._obs, self._mask, math.isfinite
        if len(obs_vec) == 6 and len(obs_mask) == 6:
            v0, v1, v2, v3, v4, v5 = obs_vec
            m0, m1, m2, m3, m4, m5 = obs_mask
            if m0 and m1 and m2 and m3 and m4 and m5 and isfin(v0 + v1 + v2 + v3 + v4 + v5):
                obs[0], obs[1], obs[2], obs[3], obs[4], obs[5] = v0, v1, v2, v3, v4, v5
                msk[0] = msk[1] = msk[2] = msk[3] = msk[4] = msk[5] = 1
            else:
                for i in range(6):
                    obs[i], msk[i] = (obs_vec[i], 1) if (obs_mask[i] and isfin(obs_vec[i])) else (0.0, 0)
        elif len(obs_vec) >= 6 and len(obs_mask) >= 6:
            for i in range(6):
                obs[i], msk[i] = (obs_vec[i], 1) if (obs_mask[i] and isfin(obs_vec[i])) else (0.0, 0)
        else:
            for i in range(6):
                obs[i], msk[i] = 0.0, 0
        g2 = gamma_vde_sq if (isfin(gamma_vde_sq) and gamma_vde_sq >= 0.0) else 256.0
        if not fusion_on:
            xc = self._x if self._lib is not None else self._py_ukf.x  # type: ignore[union-attr]
            vals = [obs[i] if msk[i] else float(xc[i]) for i in range(6)]
            return vals[0], vals[1], max(vals[2], 0.0), max(vals[3], 0.2), max(vals[4], 0.25), max(vals[5], 0.2)
        if self._lib is not None:
            if self._fn_ukf(self._p_x, self._p_p, self._p_q, self._p_r, self._p_obs, self._p_msk, dt_s, coil_i, g2, 0.12) < 0:
                vals = [obs[i] if msk[i] else (self._x[i] if isfin(self._x[i]) else 0.0) for i in range(6)]
                return vals[0], vals[1], max(vals[2], 0.0), max(vals[3], 0.2), max(vals[4], 0.25), max(vals[5], 0.2)
            x = self._x
            return x[0], x[1], max(x[2], 0.0), max(x[3], 0.2), max(x[4], 0.25), max(x[5], 0.2)
        assert self._py_ukf is not None
        dt_safe, ci_safe = (float(dt_s) if (isfin(dt_s) and dt_s > 0.0) else 0.002), (coil_i if isfin(coil_i) else 0.0)
        def _fb(pts: np.ndarray) -> np.ndarray:
            out = pts.copy()
            out[:, 0], out[:, 1] = pts[:, 0] + pts[:, 1] * dt_safe, pts[:, 1] + (g2 * pts[:, 0] + 18.0 * ci_safe) * dt_safe
            return out
        self._py_ukf.predict_batch(_fb)
        self._py_ukf.update(np.array([obs[i] for i in range(6)]), _EYE6, np.array([bool(msk[i]) for i in range(6)]))
        px = self._py_ukf.x
        return float(px[0]), float(px[1]), max(float(px[2]), 0.0), max(float(px[3]), 0.2), max(float(px[4]), 0.25), max(float(px[5]), 0.2)

    def sheaf_fuse4(self, channels: Sequence[float], fallback_w21: float, expected_scale: float = 0.008) -> tuple[float, float, bool]:
        sh = self._sheaf_in
        if len(channels) >= 4:
            sh[0], sh[1], sh[2], sh[3] = channels[0], channels[1], channels[2], channels[3]
        else:
            sh[0] = sh[1] = sh[2] = sh[3] = fallback_w21
        if self._lib is not None:
            if self._fn_sh(self._p_sh, expected_scale, self._p_f1, self._p_f2, self._p_i1) < 0:
                return fallback_w21, 0.0, False
            return self._o_f1.value, self._o_f2.value, bool(self._o_i1.value)
        assert self._py_sheaf is not None
        res = self._py_sheaf.fuse(np.array([sh[0], sh[1], sh[2], sh[3]]), expected_scale=expected_scale)
        return res.fused_value, res.sheaf_energy, res.quorum_valid

    def ssi_ep3_step(self, s0: float, s1: float, s2: float, dt_s: float, enabled: bool) -> tuple[float, float, float]:
        if self._lib is not None:
            if not enabled or self._fn_ssi(self._p_ssi, self._p_sc, self._p_shd, 12, s0, s1, s2, dt_s, 1e-4, 1e-4, self._p_f1, self._p_f2, self._p_f3) < 0:
                return 1.0, 1.0, 0.0
            return self._o_f1.value, self._o_f2.value, self._o_f3.value
        self._py_ssi.append(np.array([s0, s1, s2], dtype=np.float64))
        if not enabled or len(self._py_ssi) < 6:
            return 1.0, 1.0, 0.0
        h3 = passive_ssi_dmd_generator(np.column_stack(list(self._py_ssi)), dt_s=float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002, reg=1e-4)
        ek = fast_ep2_kappa(h3[:2, :2], sigma_delta=1e-4)
        return ek, 1.0 / max(ek, 1e-6), ep_faddeev_leverrier(h3).ep_proximity

    def confounder_step(self, r0: float, r1: float, r2: float, r3: float) -> bool:
        if self._lib is not None:
            return self._fn_cnf(self._p_cnf, self._p_cc, self._p_ci, 16, r0, r1, r2, r3, self._p_i1, self._p_f1, self._p_f2, self._p_f3) >= 0 and bool(self._o_i1.value)
        assert self._py_conf is not None
        return self._py_conf.update(np.array([r0, r1, r2, r3], dtype=np.float64)).detected
