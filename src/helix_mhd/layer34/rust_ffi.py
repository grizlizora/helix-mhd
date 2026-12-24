"""Rust cdylib C ABI loader (wheel _native + dev target) with zero-panic Python fallback."""

from __future__ import annotations

import ctypes
import math
import platform
from pathlib import Path

import numpy as np

_VP = ctypes.c_void_p
_F64 = ctypes.c_double
_I32 = ctypes.c_int


def _bind_symbols(lib: ctypes.CDLL) -> None:
    lib.helix_ep2_kappa.argtypes, lib.helix_ep2_kappa.restype = [_F64] * 9, _F64
    lib.helix_cbf_project_1d.argtypes, lib.helix_cbf_project_1d.restype = [_F64] * 5, _F64
    lib.helix_cow_step_ok.argtypes, lib.helix_cow_step_ok.restype = [_F64] * 3, _I32
    lib.helix_ukf6_vde_step.argtypes = [_VP, _VP, _VP, _VP, _VP, _VP, _F64, _F64, _F64, _F64]
    lib.helix_ukf6_vde_step.restype = _I32
    lib.helix_ssi_dmd_3x3.argtypes = [_VP, _I32, _F64, _F64, _VP]
    lib.helix_ssi_dmd_3x3.restype = _I32
    lib.helix_ssi_ring_ep3.argtypes = [_VP, _VP, _VP, _I32, _F64, _F64, _F64, _F64, _F64, _F64, _VP, _VP, _VP]
    lib.helix_ssi_ring_ep3.restype = _I32
    lib.helix_sheaf_fuse4.argtypes = [_VP, _F64, _VP, _VP, _VP]
    lib.helix_sheaf_fuse4.restype = _I32
    lib.helix_confounder_push_update.argtypes = [_VP, _VP, _VP, _I32, _F64, _F64, _F64, _F64, _VP, _VP, _VP, _VP]
    lib.helix_confounder_push_update.restype = _I32
    lib.helix_camera_pde_step.argtypes = [_VP, _VP, _VP, _I32, _I32, _I32, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP]
    lib.helix_camera_pde_step.restype = _I32
    lib.helix_camera_tbd_step.argtypes = [_VP, _I32, _I32, _F64, _VP, _VP, _VP]
    lib.helix_camera_tbd_step.restype = _I32


def _load_rust_cdylib() -> ctypes.CDLL | None:
    ext = {"darwin": ".dylib", "windows": ".dll"}.get(platform.system().lower(), ".so")
    prefix = "" if platform.system().lower() == "windows" else "lib"
    lib_name = f"{prefix}helix_mhd_kernel{ext}"
    pkg_dir = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[3]
    candidates = (
        pkg_dir / "_native" / lib_name,
        repo_root / "rust_kernel" / "target" / "release" / lib_name,
        repo_root / "rust_kernel" / "target" / "debug" / lib_name,
    )
    for path in candidates:
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
                _bind_symbols(lib)
                return lib
            except (OSError, AttributeError):
                continue
    return None


_RUST_LIB: ctypes.CDLL | None = _load_rust_cdylib()


def rust_kernel_loaded() -> bool:
    return _RUST_LIB is not None


def rust_lib() -> ctypes.CDLL | None:
    return _RUST_LIB


def fast_ep2_kappa(h_eff: np.ndarray, sigma_delta: float = 1e-4) -> float:
    """Complex 2x2 EP2 kappa via live Rust C ABI when loaded, else exact Python fallback."""
    h = np.asarray(h_eff, dtype=np.complex128)
    if h.shape != (2, 2):
        raise ValueError(f"Expected 2x2 complex matrix, got {h.shape}")
    if _RUST_LIB is not None:
        return float(
            _RUST_LIB.helix_ep2_kappa(
                float(h[0, 0].real), float(h[0, 0].imag),
                float(h[0, 1].real), float(h[0, 1].imag),
                float(h[1, 0].real), float(h[1, 0].imag),
                float(h[1, 1].real), float(h[1, 1].imag),
                float(sigma_delta),
            )
        )
    if not (np.all(np.isfinite(h)) and math.isfinite(sigma_delta)):
        return 1.0
    half_tr = 0.5 * (h[0, 0] + h[1, 1])
    a00, a01, a10, a11 = h[0, 0] - half_tr, h[0, 1], h[1, 0], h[1, 1] - half_tr
    tr_aha = float(abs(a00) ** 2 + abs(a01) ** 2 + abs(a10) ** 2 + abs(a11) ** 2)
    if tr_aha <= 1e-15:
        return 1.0
    tr_a2_abs = abs(a00 * a00 + a11 * a11 + 2.0 * a01 * a10)
    reg = math.hypot(tr_a2_abs, abs(sigma_delta))
    val = (2.0 * reg) / max(reg + tr_aha, 1e-12)
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def fast_cbf_project_1d(
    u_nom: float, z_eff: float, vz_pred: float, req_acc: float, v_max: float
) -> float:
    """Zero-panic 1D VDE CBF-QP projection via live Rust C ABI or exact Python fallback."""
    if not (math.isfinite(u_nom) and math.isfinite(z_eff) and math.isfinite(vz_pred) and math.isfinite(req_acc) and math.isfinite(v_max)) or v_max <= 0.0:
        return 0.0
    if _RUST_LIB is not None:
        return float(_RUST_LIB.helix_cbf_project_1d(u_nom, z_eff, vz_pred, req_acc, v_max))
    if abs(z_eff) <= 1e-4:
        return max(-v_max, min(v_max, u_nom))
    g_v = 0.0018
    if -2.0 * z_eff * (vz_pred + g_v * u_nom) >= req_acc:
        return max(-v_max, min(v_max, u_nom))
    v_need = (req_acc + 2.0 * z_eff * vz_pred) / (-2.0 * z_eff * g_v)
    return max(-v_max, min(v_max, v_need)) if math.isfinite(v_need) else 0.0


def fast_cow_step_ok(elapsed_us: float, budget_us: float, hj_value: float) -> int:
    """Bounded-Fuel + Level-3 Kill-Switch gate via live Rust C ABI or Python fallback."""
    if _RUST_LIB is not None:
        return int(_RUST_LIB.helix_cow_step_ok(elapsed_us, budget_us, hj_value))
    if not math.isfinite(hj_value) or hj_value < -0.15:
        return -1
    if not (math.isfinite(elapsed_us) and math.isfinite(budget_us)) or elapsed_us > budget_us:
        return 0
    return 1
