"""Explicit-Latent cross-tokamak factorization separating universal physics from coils."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from helix_mhd.core.contracts import PlasmaState


@dataclass(frozen=True, slots=True)
class TokamakDeviceMap:
    """Device-specific normalization and coil/sensor coupling matrices (A_d, C_d)."""

    name: str
    r0_m: float
    a_minor_m: float
    ip_ref_ma: float
    bt_ref_t: float
    tau_wall_ms: float
    actuator_gain: np.ndarray
    sensor_gain: np.ndarray


def build_device_catalog() -> dict[str, TokamakDeviceMap]:
    """Canonical device maps enabling cross-tokamak zero-shot transfer (ITER/DIII-D/C-Mod/SPARC/MAST-U)."""
    return {
        "iter": TokamakDeviceMap(
            "iter", 6.2, 2.0, 15.0, 5.3, 180.0,
            np.diag([1.0, 1.0, 1.0, 1.0]), np.diag([1.0, 1.0, 1.0, 1.0]),
        ),
        "d3d": TokamakDeviceMap(
            "d3d", 1.67, 0.67, 1.5, 2.0, 5.0,
            np.diag([1.35, 1.25, 0.85, 1.10]), np.diag([1.05, 0.95, 1.0, 1.0]),
        ),
        "cmod": TokamakDeviceMap(
            "cmod", 0.68, 0.22, 1.0, 5.4, 2.5,
            np.diag([1.50, 1.40, 0.70, 0.90]), np.diag([0.92, 1.08, 1.0, 1.0]),
        ),
        "sparc": TokamakDeviceMap(
            "sparc", 1.85, 0.57, 8.7, 12.2, 15.0,
            np.diag([1.20, 1.15, 1.10, 1.05]), np.diag([1.0, 1.0, 1.02, 0.98]),
        ),
        "mastu": TokamakDeviceMap(
            "mastu", 0.85, 0.65, 1.0, 0.8, 3.5,
            np.diag([1.40, 1.15, 0.80, 0.95]), np.diag([1.0, 0.98, 1.04, 1.0]),
        ),
    }


class ExplicitLatentFactorizer:
    """Factorizes device plasma state into universal dimensionless physics vector z_phys."""

    def __init__(self, device: str = "iter") -> None:
        catalog = build_device_catalog()
        if device not in catalog:
            raise KeyError(f"Unknown tokamak device '{device}'")
        self.device = catalog[device]

    def encode_universal(self, state: PlasmaState) -> np.ndarray:
        """Map physical state to 10D dimensionless device-agnostic z_phys."""
        d = self.device
        return np.array(
            [
                state.beta_n / 3.0,
                state.q95 / 3.5,
                state.li,
                state.f_gw,
                state.w_21_m / max(d.a_minor_m, 0.1),
                state.w_32_m / max(d.a_minor_m, 0.1),
                state.z_vde_m / max(d.a_minor_m, 0.1),
                state.omega_rot_krad / 25.0,
                state.w_alpha_mj / max(15.0 * (d.ip_ref_ma / 10.0), 1.0),
                state.w_imp_frac * 1e4,
            ],
            dtype=np.float64,
        )

    def map_universal_action(self, u_univ: np.ndarray) -> np.ndarray:
        """Map 4D universal control effort into device-specific coil/heating command."""
        u = np.asarray(u_univ, dtype=np.float64)
        if u.shape != (4,):
            raise ValueError(f"Expected 4D universal control vector, got {u.shape}")
        return np.asarray(np.linalg.solve(self.device.actuator_gain, u), dtype=np.float64)
