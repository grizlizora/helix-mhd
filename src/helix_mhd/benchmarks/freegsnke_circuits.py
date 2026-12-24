"""Pure-NumPy AGM elliptic integrals and SPARC (2 VS1 + 18 passive) / MAST-U circuits."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass

import numpy as np

_MU0 = 4.0e-7 * math.pi


def complete_elliptic_ke(m: float) -> tuple[float, float]:
    """Legendre-Gauss AGM complete elliptic integrals K(m), E(m) (< 1e-15 accuracy, zero scipy)."""
    mc = 0.0 if m < 0.0 else (1.0 - 1e-12 if m >= 1.0 else m)
    a, b = 1.0, math.sqrt(1.0 - mc)
    c_sum, pow2 = 0.5 * mc, 0.5
    for _ in range(18):
        a_n = 0.5 * (a + b)
        b_n = math.sqrt(a * b)
        c = 0.5 * (a - b)
        pow2 *= 2.0
        c_sum += pow2 * c * c
        a, b = a_n, b_n
        if abs(a - b) <= 1e-15 * a:
            break
    k_val = 0.5 * math.pi / a
    return k_val, k_val * (1.0 - c_sum)


def mutual_inductance_h(r1: float, z1: float, r2: float, z2: float) -> float:
    """Exact Biot-Savart mutual inductance M(r1, z1; r2, z2) [H] between coaxial filaments."""
    den = (r1 + r2) ** 2 + (z1 - z2) ** 2
    k2 = min(1.0 - 1e-12, (4.0 * r1 * r2) / max(den, 1e-12))
    if k2 <= 1e-12:
        return 0.0
    k = math.sqrt(k2)
    k_e, e_e = complete_elliptic_ke(k2)
    return _MU0 * math.sqrt(r1 * r2) * (((2.0 / k) - k) * k_e - (2.0 / k) * e_e)


def self_inductance_h(r_m: float, a_eff_m: float) -> float:
    """Toroidal filament self-inductance L = mu0 * R * (ln(8R/a) - 1.75) [H]."""
    return _MU0 * r_m * max(math.log(8.0 * r_m / max(a_eff_m, 1e-3)) - 1.75, 0.2)


@dataclass(frozen=True, slots=True)
class MachineCircuitConfig:
    """Electromagnetic active + passive conducting-structure matrices for VDE plants."""

    name: str
    n_active: int
    n_passive: int
    l_mat: np.ndarray
    r_diag: np.ndarray
    m_zp: np.ndarray
    f_z_gain: np.ndarray


def build_sparc_circuit_config() -> MachineCircuitConfig:
    """SPARC reduced electromagnetic circuit: 2 active VS1_U/L coils + 18 passive vessel/cover."""
    r_p, z_p = 1.85, 0.0
    coils: list[tuple[float, float, float, float, float]] = [
        (2.36, 0.86, 0.07, 40.0, 0.012),   # VS1_U (40 turns => L ~ 22 mH, R = 12 mOhm)
        (2.36, -0.86, 0.07, 40.0, 0.012),  # VS1_L
    ]
    rho_inconel = 8.0e-7  # SPARC vacuum vessel / cover Inconel resistivity [Ohm*m]
    for k in range(18):
        th = (2.0 * math.pi * k) / 18.0
        rk = 1.85 + 0.72 * math.cos(th)
        zk = 1.18 * math.sin(th)
        area = 0.0085
        r_elem = rho_inconel * (2.0 * math.pi * rk) / area
        coils.append((rk, zk, 0.055, 1.0, r_elem))
    return _assemble_circuit("SPARC (2 VS1 + 18 passive)", 2, coils, r_p, z_p)


def build_mastu_circuit_config() -> MachineCircuitConfig:
    """MAST-U reduced electromagnetic circuit: 2 active P6 coils + 12 passive vessel filaments."""
    r_p, z_p = 0.85, 0.0
    coils: list[tuple[float, float, float, float, float]] = [
        (1.42, 0.92, 0.06, 4.0, 0.018),
        (1.42, -0.92, 0.06, 4.0, 0.018),
    ]
    rho_ss = 7.2e-7
    for k in range(12):
        th = (2.0 * math.pi * k) / 12.0
        rk = 0.85 + 0.62 * math.cos(th)
        zk = 1.15 * math.sin(th)
        r_elem = rho_ss * (2.0 * math.pi * rk) / 0.007
        coils.append((rk, zk, 0.05, 1.0, r_elem))
    return _assemble_circuit("MAST-U (2 P6 + 12 passive)", 2, coils, r_p, z_p)


def _assemble_circuit(
    name: str, n_active: int, coils: list[tuple[float, float, float, float, float]], r_p: float, z_p: float
) -> MachineCircuitConfig:
    """Assemble physical mH / mOhm circuit matrices (L [mH] dI/dt [kA/s] + R [Ohm]*1e3 ...)."""
    n = len(coils)
    l_mat = np.zeros((n, n), dtype=np.float64)
    r_diag = np.zeros(n, dtype=np.float64)
    m_zp = np.zeros(n, dtype=np.float64)
    dz = 0.01
    # Physical SI unit conversion for ALL circuits: V [V], I [kA] => L [V*s/kA], R [V/kA] = R_Ohm * 1e3
    for i, (ri, zi, ai, ni, res_i) in enumerate(coils):
        r_diag[i] = res_i * 1.0e3
        l_mat[i, i] = (ni * ni) * self_inductance_h(ri, ai) * 1.0e3
        for j in range(i + 1, n):
            rj, zj, _, nj, _ = coils[j]
            k_seg = 0.25 if (i < n_active and j < n_active) else 0.15
            m_ij = k_seg * (ni * nj) * mutual_inductance_h(ri, zi, rj, zj) * 1.0e3
            l_mat[i, j] = l_mat[j, i] = m_ij
        dm_dz = (mutual_inductance_h(r_p, z_p + dz, ri, zi) - mutual_inductance_h(r_p, z_p - dz, ri, zi)) / (2.0 * dz)
        m_zp[i] = ni * dm_dz * 1.0e3
    l_mat = 0.5 * (l_mat + l_mat.T) + 5.0e-3 * np.eye(n, dtype=np.float64)
    scale = 18.0 / max(abs(float(m_zp[0])), 1e-9)
    return MachineCircuitConfig(name, n_active, n - n_active, l_mat, r_diag, m_zp * 0.4, m_zp * scale)


def probe_freegsnke_backend() -> str:
    """Return 'native' only when live FreeGSNKE package is importable, else 'proxy'."""
    return "native" if importlib.util.find_spec("freegsnke") is not None else "proxy"
