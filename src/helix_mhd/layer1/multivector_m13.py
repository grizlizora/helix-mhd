"""13D O(3)-equivariant multivector state M13 and discrete Hodge split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class MultivectorM13:
    """13D Cl(3,0) + Sym_0^2(R^3) state: (p, v[3], B[3], v.B, Pi_traceless[5])."""

    pressure: float
    velocity: np.ndarray
    magnetic_b: np.ndarray
    helicity_vb: float
    stress_sym0: np.ndarray

    def to_vector(self) -> np.ndarray:
        """Pack M13 into a canonical 13-element FP64 vector."""
        pi = self.stress_sym0
        sym5 = np.array([pi[0, 0], pi[1, 1], pi[0, 1], pi[0, 2], pi[1, 2]], dtype=np.float64)
        return np.concatenate(
            [
                np.array([self.pressure], dtype=np.float64),
                np.asarray(self.velocity, dtype=np.float64),
                np.asarray(self.magnetic_b, dtype=np.float64),
                np.array([self.helicity_vb], dtype=np.float64),
                sym5,
            ]
        )

    @classmethod
    def from_primitives(
        cls, pressure: float, velocity: np.ndarray, magnetic_b: np.ndarray
    ) -> MultivectorM13:
        v = np.asarray(velocity, dtype=np.float64)
        b = np.asarray(magnetic_b, dtype=np.float64)
        if v.shape != (3,) or b.shape != (3,):
            raise ValueError("velocity and magnetic_b must have shape (3,)")
        vb = float(np.dot(v, b))
        raw_pi = np.outer(b, b) - np.outer(v, v)
        pi_sym0 = raw_pi - (np.trace(raw_pi) / 3.0) * np.eye(3, dtype=np.float64)
        return cls(pressure=float(pressure), velocity=v, magnetic_b=b, helicity_vb=vb, stress_sym0=pi_sym0)

    def rotate_o3(self, rot: np.ndarray) -> MultivectorM13:
        """Apply exact O(3) transformation respecting parity det(R) on pseudovectors."""
        r = np.asarray(rot, dtype=np.float64)
        if r.shape != (3, 3):
            raise ValueError("Rotation matrix must be 3x3")
        det_sign = 1.0 if float(np.linalg.det(r)) >= 0.0 else -1.0
        v_rot = r @ self.velocity
        b_rot = det_sign * (r @ self.magnetic_b)
        pi_rot = r @ self.stress_sym0 @ r.T
        return MultivectorM13(
            pressure=self.pressure,
            velocity=v_rot,
            magnetic_b=b_rot,
            helicity_vb=det_sign * self.helicity_vb,
            stress_sym0=pi_rot,
        )

    def invariants(self) -> tuple[float, float, float, float]:
        """Return O(3)-invariant scalars: (p, |v|^2, |B|^2, Tr(Pi^2))."""
        return (
            self.pressure,
            float(np.dot(self.velocity, self.velocity)),
            float(np.dot(self.magnetic_b, self.magnetic_b)),
            float(np.trace(self.stress_sym0 @ self.stress_sym0)),
        )


@dataclass(frozen=True, slots=True)
class HodgeSplit:
    """Orthogonal discrete Hodge decomposition B = B_grad + B_cyc."""

    b_grad: np.ndarray
    b_cyc: np.ndarray
    orthogonality_err: float


def hodge_decompose(edge_field: np.ndarray, incidence_grad: np.ndarray) -> HodgeSplit:
    """Decompose magnetic edge 1-cochain into curl-free B_grad and solenoidal B_cyc."""
    b = np.asarray(edge_field, dtype=np.float64)
    d = np.asarray(incidence_grad, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != b.size:
        raise ValueError("Incidence matrix rows must match edge_field size")
    phi, _, _, _ = np.linalg.lstsq(d, b, rcond=None)
    b_grad = d @ phi
    b_cyc = b - b_grad
    denom = max(float(np.linalg.norm(b_grad) * np.linalg.norm(b_cyc)), 1e-12)
    ortho_err = abs(float(np.dot(b_grad, b_cyc))) / denom
    return HodgeSplit(b_grad=b_grad, b_cyc=b_cyc, orthogonality_err=ortho_err)
