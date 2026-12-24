"""Zero-conflict null-space merge, Regret-2 reallocation, and Quorum tail-risk estimator."""

from __future__ import annotations

import numpy as np

from helix_mhd.core.math_guards import quintic_c2_switch

_PROJ_CACHE: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}


def nullspace_project_slow(
    u_fast: np.ndarray, u_slow: np.ndarray, fast_coupling_m1: np.ndarray
) -> np.ndarray:
    """Zero-conflict merge (I - M1^+ M1) u_slow so slow profiles cannot disturb fast VDE/RWM."""
    m1 = np.asarray(fast_coupling_m1, dtype=np.float64)
    us = np.asarray(u_slow, dtype=np.float64)
    uf = np.asarray(u_fast, dtype=np.float64)
    key = (m1.shape, m1.tobytes())
    proj = _PROJ_CACHE.get(key)
    if proj is None:
        m1_pinv = np.linalg.pinv(m1)
        proj = np.eye(us.size, dtype=np.float64) - m1_pinv @ m1
        if len(_PROJ_CACHE) < 16:
            _PROJ_CACHE[key] = proj
    return np.asarray(uf + proj @ us, dtype=np.float64)


def regret2_reallocate_sectors(
    demands: np.ndarray, capacities: np.ndarray, gauge_shift: float = 0.05
) -> np.ndarray:
    """Lattice Gauge Shifting + Regret-2 toroidal coil reallocation on sector saturation (np_opt)."""
    d = np.asarray(demands, dtype=np.float64).copy()
    cap = np.asarray(capacities, dtype=np.float64)
    alloc = np.clip(d, -cap, cap)
    overflow = d - alloc
    if np.any(np.abs(overflow) > 1e-9):
        slack = np.maximum(cap - np.abs(alloc), 0.0)
        tot_slack = float(np.sum(slack))
        if tot_slack > 1e-9:
            shifted = np.roll(overflow, 1) * (0.5 + gauge_shift) + np.roll(overflow, -1) * (0.5 - gauge_shift)
            alloc = np.clip(alloc + shifted * (slack / tot_slack), -cap, cap)
    return alloc


def quorum_replica_tail_risk(predictions: np.ndarray, tail_alpha: float = 0.2) -> float:
    """QuorumReplicaEnsemble CVaR tail-risk estimator."""
    vals = np.sort(np.asarray(predictions, dtype=np.float64))
    if vals.size == 0:
        return 0.0
    ta = 0.05 if tail_alpha < 0.05 else (1.0 if tail_alpha > 1.0 else float(tail_alpha))
    k = max(1, int(np.ceil(vals.size * ta)))
    return float(np.mean(vals[-k:]))


def quintic_blend(fast_val: float, slow_val: float, stress: float, stress_max: float) -> float:
    """C^2 jerk-free transition from slow_val (stress=0) to fast_val (stress>=stress_max)."""
    w = quintic_c2_switch(stress, stress_max)
    return w * float(slow_val) + (1.0 - w) * float(fast_val)
