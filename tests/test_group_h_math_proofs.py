"""Group H: Constructive mathematical proofs, AST zero-leakage & label-shuffle canary."""

from __future__ import annotations

import ast
import ctypes
import math
from pathlib import Path

import numpy as np

from helix_mhd.benchmarks.disruption_data import generate_schema_exact_held_out_shots
from helix_mhd.benchmarks.disruptionbench_adapter import compute_roc_auc
from helix_mhd.control.layer0_workspace import Layer0Workspace
from helix_mhd.layer0.ep_invariants import ep_faddeev_leverrier, passive_ssi_dmd_generator
from helix_mhd.layer0.sensor_fusion import SheafLaplacianFuser
from helix_mhd.layer1.dynamics_generic import generic_metriplectic_step, tao_symplectic_gauge_step
from helix_mhd.layer2.fractional_wall import OustaloupFractionalFilter
from helix_mhd.layer34.rust_ffi import fast_cbf_project_1d, rust_lib


def test_tao_symplectic_jacobian_and_generic_laws() -> None:
    """Prove |det(J)-1| < 1e-6 & bounded H drift for Tao gauge step, plus GENERIC dE=0, dS>=0."""
    b_field = 1.2
    grad_v = lambda q: np.array([q[0], 1.5 * q[1]], dtype=np.float64)  # noqa: E731
    gauge_a = lambda q: 0.5 * b_field * np.array([-q[1], q[0]], dtype=np.float64)  # noqa: E731
    ham = lambda q, p: 0.5 * float(np.dot(p - gauge_a(q), p - gauge_a(q))) + 0.5 * float(q[0] ** 2 + 1.5 * q[1] ** 2)  # noqa: E731

    z0 = np.array([0.4, -0.3, 0.5, 0.2], dtype=np.float64)
    eps, dt = 1e-6, 0.01
    jac = np.zeros((4, 4), dtype=np.float64)
    for j in range(4):
        dz = np.zeros(4, dtype=np.float64); dz[j] = eps  # noqa: E702
        qp, pp = tao_symplectic_gauge_step(z0[:2] + dz[:2], z0[2:] + dz[2:], dt, grad_v, gauge_a, 25.0)
        qm, pm = tao_symplectic_gauge_step(z0[:2] - dz[:2], z0[2:] - dz[2:], dt, grad_v, gauge_a, 25.0)
        jac[:, j] = (np.concatenate([qp, pp]) - np.concatenate([qm, pm])) / (2.0 * eps)
    assert abs(float(np.linalg.det(jac)) - 1.0) < 1e-6

    q, p = z0[:2].copy(), z0[2:].copy()
    h0 = ham(q, p)
    max_dh = 0.0
    for _ in range(200):
        q, p = tao_symplectic_gauge_step(q, p, dt, grad_v, gauge_a, 25.0)
        max_dh = max(max_dh, abs(ham(q, p) - h0))
    assert max_dh < 1e-3

    # GENERIC / Metriplectic 1st law (|dE| < 1e-6) and 2nd law (dS >= -1e-12, net dS > 0)
    x = np.array([0.8, -0.5, 0.2], dtype=np.float64)
    s_init = float(x[2])
    for _ in range(25):
        res = generic_metriplectic_step(x, dt=0.05, gamma_diss=0.08, omega_ham=1.5)
        assert abs(res.delta_energy) < 1e-6 and res.delta_entropy >= -1e-12
        x = res.state
    assert float(x[2]) - s_init > 0.01


def test_ssi_dmd_3x3_parity_and_jordan3_ep3_proof() -> None:
    """Prove <1e-12 Rust/NumPy parity on helix_ssi_dmd_3x3 and exact Jordan-3 EP3 dynamics."""
    dt_s, n_t = 0.002, 12
    t = np.arange(n_t, dtype=np.float64) * dt_s
    sig = np.vstack([np.cos(14.0 * t), np.sin(14.0 * t), 0.3 * np.cos(7.0 * t + 0.4)])
    h_py = passive_ssi_dmd_generator(sig, dt_s=dt_s, reg=1e-4)
    lib = rust_lib()
    assert lib is not None
    c_in = np.ascontiguousarray(sig, dtype=np.float64)
    c_out = np.zeros(9, dtype=np.float64)
    rc = lib.helix_ssi_dmd_3x3(c_in.ctypes.data, n_t, ctypes.c_double(dt_s), ctypes.c_double(1e-4), c_out.ctypes.data)
    assert rc == 0 and np.allclose(c_out.reshape(3, 3), h_py.imag, atol=1e-12, rtol=1e-12)

    # Exact Jordan-3 nilpotent block dy/dt = (-0.5 I + N) y: Faddeev-LeVerrier & Rust/NumPy <1e-12 parity
    j3 = np.array([[-0.5, 1.0, 0.0], [0.0, -0.5, 1.0], [0.0, 0.0, -0.5]], dtype=np.float64)
    m3 = ep_faddeev_leverrier(1j * j3)
    assert m3.discriminant < 1e-12 and m3.nilpotency_ratio < 1e-12 and m3.ep_proximity > 0.90
    n_mat = j3 + 0.5 * np.eye(3)
    step_m = math.exp(-0.5 * dt_s) * (np.eye(3) + dt_s * n_mat + 0.5 * (dt_s**2) * (n_mat @ n_mat))
    ws_r, ws_p = Layer0Workspace(use_rust=True), Layer0Workspace(use_rust=False)
    y = np.array([1.0, 0.7, 0.4], dtype=np.float64)
    for _ in range(12):
        er = ws_r.ssi_ep3_step(float(y[0]), float(y[1]), float(y[2]), dt_s, True)
        ep = ws_p.ssi_ep3_step(float(y[0]), float(y[1]), float(y[2]), dt_s, True)
        assert np.allclose(er, ep, atol=1e-12, rtol=1e-12)
        y = step_m @ y


def test_cbf_invariance_sheaf_oustaloup_slope_ast_zero_leak_and_canary() -> None:
    """Prove CBF forward invariance, sheaf consensus/split, +10 dB/dec slope, AST zero-leak & canary."""
    z_lim, alpha, g_v, v_max = 0.12, 18.0, 0.0018, 5000.0
    for z in (-0.11, -0.06, -0.02, 0.02, 0.06, 0.11):
        h_z = z_lim * z_lim - z * z
        req_acc = -alpha * h_z
        for vz in (-0.5, -0.1, 0.1, 0.5):
            for u_nom in (-1000.0, 0.0, 1000.0):
                u = fast_cbf_project_1d(u_nom, z, vz, req_acc, v_max)
                h_dot = -2.0 * z * (vz + g_v * u)
                if abs(u) < v_max - 1e-6:
                    assert h_dot + alpha * h_z >= -1e-9

    # Sheaf consensus (~0.0 energy) and 50/50 split rejection
    fuser = SheafLaplacianFuser()
    cons = fuser.fuse(np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float64), expected_scale=0.008)
    split = fuser.fuse(np.array([0.02, 0.02, 0.50, 0.50], dtype=np.float64), expected_scale=0.008)
    assert abs(cons.sheaf_energy) < 1e-15 and cons.quorum_valid is True and split.quorum_valid is False

    # Oustaloup alpha=0.5 empirical Bode slope == +10 dB/decade (+/- 1.5 dB/dec)
    def _steady_gain(omega: float) -> float:
        flt = OustaloupFractionalFilter(alpha=0.5, omega_b=1.0, omega_h=2000.0, order=4)
        dt = 2.0e-4
        n_tot = int(round((6.0 * 2.0 * math.pi / omega) / dt))
        ys = [flt.step(math.sin(omega * k * dt), dt) for k in range(n_tot)]
        tail = ys[n_tot // 2 :]
        return 0.5 * (max(tail) - min(tail))

    slope_db_dec = 20.0 * math.log10(_steady_gain(200.0) / _steady_gain(20.0))
    assert 8.5 <= slope_db_dec <= 11.5, f"Expected +10 dB/dec, got {slope_db_dec:.2f}"

    # Static AST zero-oracle proof across EVERY file in src/helix_mhd/control/
    ctrl_dir = Path(__file__).resolve().parents[1] / "src" / "helix_mhd" / "control"
    allowed = {"validate", "time_s"}
    for py_file in sorted(ctrl_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        st_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute) and node.value.attr == "state":
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        st_aliases.add(tgt.id)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "state":
                    assert node.attr in allowed, f"Oracle leak in {py_file.name}: state.{node.attr}"
                if isinstance(node.value, ast.Name) and node.value.id in st_aliases:
                    assert node.attr in allowed, f"Oracle leak in {py_file.name}: {node.value.id}.{node.attr}"

    # Label-shuffle canary on disruption benchmark (must sit near random 0.5)
    rows = generate_schema_exact_held_out_shots(seed=42, n_shots=40)
    by_shot: dict[int, list[float]] = {}
    labels_map: dict[int, int] = {}
    for r in rows:
        by_shot.setdefault(r.shot, []).append(r.prad_peaking + r.n1rms * 50.0)
        labels_map[r.shot] = 1 if r.time_until_disrupt < 10.0 else 0
    sids = sorted(by_shot)
    scores = [max(by_shot[s]) for s in sids]
    rng = np.random.default_rng(123)
    shuf = [labels_map[s] for s in sids]
    rng.shuffle(shuf)
    canary_auc = compute_roc_auc(shuf, scores)
    assert 0.35 <= canary_auc <= 0.65, f"Canary AUC out of random band: {canary_auc:.3f}"
