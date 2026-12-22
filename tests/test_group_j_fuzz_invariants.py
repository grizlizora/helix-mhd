"""Group J: 500-step adversarial fuzzing (controller + 8 Rust ABIs), E2E canary & exact invariants."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from helix_mhd.benchmarks.disruption_data import (
    DISRUPTION_PY_COLUMNS,
    generate_schema_exact_held_out_shots,
)
from helix_mhd.benchmarks.disruptionbench_adapter import run_disruptionbench
from helix_mhd.control.baselines import LinearMPCController, PIDController
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.control.layer0_workspace import Layer0Workspace
from helix_mhd.core.contracts import ActuatorLimits, DiagnosticFrame, PlasmaState
from helix_mhd.layer0.ep_invariants import ep2_trace_invariants, ep_faddeev_leverrier
from helix_mhd.layer34.rust_ffi import fast_ep2_kappa, rust_lib
from helix_mhd.layer34.ufo_shield import compute_r_total_crit_mm


def _fuzz_val(rng: np.random.Generator) -> float:
    kind = int(rng.integers(0, 7))
    if kind == 0:
        return float("nan")
    if kind == 1:
        return float("inf") if rng.random() < 0.5 else float("-inf")
    if kind == 2:
        return 1e-308 if rng.random() < 0.5 else -1e-308
    if kind == 3:
        return float(rng.choice([-1e9, 1e9]))
    return 0.0 if kind == 4 else float(rng.normal(0.0, 20.0))


def test_500_step_adversarial_fuzz_controller_and_all_8_rust_abis() -> None:
    """Fuzz HelixMHDController.step() and all 8 Rust C ABI functions for 500 adversarial steps."""
    rng = np.random.default_rng(2026)
    lim = ActuatorLimits()
    ctrl = HelixMHDController(limits=lim, deterministic_fuel=True)
    pid, mpc = PIDController(limits=lim), LinearMPCController(limits=lim)
    ws = Layer0Workspace(use_rust=True)
    lib = rust_lib()
    assert lib is not None
    dt_choices = (float("nan"), float("inf"), -0.002, 0.0, 1e-308, 0.002, 0.01)

    for k in range(500):
        obs_vec = tuple(_fuzz_val(rng) for _ in range(6))
        obs_mask = (False,) * 6 if (k % 5 == 0) else tuple(bool(rng.random() > 0.35) for _ in range(6))
        dt_s = dt_choices[int(rng.integers(0, len(dt_choices)))]
        fr = DiagnosticFrame(
            state=PlasmaState(time_s=0.002 * k), obs_mask=obs_mask, obs_vec=obs_vec,
            mirnov_br_t=tuple(_fuzz_val(rng) for _ in range(8)), inline_ece_kev=tuple(_fuzz_val(rng) for _ in range(32)),
            sheaf_w21_channels=tuple(_fuzz_val(rng) for _ in range(4)), te_window_kev=tuple(_fuzz_val(rng) for _ in range(6)),
            w_i_400nm=_fuzz_val(rng), rf_arc_burst=_fuzz_val(rng), wall_temp_k=_fuzz_val(rng), neutron_rate_1e17=_fuzz_val(rng),
            obs_p_rad_mw=_fuzz_val(rng), obs_q95=_fuzz_val(rng), obs_f_gw=_fuzz_val(rng), obs_coil_i_ka=_fuzz_val(rng),
        )
        cmd, tel = ctrl.step(fr, dt_s=dt_s)
        c_pid, c_mpc = pid.step(fr, dt_s=dt_s), mpc.step(fr, dt_s=dt_s)
        for c_obj in (cmd, c_pid, c_mpc):
            vals = (c_obj.v_vde_v, c_obj.v_rwm_v, c_obj.p_ecrh_mw, c_obj.ecrh_fadis_duty, c_obj.p_nbi_mw, c_obj.nbi_torque_frac, c_obj.delta_f_t, c_obj.pellet_rate)
            assert all(math.isfinite(v) for v in vals)
            assert -lim.v_vde_max_v <= c_obj.v_vde_v <= lim.v_vde_max_v and -lim.v_rwm_max_v <= c_obj.v_rwm_v <= lim.v_rwm_max_v
            assert 0.0 <= c_obj.p_ecrh_mw <= lim.p_ecrh_max_mw and 0.0 <= c_obj.p_nbi_mw <= lim.p_nbi_max_mw
            assert 0.0 <= c_obj.ecrh_fadis_duty <= 1.0 and 0.0 <= c_obj.nbi_torque_frac <= 1.0
            assert -lim.delta_f_t_max <= c_obj.delta_f_t <= lim.delta_f_t_max and 0.0 <= c_obj.pellet_rate <= lim.pellet_max_rate
        assert math.isfinite(tel.verdict.hj_value)

        # Fuzz all 8 Rust C ABI entrypoints directly (0 panics, strict -1 or finite safe outputs)
        a, b, c = _fuzz_val(rng), _fuzz_val(rng), _fuzz_val(rng)
        assert math.isfinite(float(lib.helix_ep2_kappa(a, b, c, a, b, c, a, b, _fuzz_val(rng))))
        assert math.isfinite(float(lib.helix_cbf_project_1d(a, b, c, _fuzz_val(rng), _fuzz_val(rng))))
        assert int(lib.helix_cow_step_ok(a, b, c)) in (-1, 0, 1)
        rc_u = lib.helix_ukf6_vde_step(ws._p_x, ws._p_p, ws._p_q, ws._p_r, ws._p_obs, ws._p_msk, dt_s, a, 256.0, -0.5 if k % 3 == 0 else 0.12)
        assert rc_u in (-1, 0)
        ws._sheaf_in[0], ws._sheaf_in[1], ws._sheaf_in[2], ws._sheaf_in[3] = a, b, c, _fuzz_val(rng)
        assert lib.helix_sheaf_fuse4(ws._p_sh, abs(a) if math.isfinite(a) else -1.0, ws._p_f1, ws._p_f2, ws._p_i1) in (-1, 0)
        sig_bad = np.full(3 * 6, a, dtype=np.float64)
        out_b = np.zeros(9, dtype=np.float64)
        assert lib.helix_ssi_dmd_3x3(sig_bad.ctypes.data, 6, dt_s, -1.0 if k % 4 == 0 else 1e-4, out_b.ctypes.data) in (-1, 0)
        ws._ssi_cnt.value = -1 if k % 7 == 0 else min(max(ws._ssi_cnt.value, 0), 12)
        assert lib.helix_ssi_ring_ep3(ws._p_ssi, ws._p_sc, ws._p_shd, 12, a, b, c, dt_s, 1e-4, 1e-4, ws._p_f1, ws._p_f2, ws._p_f3) in (-1, 0)
        ws._conf_cnt.value = -1 if k % 7 == 0 else min(max(ws._conf_cnt.value, 0), 16)
        assert lib.helix_confounder_push_update(ws._p_cnf, ws._p_cc, ws._p_ci, 16, a, b, c, _fuzz_val(rng), ws._p_i1, ws._p_f1, ws._p_f2, ws._p_f3) in (-1, 0, 1)


def test_true_e2e_disruptionbench_label_shuffle_canary(tmp_path: Path) -> None:
    """Run actual run_disruptionbench() scoring pipeline on 24 shots with shuffled labels across 5 seeds."""
    rows = generate_schema_exact_held_out_shots(seed=42, n_shots=24)
    by_shot: dict[int, list] = {}
    for r in rows:
        by_shot.setdefault(r.shot, []).append(r)
    sids = sorted(by_shot)
    orig_dis = [by_shot[s][-1].time_until_disrupt < 10.0 for s in sids]

    aucs: list[float] = []
    for k in range(5):
        rng = np.random.default_rng(700 + k)
        shuf_dis = list(orig_dis)
        rng.shuffle(shuf_dis)
        csv_p = tmp_path / f"shuf_{k}.csv"
        lines = [",".join(DISRUPTION_PY_COLUMNS)]
        for sid, is_d in zip(sids, shuf_dis, strict=True):
            t_end = by_shot[sid][-1].time
            for r in by_shot[sid]:
                ttd = max(0.0, t_end - r.time) if is_d else 999.0
                vals = [str(ttd if c == "time_until_disrupt" else getattr(r, c)) for c in DISRUPTION_PY_COLUMNS]
                lines.append(",".join(vals))
        csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = run_disruptionbench(seed=42, data_path=csv_p)
        assert res["roc_auc"] is not None
        aucs.append(float(res["roc_auc"]))
    mean_auc = float(np.mean(aucs))
    assert 0.35 <= mean_auc <= 0.65, f"E2E label-shuffle canary AUC leaked: {mean_auc:.4f} ({aucs})"


def test_exact_analytical_ep_and_ufo_dimensional_invariants() -> None:
    """Prove Jordan-2 trace identity, Jordan-3 Rust/NumPy <1e-12 & EP3 > 0.90, and r_total_crit scaling."""
    # Exact Jordan-2 trace identity & Jordan-3 EP3 + Rust/NumPy <1e-12 parity
    j2 = np.array([[2.0 + 1.0j, 1.5], [0.0, 2.0 + 1.0j]], dtype=np.complex128)
    assert abs(np.trace(j2) ** 2 - 4.0 * np.linalg.det(j2)) < 1e-12
    assert ep2_trace_invariants(j2, sigma_delta=0.0).kappa_ep == 0.0 and fast_ep2_kappa(j2, sigma_delta=0.0) == 0.0
    m3 = ep_faddeev_leverrier(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.complex128))
    assert m3.discriminant < 1e-12 and m3.nilpotency_ratio < 1e-12 and m3.ep_proximity > 0.90
    # Well-conditioned near-Jordan-3 discrete trajectory parity (< 1e-12) through Rust helix_ssi_ring_ep3
    dt_s = 0.002
    ws_r, ws_p = Layer0Workspace(use_rust=True), Layer0Workspace(use_rust=False)
    y = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    a_j3 = np.array([[0.99, 0.35, 0.0], [0.0, 0.99, 0.35], [0.0, 0.0, 0.99]], dtype=np.float64)
    er = ep = (1.0, 1.0, 0.0)
    for k in range(12):
        er = ws_r.ssi_ep3_step(float(y[0]), float(y[1]), float(y[2]), dt_s, True)
        ep = ws_p.ssi_ep3_step(float(y[0]), float(y[1]), float(y[2]), dt_s, True)
        assert np.allclose(er, ep, atol=1e-12, rtol=1e-12)
        y = a_j3 @ y + np.array([0.0, 0.0, 0.02 * ((-1) ** k)])
    assert er[2] > 0.90

    # Exact dimensional cube-root scaling of compute_r_total_crit_mm
    r0 = compute_r_total_crit_mm(10.0, 0.0, 0.85, 10.0, r_sol_burn_mm=0.12) - 0.12
    r_2p = compute_r_total_crit_mm(20.0, 0.0, 0.85, 10.0, r_sol_burn_mm=0.12) - 0.12
    r_2n = compute_r_total_crit_mm(10.0, 0.0, 1.70, 10.0, r_sol_burn_mm=0.12) - 0.12
    assert abs(r_2p / r0 - (2.0 ** (1.0 / 3.0))) < 1e-12
    assert abs(r_2n / r0 - (0.5 ** (1.0 / 3.0))) < 1e-12
