"""Group G: Rust/NumPy <1e-12 parity, FFI guards, MMAE zero-leakage, AGM elliptics, C-Mod/JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.benchmarks.disruption_loaders import parse_cmod_event_records
from helix_mhd.benchmarks.disruptionbench_adapter import compute_roc_auc, run_disruptionbench
from helix_mhd.benchmarks.freegsnke_circuits import (
    build_mastu_circuit_config,
    build_sparc_circuit_config,
    complete_elliptic_ke,
)
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.control.layer0_workspace import Layer0Workspace
from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, DiagnosticFrame, PlasmaState
from helix_mhd.layer2.delay_estimator import CoilDelayMMAE
from helix_mhd.layer34.rust_ffi import rust_lib
from helix_mhd.layer34.ufo_shield import evaluate_ufo_reflex
from helix_mhd.protocols.rpc_parse import parse_diagnostic_frame
from helix_mhd.protocols.tabular_io import read_tabular_records


def test_rust_numpy_fp64_parity_and_ffi_guards() -> None:
    """Verify <1e-12 FP64 parity between Rust C ABI and NumPy, plus complete NaN/range FFI guards."""
    ws_r, ws_p = Layer0Workspace(use_rust=True), Layer0Workspace(use_rust=False)
    rng = np.random.default_rng(7)
    for k in range(18):
        obs = tuple(float(v) for v in (0.01 * np.sin(0.3 * k), 0.1 * np.cos(0.3 * k), 0.02 + 0.002 * k, 18.0, 12.0, 2.2) + rng.normal(0.0, 0.002, 6))
        mask = (k % 4 != 1, True, k % 5 != 2, True, True, True)
        if k == 7:
            obs = (float("nan"), obs[1], obs[2], obs[3], obs[4], obs[5])
        assert np.allclose(ws_r.ukf_step(obs, mask, 0.002, 0.4 * np.sin(0.2 * k), True), ws_p.ukf_step(obs, mask, 0.002, 0.4 * np.sin(0.2 * k), True), atol=1e-12, rtol=1e-12)

        ch = (0.04, 0.04, 0.95, 0.95) if k == 5 else (0.02, 0.021, float("nan") if k == 9 else 0.019, 0.14 if k == 11 else 0.022)
        sr, sp = ws_r.sheaf_fuse4(ch, 0.02, 0.008), ws_p.sheaf_fuse4(ch, 0.02, 0.008)
        assert np.isclose(sr[0], sp[0], atol=1e-12) and np.isclose(sr[1], sp[1], atol=1e-12) and sr[2] == sp[2]

        s0, s1, s2 = float(np.cos(0.4 * k)), float(np.sin(0.4 * k)), float(0.01 * np.sin(0.2 * k + 0.3))
        assert np.allclose(ws_r.ssi_ep3_step(s0, s1, s2, 0.002, True), ws_p.ssi_ep3_step(s0, s1, s2, 0.002, True), atol=1e-12, rtol=1e-12)

        rvec = (4.0, 3.8, 3.9, 4.1) if k == 14 else (0.01 * k, -0.02 * k, 0.015 * k, 0.005 * k)
        assert ws_r.confounder_step(*rvec) == ws_p.confounder_step(*rvec)

    lib = rust_lib()
    if lib is not None:
        ws_b = Layer0Workspace(use_rust=True)
        ws_b._p[0] = -1.0  # Non-SPD covariance -> Jacobi eigenvalue floor fallback
        assert all(np.isfinite(ws_b.ukf_step((0.01, 0.0, 0.02, 18.0, 12.0, 2.2), (True,) * 6, 0.002, 0.0, True)))
        # Negative adapt_rate, negative q_diag, NaN r_diag, NaN dt -> all return -1 without corrupting state
        p_snap = ws_b._p[0]
        assert lib.helix_ukf6_vde_step(ws_b._p_x, ws_b._p_p, ws_b._p_q, ws_b._p_r, ws_b._p_obs, ws_b._p_msk, 0.002, 0.0, 256.0, -0.1) == -1
        ws_b._q_diag[0] = -1.0
        assert lib.helix_ukf6_vde_step(ws_b._p_x, ws_b._p_p, ws_b._p_q, ws_b._p_r, ws_b._p_obs, ws_b._p_msk, 0.002, 0.0, 256.0, 0.12) == -1
        ws_b._q_diag[0], ws_b._r_diag[0] = 1e-4, float("nan")
        assert lib.helix_ukf6_vde_step(ws_b._p_x, ws_b._p_p, ws_b._p_q, ws_b._p_r, ws_b._p_obs, ws_b._p_msk, 0.002, 0.0, 256.0, 0.12) == -1
        assert ws_b._p[0] == p_snap
        # SSI ring & confounder negative count / NaN / negative reg guards -> -1
        ws_b._ssi_cnt.value = -1
        assert lib.helix_ssi_ring_ep3(ws_b._p_ssi, ws_b._p_sc, ws_b._p_shd, 12, 0.0, 0.0, 0.0, 0.002, 1e-4, 1e-4, ws_b._p_f1, ws_b._p_f2, ws_b._p_f3) == -1
        ws_b._ssi_cnt.value = 0
        assert lib.helix_ssi_ring_ep3(ws_b._p_ssi, ws_b._p_sc, ws_b._p_shd, 12, float("nan"), 0.0, 0.0, 0.002, 1e-4, 1e-4, ws_b._p_f1, ws_b._p_f2, ws_b._p_f3) == -1
        assert lib.helix_ssi_ring_ep3(ws_b._p_ssi, ws_b._p_sc, ws_b._p_shd, 12, 0.0, 0.0, 0.0, 0.002, -1.0, 1e-4, ws_b._p_f1, ws_b._p_f2, ws_b._p_f3) == -1
        ws_b._conf_cnt.value = -2
        assert lib.helix_confounder_push_update(ws_b._p_cnf, ws_b._p_cc, ws_b._p_ci, 16, 0.0, 0.0, 0.0, 0.0, ws_b._p_i1, ws_b._p_f1, ws_b._p_f2, ws_b._p_f3) == -1


def test_mmae_delay_zero_state_leakage_and_ufo_quorum() -> None:
    """Verify MMAE identifies unknown delay, controller ignores decoy frame.state, UFO rejects single spikes."""
    mmae = CoilDelayMMAE(nominal_delay=3)
    true_d, ci = 4, 0.0
    q_cmd = [0.0] * true_d
    for k in range(40):
        v_cmd = 900.0 * np.sin(0.35 * k)
        mmae.update(ci, 0.002)
        mmae.push_command(v_cmd)
        v_eff = q_cmd.pop(0)
        q_cmd.append(v_cmd)
        ci = float(np.clip(ci + ((v_eff - 12.0 * ci) / 28.0) * 0.002, -45.0, 45.0))
    assert abs(mmae.d_est - 4.0) < 0.35

    ctrl = HelixMHDController(deterministic_fuel=True)
    decoy_st = PlasmaState(time_s=0.002, z_vde_m=0.13, q95=1.1, f_gw=1.3, p_rad_mw=500.0, coil_i_ka=40.0)
    clean_fr = DiagnosticFrame(
        state=decoy_st, obs_mask=(True,) * 6, obs_vec=(0.0, 0.0, 0.015, 18.0, 12.0, 2.2),
        obs_coil_i_ka=0.0, obs_q95=3.4, obs_f_gw=0.72, obs_p_rad_mw=12.0,
    )
    cmd, _ = ctrl.step(clean_fr, dt_s=0.002)
    assert not cmd.kill_switch_spi and abs(cmd.v_vde_v) < 200.0

    lim = ActuatorLimits()
    elm = evaluate_ufo_reflex(ActuatorCommand(), PlasmaState(), lim, True, 0.72, 0.02, 5.0, 1700.0)
    rf = evaluate_ufo_reflex(ActuatorCommand(), PlasmaState(), lim, True, 0.06, 1.40, 5.0, 1250.0)
    assert elm.stage == "nominal" and rf.stage == "nominal"


def test_agm_elliptics_sparc_cmod_real_schemas_auc_guard_and_json_tabular(tmp_path: Path) -> None:
    """Verify AGM K/E <1e-14, SPARC/MAST-U SPD circuits, real C-Mod schemas, single-class NaN AUC, JSON I/O."""
    k_val, e_val = complete_elliptic_ke(0.5)
    assert abs(k_val - 1.8540746773013719) < 1e-14 and abs(e_val - 1.3506438810476755) < 1e-14
    sparc, mastu = build_sparc_circuit_config(), build_mastu_circuit_config()
    assert sparc.n_active == 2 and sparc.n_passive == 18 and float(np.linalg.eigvalsh(sparc.l_mat).min()) > 0.0
    assert mastu.n_active == 2 and mastu.n_passive == 12 and float(np.linalg.eigvalsh(mastu.l_mat).min()) > 0.0
    # Single-class ROC-AUC MUST be NaN (never masked as 1.0)
    assert math.isnan(compute_roc_auc([0, 0, 0], [0.1, 0.2, 0.3]))
    assert math.isnan(compute_roc_auc([1, 1], [0.9, 0.8]))

    alias_csv = tmp_path / "diiid_alias.csv"
    alias_csv.write_text(
        "shot,time,ip,zcur,n_e,greenwald_fraction_rt,bt,beta_n,li,q95_rt,n_equal_1_normalized,prad_peaking_cva_rt,v_0,kappa,time_until_disrupt\n"
        "501,0.0,1.1e6,0.005,0.8e20,0.65,5.3,2.0,0.95,3.5,0.003,1.1,15.0,1.7,\n",
        encoding="utf-8",
    )
    alias_res = run_disruptionbench(data_path=alias_csv)
    assert alias_res["shots_evaluated"] == 1 and alias_res["roc_auc"] is None

    # Real MIT PSFC cmod_ufo.csv & cmod_vde.csv schemas
    ufo_csv = tmp_path / "cmod_ufo.csv"
    ufo_csv.write_text("shot,injection_time,duration,thermal_quench_time,vetted,notes\n1160001,1.100,0.001,1.105,1,ok\n", encoding="utf-8")
    ev_u, mode_u = parse_cmod_event_records(ufo_csv)
    assert mode_u == "cmod_event_catalog_replay" and ev_u[0]["vetted"] is True and abs(ev_u[0]["time_to_tq_ms"] - 5.0) < 1e-6
    vde_csv = tmp_path / "cmod_vde.csv"
    vde_csv.write_text("shot,onset_time,notes\n1160002,1.250,vde\n", encoding="utf-8")
    ev_v, _ = parse_cmod_event_records(vde_csv)
    assert ev_v[0]["kind"] == "vde" and abs(ev_v[0]["onset_time"] - 1.25) < 1e-9

    # JSON dict, top-level list, and invalid JSON ValueError + rpc_parse te_window_kev
    assert len(parse_diagnostic_frame({}, {"te_window_kev": [12.0, 11.5, 11.0, 10.9, 10.8]}).te_window_kev) == 5
    for name, payload in (("dict.json", {"records": [{"a": 1}]}), ("list.json", [{"a": 2}, {"a": 3}])):
        jp = tmp_path / name
        jp.write_text(json.dumps(payload), encoding="utf-8")
        assert len(read_tabular_records(jp)) >= 1
    bad_jp = tmp_path / "bad.json"
    bad_jp.write_text('{"invalid": 123}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_tabular_records(bad_jp)
