"""Group I: External validation replay, no-silent-ramp C-Mod guard, and MCP external parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.benchmarks.disruption_data import (
    DISRUPTION_PY_COLUMNS,
    generate_schema_exact_held_out_shots,
)
from helix_mhd.benchmarks.external_replay import discover_cmod_data_dir, run_external_validation
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.control.layer0_workspace import Layer0Workspace
from helix_mhd.core.contracts import PlasmaState
from helix_mhd.layer0.ep_invariants import eberlein_non_normality, nilpotency_ratio
from helix_mhd.layer0.local_helicity import VcpBoozerTransfer
from helix_mhd.layer1.burning_plasma import BurningPlasmaObserver
from helix_mhd.layer34.rust_ffi import rust_lib
from helix_mhd.layer34.safety_shield import ConformalCBFShield, hj_viability_value
from helix_mhd.protocols import udp_marte2 as _udp
from helix_mhd.protocols.mcp_server import MCP_TOOLS, handle_mcp_request
from helix_mhd.protocols.rpc_parse import parse_diagnostic_frame
from helix_mhd.protocols.servers import dispatch_jsonrpc_step
from helix_mhd.protocols.tabular_io import read_states_csv


def test_external_validation_shot_replay_and_no_synthetic_ramps(tmp_path: Path) -> None:
    """Verify run_external_validation on CSV shot export + direct event-catalog routing (no ramps)."""
    rows = generate_schema_exact_held_out_shots(seed=42, n_shots=8)
    csv_p = tmp_path / "shots.csv"
    lines = [",".join(DISRUPTION_PY_COLUMNS)]
    for r in rows:
        lines.append(",".join(str(getattr(r, col)) for col in DISRUPTION_PY_COLUMNS))
    csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rep = run_external_validation(seed=42, data_path=csv_p)
    replay = rep["external_shot_replay"]
    assert replay["shots"] == 8 and replay["data_mode"] == "disruption_py_table"
    for key in ("HELIX-MHD", "PID", "LinearMPC", "label_shuffle_canary_auc"):
        assert key in replay

    # Event catalog passed via --data-path MUST NOT synthesize 36-step ramps
    ufo_p = tmp_path / "cmod_ufo.csv"
    ufo_p.write_text(
        "shot,injection_time,duration,thermal_quench_time,vetted,notes\n"
        "1160001,1.100,0.001,1.105,1,ok\n"
        "1160002,1.200,0.002,1.207,0,ok\n",
        encoding="utf-8",
    )
    ev_rep = run_external_validation(seed=42, data_path=ufo_p)
    assert "external_shot_replay" not in ev_rep
    cat = ev_rep["external_event_catalog"]
    assert cat["synthetic_trajectories"] is False and cat["total_shots"] == 2 and cat["vetted_shots"] == 1


def test_external_cmod_real_catalog_and_mcp_external_parity() -> None:
    """Verify MCP mhd_bench enum/dispatch parity for 'external' and real C-Mod catalogs when present."""
    bench_tool = next(t for t in MCP_TOOLS if t["name"] == "mhd_bench")
    assert "external" in bench_tool["inputSchema"]["properties"]["suite"]["enum"]

    ctrl = HelixMHDController(deterministic_fuel=True)
    resp = handle_mcp_request(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "mhd_bench", "arguments": {"suite": "external", "seed": 42}}},
        ctrl,
    )
    assert resp is not None and "result" in resp
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["benchmark"] == "external_validation"

    if discover_cmod_data_dir() is not None:
        cmod = payload["real_cmod_catalogs"]
        assert cmod["available"] is True and cmod["synthetic_trajectories"] is False
        assert cmod["cmod_ufo"]["total_shots"] == 122 and cmod["cmod_ufo"]["vetted_shots"] == 20
        assert cmod["cmod_vde"]["total_shots"] == 99


def test_udp_mcp_wire_telemetry_and_strict_parsing(tmp_path: Path) -> None:
    """Prove UDP/MCP consume live wire telemetry and reject malformed/non-finite inputs."""
    p_nom = _udp.Marte2StatePacket(1_000_000, 0.0, 0.0, 0.015, 0.0, 2.2, 3.4, 12.0, 1e-5, 0.0, 18.0, 12.0, 10.0, 5.3, 0.85, 0.72, 2)
    p_dis = _udp.Marte2StatePacket(3_000_000, 0.18, 2.0, 0.11, 0.0, 3.8, 1.8, 1.5, 1e-4, 1.0, 2.0, 95.0, 10.0, 5.3, 0.85, 1.15, 2)
    _, cmd_n = _udp.unpack_command_packet(_udp.Marte2UdpSession(HelixMHDController()).process(_udp.pack_state_packet_v2(p_nom)))
    _, cmd_d = _udp.unpack_command_packet(_udp.Marte2UdpSession(HelixMHDController()).process(_udp.pack_state_packet_v2(p_dis)))
    assert not cmd_n.kill_switch_spi and cmd_d.kill_switch_spi and abs(cmd_d.v_vde_v - cmd_n.v_vde_v) > 500.0

    r_nom = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mhd_step", "arguments": {"state": {"z_vde_m": 0.0, "w_21_m": 0.015, "p_rad_mw": 12.0}}}}, HelixMHDController())
    r_dis = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mhd_step", "arguments": {"state": {"z_vde_m": 0.18, "w_21_m": 0.11, "p_rad_mw": 95.0}}}}, HelixMHDController())
    assert r_nom is not None and r_dis is not None
    cn, cd = json.loads(r_nom["result"]["content"][0]["text"])["command"], json.loads(r_dis["result"]["content"][0]["text"])["command"]
    assert not cn["kill_switch_spi"] and cd["kill_switch_spi"] and abs(cd["v_vde_v"] - cn["v_vde_v"]) > 500.0
    d_dis = handle_mcp_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mhd_diagnose", "arguments": {"state": {"z_vde_m": 0.18, "w_21_m": 0.11, "p_rad_mw": 95.0}}}}, HelixMHDController())
    assert d_dis is not None and not json.loads(d_dis["result"]["content"][0]["text"])["telemetry"]["verdict"]["viable"]

    # Strict CSV non-finite rejection + partial IMAS + tuple string rejection + bad params/dt_s
    for bad_tok in ("nan", "inf", "-inf", "1e999"):
        bad_csv = tmp_path / f"bad_{bad_tok}.csv"
        bad_csv.write_text(f"time_s,beta_n\n0.1,{bad_tok}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            read_states_csv(bad_csv)
    assert parse_diagnostic_frame({"core_profiles": {"te_core_ev": 15000.0}}).state.te_kev == pytest.approx(15.0)
    for args in (([1, 2], None), ({}, {"obs_mask": "000000"}), ({}, {"obs_vec": "123456"})):
        with pytest.raises(ValueError):
            parse_diagnostic_frame(*args)  # type: ignore[arg-type]
    for bad_req in (
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": [1, 2]},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "mhd_step", "arguments": "bad"}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "mhd_step", "arguments": {"dt_s": 0.0}}},
    ):
        err = handle_mcp_request(bad_req, HelixMHDController())
        assert err is not None and err["error"]["code"] == -32602
    with pytest.raises(ValueError):
        dispatch_jsonrpc_step({"id": 7, "dt_s": -0.002, "state": {}}, HelixMHDController())


def test_nan_and_overflow_safety_sweep() -> None:
    """Verify NaN/Inf/overflow guards in HJ viability, ACI, burning plasma, EP invariants, VCP & Rust."""
    nan = float("nan")
    assert hj_viability_value(PlasmaState(), nan, 1.0) == -1.0
    for kw in ({"q95": nan}, {"f_gw": nan}, {"beta_n": nan}, {"te_kev": nan}):
        assert hj_viability_value(PlasmaState(**kw), 0.1, 1.0) == -1.0
    sh = ConformalCBFShield()
    q0 = sh.update_aci(nan)
    assert math.isfinite(q0) and math.isfinite(sh.quantile())
    bd = BurningPlasmaObserver().step(0.002, 12.0, 12.0, 0.85, 2.2, 3.4, 50.0, 20.0, 0.0, nan, 0.1)
    assert math.isfinite(bd.he_ash_frac) and math.isfinite(bd.he_ash_clearance_rate)
    huge = np.array([[1e200, 1e200], [0.0, 1e200]], dtype=np.complex128)
    assert math.isfinite(nilpotency_ratio(huge)) and math.isfinite(eberlein_non_normality(huge))
    assert math.isfinite(VcpBoozerTransfer().invert_mode0([0.01] * 8, nan, float("inf")))
    lib = rust_lib()
    if lib is not None:
        ws = Layer0Workspace(use_rust=True)
        assert lib.helix_sheaf_fuse4(ws._p_sh, 0.0, ws._p_f1, ws._p_f2, ws._p_i1) == -1
        assert math.isfinite(float(lib.helix_ep2_kappa(1e200, 0.0, 1e200, 0.0, 0.0, 0.0, 1e200, 0.0, 1e-4)))
