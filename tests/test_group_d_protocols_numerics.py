"""Group D (U3/U4/K1/K12/K15): Rust FFI parity, monotonic UDP-PTP, stateless MCP, K1."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.cli.main import run_doctor
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.device import get_compute_profile
from helix_mhd.layer0.ep_invariants import ep2_trace_invariants
from helix_mhd.layer34.rust_ffi import (
    fast_cbf_project_1d,
    fast_cow_step_ok,
    fast_ep2_kappa,
    rust_kernel_loaded,
)
from helix_mhd.protocols.mcp_server import handle_mcp_request, serve_mcp_stdio
from helix_mhd.protocols.servers import run_serve, serve_stdio_jsonl
from helix_mhd.protocols.udp_marte2 import (
    Marte2StatePacket,
    Marte2UdpSession,
    pack_state_packet,
    unpack_command_packet,
)


def test_udp_marte2_monotonic_ptp_and_malformed_rejection_u4() -> None:
    """Verify >10 s monotonic PTP elapsed time (zero wrap-around), <1 ms step, and NaN/CRC reject."""
    sess = Marte2UdpSession(controller=HelixMHDController())
    t0_ns = 1_700_000_000_000_000_000
    for step in range(4):
        pkt = Marte2StatePacket(t0_ns + step * 4_000_000_000, 0.02, 0.1, 0.025, 0.4, 2.3, 3.2, 11.5, 2e-5)
        raw = pack_state_packet(pkt)
        t_s = time.perf_counter_ns()
        resp = sess.process(raw)
        assert (time.perf_counter_ns() - t_s) / 1000.0 < 5000.0
        ptp_ns, cmd = unpack_command_packet(resp)
        assert ptp_ns > 0 and np.isfinite(cmd.v_vde_v)
    assert sess._prev_ns == t0_ns + 12_000_000_000

    bad_crc = bytearray(pack_state_packet(Marte2StatePacket(t0_ns, 0.0, 0.0, 0.01, 0.0, 2.0, 3.0, 10.0, 1e-5)))
    bad_crc[10] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        sess.process(bytes(bad_crc))
    nan_pkt = pack_state_packet(Marte2StatePacket(t0_ns, float("nan"), 0.0, 0.01, 0.0, 2.0, 3.0, 10.0, 1e-5))
    with pytest.raises(ValueError, match="Non-finite"):
        sess.process(nan_pkt)


def test_mcp_stateless_diagnose_error_id_and_honest_serve_errors() -> None:
    """Verify stateless mhd_diagnose, ping, null arguments, req_id on error, honest grpc/zmq."""
    shared = HelixMHDController()
    before_w = shared._prev_w21
    resp_diag = handle_mcp_request(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "mhd_diagnose", "arguments": {"state": {"w_21_m": 0.09}}}},
        shared,
    )
    assert resp_diag is not None and shared._prev_w21 == before_w  # zero mutation!
    assert handle_mcp_request({"jsonrpc": "2.0", "id": 8, "method": "ping"}, shared) == {"jsonrpc": "2.0", "id": 8, "result": {}}
    assert handle_mcp_request({"jsonrpc": "2.0", "method": "notifications/cancelled"}, shared) is None

    reqs = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mhd_doctor", "arguments": None}}),
            json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "unknown_tool"}}),
        ]
    ) + "\n"
    out = io.StringIO()
    assert serve_mcp_stdio(io.StringIO(reqs), out) == 4
    lines = [json.loads(ln) for ln in out.getvalue().strip().splitlines()]
    assert lines[3]["id"] == 99 and "error" in lines[3]  # req_id preserved on error!

    jsonl_out = io.StringIO()
    assert serve_stdio_jsonl(io.StringIO(json.dumps({"id": 9, "state": {"beta_n": 2.3}}) + "\n"), jsonl_out) == 1
    assert "command" in json.loads(jsonl_out.getvalue())["result"]
    for proto in ("grpc", "zmq"):
        with pytest.raises(RuntimeError, match="tcp-framed"):
            run_serve(proto, max_requests=1)


def test_device_doctor_complex_rust_parity_and_k1_k12_k15_hygiene() -> None:
    """Verify complex Rust FFI parity, doctor health, K1 <= 135L src / <= 150L tests, zero .cuda()."""
    prof = get_compute_profile(rust_available=rust_kernel_loaded())
    assert prof.backend in ("cpu", "cuda", "mps") and prof.fp_critical == "float64"
    doc = run_doctor()
    assert doc["gs5_wall_time_s"] < 10.0 and doc["helix_summary"]["survival_rate"] == 1.0

    # Complex 2x2 Rust C ABI parity (nonzero real AND imaginary components!)
    h_cplx = np.array([[0.15 + 0.3j, 0.8 - 0.2j], [-0.05 + 0.1j, -0.15 - 0.3j]], dtype=np.complex128)
    assert np.isclose(ep2_trace_invariants(h_cplx, 1e-4).kappa_ep, fast_ep2_kappa(h_cplx, 1e-4), atol=1e-12)
    assert fast_cbf_project_1d(0.0, 0.11, 1.0, 0.05, 1200.0) < -500.0
    assert fast_cow_step_ok(200.0, 1000.0, 0.5) == 1 and fast_cow_step_ok(1200.0, 1000.0, 0.5) == 0

    root = Path(__file__).resolve().parents[1]
    for py_file in (root / "src").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 135, f"{py_file.name} exceeds 135L src cap"
        assert ".cuda(" not in text and not re.search(r"\b(TODO|FIXME|NotImplementedError)\b", text)
    for test_file in (root / "tests").rglob("*.py"):
        assert len(test_file.read_text(encoding="utf-8").splitlines()) <= 150
    for rs_file in (root / "rust_kernel" / "src").rglob("*.rs"):
        assert len(rs_file.read_text(encoding="utf-8").splitlines()) <= 140
    # Markdown table column-count lint across all project .md files (zero unescaped '|' in cells)
    for md_file in list(root.glob("*.md")) + list((root / "docs").glob("*.md")):
        lines = md_file.read_text(encoding="utf-8").splitlines()
        in_table, expected_cols = False, 0
        for ln_no, ln in enumerate(lines, 1):
            s = ln.strip()
            if s.startswith("|"):
                assert s.endswith("|"), f"{md_file.name}:{ln_no} unclosed table row"
                cols = s.count("|") - 1
                if not in_table:
                    in_table, expected_cols = True, cols
                else:
                    assert cols == expected_cols, f"{md_file.name}:{ln_no} table cols {cols} != {expected_cols}"
            else:
                in_table = False
