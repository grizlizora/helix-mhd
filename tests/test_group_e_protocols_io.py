"""Group E: Loopback WS/TCP/UDP-v2 servers and CSV/JSON/IMAS/MDSplus/Gym I/O."""

from __future__ import annotations

import json
import socket
import struct
import threading
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.benchmarks.disruptionbench_adapter import run_disruptionbench
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import ActuatorCommand, PlasmaState
from helix_mhd.protocols import udp_marte2 as _udp
from helix_mhd.protocols import ws_framing as _ws
from helix_mhd.protocols.mcp_server import handle_mcp_request
from helix_mhd.protocols.schemas import (
    HelixGymEnv,
    imas_ids_to_plasma_state,
    load_mdsplus_xarray_mapping,
    plasma_state_to_imas_ids,
)
from helix_mhd.protocols.servers import serve_framed_tcp
from helix_mhd.protocols.tabular_io import read_states_csv, write_states_csv


def _free_port(kind: int) -> int:
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ws_masked(fin: bool, opcode: int, data: bytes) -> bytes:
    mask = b"\x12\x34\x56\x78"
    first = (0x80 if fin else 0x00) | (opcode & 0x0F)
    n = len(data)
    hdr = struct.pack("!BB", first, 0x80 | n) if n < 126 else struct.pack("!BBH", first, 0x80 | 126, n)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return hdr + mask + masked


def test_loopback_ws_tcp_framed_and_udp_v2_servers() -> None:
    """Exercise live loopback ws (400 + FIN/CONT + PING), persistent tcp-framed, and UDP HMH2."""
    p_ws = _free_port(socket.SOCK_STREAM)
    t_ws = threading.Thread(target=serve_framed_tcp, args=("127.0.0.1", p_ws, "ws", 1), daemon=True)
    t_ws.start()
    with socket.create_connection(("127.0.0.1", p_ws), timeout=3.0) as c400:
        c400.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert b"400 Bad Request" in c400.recv(256)
    with socket.create_connection(("127.0.0.1", p_ws), timeout=3.0) as cws:
        cws.sendall(b"GET / HTTP/1.1\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
        assert b"101 Switching Protocols" in cws.recv(512)
        cws.sendall(_ws_masked(True, _ws.OP_PING, b"hi"))
        assert _ws.ws_read_frame(cws) == (_ws.OP_PONG, b"hi")
        msg = json.dumps({"id": 4, "state": {"z_vde_m": 0.01}}).encode("utf-8")
        cws.sendall(_ws_masked(False, _ws.OP_TEXT, msg[:12]) + _ws_masked(True, _ws.OP_CONT, msg[12:]))
        op, body = _ws.ws_read_frame(cws) or (0, b"")
        assert op == _ws.OP_TEXT and json.loads(body.decode("utf-8"))["id"] == 4
        cws.sendall(_ws_masked(True, _ws.OP_CLOSE, b""))
    t_ws.join(timeout=3.0)

    p_tcp = _free_port(socket.SOCK_STREAM)
    t_tcp = threading.Thread(target=serve_framed_tcp, args=("127.0.0.1", p_tcp, "tcp-framed", 3), daemon=True)
    t_tcp.start()
    with socket.create_connection(("127.0.0.1", p_tcp), timeout=3.0) as ctcp:
        payloads = (
            b"{bad",
            json.dumps({"id": 2, "state": {"bogus": 1}}).encode("utf-8"),
            json.dumps({"id": 3, "state": {"beta_n": 2.4}}).encode("utf-8"),
        )
        codes: list[int] = []
        for raw_msg in payloads:
            ctcp.sendall(struct.pack("!I", len(raw_msg)) + raw_msg)
            ln = struct.unpack("!I", ctcp.recv(4))[0]
            resp = json.loads(ctcp.recv(ln).decode("utf-8"))
            codes.append(int(resp["error"]["code"]) if "error" in resp else int(resp["id"]))
        assert codes == [-32700, -32602, 3]
    t_tcp.join(timeout=3.0)

    p_udp = _free_port(socket.SOCK_DGRAM)
    t_udp = threading.Thread(target=_udp.serve_udp_marte2, args=("127.0.0.1", p_udp, 1), daemon=True)
    t_udp.start()
    pkt = _udp.Marte2StatePacket(1_700_000_000_000_000_000, 0.01, 0.05, 0.02, 0.2, 2.3, 3.1, 12.0, 1e-5, -0.5, 14.0, 22.0, 11.5, 5.3, 0.85, 0.74, 2)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cudp:
        cudp.settimeout(0.25)
        raw_pkt = _udp.pack_state_packet_v2(pkt)
        resp_bytes = b""
        for _ in range(20):
            cudp.sendto(raw_pkt, ("127.0.0.1", p_udp))
            try:
                resp_bytes = cudp.recv(512)
                break
            except (TimeoutError, ConnectionResetError):
                continue
        _, cmd = _udp.unpack_command_packet(resp_bytes)
        assert np.isfinite(cmd.v_vde_v) and np.isfinite(cmd.pellet_rate)
    t_udp.join(timeout=3.0)
    with pytest.raises(ValueError, match="Non-finite"):
        _udp.unpack_command_packet(_udp.pack_command_packet_v2(1, ActuatorCommand(v_vde_v=float("nan"))))


def test_csv_json_disruption_data_imas_mcp_and_gym_io(tmp_path: Path) -> None:
    """Verify CSV/JSON disruption_data (empty/NaN time_until_disrupt), IMAS MCP, 0-D MDSplus, Gym."""
    csv_p = tmp_path / "shots.csv"
    csv_p.write_text(
        "shot,time,ip,z_error,n_e,greenwald_fraction,bt,beta_n,li,q95,n1rms,prad_peaking,v_0,time_until_disrupt\n"
        "101,0.0,1.1e6,0.01,0.8e20,0.65,5.3,2.0,0.95,3.5,0.003,1.1,15.0,\n"
        "101,0.02,1.1e6,0.01,0.8e20,0.65,5.3,2.0,0.95,3.5,0.003,1.1,15.0,NaN\n",
        encoding="utf-8",
    )
    res = run_disruptionbench(seed=42, data_path=csv_p)
    assert res["shots_evaluated"] == 1 and res["fpr"] == 0.0
    json_p = tmp_path / "shots.json"
    json_p.write_text(json.dumps([{"shot": 202, "time": 0.0, "ip": 1.1e6, "time_until_disrupt": None}]), encoding="utf-8")
    assert run_disruptionbench(seed=42, data_path=json_p)["shots_evaluated"] == 1

    st_csv = tmp_path / "states.csv"
    write_states_csv(st_csv, [PlasmaState(time_s=0.1, beta_n=2.6)])
    assert abs(read_states_csv(st_csv)[0].beta_n - 2.6) < 1e-9
    null_csv = tmp_path / "null_state.csv"
    null_csv.write_text("time_s,beta_n\n0.2,null\n", encoding="utf-8")
    assert abs(read_states_csv(null_csv)[0].beta_n - PlasmaState().beta_n) < 1e-9
    assert abs(imas_ids_to_plasma_state({"time": np.array([0.05, 0.1])}).time_s - 0.05) < 1e-9

    ctrl = HelixMHDController()
    imas = plasma_state_to_imas_ids(PlasmaState(beta_n=2.7, w_21_m=0.03))
    r_ok = handle_mcp_request({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "mhd_step", "arguments": {"state": imas, "frame": {"obs_q95": 3.1}}}}, ctrl)
    assert r_ok is not None and "result" in r_ok
    r_bad = handle_mcp_request({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "mhd_step", "arguments": {"state": {"unknown_x": 1.0}}}}, ctrl)
    assert r_bad is not None and r_bad["error"]["code"] == -32602

    st0 = load_mdsplus_xarray_mapping({"beta_n": np.asarray(2.9), "time": np.asarray(0.5)})
    assert abs(st0.beta_n - 2.9) < 1e-9 and abs(st0.time_s - 0.5) < 1e-9
    env = HelixGymEnv()
    obs, _ = env.reset(seed=7, options={"scenario": "ntm_mode_lock"})
    assert set(obs.keys()) == set(env.observation_space.keys())
    obs2, _, _, _, _ = env.step(np.array([100.0, -50.0, 6.0, 12.0]))
    assert np.isfinite(obs2["z_vde_m"])
