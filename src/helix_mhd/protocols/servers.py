"""Headless serve adapters: stdio JSONL, multi-frame WebSocket, UDP, persistent tcp-framed."""

from __future__ import annotations

import json
import math
import socket
import struct
import sys
from dataclasses import asdict
from typing import Any, TextIO

from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.protocols.rpc_parse import parse_diagnostic_frame
from helix_mhd.protocols.udp_marte2 import serve_udp_marte2
from helix_mhd.protocols.ws_framing import MAX_FRAME_BYTES, handle_ws_connection, recv_exact


def _rpc_err(req_id: Any, code: int, msg: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": msg}}


def dispatch_jsonrpc_step(payload: dict[str, Any], ctrl: HelixMHDController) -> dict[str, Any]:
    """Process one JSON-RPC / digital-twin control step over any transport."""
    if not isinstance(payload, dict):
        raise TypeError("JSON-RPC payload must be an object")
    req_id = payload.get("id", 1)
    raw_params = payload.get("params")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else payload
    raw_state = params.get("state")
    if raw_state is None:
        raw_state = {k: v for k, v in params.items() if k not in ("jsonrpc", "id", "method", "dt_s", "frame")}
    frame = parse_diagnostic_frame(raw_state, params.get("frame"))
    dt_s = float(params.get("dt_s", 0.002))
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and strictly positive")
    cmd, tel = ctrl.step(frame, dt_s=dt_s)
    return {"jsonrpc": "2.0", "id": req_id, "result": {"command": asdict(cmd), "telemetry": asdict(tel)}}


def _safe_dispatch_bytes(raw: bytes, ctrl: HelixMHDController) -> dict[str, Any]:
    req_id: Any = None
    try:
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            return _rpc_err(None, -32600, "Invalid Request: expected JSON object")
        req_id = parsed.get("id")
        return dispatch_jsonrpc_step(parsed, ctrl)
    except json.JSONDecodeError as exc:
        return _rpc_err(None, -32700, f"Parse error: {exc}")
    except (ValueError, KeyError, TypeError) as exc:
        return _rpc_err(req_id, -32602, str(exc))
    except Exception as exc:
        return _rpc_err(req_id, -32603, str(exc))


def serve_stdio_jsonl(
    inp: TextIO | None = None, out: TextIO | None = None, max_requests: int | None = None
) -> int:
    """Serve newline-delimited JSON-RPC over stdin/stdout with standard error codes."""
    reader = sys.stdin if inp is None else inp
    writer = sys.stdout if out is None else out
    ctrl = HelixMHDController()
    count = 0
    if max_requests is not None and max_requests <= 0:
        return 0
    for line in reader:
        text = line.strip()
        if not text:
            continue
        writer.write(json.dumps(_safe_dispatch_bytes(text.encode("utf-8"), ctrl)) + "\n")
        writer.flush()
        count += 1
        if max_requests is not None and count >= max_requests:
            break
    return count


def _handle_tcp_framed_conn(conn: socket.socket, ctrl: HelixMHDController, max_left: int | None) -> int:
    """Persistent multi-request loop on one 4-byte big-endian length-prefixed TCP socket."""
    handled = 0
    while max_left is None or handled < max_left:
        raw_len = recv_exact(conn, 4)
        if raw_len is None:
            break
        msg_len = struct.unpack("!I", raw_len)[0]
        if msg_len == 0 or msg_len > MAX_FRAME_BYTES:
            resp = json.dumps(_rpc_err(None, -32600, f"Invalid frame length: {msg_len}")).encode("utf-8")
            conn.sendall(struct.pack("!I", len(resp)) + resp)
            break
        body = recv_exact(conn, msg_len)
        if body is None:
            break
        resp = json.dumps(_safe_dispatch_bytes(body, ctrl)).encode("utf-8")
        conn.sendall(struct.pack("!I", len(resp)) + resp)
        handled += 1
    return handled


def serve_framed_tcp(host: str, port: int, proto: str, max_requests: int | None = None) -> int:
    """Serve multi-frame WebSocket (`ws`) or persistent length-prefixed TCP (`tcp-framed`)."""
    ctrl = HelixMHDController()
    handled = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(4)
        while max_requests is None or handled < max_requests:
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(5.0)
                try:
                    rem = None if max_requests is None else (max_requests - handled)
                    if proto == "ws":
                        handled += handle_ws_connection(conn, lambda p: dispatch_jsonrpc_step(p, ctrl), rem)
                    else:
                        handled += _handle_tcp_framed_conn(conn, ctrl, rem)
                except (OSError, ValueError):
                    continue
    return handled


def run_serve(proto: str, host: str = "127.0.0.1", port: int = 9000, max_requests: int | None = None) -> int:
    """Dispatch `helix-mhd serve --proto ws|udp|tcp-framed|stdio|grpc|zmq` honestly."""
    if proto == "stdio":
        return serve_stdio_jsonl(max_requests=max_requests)
    if proto == "udp":
        return serve_udp_marte2(host=host, port=port, max_packets=max_requests)
    if proto in ("ws", "tcp-framed"):
        return serve_framed_tcp(host=host, port=port, proto=proto, max_requests=max_requests)
    if proto in ("grpc", "zmq"):
        raise RuntimeError(
            f"Native `{proto}` transport is not bundled in this build; use `--proto tcp-framed` for zero-dependency framed JSON-RPC."
        )
    raise ValueError(f"Unsupported serve protocol: {proto!r}")
