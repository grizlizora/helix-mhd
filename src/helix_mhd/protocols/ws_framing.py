"""RFC 6455 stdlib WebSocket framing with FIN reassembly, size cap, and 400 validation."""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
from collections.abc import Callable
from typing import Any

OP_CONT, OP_TEXT, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x8, 0x9, 0xA
MAX_FRAME_BYTES = 1_048_576


def recv_exact(conn: socket.socket, n_bytes: int) -> bytes | None:
    """Read exactly n_bytes from a stream socket or return None on EOF."""
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = conn.recv(n_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def ws_accept_key(sec_key: str) -> str:
    guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
    return base64.b64encode(hashlib.sha1((sec_key + guid).encode("ascii")).digest()).decode("ascii")


def ws_read_frame_raw(conn: socket.socket) -> tuple[bool, int, bytes] | None:
    """Read one RFC 6455 frame -> (fin, opcode, unmasked_payload) or None."""
    hdr = recv_exact(conn, 2)
    if hdr is None:
        return None
    fin, opcode = bool(hdr[0] & 0x80), hdr[0] & 0x0F
    masked, length = bool(hdr[1] & 0x80), hdr[1] & 0x7F
    if length in (126, 127):
        ext = recv_exact(conn, 2 if length == 126 else 8)
        if ext is None:
            return None
        length = struct.unpack("!H" if length == 126 else "!Q", ext)[0]
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"WebSocket frame exceeds {MAX_FRAME_BYTES} bytes")
    mask = recv_exact(conn, 4) if masked else b""
    if masked and mask is None:
        return None
    raw = recv_exact(conn, length) if length > 0 else b""
    if raw is None:
        return None
    data = bytearray(raw)
    if masked and mask is not None:
        for i in range(len(data)):
            data[i] ^= mask[i % 4]
    return fin, opcode, bytes(data)


def ws_read_frame(conn: socket.socket) -> tuple[int, bytes] | None:
    raw = ws_read_frame_raw(conn)
    return None if raw is None else (raw[1], raw[2])


def ws_write_frame(conn: socket.socket, opcode: int, payload: bytes) -> None:
    n = len(payload)
    first = 0x80 | (opcode & 0x0F)
    if n < 126:
        header = struct.pack("!BB", first, n)
    elif n < 65536:
        header = struct.pack("!BBH", first, 126, n)
    else:
        header = struct.pack("!BBQ", first, 127, n)
    conn.sendall(header + payload)


def ws_write_text_frame(conn: socket.socket, text: str) -> None:
    ws_write_frame(conn, OP_TEXT, text.encode("utf-8"))


def handle_ws_connection(
    conn: socket.socket,
    dispatch_fn: Callable[[dict[str, Any]], dict[str, Any]],
    max_left: int | None,
) -> int:
    """Run RFC 6455 handshake (400 if no key) + FIN/continuation text/ping/close loop."""
    req_hdr = conn.recv(4096).decode("utf-8", errors="ignore")
    sec_key = next(
        (ln.split(":", 1)[1].strip() for ln in req_hdr.splitlines() if ln.lower().startswith("sec-websocket-key:")),
        "",
    )
    if not sec_key:
        conn.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        return 0
    conn.sendall(
        f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {ws_accept_key(sec_key)}\r\n\r\n".encode("ascii")
    )
    handled, frag_buf = 0, bytearray()
    while max_left is None or handled < max_left:
        frame = ws_read_frame_raw(conn)
        if frame is None:
            break
        fin, opcode, payload = frame
        if opcode == OP_CLOSE:
            ws_write_frame(conn, OP_CLOSE, b"")
            break
        if opcode == OP_PING:
            ws_write_frame(conn, OP_PONG, payload)
            continue
        if opcode in (OP_TEXT, OP_CONT):
            frag_buf.extend(payload)
            if len(frag_buf) > MAX_FRAME_BYTES:
                ws_write_frame(conn, OP_CLOSE, b"")
                break
            if not fin:
                continue
            msg = bytes(frag_buf)
            frag_buf.clear()
            req_id: Any = None
            try:
                parsed = json.loads(msg.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise TypeError("JSON-RPC payload must be an object")
                req_id = parsed.get("id")
                resp = dispatch_fn(parsed)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
            ws_write_text_frame(conn, json.dumps(resp))
            handled += 1
    return handled
