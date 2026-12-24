"""Isochronous loopback UDP HMH2 shadow-mode PCS replay + fault-injection verification."""

from __future__ import annotations

import gc
import json
import socket
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from helix_mhd.protocols.marte2_codec import (
    CMD_V2_SIZE,
    STATE_V2_SIZE,
    Marte2StatePacket,
    pack_state_packet_v2,
    unpack_command_packet,
)
from helix_mhd.protocols.udp_marte2 import ShadowStats, serve_udp_marte2


def _make_pkt(ptp_ns: int, k: int) -> Marte2StatePacket:
    ramp = max(0.0, (k - 140) / 80.0)
    return Marte2StatePacket(
        ptp_ns=ptp_ns, z_vde_m=0.015 * float(np.sin(0.12 * k)) + 0.025 * ramp,
        vz_vde_ms=0.25 * float(np.cos(0.12 * k)), w_21_m=0.015 + 0.035 * ramp,
        phi_mode_rad=0.1 * k, beta_n=2.2 + 0.4 * ramp, q95=max(2.3, 3.4 - 0.6 * ramp),
        te_kev=max(6.0, 12.0 - 3.0 * ramp), w_imp_frac=1e-5,
        coil_i_ka=1.2 * float(np.sin(0.1 * k)), p_rad_mw=14.0 + 18.0 * ramp,
        omega_rot_krad=max(4.0, 18.0 - 8.0 * ramp), ip_ma=10.0, bt_t=5.3,
        ne_1e20=0.85, f_gw=min(0.95, 0.72 + 0.18 * ramp), protocol_version=2,
    )


def run_shadow_replay(n_frames: int = 240) -> dict[str, Any]:
    """Execute full loopback UDP HMH2 shadow replay with 3 deterministic fault injections."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])

    stats = ShadowStats()
    srv = threading.Thread(
        target=serve_udp_marte2,
        kwargs={"host": "127.0.0.1", "port": port, "max_packets": n_frames + 1, "shadow_mode": True, "stats": stats},
        daemon=True,
    )
    srv.start()
    time.sleep(0.05)

    rtts_us: list[float] = []
    ptp_matches = dropped = 0
    base_ptp_ns = 1_700_000_000_000_000_000
    was_gc = gc.isenabled()
    if was_gc:
        gc.disable()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cli:
            cli.settimeout(0.5)
            for k in range(n_frames):
                ptp_ns = base_ptp_ns + (k + 1) * 2_000_000
                pkt = pack_state_packet_v2(_make_pkt(ptp_ns, k))
                assert len(pkt) == STATE_V2_SIZE
                t0 = time.perf_counter_ns()
                cli.sendto(pkt, ("127.0.0.1", port))
                try:
                    raw_cmd, _ = cli.recvfrom(4096)
                    rtts_us.append((time.perf_counter_ns() - t0) * 1e-3)
                    assert len(raw_cmd) == CMD_V2_SIZE
                    cmd_ts, _ = unpack_command_packet(raw_cmd)
                    if cmd_ts == ptp_ns:
                        ptp_matches += 1
                except TimeoutError:
                    dropped += 1

            # Fault #1: corrupted CRC32 (isolated & counted, no reply)
            bad_crc = bytearray(pack_state_packet_v2(_make_pkt(base_ptp_ns + 999_000_000, n_frames - 1)))
            bad_crc[-1] ^= 0xFF
            cli.sendto(bytes(bad_crc), ("127.0.0.1", port))

            # Fault #2: NaN payload with valid CRC32 (isolated & counted, no reply)
            raw_nan = bytearray(pack_state_packet_v2(_make_pkt(base_ptp_ns + 1_000_000_000, n_frames - 1)))
            struct.pack_into("<d", raw_nan, 12, float("nan"))
            struct.pack_into("<I", raw_nan, len(raw_nan) - 4, zlib.crc32(raw_nan[:-4]) & 0xFFFFFFFF)
            cli.sendto(bytes(raw_nan), ("127.0.0.1", port))

            # Fault #3: backward PTP jump (safely clamped dt_s & echoed back)
            back_ptp = base_ptp_ns + 500_000
            cli.sendto(pack_state_packet_v2(_make_pkt(back_ptp, n_frames - 1)), ("127.0.0.1", port))
            raw_back, _ = cli.recvfrom(4096)
            assert unpack_command_packet(raw_back)[0] == back_ptp
    finally:
        if was_gc:
            gc.enable()

    srv.join(timeout=2.0)
    arr = np.asarray(rtts_us, dtype=np.float64)
    fault_ok = (stats.crc_errors == 1) and (stats.non_finite_rejects == 1) and (stats.ptp_backward_jumps == 1)
    p99_rtt = float(np.percentile(arr, 99.0)) if arr.size else 9999.0
    return {
        "benchmark": "shadow_pcs_replay",
        "protocol": "UDP HMH2 (136 B -> 81 B, IEEE 1588 PTP + CRC32, echo_ptp=True)",
        "frames_sent": n_frames, "packets_ok": stats.packets_ok, "dropped_frames": dropped,
        "ptp_echo_matches": ptp_matches, "missed_1ms_deadlines": stats.missed_1ms_deadlines,
        "mean_rtt_us": round(float(np.mean(arr)), 2), "p99_rtt_us": round(p99_rtt, 2),
        "max_proc_us": round(stats.max_proc_us, 2),
        "fault_injection": {
            "crc_errors": stats.crc_errors, "non_finite_rejects": stats.non_finite_rejects,
            "ptp_backward_jumps": stats.ptp_backward_jumps, "fault_injection_isolated": fault_ok,
        },
        "passed_all_gates": bool(dropped == 0 and stats.missed_1ms_deadlines == 0 and p99_rtt < 1000.0 and fault_ok),
    }


def main() -> None:
    res = run_shadow_replay(240)
    out = Path(__file__).resolve().parents[1] / "docs" / "external_results" / "shadow_pcs_replay.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert res["passed_all_gates"], "Shadow PCS replay failed hard gates!"


if __name__ == "__main__":
    main()
