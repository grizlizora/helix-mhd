"""Fixed-size IEEE 1588 PTP binary UDP server (HMHD + HMH2 + Shadow-Mode PCS) for MARTe2/FPGA."""

from __future__ import annotations

import gc
import socket
import time
from collections import deque
from dataclasses import dataclass, field

from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import PlasmaState
from helix_mhd.protocols.marte2_codec import (
    CMD_FMT,
    CMD_SIZE,
    CMD_V2_FMT,
    CMD_V2_SIZE,
    PACKET_MAGIC,
    PACKET_MAGIC_V2,
    STATE_FMT,
    STATE_SIZE,
    STATE_V2_FMT,
    STATE_V2_SIZE,
    Marte2StatePacket,
    pack_command_packet,
    pack_command_packet_v2,
    pack_state_packet,
    pack_state_packet_v2,
    unpack_command_packet,
    unpack_state_packet,
)
from helix_mhd.protocols.rpc_parse import state_to_observable_frame

ShadowAuditRow = tuple[int, float, float, float, bool, bool]


@dataclass(slots=True)
class ShadowStats:
    """Telemetry counters & bounded audit ring for UDP HMH2 shadow-mode PCS replay."""

    packets_ok: int = 0; crc_errors: int = 0; length_errors: int = 0  # noqa: E702
    non_finite_rejects: int = 0; ptp_backward_jumps: int = 0; missed_1ms_deadlines: int = 0  # noqa: E702
    max_proc_us: float = 0.0
    recent: deque[ShadowAuditRow] = field(default_factory=lambda: deque(maxlen=256))

    def record_error(self, msg: str) -> None:
        low = msg.lower()
        if "crc" in low:
            self.crc_errors += 1
        elif any(k in low for k in ("finite", "nan", "inf")):
            self.non_finite_rejects += 1
        else:
            self.length_errors += 1


@dataclass(slots=True)
class Marte2UdpSession:
    """Monotonic PTP session avoiding 10 s wrap-around with optional shadow-mode auditing."""

    controller: HelixMHDController
    echo_ptp: bool = False; stats: ShadowStats | None = None; _t0_ns: int | None = None; _prev_ns: int | None = None  # noqa: E702

    def warmup(self, steps: int = 20) -> None:
        """Warm up Rust C ABI / Python caches without mutating session PTP clocks."""
        warm_ctrl, frame = HelixMHDController(deterministic_fuel=True), state_to_observable_frame(PlasmaState())
        for _ in range(max(int(steps), 1)):
            warm_ctrl.step(frame, dt_s=0.002)

    def process(self, raw: bytes) -> bytes:
        t0_p, pkt = time.perf_counter_ns(), unpack_state_packet(raw)
        if self._t0_ns is None:
            self._t0_ns, self._prev_ns, dt_s = pkt.ptp_ns, pkt.ptp_ns, 0.002
        else:
            dt_ns = pkt.ptp_ns - (self._prev_ns if self._prev_ns is not None else self._t0_ns)
            if dt_ns <= 0:
                if self.stats is not None:
                    self.stats.ptp_backward_jumps += 1
                dt_s = 0.002
            else:
                self._prev_ns, dt_s = pkt.ptp_ns, float(max(1e-5, min(dt_ns * 1e-9, 0.05)))
        sim_t = float(max(0, pkt.ptp_ns - self._t0_ns) * 1e-9)
        st = PlasmaState(
            time_s=sim_t, ip_ma=pkt.ip_ma, bt_t=pkt.bt_t, beta_n=pkt.beta_n, q95=pkt.q95, f_gw=pkt.f_gw, te_kev=pkt.te_kev, ti_kev=pkt.te_kev,
            ne_1e20=pkt.ne_1e20, omega_rot_krad=pkt.omega_rot_krad, z_vde_m=pkt.z_vde_m, vz_vde_ms=pkt.vz_vde_ms,
            w_21_m=pkt.w_21_m, phi_mode_rad=pkt.phi_mode_rad, w_imp_frac=pkt.w_imp_frac, coil_i_ka=pkt.coil_i_ka, p_rad_mw=pkt.p_rad_mw,
        )
        cmd, _ = self.controller.step(state_to_observable_frame(st), dt_s=dt_s)
        ts_ns = pkt.ptp_ns if self.echo_ptp else time.time_ns()
        out = pack_command_packet_v2(ts_ns, cmd) if pkt.protocol_version >= 2 else pack_command_packet(ts_ns, cmd)
        if self.stats is not None:
            proc_us = (time.perf_counter_ns() - t0_p) * 1e-3
            self.stats.packets_ok += 1; self.stats.max_proc_us = max(self.stats.max_proc_us, proc_us)  # noqa: E702
            self.stats.missed_1ms_deadlines += int(proc_us >= 1000.0)
            self.stats.recent.append((pkt.ptp_ns, proc_us, cmd.v_vde_v, cmd.p_ecrh_mw, cmd.kill_switch_spi, cmd.trigger_hl_screen))
        return out


def handle_udp_datagram(raw: bytes, controller: HelixMHDController) -> bytes:
    """Stateless convenience entry processing one MARTe2 binary datagram."""
    return Marte2UdpSession(controller=controller).process(raw)


def serve_udp_marte2(host: str = "127.0.0.1", port: int = 9000, max_packets: int | None = None, shadow_mode: bool = False, stats: ShadowStats | None = None) -> int:
    """Serve MARTe2 binary UDP loop with malformed/bad-CRC isolation & optional shadow mode."""
    sh_stats = stats if stats is not None else (ShadowStats() if shadow_mode else None)
    session = Marte2UdpSession(controller=HelixMHDController(), echo_ptp=shadow_mode, stats=sh_stats)
    handled, was_gc = 0, gc.isenabled()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        if shadow_mode:
            session.warmup(20)
            if was_gc:
                gc.disable()
        try:
            while max_packets is None or handled < max_packets:
                data, addr = sock.recvfrom(4096)
                try:
                    sock.sendto(session.process(data), addr)
                    handled += 1
                except ValueError as exc:
                    if sh_stats is not None:
                        sh_stats.record_error(str(exc))
        finally:
            if shadow_mode and was_gc:
                gc.enable()
    return handled


__all__ = [
    "CMD_FMT", "CMD_SIZE", "CMD_V2_FMT", "CMD_V2_SIZE", "Marte2StatePacket", "Marte2UdpSession", "PACKET_MAGIC",
    "PACKET_MAGIC_V2", "STATE_FMT", "STATE_SIZE", "STATE_V2_FMT", "STATE_V2_SIZE", "ShadowAuditRow", "ShadowStats",
    "handle_udp_datagram", "pack_command_packet", "pack_command_packet_v2", "pack_state_packet",
    "pack_state_packet_v2", "serve_udp_marte2", "unpack_command_packet", "unpack_state_packet",
]
