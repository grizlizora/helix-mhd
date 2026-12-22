"""Binary IEEE 1588 PTP codecs for legacy HMHD and extended HMH2 MARTe2 packets."""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass

from helix_mhd.core.contracts import ActuatorCommand

PACKET_MAGIC = b"HMHD"
PACKET_MAGIC_V2 = b"HMH2"
STATE_FMT, CMD_FMT = "<4sQ8dI", "<4sQ6dBI"
STATE_V2_FMT, CMD_V2_FMT = "<4sQ15dI", "<4sQ8dBI"
STATE_SIZE, CMD_SIZE = struct.calcsize(STATE_FMT), struct.calcsize(CMD_FMT)
STATE_V2_SIZE, CMD_V2_SIZE = struct.calcsize(STATE_V2_FMT), struct.calcsize(CMD_V2_FMT)


@dataclass(frozen=True, slots=True)
class Marte2StatePacket:
    """IEEE 1588 PTP-timestamped diagnostic packet (legacy 8-float or extended 15-float)."""

    ptp_ns: int
    z_vde_m: float
    vz_vde_ms: float
    w_21_m: float
    phi_mode_rad: float
    beta_n: float
    q95: float
    te_kev: float
    w_imp_frac: float
    coil_i_ka: float = 0.0
    p_rad_mw: float = 12.0
    omega_rot_krad: float = 28.0
    ip_ma: float = 12.0
    bt_t: float = 5.3
    ne_1e20: float = 0.85
    f_gw: float = 0.72
    protocol_version: int = 1


def _verify_crc(raw: bytes, label: str) -> bytes:
    body, rx_crc = raw[:-4], struct.unpack("<I", raw[-4:])[0]
    if rx_crc != (zlib.crc32(body) & 0xFFFFFFFF):
        raise ValueError(f"CRC32 mismatch on MARTe2 {label} packet")
    return body


def _check_finite(vals: tuple[float, ...], label: str) -> None:
    if any(not math.isfinite(val) for val in vals):
        raise ValueError(f"Non-finite float field in MARTe2 {label} packet")


def pack_state_packet(pkt: Marte2StatePacket) -> bytes:
    body = struct.pack(
        "<4sQ8d", PACKET_MAGIC, pkt.ptp_ns, pkt.z_vde_m, pkt.vz_vde_ms,
        pkt.w_21_m, pkt.phi_mode_rad, pkt.beta_n, pkt.q95, pkt.te_kev, pkt.w_imp_frac,
    )
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def pack_state_packet_v2(pkt: Marte2StatePacket) -> bytes:
    body = struct.pack(
        "<4sQ15d", PACKET_MAGIC_V2, pkt.ptp_ns, pkt.z_vde_m, pkt.vz_vde_ms,
        pkt.w_21_m, pkt.phi_mode_rad, pkt.beta_n, pkt.q95, pkt.te_kev, pkt.w_imp_frac,
        pkt.coil_i_ka, pkt.p_rad_mw, pkt.omega_rot_krad, pkt.ip_ma, pkt.bt_t, pkt.ne_1e20, pkt.f_gw,
    )
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def unpack_state_packet(raw: bytes) -> Marte2StatePacket:
    if len(raw) == STATE_V2_SIZE and raw[:4] == PACKET_MAGIC_V2:
        body = _verify_crc(raw, "state_v2")
        _, ptp_ns, z, vz, w21, phi, bn, q95, te, wimp, ci, prad, om, ip, bt, ne, fgw = struct.unpack("<4sQ15d", body)
        _check_finite((z, vz, w21, phi, bn, q95, te, wimp, ci, prad, om, ip, bt, ne, fgw), "state_v2")
        return Marte2StatePacket(int(ptp_ns), z, vz, w21, phi, bn, q95, te, wimp, ci, prad, om, ip, bt, ne, fgw, 2)
    if len(raw) != STATE_SIZE:
        raise ValueError(f"Expected {STATE_SIZE} or {STATE_V2_SIZE} bytes, got {len(raw)}")
    body = _verify_crc(raw, "state")
    magic, ptp_ns, z, vz, w21, phi, bn, q95, te, wimp = struct.unpack("<4sQ8d", body)
    if magic != PACKET_MAGIC:
        raise ValueError(f"Invalid packet magic: {magic!r}")
    _check_finite((z, vz, w21, phi, bn, q95, te, wimp), "state")
    return Marte2StatePacket(int(ptp_ns), z, vz, w21, phi, bn, q95, te, wimp, protocol_version=1)


def pack_command_packet(ptp_ns: int, cmd: ActuatorCommand) -> bytes:
    flags = (1 if cmd.trigger_hl_screen else 0) | (2 if cmd.kill_switch_spi else 0)
    body = struct.pack(
        "<4sQ6dB", PACKET_MAGIC, ptp_ns, cmd.v_vde_v, cmd.v_rwm_v,
        cmd.p_ecrh_mw, cmd.ecrh_fadis_duty, cmd.p_nbi_mw, cmd.delta_f_t, flags,
    )
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def pack_command_packet_v2(ptp_ns: int, cmd: ActuatorCommand) -> bytes:
    flags = (1 if cmd.trigger_hl_screen else 0) | (2 if cmd.kill_switch_spi else 0)
    body = struct.pack(
        "<4sQ8dB", PACKET_MAGIC_V2, ptp_ns, cmd.v_vde_v, cmd.v_rwm_v, cmd.p_ecrh_mw,
        cmd.ecrh_fadis_duty, cmd.p_nbi_mw, cmd.delta_f_t, cmd.nbi_torque_frac, cmd.pellet_rate, flags,
    )
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def unpack_command_packet(raw: bytes) -> tuple[int, ActuatorCommand]:
    if len(raw) == CMD_V2_SIZE and raw[:4] == PACKET_MAGIC_V2:
        body = _verify_crc(raw, "command_v2")
        _, ptp_ns, v_vde, v_rwm, p_ecrh, fadis, p_nbi, df_t, trq, pel, flags = struct.unpack("<4sQ8dB", body)
        _check_finite((v_vde, v_rwm, p_ecrh, fadis, p_nbi, df_t, trq, pel), "command_v2")
        return int(ptp_ns), ActuatorCommand(
            v_vde_v=v_vde, v_rwm_v=v_rwm, p_ecrh_mw=p_ecrh, ecrh_fadis_duty=fadis,
            p_nbi_mw=p_nbi, delta_f_t=df_t, nbi_torque_frac=trq, pellet_rate=pel,
            trigger_hl_screen=bool(flags & 1), kill_switch_spi=bool(flags & 2),
        )
    if len(raw) != CMD_SIZE:
        raise ValueError(f"Expected {CMD_SIZE} or {CMD_V2_SIZE} bytes, got {len(raw)}")
    body = _verify_crc(raw, "command")
    magic, ptp_ns, v_vde, v_rwm, p_ecrh, fadis, p_nbi, df_t, flags = struct.unpack("<4sQ6dB", body)
    if magic != PACKET_MAGIC:
        raise ValueError(f"Invalid command magic: {magic!r}")
    _check_finite((v_vde, v_rwm, p_ecrh, fadis, p_nbi, df_t), "command")
    return int(ptp_ns), ActuatorCommand(
        v_vde_v=v_vde, v_rwm_v=v_rwm, p_ecrh_mw=p_ecrh, ecrh_fadis_duty=fadis,
        p_nbi_mw=p_nbi, delta_f_t=df_t,
        trigger_hl_screen=bool(flags & 1), kill_switch_spi=bool(flags & 2),
    )
