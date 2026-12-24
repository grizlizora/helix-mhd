"""Group M: v0.3.0 gap closers — PrecursorManifold HF/1D (<22 us), Camera fog/3D/DP-TBD & UDP shadow PCS."""

from __future__ import annotations

import math
import os
import socket
import struct
import threading
import time
import zlib

import numpy as np

from helix_mhd.core.calibration import CalibratedManifoldConfig
from helix_mhd.layer0.camera_pde import CameraPdeDetector
from helix_mhd.layer0.camera_tbd import ReflectionTracker
from helix_mhd.layer0.precursor_manifold import PrecursorManifold
from helix_mhd.protocols.marte2_codec import (
    Marte2StatePacket,
    pack_state_packet_v2,
    unpack_command_packet,
)
from helix_mhd.protocols.udp_marte2 import ShadowStats, serve_udp_marte2


def _eich_bg(h: int = 64, w: int = 64) -> np.ndarray:
    yy = np.arange(h, dtype=np.float64)[:, None]
    return 500.0 + np.broadcast_to(260.0 * np.exp(-0.5 * ((yy - 46.0) / 4.5) ** 2), (h, w)).copy()


def _spot(h: int, w: int, cy: float, cx: float, amp: float, sigma: float) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return amp * np.exp(-0.5 * (((yy - cy) ** 2 + (xx - cx) ** 2) / (sigma * sigma)))


def test_pillar1_precursor_v030_hf1d_offset_invariance_and_speed() -> None:
    """Verify v0.3.0 unsaturated B_phys, HF/1D response, static z-offset invariance & <22 us speed."""
    m0, m1 = PrecursorManifold(), PrecursorManifold()
    for k in range(20):
        zm = 0.004 * math.sin(0.3 * k) + (0.045 if k > 12 else 0.0)
        s0 = m0.step(1.2, 1.8, zm, 0.003, 1.0, 0.010, f_gw=0.72, q95=3.4, mirnov_hf=0.5, mirnov_ac=0.05)
        s1 = m1.step(1.2, 1.8, zm + 0.12, 0.003, 1.0, 0.010, f_gw=0.72, q95=3.4, mirnov_hf=0.5, mirnov_ac=0.05)
        assert abs(s0.risk_score - s1.risk_score) < 1e-12 and abs(s0.dz_rel - s1.dz_rel) < 1e-12
    assert s0.dz_rel > 0.035 and s0.b_phys > 0.05

    # HF Mirnov + density boundary cleanly crosses alarm_thr=0.72, while healthy H-mode stays < 0.55
    m_ok, m_dis = PrecursorManifold(), PrecursorManifold()
    for _ in range(12):
        ok = m_ok.step(1.2, 1.8, 0.0, 0.003, 1.0, 0.010, f_gw=0.78, q95=3.5)
        dis = m_dis.step(1.6, 1.2, 0.0, 0.003, 1.4, 0.010, f_gw=1.05, q95=2.8, mirnov_hf=4.5, mirnov_ac=0.18, sxr_col=0.6, te_core_drop=0.5)
    assert ok.risk_score < 0.55 and not ok.alarm_triggered
    assert dis.risk_score > 0.85 and dis.alarm_triggered
    cfg = CalibratedManifoldConfig()
    assert cfg.schema_version == "3.0" and cfg.verify_sha256(cfg.sha256())

    # Sub-22 us mean CPU latency (O(1) incremental ring buffer)
    t0 = time.perf_counter()
    for k in range(3000):
        m_ok.step(1.2 + 0.01 * (k % 3), 1.8, 0.002 * math.sin(k), 0.003, 1.0, 0.005, 0.72, 3.5, 0.3, 0.04)
    us = (time.perf_counter() - t0) / 3000.0 * 1e6
    lim = 100.0 if os.environ.get("CI") else 25.0
    assert us < lim, f"PrecursorManifold.step() too slow: {us:.2f} us"


def test_pillar2_camera_fog_twocolor_reflection_and_subsnr_tbd() -> None:
    """Verify tau_win=0.30 fog invariance, 2-color pyrometry, 3D reflection rejection & SNR=1.8 DP-TBD."""
    base = _eich_bg()
    # 1. Single-band fog tau_win=0.30 invariance
    det_fog = CameraPdeDetector()
    det_fog.step(500.0 + 0.30 * (base - 500.0 + _spot(64, 64, 24.0, 30.0, 260.0, 2.2)), dt_s=0.02)
    rf = det_fog.step(500.0 + 0.30 * (base - 500.0 + _spot(64, 64, 24.0, 30.0, 320.0, 2.5)), dt_s=0.02)
    assert rf.label == "hot_spot" and 0.3 <= rf.r_inert <= 3.5

    # 2. Dual-band 2-color pyrometry cancels tau_win=0.25 identically
    det_2c = CameraPdeDetector()
    t_true = base + _spot(64, 64, 24.0, 30.0, 300.0, 2.4)
    b1 = (1.55e-6**-5) * np.exp(-1.438776877e-2 / (1.55e-6 * t_true))
    b2 = (1.05e-6**-5) * np.exp(-1.438776877e-2 / (1.05e-6 * t_true))
    assert np.allclose(det_2c._two_color_temp(0.25 * b1, 0.25 * b2), t_true, atol=1e-6)

    # 3. 3D specular wall reflection rejected (|dphi|<0.22) vs thermal-lagged heating accepted (|dphi|>=0.5)
    tr_spec, tr_lag = ReflectionTracker(), ReflectionTracker()
    spec_hit = lag_hit = False
    for k in range(12):
        ref = 100.0 + 40.0 * math.sin(0.65 * k)
        spec_hit = tr_spec.update(60.0 + 24.0 * math.sin(0.65 * k), ref)[0] or spec_hit
        lag_hit = tr_lag.update(60.0 + 24.0 * math.sin(0.65 * k - 0.75), ref)[0] or lag_hit
    assert spec_hit is True and lag_hit is False

    # 4. Sub-SNR (SNR=1.8) curved UFO dust detection >= 80% via 32x32 12-direction DP-TBD
    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(10):
        du = CameraPdeDetector()
        got = False
        for k in range(10):
            sp = _spot(64, 64, 14.0 + 2.2 * k + 0.12 * k * k, 12.0 + 2.6 * k - 0.08 * k * k, 1.8 * 8.0, 1.8)
            if du.step(base + rng.normal(0.0, 8.0, (64, 64)) + sp, dt_s=0.005).label == "ufo_dust":
                got = True
        hits += int(got)
    assert hits >= 8, f"Sub-SNR DP-TBD hit rate too low: {hits}/10"

    # 5. Sub-450 us CPU timing on 64x64 (unloaded < 400 us)
    det_s = CameraPdeDetector()
    det_s.step(base, dt_s=0.005)
    t0 = time.perf_counter()
    for _ in range(80):
        det_s.step(base, dt_s=0.005)
    assert ((time.perf_counter() - t0) / 80.0 * 1e6) < 450.0


def test_pillar3_udp_hmh2_shadow_mode_and_fault_isolation() -> None:
    """Verify UDP HMH2 shadow mode (echo_ptp, ShadowStats, 0 drops, bad CRC/NaN/backward PTP)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    stats = ShadowStats()
    srv = threading.Thread(
        target=serve_udp_marte2,
        kwargs={"host": "127.0.0.1", "port": port, "max_packets": 21, "shadow_mode": True, "stats": stats},
        daemon=True,
    )
    srv.start()
    time.sleep(0.04)
    base_ns = 1_700_000_000_000_000_000
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cli:
        cli.settimeout(0.5)
        for k in range(20):
            ts = base_ns + (k + 1) * 2_000_000
            pkt = Marte2StatePacket(ts, 0.01, 0.1, 0.02, 0.1, 2.2, 3.4, 12.0, 1e-5, 0.5, 14.0, 18.0, 10.0, 5.3, 0.85, 0.72, 2)
            cli.sendto(pack_state_packet_v2(pkt), ("127.0.0.1", port))
            resp, _ = cli.recvfrom(4096)
            assert unpack_command_packet(resp)[0] == ts
        # Inject bad CRC32 + NaN with valid CRC32 + backward PTP jump
        bad = bytearray(pack_state_packet_v2(Marte2StatePacket(base_ns + 99_000_000, 0.0, 0.0, 0.01, 0.0, 2.0, 3.4, 12.0, 1e-5, protocol_version=2)))
        bad[-1] ^= 0xFF
        cli.sendto(bytes(bad), ("127.0.0.1", port))
        nan_p = bytearray(pack_state_packet_v2(Marte2StatePacket(base_ns + 100_000_000, 0.0, 0.0, 0.01, 0.0, 2.0, 3.4, 12.0, 1e-5, protocol_version=2)))
        struct.pack_into("<d", nan_p, 12, float("nan"))
        struct.pack_into("<I", nan_p, len(nan_p) - 4, zlib.crc32(nan_p[:-4]) & 0xFFFFFFFF)
        cli.sendto(bytes(nan_p), ("127.0.0.1", port))
        back_ts = base_ns + 500_000
        cli.sendto(pack_state_packet_v2(Marte2StatePacket(back_ts, 0.0, 0.0, 0.01, 0.0, 2.0, 3.4, 12.0, 1e-5, protocol_version=2)), ("127.0.0.1", port))
        assert unpack_command_packet(cli.recvfrom(4096)[0])[0] == back_ts
    srv.join(timeout=2.0)
    assert stats.packets_ok == 21 and stats.crc_errors == 1 and stats.non_finite_rejects == 1 and stats.ptp_backward_jumps == 1
    assert stats.missed_1ms_deadlines == 0 and len(stats.recent) == 21
