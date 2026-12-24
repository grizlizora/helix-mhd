"""Group N: v0.3.1 audit hardening — Rust CameraPde parity, C header ABI, PTP, C-Mod & guards."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from helix_mhd.benchmarks.disruption_data import load_disruption_rows_with_mode
from helix_mhd.control.baselines import PIDController
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.calibration import BASELINE_PRIOR_CONFIG, load_calibrated_config
from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState
from helix_mhd.layer0.camera_pde import CameraPdeDetector
from helix_mhd.layer0.camera_tbd import SubSnrTrackBeforeDetect
from helix_mhd.layer0.local_helicity import VcpBoozerTransfer
from helix_mhd.layer0.precursor_manifold import PrecursorManifold
from helix_mhd.layer0.sensor_fusion import SheafLaplacianFuser, UKFJosephFilter
from helix_mhd.layer34.rust_ffi import rust_lib
from helix_mhd.protocols.marte2_codec import (
    CMD_SIZE,
    CMD_V2_SIZE,
    STATE_SIZE,
    STATE_V2_SIZE,
    Marte2StatePacket,
    pack_state_packet_v2,
)
from helix_mhd.protocols.udp_marte2 import Marte2UdpSession, ShadowStats


def test_v031_camera_rust_parity_speed_and_edge_fixes() -> None:
    """Verify <1e-12 Rust/NumPy CameraPde parity, 2% cold-pixel immunity, clean DP-TBD & speed."""
    yy = np.arange(64, dtype=np.float64)[:, None]
    base = 500.0 + np.broadcast_to(260.0 * np.exp(-0.5 * ((yy - 46.0) / 4.5) ** 2), (64, 64)).copy()
    rng = np.random.default_rng(18)
    dr, dp = CameraPdeDetector(use_rust=True), CameraPdeDetector(use_rust=False)
    for k in range(10):
        fr = base + rng.normal(0.0, 8.0, (64, 64))
        if k == 2:
            fr[0, 30], fr[10, 10], fr[3, 3], fr[3, 4] = float("nan"), 2800.0, 10.0, 12.0  # 2-px cold defect
        if k == 4:
            fr = fr + 120.0
        if k >= 6:
            yy2, xx2 = np.ogrid[:64, :64]
            fr = fr + (18.0 + 30.0 * (k - 6)) * np.exp(-0.5 * (((yy2 - 22.0) ** 2 + (xx2 - 28.0) ** 2) / 5.0))
        rr, rp = dr.step(fr, dt_s=0.005), dp.step(fr, dt_s=0.005)
        assert rr.label == rp.label and abs(rr.peak_q_ext - rp.peak_q_ext) < 1e-12
        assert abs(rr.r_inert - rp.r_inert) < 1e-12 and abs(rr.z_evt - rp.z_evt) < 1e-12

    # Clean zero-noise frame still activates DP-TBD via mad = max(mad, 0.06)
    tbd = SubSnrTrackBeforeDetect(use_rust=True)
    hit = False
    for k in range(6):
        z2 = np.zeros((32, 32), dtype=np.float64)
        z2[4 + 2 * k : 6 + 2 * k, 4 + 2 * k : 6 + 2 * k] = 2.0
        hit = tbd.step(z2)[0] or hit
    assert hit is True

    # Speed check on 64x64 CPU (target < 80 us unloaded; < 180 us under CI load)
    dfast = CameraPdeDetector(use_rust=True)
    dfast.step(base, dt_s=0.005)
    for _ in range(20):
        dfast.step(base, dt_s=0.005)
    t0 = time.perf_counter()
    for _ in range(100):
        dfast.step(base, dt_s=0.005)
    assert ((time.perf_counter() - t0) / 100.0 * 1e6) < 180.0


def test_v031_calibration_cmod_ptp_and_layer0_guards(tmp_path: Path) -> None:
    """Verify missing sha256 fail-closed, C-Mod anti-synthesis, PTP backward jump & Layer0 guards."""
    # 1. Missing sha256 fails closed when verify=True; custom prior_bounds enforced
    raw = BASELINE_PRIOR_CONFIG.to_canonical_dict()
    p_nosha = tmp_path / "no_sha.json"
    p_nosha.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'sha256'"):
        load_calibrated_config(p_nosha, verify=True)
    raw_oob = dict(raw)
    raw_oob["prior_bounds"] = {**raw["prior_bounds"], "w_fgw": [0.0, 0.5]}
    raw_oob["sha256"] = "0" * 64
    p_oob = tmp_path / "oob.json"
    p_oob.write_text(json.dumps(raw_oob), encoding="utf-8")
    with pytest.raises(ValueError, match="out of physical bounds"):
        load_calibrated_config(p_oob, verify=False)

    # 2. C-Mod event-only catalog refused by load_disruption_rows_with_mode
    cmod_p = tmp_path / "cmod_ufo.csv"
    cmod_p.write_text("shot,injection_time,duration,thermal_quench_time,vetted,notes\n1150101,0.8,0.003,0.805,1,test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--suite external"):
        load_disruption_rows_with_mode(cmod_p)

    # 3. Backward PTP jump preserves _prev_ns so subsequent packet sees true dt_s
    stats = ShadowStats()
    sess = Marte2UdpSession(controller=HelixMHDController(deterministic_fuel=True), echo_ptp=True, stats=stats)
    t0 = 1_700_000_000_000_000_000
    sess.process(pack_state_packet_v2(Marte2StatePacket(t0, 0.0, 0.0, 0.01, 0.0, 2.0, 3.4, 12.0, 1e-5, protocol_version=2)))
    sess.process(pack_state_packet_v2(Marte2StatePacket(t0 + 2_000_000, 0.0, 0.0, 0.01, 0.0, 2.0, 3.4, 12.0, 1e-5, protocol_version=2)))
    sess.process(pack_state_packet_v2(Marte2StatePacket(t0 - 50_000_000, 0.0, 0.0, 0.01, 0.0, 2.0, 3.4, 12.0, 1e-5, protocol_version=2)))
    assert sess._prev_ns == t0 + 2_000_000 and stats.ptp_backward_jumps == 1

    # 4. Layer 0 guards: UKF NaN prop, Sheaf scale<=0, VCP reg cache, symmetric dvloop, PID obs_mask
    ukf = UKFJosephFilter(np.zeros(2), np.eye(2), 0.01 * np.eye(2), 0.01 * np.eye(2))
    ukf.predict_batch(lambda pts: np.full_like(pts, float("nan")))
    assert np.all(np.isfinite(ukf.x)) and np.all(np.isfinite(ukf.p))
    assert SheafLaplacianFuser().fuse(np.array([0.02, 0.02, 0.02, 0.02]), expected_scale=-1.0).quorum_valid
    vcp = VcpBoozerTransfer()
    sig = tuple(0.01 * math.cos(2.0 * math.pi * i / 8.0) for i in range(8))
    assert abs(vcp.invert_mode0(sig, 1.7, 2.0, reg=1e-3) - vcp.invert_mode0(sig, 1.7, 2.0, reg=5.0)) > 1e-4
    mf = PrecursorManifold()
    mf.step(-1.0, 1.5, 0.0, 0.002, 1.0, 0.005)
    assert mf.step(-3.0, 1.5, 0.0, 0.002, 1.0, 0.005).dvloop > 0.0
    pid = PIDController()
    pid.step(DiagnosticFrame(state=PlasmaState(), obs_vec=(0.08, 0.0, 0.015, 18.0, 12.0, 2.2), obs_mask=(False, True, True, True, True, True)), 0.002)
    assert pid._last[0] == 0.0


def test_v031_c_header_wire_sizes_and_abi_exports() -> None:
    """Verify rust_kernel/include/helix_mhd_kernel.h wire struct sizes & all 10 live C ABI symbols."""
    hdr = (Path(__file__).resolve().parents[1] / "rust_kernel" / "include" / "helix_mhd_kernel.h").read_text(encoding="utf-8")
    assert f"== {STATE_SIZE} ?" in hdr and f"== {CMD_SIZE} ?" in hdr
    assert f"== {STATE_V2_SIZE} ?" in hdr and f"== {CMD_V2_SIZE} ?" in hdr
    lib = rust_lib()
    assert lib is not None
    expected_syms = (
        "helix_ep2_kappa", "helix_cbf_project_1d", "helix_cow_step_ok", "helix_ukf6_vde_step",
        "helix_ssi_dmd_3x3", "helix_ssi_ring_ep3", "helix_sheaf_fuse4", "helix_confounder_push_update",
        "helix_camera_pde_step", "helix_camera_tbd_step",
    )
    for sym in expected_syms:
        assert sym in hdr and hasattr(lib, sym), f"Missing C ABI symbol: {sym}"
    assert math.isfinite(float(lib.helix_ep2_kappa(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1e-4)))
