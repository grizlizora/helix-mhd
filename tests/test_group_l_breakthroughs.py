"""Group L: Scale-free PrecursorManifold (v0.1.0) & zero-dataset 2D CameraPdeDetector."""

from __future__ import annotations

import math
import time

import numpy as np

from helix_mhd.core.calibration import BASELINE_MANIFOLD_PARAMS, MANIFOLD_BOUNDS, ManifoldRiskParams
from helix_mhd.layer0.camera_pde import CameraPdeDetector
from helix_mhd.layer0.precursor_manifold import PrecursorManifold


def test_precursor_manifold_offset_invariance_quantum_bio_and_nan_safety() -> None:
    """Prove static z-offset invariance, S_vN/chi_F/PE/CSD/Allo dynamics, NaN safety & SHA-256."""
    m_base, m_shift = PrecursorManifold(), PrecursorManifold()
    dt_s = 0.005
    # 1. Exact static z-offset invariance (+0.12 m USN/LSN shift produces identical scores)
    for k in range(20):
        vl = 1.2 + (0.05 * k if k > 10 else 0.0)
        bn = 1.8 - (0.04 * (k - 10) if k > 10 else 0.0)
        zm = 0.005 * math.sin(0.3 * k)
        n1 = 0.004 + (0.005 * (k - 10) if k > 10 else 0.0)
        pr = 1.0 + (0.2 * (k - 10) if k > 10 else 0.0)
        s0 = m_base.step(vl, bn, zm, n1, pr, dt_s)
        s1 = m_shift.step(vl, bn, zm + 0.12, n1, pr, dt_s)
        assert abs(s0.risk_score - s1.risk_score) < 1e-12
        assert abs(s0.dzdt - s1.dzdt) < 1e-12 and not s0.ep_active

    # 2. Coherent locked mode collapses von Neumann entropy (svn_collapse surges)
    m_coh = PrecursorManifold()
    for k in range(8):
        m_coh.step(1.2 + 0.02 * (k % 2), 1.8 - 0.01 * (k % 3), 0.002 * ((-1) ** k), 0.003, 1.0, 0.002)
    s_base = m_coh.step(1.2, 1.8, 0.0, 0.003, 1.0, 0.002)
    s_coh = s_base
    for k in range(1, 12):
        # All 5 channels ramp smoothly in lockstep (unsaturated) -> rank-1 correlation -> high svn_collapse
        s_coh = m_coh.step(1.2 + 0.25 * k, max(0.5, 1.8 - 0.0015 * k * k), 0.0008 * k * k, 0.004 * k, 1.0 + 0.3 * k, 0.002)
    assert s_coh.ep_active and s_coh.svn_collapse > 0.65 and s_coh.svn_collapse > s_base.svn_collapse + 0.40
    assert s_coh.allostatic_load > 0.25 and s_coh.pe_csd > 0.2

    # 3. Basis rotation triggers Hilbert-Schmidt fidelity susceptibility chi_f spike
    m_rot = PrecursorManifold()
    steady_chif = 0.0
    for k in range(14):
        steady_chif = m_rot.step(1.2 + 0.5 * math.sin(0.6 * k), 1.8, 0.0, 0.003, 1.0, 0.005).chi_f
    max_chif = 0.0
    for k in range(8):
        sr = m_rot.step(1.2, 1.8, 0.02 * math.sin(0.7 * k), 0.003, 1.0 + 0.8 * math.sin(0.7 * k), 0.005)
        max_chif = max(max_chif, sr.chi_f)
    assert max_chif > 0.05 and max_chif > steady_chif * 3.0

    # 4. Healthy high-density flattop (f_gw=0.78, q95=3.5) stays well below alarm_thr=0.72
    m_ok = PrecursorManifold()
    for _ in range(14):
        s_ok = m_ok.step(1.2, 1.8, 0.01, 0.003, 1.0, 0.010, f_gw=0.78, q95=3.5)
    assert s_ok.risk_score < 0.55 and not s_ok.alarm_triggered
    # Step-0 NaN preserves static z-offset invariance; negative v_loop (reversed Ip) still triggers dvloop
    m_n0, m_n1 = PrecursorManifold(), PrecursorManifold()
    m_n0.step(float("nan"), 1.8, float("nan"), 0.003, float("nan"), 0.005)
    m_n1.step(float("nan"), 1.8, float("nan"), 0.003, float("nan"), 0.005)
    for k in range(1, 10):
        a0 = m_n0.step(-1.2 - (0.4 * k if k > 6 else 0.0), 1.8, 0.002 * k, 0.003, 1.0, 0.005)
        a1 = m_n1.step(-1.2 - (0.4 * k if k > 6 else 0.0), 1.8, 0.12 + 0.002 * k, 0.003, 1.0, 0.005)
        assert abs(a0.risk_score - a1.risk_score) < 1e-12
    assert a0.dvloop > 0.8
    # 5. NaN / Inf resilience & ManifoldRiskParams SHA-256 / bounds verification
    s_nan = m_rot.step(float("nan"), float("inf"), float("-inf"), float("nan"), float("nan"), float("nan"))
    assert math.isfinite(s_nan.risk_score) and math.isfinite(s_nan.svn_collapse) and math.isfinite(s_nan.chi_f)
    h0 = BASELINE_MANIFOLD_PARAMS.sha256()
    assert len(h0) == 64 and BASELINE_MANIFOLD_PARAMS.verify_sha256(h0) and not BASELINE_MANIFOLD_PARAMS.verify_sha256("0" * 64)
    assert BASELINE_MANIFOLD_PARAMS.within_bounds(MANIFOLD_BOUNDS) and not ManifoldRiskParams(w_dvloop=-0.5).within_bounds() and not ManifoldRiskParams(alarm_thr=float("nan")).within_bounds()


def _base_frame(h: int = 64, w: int = 64) -> np.ndarray:
    """Axisymmetric Eich divertor strike-point thermal background (constant along toroidal x)."""
    yy = np.arange(h, dtype=np.float64)[:, None]
    eich = 260.0 * np.exp(-0.5 * ((yy - 46.0) / 4.5) ** 2)
    return 500.0 + np.broadcast_to(eich, (h, w)).copy()


def _gauss_spot(h: int, w: int, cy: float, cx: float, amp: float, sigma: float) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return amp * np.exp(-0.5 * (((yy - cy) ** 2 + (xx - cx) ** 2) / (sigma * sigma)))


def test_camera_pde_detector_physics_classes_false_alarm_rejection_and_speed() -> None:
    """Verify hot_spot, ufo_dust, marfe detection; 0% FA on glare/ELM/dead pixels; <500 us/frame."""
    base = _base_frame()

    # 1. Stationary tungsten hot_spot (real diffused thermal ramp -> R_inert in [0.3, 3.0])
    det_hs = CameraPdeDetector()
    det_hs.step(base + _gauss_spot(64, 64, 24.0, 30.0, 260.0, 2.2), dt_s=0.02)
    rep_hs = det_hs.step(base + _gauss_spot(64, 64, 24.0, 30.0, 320.0, 2.5), dt_s=0.02)
    assert rep_hs.label == "hot_spot" and 0.3 <= rep_hs.r_inert <= 3.5 and rep_hs.z_evt > 2.8

    # 2. Fast moving ufo_dust + biological Lee tau_TTC
    det_ufo = CameraPdeDetector()
    det_ufo.step(base + _gauss_spot(64, 64, 18.0, 14.0, 220.0, 1.8), dt_s=0.005)
    det_ufo.step(base + _gauss_spot(64, 64, 19.0, 17.5, 290.0, 2.0), dt_s=0.005)
    rep_ufo = det_ufo.step(base + _gauss_spot(64, 64, 20.5, 21.5, 360.0, 2.4), dt_s=0.005)
    assert rep_ufo.label == "ufo_dust" and rep_ufo.speed_px_s > 150.0 and math.isfinite(rep_ufo.tau_ttc_s)

    # 3. Poloidally localized, toroidally uniform MARFE band
    det_mf = CameraPdeDetector()
    yy = np.arange(64, dtype=np.float64)[:, None]
    band1 = np.broadcast_to(180.0 * np.exp(-0.5 * ((yy - 14.0) / 2.2) ** 2), (64, 64))
    band2 = np.broadcast_to(230.0 * np.exp(-0.5 * ((yy - 14.0) / 2.3) ** 2), (64, 64))
    det_mf.step(base + band1, dt_s=0.02)
    rep_mf = det_mf.step(base + band2, dt_s=0.02)
    assert rep_mf.label == "marfe"

    # 4. Zero false alarms on instantaneous optical glare (R_inert >> 5), global ELM flash & dead pixels
    det_gl = CameraPdeDetector()
    det_gl.step(base, dt_s=0.001)
    rep_gl = det_gl.step(base + _gauss_spot(64, 64, 30.0, 30.0, 900.0, 3.0), dt_s=0.001)
    assert rep_gl.label == "glare_or_flash" and rep_gl.r_inert > 5.0

    det_elm = CameraPdeDetector()
    det_elm.step(base, dt_s=0.002)
    rep_elm = det_elm.step(base + 120.0, dt_s=0.002)
    assert rep_elm.label == "glare_or_flash" and rep_elm.uniform_flash is True
    assert det_elm.step(base, dt_s=0.002).label == "normal"  # clean post-flash recovery

    det_dp = CameraPdeDetector()
    dead = base.copy()
    dead[0, 30] = 2800.0  # border dead pixel
    dead[22, 45] = float("nan")
    det_dp.step(dead, dt_s=0.005)
    assert det_dp.step(dead, dt_s=0.005).label == "normal"
    det_bg = CameraPdeDetector()
    det_bg.step(base, dt_s=0.02)
    assert det_bg.step(base + 5.0 * (base - 500.0) / 260.0, dt_s=0.02).label == "normal"  # gentle strike-point heating
    assert det_bg.step(base, dt_s=0.0).label == "normal"  # dt_s <= 0 safe guard
    # Small non-mult-8 frame (12x12) still detects hot_spot cleanly
    det_sm, b12 = CameraPdeDetector(), np.full((12, 12), 500.0)
    det_sm.step(b12 + _gauss_spot(12, 12, 6.0, 6.0, 260.0, 2.0), dt_s=0.02)
    assert det_sm.step(b12 + _gauss_spot(12, 12, 6.0, 6.0, 320.0, 2.3), dt_s=0.02).label == "hot_spot"

    # 5. Sub-500 us CPU speed check on 64x64 frames
    det_t = CameraPdeDetector()
    det_t.step(base, dt_s=0.005)
    t0 = time.perf_counter()
    for _ in range(50):
        det_t.step(base, dt_s=0.005)
    mean_us = ((time.perf_counter() - t0) / 50.0) * 1e6
    assert mean_us < 500.0, f"CameraPdeDetector too slow: {mean_us:.1f} us/frame"
