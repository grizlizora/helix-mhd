"""Group B (Part 1): Quantitative oracles for EP/SSI-DMD, NaN UKF/Sheaf, Tao Lorentz, burn."""

from __future__ import annotations

import numpy as np

from helix_mhd.layer0.confounder_danger import (
    DangerTheoryDDCA,
    LatentConfounderSynthesizer,
    detect_sol_pre_horizon,
    thermionic_precursor_j,
)
from helix_mhd.layer0.ep_invariants import (
    calibration_free_pole_order,
    ep2_trace_invariants,
    ep_faddeev_leverrier,
    passive_ssi_dmd_generator,
)
from helix_mhd.layer0.local_helicity import (
    VcpBoozerTransfer,
    compute_ece_flattening,
    evaluate_helicity_state,
)
from helix_mhd.layer0.sensor_fusion import SheafLaplacianFuser, UKFJosephFilter
from helix_mhd.layer1.burning_plasma import (
    BurningPlasmaObserver,
    bosch_hale_dt_reactivity,
    spitzer_slowing_down_time,
)
from helix_mhd.layer1.dynamics_generic import (
    baoab_rrespa_step,
    generic_metriplectic_step,
    tao_symplectic_gauge_step,
)


def test_ep2_ep3_ep4_pole_order_and_ssi_eigenvalue_recovery() -> None:
    """Quantitative EP2/3/4 + exact SSI-DMD +-40 rad/s eigenvalue recovery."""
    ep_norm = ep2_trace_invariants(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128), 1e-6)
    assert np.isclose(ep_norm.petermann_k, 1.0, atol=1e-6) and ep_norm.kappa_ep > 0.99
    ep_j2 = ep2_trace_invariants(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128), 1e-4)
    assert ep_j2.petermann_k > 1e5 and ep_j2.kappa_ep < 1e-3

    m3 = ep_faddeev_leverrier(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.complex128))
    m4 = ep_faddeev_leverrier(np.diag([1.0, 1.0, 1.0], k=1).astype(np.complex128))
    assert m3.discriminant < 1e-12 and m4.discriminant < 1e-12

    w0, dw = 10.0 + 0.5j, 1e-3
    assert abs(calibration_free_pole_order(1.0 / (w0 - dw) ** 2, 1.0 / (w0**2), 1.0 / (w0 + dw) ** 2, dw) - 2.0) < 0.05

    # Quantitative SSI-DMD sign & frequency oracle: recover +-40 rad/s real eigenvalues
    dt = 0.001
    t = np.arange(120) * dt
    sig = np.vstack([np.cos(40.0 * t), np.sin(40.0 * t)])
    h_dmd = passive_ssi_dmd_generator(sig, dt_s=dt, reg=1e-9)
    eigs = np.sort(np.real(np.linalg.eigvals(h_dmd)))
    assert np.allclose(eigs, np.array([-40.0, 40.0]), rtol=0.02)


def test_ece_flattening_ukf_nan_resilience_and_sheaf_quorum() -> None:
    """Verify robust slope ECE flattening and NaN-masked UKF-Joseph + Sheaf quorum."""
    flat_te = np.array([12.0, 11.2, 10.4, 10.35, 10.32, 10.30, 9.5, 8.7, 7.9])
    linear_te = np.linspace(12.0, 8.0, 9)
    assert compute_ece_flattening(flat_te) > 0.75
    assert compute_ece_flattening(linear_te) < 0.10
    hel = evaluate_helicity_state(0.04, 0.03, 0.62, 0.52, 6.2, 5.3, 1.1, 0.004, 0.002, 0.01, 15000.0, flat_te)
    assert hel.h_loc_21 > 0.0 and hel.gamma_h_21 > 10.0 and hel.ece_flattening > 0.75
    vcp = VcpBoozerTransfer()
    modes = vcp.invert_modes(np.cos(np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)), 1.7, 2.0)
    # Pure m=1 cosine signal must recover dominant mode 0 over higher harmonics
    assert abs(modes[0]) > 0.8 and abs(modes[0]) > 5.0 * float(np.max(np.abs(modes[1:])))

    # Quantitative NaN resilience in UKF-Joseph (P stays SPD and state stays finite!)
    ukf = UKFJosephFilter(np.zeros(4), np.eye(4) * 0.1, np.eye(4) * 1e-3, np.eye(4) * 1e-2)
    for _ in range(8):
        ukf.predict(lambda x: x * 0.98)
        z_nan = np.array([0.2, float("nan"), -0.1, float("nan")])
        ukf.update(z_nan, np.eye(4), obs_mask=np.array([True, False, True, True]))
        assert np.all(np.isfinite(ukf.x)) and float(np.linalg.eigvalsh(ukf.p).min()) > 0.0

    sheaf = SheafLaplacianFuser()
    res = sheaf.fuse(np.array([0.04, 0.041, float("nan"), 0.95]))
    assert 2 in res.quarantined and 3 in res.quarantined and abs(res.fused_value - 0.0405) < 0.002


def test_tao_lorentz_energy_conservation_generic_and_burning_plasma() -> None:
    """Quantitative Tao gauge-field energy conservation (Lorentz force!), GENERIC, and burn units."""
    def _gauge(q: np.ndarray) -> np.ndarray:
        return np.array([-0.6 * q[1], 0.6 * q[0]], dtype=np.float64)

    def _energy_h(q: np.ndarray, p: np.ndarray) -> float:
        vel = p - _gauge(q)
        return float(0.5 * np.dot(vel, vel) + 0.5 * np.dot(q, q))

    q, p = np.array([0.8, -0.3]), np.array([0.2, 0.5])
    e0 = _energy_h(q, p)
    max_drift = 0.0
    for _ in range(100):
        q, p = tao_symplectic_gauge_step(q, p, 0.005, lambda x: x, _gauge, omega_bind=30.0)
        max_drift = max(max_drift, abs(_energy_h(q, p) - e0))
    assert max_drift < 2e-3  # bounded symplectic energy with active Lorentz force

    x = np.array([1.2, -0.7, 0.5], dtype=np.float64)
    for _ in range(20):
        res = generic_metriplectic_step(x, dt=0.02, gamma_diss=0.1)
        assert abs(res.delta_energy) < 1e-12 and res.delta_entropy > 0.0
        x = res.state
    s_n, fq_n, fp_n = baoab_rrespa_step(np.array([1.0]), np.array([0.2]), np.array([0.0]), 0.02, 4, lambda s, q: -0.1 * s, lambda q, s: -4.0 * q)
    assert abs(s_n[0] - 0.998) < 1e-3 and np.all(np.isfinite(fq_n)) and np.all(np.isfinite(fp_n))

    # Quantitative Spitzer tau_sd (~0.3-0.65 s at 12 keV, 0.85e20) and 0.056397 MW/(1e17 n/s)
    tau_sd = spitzer_slowing_down_time(12.0, 0.85)
    assert 0.35 < tau_sd < 0.65
    assert bosch_hale_dt_reactivity(15.0) > bosch_hale_dt_reactivity(5.0)
    burn_obs = BurningPlasmaObserver(w_alpha_mj=0.0, he_ash_frac=0.0)
    b_small = burn_obs.step(0.002, 12.0, 15.0, 0.85, 2.8, 3.2, 1000.0, 15.0, 0.0, 1.6, 0.5)
    assert abs(burn_obs.w_alpha_mj - 56.397 * 0.002) < 0.005 and b_small.k_burn >= 0.0
    # Semi-implicit update stays strictly positive and bounded even at large dt_s=1.0
    b_large = burn_obs.step(1.0, 12.0, 15.0, 0.85, 2.8, 3.2, 1000.0, 15.0, 0.0, 1.6, 0.5)
    assert 10.0 < burn_obs.w_alpha_mj < 35.0 and b_large.he_ash_frac > 0.0

    syn = LatentConfounderSynthesizer()
    for i in range(10):
        syn.update(np.array([0.01 * i] * 4))
    assert syn.update(np.array([4.0, 3.8, 3.9, 4.1])).detected
    ddca = DangerTheoryDDCA()
    assert max(ddca.step(1.2, 0.9, 0.05) for _ in range(4)) > 0.5
    assert thermionic_precursor_j(3000.0) > 1.0 and detect_sol_pre_horizon(2.5, 1.4, 90.0, 3000.0).pre_horizon_detected
