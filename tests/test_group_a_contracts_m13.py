"""Group A (U3/U4): Contracts, V_max clamp, M13 O(3), Hodge, full IMAS/Gym round-trip."""

from __future__ import annotations

import numpy as np
import pytest

from helix_mhd.core.adaptive_stats import (
    AdaptiveKneeGovernor,
    RobustWindowStats,
    ThreeFactorHysteresis,
)
from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, PlasmaState
from helix_mhd.core.registry import PuzzleConfig, PuzzleRegistry
from helix_mhd.layer1.explicit_latent import ExplicitLatentFactorizer
from helix_mhd.layer1.multivector_m13 import MultivectorM13, hodge_decompose
from helix_mhd.protocols.schemas import (
    HelixGymEnv,
    imas_ids_to_plasma_state,
    load_mdsplus_xarray_mapping,
    plasma_state_to_imas_ids,
)
from helix_mhd.sim.scenarios import get_scenario_suite, held_out_scenarios


def test_plasma_state_and_actuator_clamp_u4() -> None:
    """U4 falsifiable oracle: reject NaN/Inf/bounds AND enforce exact V_max clamping."""
    PlasmaState().validate()
    for bad in (
        PlasmaState(te_kev=float("nan")),
        PlasmaState(z_vde_m=float("inf")),
        PlasmaState(q95=0.4),
        PlasmaState(w_21_m=-0.01),
    ):
        with pytest.raises(ValueError):
            bad.validate()
    limits = ActuatorLimits(v_vde_max_v=1200.0, v_rwm_max_v=600.0, p_ecrh_max_mw=20.0)
    clamped = ActuatorCommand(v_vde_v=9999.0, v_rwm_v=-2500.0, p_ecrh_mw=45.0, ecrh_fadis_duty=1.8).clamp(limits)
    assert clamped.v_vde_v == 1200.0 and clamped.v_rwm_v == -600.0
    assert clamped.p_ecrh_mw == 20.0 and clamped.ecrh_fadis_duty == 1.0
    with pytest.raises(ValueError):
        ActuatorCommand(v_vde_v=float("nan")).clamp(limits)


def test_m13_o3_equivariance_and_hodge_orthogonality() -> None:
    """Verify 13D M13 O(3) equivariance + parity and exact discrete Hodge split."""
    m = MultivectorM13.from_primitives(2.5, np.array([1.2, -0.5, 0.8]), np.array([0.3, 2.1, -1.4]))
    assert m.to_vector().shape == (13,)
    ang = 0.73
    rot = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    m_rot = m.rotate_o3(rot)
    assert np.allclose(m.invariants(), m_rot.invariants(), atol=1e-12)
    assert np.isclose(m_rot.helicity_vb, m.helicity_vb, atol=1e-12)
    m_refl = m.rotate_o3(np.diag([-1.0, 1.0, 1.0]))
    assert np.isclose(m_refl.helicity_vb, -m.helicity_vb, atol=1e-12)

    d_mat = np.array([[-1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1], [1, 0, 0, -1]], dtype=np.float64)
    edge_b = np.array([1.5, 0.8, 2.1, -0.4], dtype=np.float64)
    split = hodge_decompose(edge_b, d_mat)
    assert np.allclose(split.b_grad + split.b_cyc, edge_b, atol=1e-12)
    assert split.orthogonality_err < 1e-12


def test_full_imas_mdsplus_gym_and_explicit_latent_roundtrip() -> None:
    """Verify lossless IMAS/IDS + MDSplus round-trip, Gym spaces, and 5 tokamak maps."""
    st = PlasmaState(
        time_s=0.42, ip_ma=8.7, bt_t=12.2, beta_n=2.4, q95=3.1, te_kev=14.0,
        vz_vde_ms=-0.35, coil_i_ka=4.2, wall_eddy_ka=-0.9, w_alpha_mj=21.5,
    )
    rebuilt = imas_ids_to_plasma_state(plasma_state_to_imas_ids(st))
    assert np.isclose(rebuilt.vz_vde_ms, -0.35) and np.isclose(rebuilt.coil_i_ka, 4.2)
    assert np.isclose(rebuilt.wall_eddy_ka, -0.9) and np.isclose(rebuilt.w_alpha_mj, 21.5)
    mds = load_mdsplus_xarray_mapping(
        {"time": np.array([0.1, 0.2]), "beta_n": np.array([2.0, 2.6]), "coil_i_ka": np.array([0.0, 3.3])},
        index=1,
    )
    assert np.isclose(mds.beta_n, 2.6) and np.isclose(mds.coil_i_ka, 3.3)

    env = HelixGymEnv()
    assert "z_vde_m" in env.observation_space and "v_vde_v" in env.action_space
    obs, _ = env.reset(seed=42)
    assert obs["ip_ma"] > 0.0
    for dev in ("iter", "d3d", "cmod", "sparc", "mastu"):
        fac = ExplicitLatentFactorizer(dev)
        z = fac.encode_universal(st)
        assert z.shape == (10,) and np.isclose(z[0], st.beta_n / 3.0) and np.isclose(z[1], st.q95 / 3.5)
        u_in = np.array([1.0, -0.5, 0.2, 0.1])
        u_dev = fac.map_universal_action(u_in)
        assert np.allclose(fac.device.actuator_gain @ u_dev, u_in, atol=1e-12)


def test_registry_adaptive_stats_and_zero_leakage_splits() -> None:
    """Verify K6 registry, K7 adaptive stats, and GS-3 strict held-out splits."""
    reg = PuzzleRegistry()
    reg.register("diagnostics", "ep2", lambda x: x)
    assert "ep2" in reg.list_puzzles()["diagnostics"]
    assert PuzzleConfig().without("ep_invariants").ep_invariants is False
    stats = RobustWindowStats()
    for v in [1.0, 1.1, 0.9, 1.05, 0.95, 1.02]:
        stats.update(v)
    assert abs(stats.z_score(10.0)) > 10.0
    assert abs(AdaptiveKneeGovernor().step(2000.0, 0.2, 1200.0)) <= 1200.0
    hyst = ThreeFactorHysteresis(dwell_enter=2, dwell_exit=2)
    assert not hyst.update(0.8, 0.5) and hyst.update(0.8, 0.5)
    ho = held_out_scenarios()
    assert all(sc.split in ("test", "ood") for sc in ho) and len(ho) < len(get_scenario_suite())
