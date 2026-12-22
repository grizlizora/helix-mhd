"""Group F: Negative/edge math, safety, Ratchet resync, signed DAG, He-ash, NaN Mirnov."""

from __future__ import annotations

import numpy as np

from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, DiagnosticFrame, PlasmaState
from helix_mhd.layer0.confounder_danger import DangerTheoryDDCA, detect_sol_pre_horizon
from helix_mhd.layer0.ep_invariants import ep2_trace_invariants, ep_faddeev_leverrier
from helix_mhd.layer0.sensor_fusion import SheafLaplacianFuser
from helix_mhd.layer1.burning_plasma import BurningPlasmaObserver
from helix_mhd.layer2.causal_adapter import CausalBivectorSurgery, SprtChannelMonitor
from helix_mhd.layer34.rt_envelope import CoWSnapshot, RealTimeSafetyEnvelope


def test_normal_ep_sheaf_50_50_ddca_and_sprt_edge_guards() -> None:
    """Verify normal degenerate matrices, Sheaf 50/50 split & n=1, DDCA safe-only, SPRT NaN."""
    assert ep_faddeev_leverrier(3.0 * np.eye(3, dtype=np.complex128)).ep_proximity == 0.0
    ep2_id = ep2_trace_invariants(2.0 * np.eye(2, dtype=np.complex128))
    assert ep2_id.petermann_k == 1.0 and ep2_id.kappa_ep == 1.0
    assert SheafLaplacianFuser().fuse(np.array([0.04, 0.04, 0.95, 0.95])).quorum_valid is False
    assert SheafLaplacianFuser((1.0,)).fuse(np.array([0.05])).quorum_valid is True
    assert DangerTheoryDDCA().step(0.0, 0.0, 2.0) < 0.5
    assert detect_sol_pre_horizon(float("nan"), 1.5, 95.0, 3000.0).pre_horizon_detected is True
    mon = SprtChannelMonitor()
    assert mon.update(float("nan")) is True and mon.faulted is True


def test_ratchet_resync_signed_dag_he_ash_and_e2e_nan_mirnov() -> None:
    """Verify Dual-Clock Ratchet resync, signed DAG direction, He-ash dilution, and NaN Mirnov."""
    rt = RealTimeSafetyEnvelope(deterministic_fuel=True, max_ptp_jump_s=0.02)
    rt.begin_step(0.0)
    _, _, rb1 = rt.finalize_command(ActuatorCommand(v_vde_v=100.0), ActuatorLimits(), 0.5, 0.1, CoWSnapshot({}))
    rt.begin_step(0.50)  # forward jump triggers rollback AND resyncs _last_sim_t
    _, _, rb2 = rt.finalize_command(ActuatorCommand(v_vde_v=100.0), ActuatorLimits(), 0.5, 0.1, CoWSnapshot({}))
    rt.begin_step(0.502)  # must recover cleanly instead of locking permanently
    _, _, rb3 = rt.finalize_command(ActuatorCommand(v_vde_v=100.0), ActuatorLimits(), 0.5, 0.1, CoWSnapshot({}))
    assert (rb1, rb2, rb3) == (False, True, False)

    dag = CausalBivectorSurgery()
    out_dag = dag.do_surgery(np.array([14.0, 12.0, 18.0, 0.02, 5.0]), 0, 4.0)
    assert out_dag[2] < 18.0 and out_dag[3] > 0.02

    b_clean = BurningPlasmaObserver(w_alpha_mj=0.0, he_ash_frac=0.0)
    b_ash = BurningPlasmaObserver(w_alpha_mj=0.0, he_ash_frac=0.10)
    b_clean.step(0.01, 14.0, 14.0, 0.85, 2.5, 3.2, 1000.0, 14.0, 0.0, 1.5, 0.4)
    b_ash.step(0.01, 14.0, 14.0, 0.85, 2.5, 3.2, 1000.0, 14.0, 0.0, 1.5, 0.4)
    assert b_ash.w_alpha_mj < b_clean.w_alpha_mj * 0.70

    ctrl = HelixMHDController()
    fr_nan = DiagnosticFrame(
        state=PlasmaState(),
        mirnov_br_t=(float("nan"),) * 8,
        obs_q95=float("nan"),
        obs_f_gw=float("nan"),
        obs_coil_i_ka=float("nan"),
    )
    cmd_nan, tel_nan = ctrl.step(fr_nan, dt_s=0.002)
    assert np.isfinite(cmd_nan.v_vde_v) and np.isfinite(cmd_nan.v_rwm_v) and np.isfinite(tel_nan.ep_kappa)
