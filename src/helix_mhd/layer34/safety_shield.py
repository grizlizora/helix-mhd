"""L-infinity HJ-CBVF + Adaptive Conformal Inference (ACI) robust CBF-QP safety filter."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from helix_mhd.core.adaptive_stats import RobustWindowStats
from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits, PlasmaState
from helix_mhd.core.math_guards import MondrianHTACI
from helix_mhd.layer34.actuator_merge import (
    nullspace_project_slow,
    quorum_replica_tail_risk,
    regret2_reallocate_sectors,
)
from helix_mhd.layer34.rust_ffi import fast_cbf_project_1d


def hj_viability_value(state: PlasmaState, chirikov: float, ep_kappa: float) -> float:
    """L-infinity Hamilton-Jacobi viability kernel V(x, 0) >= 0 on physical survival bounds."""
    _ = ep_kappa
    if not (
        math.isfinite(state.z_vde_m) and math.isfinite(chirikov) and math.isfinite(state.q95)
        and math.isfinite(state.f_gw) and math.isfinite(state.beta_n) and math.isfinite(state.te_kev)
    ):
        return -1.0
    return min(
        1.0 - abs(state.z_vde_m) / 0.14,
        1.0 - chirikov / 0.92,
        (state.q95 - 2.05) / 1.5,
        (1.02 - state.f_gw) / 0.35,
        (4.2 - state.beta_n) / 1.8,
        (state.te_kev - 1.2) / 6.0,
    )


@dataclass(slots=True)
class ConformalCBFShield:
    """HJ-CBVF + MondrianHTACI robust CBF-QP with live Rust projection and phase-safe EP damping."""

    alpha_target: float = 0.08
    aci_gamma: float = 0.04
    cbf_alpha: float = 18.0
    lipschitz_lh: float = 1.25
    alpha_t: float = 0.08
    _last_q: float = 0.02
    _aci: MondrianHTACI = field(init=False)
    _chirikov_stats: RobustWindowStats = field(init=False)

    def __post_init__(self) -> None:
        self._aci = MondrianHTACI(alpha_target=self.alpha_target, gamma0=self.aci_gamma, maxlen=16, init_q=0.02)
        self._chirikov_stats = RobustWindowStats(maxlen=16, floor=0.05)

    def update_aci(
        self, residual: float, group: str = "default", observed: bool = True, propensity: float = 1.0
    ) -> float:
        """Online Horvitz-Thompson Mondrian ACI update with O(n) partition quantiles."""
        if observed and not math.isfinite(residual):
            return self._last_q
        q_new = self._aci.update(residual, group=group, observed=observed, propensity=propensity)
        if group == "default":
            self.alpha_t = self._aci.alpha(group)
            self._last_q = q_new
        return q_new

    def quantile(self, group: str = "default") -> float:
        return self._aci.quantile(group)

    def project_command(
        self, cmd: ActuatorCommand, state: PlasmaState, z_pred: float, vz_pred: float,
        chirikov: float, ep_kappa: float, limits: ActuatorLimits, group: str = "default",
    ) -> tuple[ActuatorCommand, float, float]:
        """Project nominal command onto robust CBF half-space via live Rust/NumPy kernel."""
        v_hj = hj_viability_value(state, chirikov, ep_kappa)
        q_aci = self._last_q if group == "default" else self._aci.last_q(group)
        z_lim = 0.12
        z_eff = z_pred + 0.012 * vz_pred
        h_z = z_lim * z_lim - z_eff * z_eff
        req_acc = -self.cbf_alpha * h_z + self.lipschitz_lh * q_aci * 0.008
        v_vde = fast_cbf_project_1d(cmd.v_vde_v, z_eff, vz_pred, req_acc, limits.v_vde_max_v)
        c_fin = chirikov if math.isfinite(chirikov) else 1.0
        ep_fin = ep_kappa if math.isfinite(ep_kappa) else 0.0
        self._chirikov_stats.push(c_fin)
        p_ecrh = cmd.p_ecrh_mw
        trig = (c_fin + 0.35 * q_aci > 0.32) or (ep_fin < 0.35)
        if not trig and c_fin > 0.11:
            med_c, mad_c = self._chirikov_stats.median_and_mad()
            trig = (c_fin - med_c) / mad_c > 2.2
        if trig:
            p_ecrh = max(p_ecrh, min(limits.p_ecrh_max_mw, 10.0 + 18.0 * c_fin))
        # Phase-safe EP damping (no anti-phase duplicate RWM kick!)
        v_rwm = cmd.v_rwm_v * (0.70 if ep_fin < 0.25 else 1.0)
        kill = cmd.kill_switch_spi or (v_hj < -0.15)
        if v_vde == cmd.v_vde_v and v_rwm == cmd.v_rwm_v and p_ecrh == cmd.p_ecrh_mw and kill == cmd.kill_switch_spi:
            return cmd, v_hj, q_aci
        safe_cmd = ActuatorCommand(
            v_vde_v=v_vde, v_rwm_v=v_rwm, p_ecrh_mw=p_ecrh,
            ecrh_fadis_duty=cmd.ecrh_fadis_duty, p_nbi_mw=cmd.p_nbi_mw,
            nbi_torque_frac=cmd.nbi_torque_frac, delta_f_t=cmd.delta_f_t,
            pellet_rate=cmd.pellet_rate, trigger_hl_screen=cmd.trigger_hl_screen,
            kill_switch_spi=kill,
        ).clamp(limits)
        return safe_cmd, v_hj, q_aci


__all__ = [
    "ConformalCBFShield",
    "hj_viability_value",
    "nullspace_project_slow",
    "quorum_replica_tail_risk",
    "regret2_reallocate_sectors",
]
