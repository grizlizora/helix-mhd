"""Hermetic deterministic coupled 5-loop MHD plasma plant simulator (GS-5 < 10 s)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from helix_mhd.core.contracts import (
    ActuatorCommand,
    ActuatorLimits,
    DiagnosticFrame,
    PlasmaState,
)
from helix_mhd.core.device import make_rng
from helix_mhd.layer1.burning_plasma import spitzer_slowing_down_time
from helix_mhd.layer2.fractional_wall import OustaloupFractionalFilter
from helix_mhd.layer34.ufo_shield import compute_r_total_crit_mm, effective_deposited_radius_mm
from helix_mhd.sim.diagnostics_synth import build_diagnostic_frame
from helix_mhd.sim.scenarios import ScenarioConfig


@dataclass(frozen=True, slots=True)
class PlantStepOutcome:
    """Single step result from the coupled 5-loop MHD plant."""

    state: PlasmaState
    frame: DiagnosticFrame
    disrupted: bool
    disruption_cause: str
    spi_triggered: bool


class CoupledFiveLoopPlant:
    """Coupled 5-loop plasma plant: W-UFO/RWTM, VDE/coil-RL, NBI/NTM, lag/C_fbk, Q>1 burn."""

    def __init__(self, scenario: ScenarioConfig, seed: int = 42, limits: ActuatorLimits | None = None) -> None:
        self.sc = scenario
        self.limits = limits or ActuatorLimits()
        self.rng = make_rng(seed)
        self._step_idx = 0
        self.state = PlasmaState()
        self._v_delay: deque[tuple[float, float]] = deque(
            [(0.0, 0.0)] * max(1, scenario.coil_delay_steps),
            maxlen=max(1, scenario.coil_delay_steps),
        )
        self._wall_frac = OustaloupFractionalFilter(alpha=0.5, order=3)
        self._r_channels = np.linspace(0.52, 0.72, 32, dtype=np.float64)
        self.disrupted = False
        self.disruption_cause = "none"

    def make_diagnostic_frame(self) -> DiagnosticFrame:
        return build_diagnostic_frame(self.state, self.sc, self._step_idx, self._r_channels, self.rng)

    def step(self, raw_cmd: ActuatorCommand) -> PlantStepOutcome:
        cmd = raw_cmd.clamp(self.limits)
        dt = self.sc.dt_s
        self._step_idx += 1
        st = self.state
        if cmd.kill_switch_spi:
            return PlantStepOutcome(st, self.make_diagnostic_frame(), False, "mitigated_spi", True)

        v_vde_eff, v_rwm_eff = self._v_delay[0]
        self._v_delay.append((cmd.v_vde_v, cmd.v_rwm_v))
        coil_i = float(np.clip(st.coil_i_ka + ((v_vde_eff - 12.0 * st.coil_i_ka) / 28.0) * dt, -self.limits.coil_i_max_ka, self.limits.coil_i_max_ka))
        # Physical Lenz-law conducting-wall skin eddy current: I_eddy = gain * sqrt(tau_w) * D_t^(1/2) I_coil
        raw_eddy = self.sc.wall_skin_gain * float(np.sqrt(0.003)) * self._wall_frac.step(coil_i, dt)
        wall_eddy = float(np.clip(raw_eddy, -0.85 * abs(coil_i) - 0.1, 0.85 * abs(coil_i) + 0.1))
        kick = self.sc.vde_kick_vz if self._step_idx == self.sc.vde_kick_step else 0.0
        acc_z = (self.sc.gamma_vde**2) * st.z_vde_m + 18.0 * (coil_i - wall_eddy)
        vz_new = float(st.vz_vde_ms + kick + acc_z * dt + self.rng.normal(0.0, 0.004 * self.sc.sensor_noise_scale))
        z_new = float(st.z_vde_m + vz_new * dt)

        w_imp = st.w_imp_frac
        if self._step_idx == self.sc.ufo_step and self.sc.ufo_radius_mm > 0.0:
            r_eff = effective_deposited_radius_mm(self.sc.ufo_radius_mm, self.sc.ufo_speed_ms)
            r_crit = compute_r_total_crit_mm(max(self.limits.p_ecrh_max_mw - 2.0, 2.0), st.te_kev * st.ne_1e20 * 12.0, st.ne_1e20, st.te_kev)
            influx = 0.0045 * ((r_eff / max(r_crit, 0.1)) ** 3)
            w_imp += influx * (0.28 if (cmd.p_ecrh_mw >= 14.0 or cmd.trigger_hl_screen) else 1.0)
        w_imp = float(max(1e-5, w_imp * np.exp(-(15.0 if cmd.p_ecrh_mw >= 13.0 else 1.8) * dt)))
        p_rad = float(8.0 + 26000.0 * w_imp * st.ne_1e20)

        tau_sd = spitzer_slowing_down_time(st.te_kev, st.ne_1e20)
        p_alpha_birth = self.sc.burn_q_drive * 62.0 * ((st.ti_kev / 12.0) ** 2.2) * max(0.0, 1.0 - 4.0 * (cmd.delta_f_t**2))
        p_alpha_dep = st.w_alpha_mj / max(tau_sd, 0.05)
        w_alpha = float(max(0.0, st.w_alpha_mj + (p_alpha_birth - p_alpha_dep) * dt))
        p_net = cmd.p_nbi_mw + cmd.p_ecrh_mw + p_alpha_dep - p_rad - 2.8 * st.te_kev
        te_new = float(np.clip(st.te_kev + 0.14 * p_net * dt, 0.25, 34.0))
        ti_new = float(np.clip(st.ti_kev + 0.13 * (p_net + 0.35 * p_alpha_dep) * dt, 0.25, 34.0))
        beta_new = float(np.clip(st.beta_n + 1.4 * ((te_new + ti_new) / 23.5 - st.beta_n / 2.2) * dt, 0.2, 5.2))
        q95_new = float(np.clip(st.q95 - 1.45 * max(0.0, (p_rad - 24.0) / 30.0) * dt + 0.06 * (3.4 - st.q95) * dt, 1.2, 6.0))
        f_gw_new = float(np.clip(st.f_gw + 0.12 * (cmd.pellet_rate - 0.5) * dt - 0.15 * (0.25 if cmd.trigger_hl_screen else 0.0) * dt, 0.25, 1.35))

        omega_rot = float(np.clip(st.omega_rot_krad + (0.65 * cmd.p_nbi_mw * cmd.nbi_torque_frac - 0.28 * st.omega_rot_krad - 28.0 * (st.w_21_m**2)) * dt, 0.2, 45.0))
        phi_new = float((st.phi_mode_rad + self.sc.mode_freq_rad_s * (omega_rot / 18.0) * dt + np.pi) % (2.0 * np.pi) - np.pi)
        r_s_new = float(0.62 + self.sc.r_s_drift_m * np.sin(2.5 * st.time_s + 0.9))
        align = float(np.exp(-(((0.52 + 0.20 * cmd.ecrh_fadis_duty) - r_s_new) / 0.011) ** 2))
        # Delayed RWM torque: negative when in-phase (damps NTM), positive when lag > pi/2 (C_fbk < 0!)
        rwm_torque = (v_rwm_eff / self.limits.v_rwm_max_v) * float(np.sin(phi_new)) * 0.65
        ntm_growth = (
            self.sc.ntm_drive * (1.0 + 0.65 * max(beta_new - 2.2, 0.0) + 1.4 * max(2.5 - q95_new, 0.0))
            - 0.015 * omega_rot - 0.068 * cmd.p_ecrh_mw * align + rwm_torque
        )
        w21_new = float(np.clip(st.w_21_m + 0.95 * ntm_growth * dt, 0.002, 0.25))
        w32_new = float(np.clip(st.w_32_m + 0.55 * (0.65 * ntm_growth - 0.20) * dt, 0.002, 0.18))

        self.state = PlasmaState(
            time_s=st.time_s + dt, ip_ma=st.ip_ma, bt_t=st.bt_t, beta_n=beta_new, q95=q95_new,
            li=st.li + (0.04 if cmd.trigger_hl_screen else -0.01 * (st.li - 0.85)) * dt,
            f_gw=f_gw_new, te_kev=te_new, ti_kev=ti_new, ne_1e20=st.ne_1e20,
            omega_rot_krad=omega_rot, z_vde_m=z_new, vz_vde_ms=vz_new, w_21_m=w21_new,
            w_32_m=w32_new, r_s_m=r_s_new, phi_mode_rad=phi_new, w_alpha_mj=w_alpha,
            w_imp_frac=w_imp, coil_i_ka=coil_i, wall_eddy_ka=wall_eddy, p_rad_mw=p_rad,
        )
        cause = (
            "vde_wall_hit" if abs(z_new) >= 0.14
            else "ntm_rwtm_overlap" if (w21_new >= 0.125 or (w21_new + w32_new) >= 0.19)
            else "radiative_thermal_quench" if (te_new <= 1.0 or q95_new <= 1.85)
            else "greenwald_density_limit" if f_gw_new >= 1.18
            else "beta_burn_runaway" if beta_new >= 4.45
            else "none"
        )
        if cause != "none":
            self.disrupted, self.disruption_cause = True, cause
        return PlantStepOutcome(self.state, self.make_diagnostic_frame(), self.disrupted, cause, False)
