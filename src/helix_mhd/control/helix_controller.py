"""End-to-end HELIX-MHD controller: zero state leakage, MMAE delay & online gamma_vde."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

from helix_mhd.control.layer0_stage import run_layer0_stage
from helix_mhd.control.layer0_workspace import Layer0Workspace
from helix_mhd.control.nominal_stage import build_nominal_command
from helix_mhd.core import contracts as _ct
from helix_mhd.core.adaptive_stats import AdaptiveKneeGovernor
from helix_mhd.core.registry import PuzzleConfig
from helix_mhd.layer0 import confounder_danger as _cd
from helix_mhd.layer0 import local_helicity as _lh
from helix_mhd.layer1.burning_plasma import BurningPlasmaObserver
from helix_mhd.layer2 import causal_adapter as _ca
from helix_mhd.layer2 import delay_estimator as _de
from helix_mhd.layer2 import fractional_wall as _fw
from helix_mhd.layer2 import island_locator as _isl
from helix_mhd.layer34 import rt_envelope as _rt
from helix_mhd.layer34 import safety_shield as _ss
from helix_mhd.layer34 import ufo_shield as _ufo

_R_CHANNELS: tuple[float, ...] = tuple(0.52 + 0.20 * (i / 31.0) for i in range(32))


def _clean_opt(val: float | None, fallback: float) -> float:
    return float(val) if (val is not None and math.isfinite(val)) else float(fallback)


@dataclass(slots=True)
class HelixMHDController:
    """Live 5-layer hybrid MHD controller operating strictly on estimated/noisy sensors."""

    puzzles: PuzzleConfig = field(default_factory=PuzzleConfig)
    limits: _ct.ActuatorLimits = field(default_factory=_ct.ActuatorLimits)
    delay_steps: int = 3; gamma_vde: float = 16.0; deterministic_fuel: bool = False; last_z_1step_pred: float = 0.0  # noqa: E702
    _ws: Layer0Workspace = field(init=False); _vcp: _lh.VcpBoozerTransfer = field(init=False)  # noqa: E702
    _sprt: _ca.SprtChannelMonitor = field(init=False); _ddca: _cd.DangerTheoryDDCA = field(init=False)  # noqa: E702
    _burn: BurningPlasmaObserver = field(init=False); _causal: _ca.CausalBivectorSurgery = field(init=False)  # noqa: E702
    _frac_pid: _fw.FractionalPID = field(init=False); _aspc: _fw.AspcDelayPredictor = field(init=False)  # noqa: E702
    _delay_est: _de.CoilDelayMMAE = field(init=False); _locator: _isl.InlineEceIslandLocator = field(init=False)  # noqa: E702
    _shield: _ss.ConformalCBFShield = field(init=False); _rt_env: _rt.RealTimeSafetyEnvelope = field(init=False)  # noqa: E702
    _knee: AdaptiveKneeGovernor = field(init=False); _z_pred_fifo: deque[float] = field(init=False)  # noqa: E702
    _prev_cmd: _ct.ActuatorCommand = field(default_factory=_ct.ActuatorCommand)
    _hist: list[float] = field(init=False)

    def __post_init__(self) -> None:
        self._ws, self._vcp = Layer0Workspace(), _lh.VcpBoozerTransfer()
        self._sprt = _ca.SprtChannelMonitor(sigma0=0.008, mu_fault=0.035, threshold=4.5)
        self._ddca, self._burn, self._causal = _cd.DangerTheoryDDCA(), BurningPlasmaObserver(), _ca.CausalBivectorSurgery()
        self._frac_pid = _fw.FractionalPID(kp=1.2, ki=3.5, kd=0.10)
        self._aspc = _fw.AspcDelayPredictor(n_delay_steps=self.delay_steps, gamma_unstable=self.gamma_vde)
        self._delay_est = _de.CoilDelayMMAE(nominal_delay=self.delay_steps)
        self._locator = _isl.InlineEceIslandLocator(r_channels_m=_R_CHANNELS)
        self._shield, self._knee = _ss.ConformalCBFShield(), AdaptiveKneeGovernor()
        self._rt_env = _rt.RealTimeSafetyEnvelope(deterministic_fuel=self.deterministic_fuel)
        self._z_pred_fifo = deque([0.0] * 5, maxlen=5)
        self._hist = [0.015, -1.0, 0.0, 0.0, 0.0, float(self.gamma_vde), 0.62, 0.0, 3.4, 0.72]

    @property
    def _prev_w21(self) -> float: return self._hist[0]  # noqa: E701
    @property
    def _prev_phi(self) -> float: return self._hist[7]  # noqa: E701

    def step(self, frame: _ct.DiagnosticFrame, dt_s: float = 0.002) -> tuple[_ct.ActuatorCommand, _ct.StepTelemetry]:
        t0_ns = time.perf_counter_ns()
        dt_s = float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else 0.002
        st = frame.state; st.validate(); self._rt_env.begin_step(st.time_s); h = self._hist  # noqa: E702
        g_ukf = min(h[5], 36.0)
        l0 = run_layer0_stage(frame, dt_s, self.puzzles, self._ws, self._vcp, self._sprt, self._ddca, h[0], h[1], h[2], h[3], h[6], self.last_z_1step_pred, g_ukf * g_ukf)
        h[0], h[1], h[2] = l0.w21_est, l0.p_rad_obs, l0.dprad_dt
        coil_i, q95_obs, fgw_obs = _clean_opt(frame.obs_coil_i_ka, h[3]), _clean_opt(frame.obs_q95, h[8]), _clean_opt(frame.obs_f_gw, h[9])
        h[3], h[8], h[9] = coil_i, q95_obs, fgw_obs
        ne_est = max(0.15, min(2.5, fgw_obs * (0.85 / 0.72)))
        if abs(l0.z_est) > 0.012 and dt_s > 1e-5:
            g2_obs = ((l0.vz_est - h[4]) / dt_s - 18.0 * coil_i) / l0.z_est
            if 100.0 < g2_obs < 18000.0:
                h[5] = max(14.0, min(120.0, 0.90 * h[5] + 0.10 * math.sqrt(g2_obs)))
        h[4] = l0.vz_est
        self._aspc.gamma_unstable = min(h[5], 45.0)
        d_est, sigma_d = self._delay_est.update(coil_i, dt_s)
        d_int = max(1, min(5, round(d_est)))
        self._shield.update_aci(l0.z_est - self._z_pred_fifo[-d_int])
        p_aux_prev = self._prev_cmd.p_nbi_mw + self._prev_cmd.p_ecrh_mw
        burn = self._burn.step(dt_s, l0.te_est, l0.te_est, ne_est, l0.beta_est, q95_obs, frame.neutron_rate_1e17, p_aux_prev, self._prev_cmd.delta_f_t, 1.55, self._prev_cmd.pellet_rate)
        g_boost = 1.0 + 0.035 * min(max(h[5] - 18.0, 0.0), 24.0)
        if self.puzzles.fractional_wall:
            z_pred, vz_pred = self._aspc.predict_unstable_state(l0.z_est, l0.vz_est, dt_s, b_gain=18.0, coil_i_now=coil_i, delay_steps=d_int)
            v_vde_raw = (-21000.0 * z_pred - 1850.0 * vz_pred) * g_boost - 360.0 * coil_i - 540.0 * self._frac_pid.step(z_pred, dt_s)
        else:
            z_pred, vz_pred = l0.z_est, l0.vz_est
            v_vde_raw = (-21000.0 * l0.z_est - 1850.0 * l0.vz_est) * g_boost - 360.0 * coil_i
        self._z_pred_fifo.append(z_pred)
        z_fc, vz_fc = l0.z_est, l0.vz_est
        if len(frame.obs_vec) >= 2 and len(frame.obs_mask) >= 2 and frame.obs_mask[0] and frame.obs_mask[1]:
            zo, vzo = frame.obs_vec[0], frame.obs_vec[1]
            if math.isfinite(zo) and math.isfinite(vzo) and abs(zo - z_fc) > 0.0025:
                w_fc = min((abs(zo - z_fc) - 0.0025) / 0.005, 0.90)
                z_fc, vz_fc = z_fc + w_fc * (zo - z_fc), vz_fc + w_fc * (vzo - vz_fc)
        self.last_z_1step_pred = z_fc + vz_fc * dt_s + 0.5 * ((h[5] * h[5]) * z_fc + 18.0 * coil_i) * (dt_s * dt_s)
        if self.puzzles.inline_ece_fadis and len(frame.inline_ece_kev) >= 4:
            loc = self._locator.locate(frame.inline_ece_kev, frame.mirnov_br_t, dt_s, l0.w21_est, l0.omega_est, ne_est, l0.dw_dt, tau_lat_s=(d_est + 1.0) * dt_s)
            r_s_est, fadis_d, phi_pred, omega_m = loc.r_s_m, loc.fadis_duty, loc.phi_o_point_rad, loc.omega_mode_rad_s
            h[6] = r_s_est
        else:
            r_s_est, fadis_d = 0.62, _isl.fadis_pwm_duty(0.62)
            if len(frame.mirnov_br_t) >= 4:
                phi_pred = _isl.kuramoto_phase_lock(frame.mirnov_br_t)[0]
                omega_m = max(-600.0, min(600.0, math.atan2(math.sin(phi_pred - h[7]), math.cos(phi_pred - h[7])) / max(dt_s, 1e-6)))
            else:
                omega_m = min(l0.omega_est * 25.0, 600.0)
                phi_pred = (((h[7] + omega_m * dt_s + math.pi) % (2.0 * math.pi)) - math.pi)
        h[7] = phi_pred
        phase_damp = max(0.0, math.cos(min(abs(omega_m) * dt_s * sigma_d, math.pi * 0.5)))
        w_alpha_val = 0.0 if self._burn.w_alpha_mj is None else self._burn.w_alpha_mj
        est = _ct.PlasmaState(st.time_s, 10.0, 5.3, l0.beta_est, q95_obs, 0.85, fgw_obs, l0.te_est, l0.te_est, ne_est, l0.omega_est, l0.z_est, l0.vz_est, l0.w21_est, 0.65 * l0.w21_est, r_s_est, phi_pred, w_alpha_val, 0.0, coil_i, 0.0, l0.p_rad_obs)
        nom, horizon = build_nominal_command(est, l0, burn, self.puzzles, self.limits, self._causal, self._knee, v_vde_raw, fadis_d, phi_pred, p_nbi_prev=self._prev_cmd.p_nbi_mw, phase_damp=phase_damp)
        cmd, v_hj, q_aci = self._shield.project_command(nom, est, z_pred, vz_pred, l0.chirikov, l0.ep_kappa, self.limits) if self.puzzles.hj_cbvf_aci else (nom, 0.5, 0.0)
        ufo_dec = _ufo.evaluate_ufo_reflex(cmd, est, self.limits, l0.sol_detected, frame.w_i_400nm, frame.rf_arc_burst, l0.dprad_dt, frame.wall_temp_k)
        if self.puzzles.ufo_shield:
            cmd = ufo_dec.command
        self._aspc.push_command(cmd.v_vde_v)
        self._delay_est.push_command(cmd.v_vde_v)
        final_cmd, fuel_us, rb = self._rt_env.finalize_command(cmd, self.limits, v_hj, max(l0.mcav, 1.0 - l0.ep_kappa, l0.ep3_proximity, l0.chirikov), None)
        self._prev_cmd = final_cmd
        lat_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        verdict = _ct.SafetyVerdict(v_hj >= 0.0 and not final_cmd.kill_switch_spi, v_hj, q_aci, l0.ep_kappa, l0.chirikov, l0.sheaf_energy, l0.mcav, ufo_dec.r_est_mm, ufo_dec.r_total_crit_mm, final_cmd.kill_switch_spi, fuel_us, rb)
        return final_cmd, _ct.StepTelemetry(st.time_s, lat_us, l0.ep_k, l0.ep_kappa, l0.h_loc_21, l0.chirikov, r_s_est, burn.k_burn, horizon, verdict)
