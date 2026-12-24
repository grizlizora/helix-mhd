"""Closed-loop Gymnasium adapter compatible with DeepMind TORAX & Gym-TORAX (ITER/SPARC)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import numpy as np

from helix_mhd.control.baselines import PIDController
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState
from helix_mhd.core.device import make_rng
from helix_mhd.layer1.burning_plasma import bosch_hale_dt_reactivity, spitzer_slowing_down_time

GYMTORAX_ACTIONS: tuple[str, ...] = ("IpAction", "EcrhAction", "NbiAction", "PelletAction", "GasPuffAction")


@dataclass(slots=True)
class ToraxGymAdapter:
    """Gymnasium-compatible reset/step wrapper mirroring gymtorax ITER/SPARC transport."""

    scenario: str = "iter_rampdown"
    seed: int = 42
    dt_s: float = 0.01
    _step_idx: int = 0
    _state: PlasmaState = PlasmaState()
    _rng: np.random.Generator = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._rng = make_rng(self.seed)

    @property
    def live_torax_installed(self) -> bool:
        return importlib.util.find_spec("torax") is not None

    @property
    def backend_mode(self) -> str:
        return "proxy"

    @property
    def observation_space(self) -> dict[str, tuple[float, float]]:
        return {"ip_ma": (2.5, 16.0), "q95": (1.8, 7.5), "f_gw": (0.2, 1.3), "beta_n": (0.3, 4.5), "w_21_m": (0.0, 0.18)}

    @property
    def action_space(self) -> dict[str, tuple[float, float]]:
        return {"IpAction": (2.5, 16.0), "EcrhAction": (0.0, 20.0), "NbiAction": (0.0, 33.0), "PelletAction": (0.0, 5.0), "GasPuffAction": (0.0, 5.0)}

    def reset(self, seed: int | None = None) -> tuple[dict[str, float], dict[str, Any]]:
        if seed is not None:
            self.seed = seed
        self._rng, self._step_idx = make_rng(self.seed), 0
        if self.scenario == "sparc_burn":
            self._state = PlasmaState(ip_ma=8.7, bt_t=12.2, beta_n=2.0, q95=3.2, te_kev=15.0, ti_kev=14.5, ne_1e20=1.8, w_alpha_mj=14.0)
        else:
            self._state = PlasmaState(ip_ma=15.0, bt_t=5.3, beta_n=2.1, q95=3.1, te_kev=13.0, ti_kev=12.5, ne_1e20=0.95, w_alpha_mj=22.0)
        return self._state.to_dict(), {"scenario": self.scenario, "backend_mode": self.backend_mode}

    def step(self, action: dict[str, float]) -> tuple[dict[str, float], float, bool, bool, dict[str, Any]]:
        """Execute gymtorax-named action dict with natural ramp-down physics (zero override)."""
        self._step_idx += 1
        st = self._state
        ip_ref = max(st.ip_ma - (0.06 if self.scenario == "iter_rampdown" else 0.0), 4.0)
        ip_new = float(np.clip(st.ip_ma + 0.25 * (float(action.get("IpAction", ip_ref)) - st.ip_ma), 2.5, 16.0))
        p_ecrh = float(np.clip(action.get("EcrhAction", 8.0), 0.0, 20.0))
        p_nbi = float(np.clip(action.get("NbiAction", 12.0), 0.0, 33.0))
        pellet = float(np.clip(action.get("PelletAction", 0.35), 0.0, 5.0))
        gas_puff = float(np.clip(action.get("GasPuffAction", 0.15), 0.0, 5.0))
        sv = bosch_hale_dt_reactivity(st.ti_kev)
        tau_sd = spitzer_slowing_down_time(st.te_kev, st.ne_1e20)
        p_alpha = st.w_alpha_mj / max(tau_sd, 0.05)
        w_alpha = float(max(0.0, st.w_alpha_mj + (0.25 * (st.ne_1e20**2) * (sv / 1e-22) * 18.0 - p_alpha) * self.dt_s))
        te_new = float(np.clip(st.te_kev + 0.05 * (p_ecrh + p_nbi + p_alpha - 2.9 * st.te_kev) * self.dt_s, 0.5, 30.0))
        ti_new = float(np.clip(st.ti_kev + 0.048 * (p_nbi + p_alpha - 2.7 * st.ti_kev) * self.dt_s, 0.5, 30.0))
        # All state rates consistently scaled by dt_s (including GasPuffAction fueling)
        ip_ratio = st.ip_ma / max(ip_new, 0.5)
        df_gw = (1.5 * (ip_ratio - 1.0) - 0.65 * st.f_gw + 0.55 * pellet + 0.35 * gas_puff) * self.dt_s
        f_gw_new = float(np.clip(st.f_gw + df_gw, 0.2, 1.3))
        q95_new = float(np.clip(st.q95 * (ip_ratio**0.35), 1.8, 7.5))
        beta_new = float(np.clip(st.beta_n + 2.5 * ((te_new + ti_new) / 24.0 - st.beta_n / 2.1) * self.dt_s, 0.3, 4.5))
        w21_new = float(np.clip(st.w_21_m + (0.018 * max(beta_new - 2.1, 0.0) - 0.0022 * p_ecrh) * self.dt_s, 0.003, 0.18))
        li_new = st.li + 1.2 * max(st.ip_ma - ip_new, 0.0) * self.dt_s
        self._state = PlasmaState(
            st.time_s + self.dt_s, ip_new, st.bt_t, beta_new, q95_new, li_new,
            f_gw_new, te_new, ti_new, st.ne_1e20, st.omega_rot_krad, 0.0, 0.0, w21_new, st.w_32_m,
            st.r_s_m, st.phi_mode_rad, w_alpha, st.w_imp_frac, st.coil_i_ka, st.wall_eddy_ka, st.p_rad_mw,
        )
        term = bool(f_gw_new >= 1.05 or q95_new <= 2.0 or w21_new >= 0.12)
        reward = -10.0 if term else float(1.0 - 0.4 * abs(f_gw_new - 0.72) - 2.5 * w21_new)
        return self._state.to_dict(), reward, term, self._step_idx >= 80, {"q95": q95_new, "f_gw": f_gw_new}


def _eval_torax_controller(scenario: str, seed: int, use_helix: bool) -> dict[str, Any]:
    env = ToraxGymAdapter(scenario=scenario, seed=seed)
    obs, _ = env.reset(seed=seed)
    ctrl_h, ctrl_p = HelixMHDController(deterministic_fuel=True), PIDController()
    total_r, survived = 0.0, True
    for i in range(80):
        st, r_n = env._state, env._rng.normal
        mask = (True, True, i % 15 != 7, True, True, i % 19 != 5)
        raw = (
            st.z_vde_m + float(r_n(0.0, 8e-4)), st.vz_vde_ms + float(r_n(0.0, 0.01)),
            max(0.0, st.w_21_m + float(r_n(0.0, 1e-3))), max(0.2, st.omega_rot_krad + float(r_n(0.0, 0.2))),
            max(0.5, st.te_kev + float(r_n(0.0, 0.08))), max(0.2, st.beta_n + float(r_n(0.0, 0.02))),
        )
        frame = DiagnosticFrame(
            state=st, obs_mask=mask, obs_vec=tuple(raw[k] if mask[k] else float("nan") for k in range(6)),
            obs_q95=max(1.0, st.q95 + float(r_n(0.0, 0.02))), obs_f_gw=max(0.1, st.f_gw + float(r_n(0.0, 0.01))),
            obs_p_rad_mw=max(0.5, st.p_rad_mw + float(r_n(0.0, 0.3))), obs_coil_i_ka=st.coil_i_ka + float(r_n(0.0, 0.05)),
        )
        cmd = ctrl_h.step(frame, dt_s=env.dt_s)[0] if use_helix else ctrl_p.step(frame, dt_s=env.dt_s)
        obs, r, term, trunc, _ = env.step({"EcrhAction": cmd.p_ecrh_mw, "NbiAction": cmd.p_nbi_mw, "PelletAction": cmd.pellet_rate})
        total_r += r
        if term:
            survived = False
            break
        if trunc:
            break
    return {
        "survived": survived, "final_ip_ma": round(obs["ip_ma"], 3),
        "final_q95": round(obs["q95"], 3), "final_f_gw": round(obs["f_gw"], 3),
        "cumulative_reward": round(total_r, 3),
    }


def run_torax_benchmark(seed: int = 42) -> dict[str, Any]:
    """Compare HELIX-MHD vs PID on ITER ramp-down and SPARC burn transport scenarios."""
    scenarios = {
        sc: {"HELIX-MHD": _eval_torax_controller(sc, seed, True), "PID": _eval_torax_controller(sc, seed, False)}
        for sc in ("iter_rampdown", "sparc_burn")
    }
    return {"benchmark": "torax_adapter", "backend_mode": "proxy", "seed": seed, "actions_contract": list(GYMTORAX_ACTIONS), "scenarios": scenarios}
