"""Full round-trip IMAS/IDS mapper, MDSplus/Xarray loader, and Gymnasium wrapper."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from helix_mhd.core.contracts import ActuatorCommand, DiagnosticFrame, PlasmaState
from helix_mhd.sim.coupled_5loop import CoupledFiveLoopPlant
from helix_mhd.sim.scenarios import ScenarioConfig, get_scenario_suite


def plasma_state_to_imas_ids(state: PlasmaState) -> dict[str, Any]:
    """Export full PlasmaState into IMAS/IDS-aligned dictionary (lossless round-trip)."""
    return {
        "ids_properties": {"homogeneous_time": 1, "provider": "helix-mhd"},
        "time": [state.time_s],
        "equilibrium": {
            "global_quantities": {
                "ip": state.ip_ma * 1e6, "beta_normal": state.beta_n, "q_95": state.q95,
                "li_3": state.li, "magnetic_axis_z": state.z_vde_m, "magnetic_axis_vz": state.vz_vde_ms,
            },
            "vacuum_toroidal_field": {"b0": state.bt_t},
        },
        "pf_active": {"coil_i_ka": state.coil_i_ka, "wall_eddy_ka": state.wall_eddy_ka},
        "core_profiles": {
            "te_core_ev": state.te_kev * 1e3, "ti_core_ev": state.ti_kev * 1e3,
            "ne_core_m3": state.ne_1e20 * 1e20, "greenwald_fraction": state.f_gw,
            "rotation_krad_s": state.omega_rot_krad,
        },
        "mhd_linear": {
            "w_21_m": state.w_21_m, "w_32_m": state.w_32_m, "r_s_m": state.r_s_m,
            "phi_mode_rad": state.phi_mode_rad, "w_alpha_mj": state.w_alpha_mj,
            "w_imp_frac": state.w_imp_frac, "p_rad_mw": state.p_rad_mw,
        },
    }


def imas_ids_to_plasma_state(ids: dict[str, Any]) -> PlasmaState:
    """Parse complete or partial IMAS/IDS dictionary into a validated PlasmaState."""
    eq_root = ids.get("equilibrium") or {}
    eq, bt_blk = eq_root.get("global_quantities") or {}, eq_root.get("vacuum_toroidal_field") or {}
    cp, mhd, pf = ids.get("core_profiles") or {}, ids.get("mhd_linear") or {}, ids.get("pf_active") or {}
    raw_t = ids.get("time")
    if isinstance(raw_t, (list, tuple, np.ndarray)):
        t0 = float(raw_t[0]) if len(raw_t) > 0 else 0.0
    else:
        t0 = 0.0 if raw_t is None else float(raw_t)
    st = PlasmaState(
        time_s=t0, ip_ma=float(eq.get("ip", 12.0e6)) * 1e-6, bt_t=float(bt_blk.get("b0", 5.3)),
        beta_n=float(eq.get("beta_normal", 2.4)), q95=float(eq.get("q_95", 3.1)),
        li=float(eq.get("li_3", 0.95)), f_gw=float(cp.get("greenwald_fraction", 0.72)),
        te_kev=float(cp.get("te_core_ev", 14.0e3)) * 1e-3, ti_kev=float(cp.get("ti_core_ev", 13.5e3)) * 1e-3,
        ne_1e20=float(cp.get("ne_core_m3", 0.85e20)) * 1e-20, omega_rot_krad=float(cp.get("rotation_krad_s", 28.0)),
        z_vde_m=float(eq.get("magnetic_axis_z", 0.0)), vz_vde_ms=float(eq.get("magnetic_axis_vz", 0.0)),
        w_21_m=float(mhd.get("w_21_m", 0.015)), w_32_m=float(mhd.get("w_32_m", 0.010)),
        r_s_m=float(mhd.get("r_s_m", 0.62)), phi_mode_rad=float(mhd.get("phi_mode_rad", 0.0)),
        w_alpha_mj=float(mhd.get("w_alpha_mj", 18.0)), w_imp_frac=float(mhd.get("w_imp_frac", 1e-5)),
        coil_i_ka=float(pf.get("coil_i_ka", 0.0)), wall_eddy_ka=float(pf.get("wall_eddy_ka", 0.0)),
        p_rad_mw=float(mhd.get("p_rad_mw", 12.0)),
    )
    st.validate()
    return st


def load_mdsplus_xarray_mapping(tree_signals: dict[str, np.ndarray], index: int = 0) -> PlasmaState:
    """Convert MDSplus / Xarray 1-D arrays or 0-D scalars into a validated PlasmaState."""
    defaults = PlasmaState().to_dict()
    parsed: dict[str, float] = {}
    for key, default in defaults.items():
        arr = tree_signals.get("time" if key == "time_s" and "time" in tree_signals else key)
        if arr is None:
            parsed[key] = default
        else:
            np_arr = np.asarray(arr)
            parsed[key] = float(np_arr.item()) if np_arr.ndim == 0 else float(np_arr[index])
    st = PlasmaState(**parsed)
    st.validate()
    return st


class HelixGymEnv:
    """Gymnasium-compatible environment supporting dict, ActuatorCommand, and np.ndarray actions."""

    def __init__(self, scenario_name: str = "high_beta_rwtm", seed: int = 42) -> None:
        self.scenario: ScenarioConfig = get_scenario_suite()[scenario_name]
        self.seed = seed
        self._plant = CoupledFiveLoopPlant(self.scenario, seed=seed)
        self._step_i = 0

    @property
    def observation_space(self) -> dict[str, tuple[float, float]]:
        return {k: (-1e4, 1e4) for k in PlasmaState.__dataclass_fields__}

    @property
    def action_space(self) -> dict[str, tuple[float, float]]:
        lim = self._plant.limits
        return {"v_vde_v": (-lim.v_vde_max_v, lim.v_vde_max_v), "v_rwm_v": (-lim.v_rwm_max_v, lim.v_rwm_max_v), "p_ecrh_mw": (0.0, lim.p_ecrh_max_mw), "p_nbi_mw": (0.0, lim.p_nbi_max_mw)}

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, float], dict[str, Any]]:
        if seed is not None:
            self.seed = seed
        if options and "scenario" in options:
            self.scenario = get_scenario_suite()[str(options["scenario"])]
        self._plant = CoupledFiveLoopPlant(self.scenario, seed=self.seed)
        self._step_i = 0
        return self._plant.state.to_dict(), {"scenario": self.scenario.name}

    def step(
        self, action: ActuatorCommand | dict[str, Any] | np.ndarray
    ) -> tuple[dict[str, float], float, bool, bool, dict[str, Any]]:
        if isinstance(action, ActuatorCommand):
            cmd = action
        elif isinstance(action, np.ndarray):
            vec = np.asarray(action, dtype=np.float64).ravel()
            if vec.size != 4:
                raise ValueError(f"Expected 4 action values, got {vec.size}")
            cmd = ActuatorCommand(v_vde_v=float(vec[0]), v_rwm_v=float(vec[1]), p_ecrh_mw=float(vec[2]), p_nbi_mw=float(vec[3]))
        else:
            cmd = ActuatorCommand(**action)
        self._step_i += 1
        out = self._plant.step(cmd)
        reward = -20.0 if out.disrupted else float(1.0 - 5.0 * abs(out.state.z_vde_m) - 6.0 * out.state.w_21_m)
        return out.state.to_dict(), reward, out.disrupted or out.spi_triggered, self._step_i >= self.scenario.steps, {"cause": out.disruption_cause}

    def diagnostic_frame(self) -> DiagnosticFrame:
        return self._plant.make_diagnostic_frame()

    def command_to_dict(self, cmd: ActuatorCommand) -> dict[str, Any]:
        return asdict(cmd)
