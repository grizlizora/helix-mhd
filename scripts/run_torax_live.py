"""Live 1D JAX TORAX 2.0 CPU probe: W-collapse + healthy ITER H-mode negative control."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torax
from torax.tests.test_data import (
    test_iterhybrid_predictor_corrector,
    test_iterhybrid_radiation_collapse,
)

from helix_mhd.control.baselines import PIDController
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState


def _eval_torax_scenario(cfg_dict: dict[str, Any], name: str) -> dict[str, Any]:
    cfg = torax.ToraxConfig.from_dict(cfg_dict)
    sh = torax.run_simulation(cfg, progress_bar=False)
    dt_xr = sh.simulation_output_to_xr()
    times = np.asarray(dt_xr.time.values, dtype=np.float64)
    te_core = np.asarray(dt_xr.profiles["T_e"].values[:, 0], dtype=np.float64)
    ti_core = np.asarray(dt_xr.profiles["T_i"].values[:, 0], dtype=np.float64)
    sc, pr = dt_xr.scalars, dt_xr.profiles
    ne_arr = sc["n_e_line_avg"].values if "n_e_line_avg" in sc else pr["n_e"].values[:, 0]
    ne_line = np.asarray(ne_arr, dtype=np.float64) * 1e-20
    fgw_arr = np.asarray(sc["f_GW_n_e_line_avg"].values, dtype=np.float64) if "f_GW_n_e_line_avg" in sc else np.minimum(ne_line / 0.85, 1.5)
    q95_arr = np.asarray(sc["q95"].values, dtype=np.float64) if "q95" in sc else np.asarray(pr["q"].values[:, -1], dtype=np.float64)
    bn_arr = np.asarray(sc["beta_N"].values, dtype=np.float64) if "beta_N" in sc else np.full(times.size, 1.8)
    ip_arr = sc["I_p"].values if "I_p" in sc else (pr["Ip_profile"].values[:, -1] if "Ip_profile" in pr else np.full(times.size, 10.5e6))
    prad_key = "P_impurity_radiation_e" if "P_impurity_radiation_e" in sc else next((k for k in sc.data_vars if "rad" in str(k).lower()), None)
    ip_ma = np.asarray(ip_arr, dtype=np.float64) * 1e-6
    p_rad_mw = np.abs(np.asarray(sc[prad_key].values, dtype=np.float64)) * 1e-6 if prad_key else np.full(times.size, 20.0)

    ctrl_h, ctrl_p = HelixMHDController(deterministic_fuel=True), PIDController()
    h_warn: float | None = None
    h_spi: float | None = None
    p_spi: float | None = None
    prev_t = float(times[0]) if times.size else 0.0
    for i in range(times.size):
        t_i = float(times[i])
        dt_s, prev_t = max(t_i - prev_t, 0.002), t_i
        te_i, ti_i = max(float(te_core[i]), 0.05), max(float(ti_core[i]), 0.05)
        ne_i, fgw_i = max(float(ne_line[i]), 0.1), max(float(fgw_arr[i]), 0.1)
        q_i, bn_i = max(float(q95_arr[i]), 1.1), max(float(bn_arr[i]), 0.2)
        ip_i, pr_i = max(float(ip_ma[i]), 0.2), max(float(p_rad_mw[i]), 0.5)
        st = PlasmaState(time_s=t_i, ip_ma=ip_i, bt_t=5.3, beta_n=bn_i, q95=q_i, f_gw=fgw_i, te_kev=te_i, ti_kev=ti_i, ne_1e20=ne_i, p_rad_mw=pr_i)
        fr = DiagnosticFrame(state=st, obs_mask=(True,) * 6, obs_vec=(0.0, 0.0, 0.015, 18.0, te_i, bn_i), obs_p_rad_mw=pr_i, obs_q95=q_i, obs_f_gw=fgw_i, obs_coil_i_ka=0.0)
        cmd_h, tel_h = ctrl_h.step(fr, dt_s=dt_s)
        cmd_p = ctrl_p.step(fr, dt_s=dt_s)
        if h_warn is None and (cmd_h.p_ecrh_mw >= 15.0 or not tel_h.verdict.viable):
            h_warn = t_i
        if h_spi is None and cmd_h.kill_switch_spi:
            h_spi = t_i
        if p_spi is None and cmd_p.kill_switch_spi:
            p_spi = t_i
    t_end = float(times[-1]) if times.size else 0.0
    return {
        "scenario": name, "sim_error": str(sh.sim_error), "n_steps": int(times.size),
        "t_end_s": round(t_end, 4),
        "te_core_initial_kev": round(float(te_core[0]) if te_core.size else 0.0, 3),
        "te_core_final_kev": round(float(te_core[-1]) if te_core.size else 0.0, 4),
        "p_rad_initial_mw": round(float(p_rad_mw[0]) if p_rad_mw.size else 0.0, 2),
        "max_p_rad_mw": round(float(np.max(p_rad_mw)) if p_rad_mw.size else 0.0, 2),
        "helix_warning_time_s": round(h_warn, 4) if h_warn is not None else None,
        "helix_spi_time_s": round(h_spi, 4) if h_spi is not None else None,
        "pid_spi_time_s": round(p_spi, 4) if p_spi is not None else None,
        "warning_lead_before_end_ms": round((t_end - h_warn) * 1000.0, 1) if h_warn is not None else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    collapse_cfg = copy.deepcopy(test_iterhybrid_radiation_collapse.CONFIG)
    healthy_cfg = copy.deepcopy(test_iterhybrid_predictor_corrector.CONFIG)
    healthy_cfg["time_step_calculator"] = copy.deepcopy(collapse_cfg.get("time_step_calculator", {"calculator_type": "fixed"}))
    collapse = _eval_torax_scenario(collapse_cfg, "iterhybrid_radiation_collapse (mavrin_fit W-collapse)")
    healthy = _eval_torax_scenario(healthy_cfg, "iterhybrid_predictor_corrector (healthy ITER H-mode)")
    report: dict[str, Any] = {
        "benchmark": "torax_live_cpu", "backend_mode": "torax_live", "torax_version": torax.__version__,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "radiation_collapse": collapse,
        "healthy_negative_control": healthy,
        "false_alarm_on_healthy_control": healthy["helix_spi_time_s"] is not None or healthy["helix_warning_time_s"] is not None,
    }
    out = Path(__file__).resolve().parents[1] / "docs" / "external_results" / "torax_live_cpu.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
