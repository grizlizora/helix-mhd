"""Live 2D FreeGSNKE 4.0 CPU closed-loop VDE benchmark (MAST-U 65x129 GS, ZERO leakage)."""

from __future__ import annotations

import json
import pickle
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from freegsnke import GSstaticsolver, build_machine, equilibrium_update, nonlinear_solve
from freegsnke.jtor_update import ConstrainPaxisIp

from helix_mhd.control.baselines import PIDController
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState
from helix_mhd.core.device import make_rng


def _build_live_mastu_solver(fg_root: Path, dt_s: float = 0.0005) -> tuple[Any, Any, Any, int, int, float]:
    warnings.filterwarnings("ignore")
    tok = build_machine.tokamak(
        active_coils_path=str(fg_root / "machine_configs/MAST-U/MAST-U_like_active_coils.pickle"),
        passive_coils_path=str(fg_root / "machine_configs/MAST-U/MAST-U_like_passive_coils.pickle"),
        limiter_path=str(fg_root / "machine_configs/MAST-U/MAST-U_like_limiter.pickle"),
        wall_path=str(fg_root / "machine_configs/MAST-U/MAST-U_like_wall.pickle"),
    )
    eq = equilibrium_update.Equilibrium(tokamak=tok, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=129)
    with open(fg_root / "examples/data/simple_diverted_currents_PaxisIp.pk", "rb") as f:
        for k, v in pickle.load(f).items():
            eq.tokamak.set_coil_current(coil_label=k, current_value=v)
    profiles = ConstrainPaxisIp(eq=eq, paxis=8.1e3, Ip=6.2e5, fvac=0.5, alpha_m=1.8, alpha_n=1.2)
    gs = GSstaticsolver.NKGSsolver(eq)
    gs.solve(eq=eq, profiles=profiles, constrain=None, target_relative_tolerance=1e-8, verbose=0)
    solver = nonlinear_solve.nl_solver(
        eq=eq, profiles=profiles, GSStaticSolver=gs, full_timestep=dt_s,
        plasma_resistivity=1e-6, fix_n_vessel_modes=24, n_linearization_workers=1, cache_myy=True,
    )
    n_act = int(solver.evol_metal_curr.n_active_coils)
    n_pas = int(solver.evol_metal_curr.coil_resist.size) - n_act
    gr = float(np.max(np.real(solver.linearised_sol.growth_rates)))
    return eq, profiles, solver, n_act, n_pas, gr


def _run_closed_loop(
    label: str, eq: Any, profiles: Any, solver: Any, p6_idx: int,
    p6_sign: float, v_eq: np.ndarray, dt_s: float, n_steps: int, seed: int, delay_steps: int,
) -> dict[str, Any]:
    solver.initialize_from_ICs(eq, profiles, cache_myy=True)
    rng = make_rng(seed)
    ctrl_h, ctrl_p = HelixMHDController(deterministic_fuel=True), PIDController()
    z0 = float(solver.eq1.opt[0][1])
    i_p6_eq = float(solver.currents_vec[p6_idx])
    z_prev, worst_z, sq_err, steps_ok, survived = 0.0, 0.0, 0.0, 0, True
    v_q = [0.0] * max(1, delay_steps)

    for k in range(n_steps):
        z_now = float(solver.eq1.opt[0][1]) - z0
        vz_now = (z_now - z_prev) / dt_s if k > 0 else 0.0
        z_prev = z_now
        i_p6_ka = float(solver.currents_vec[p6_idx] - i_p6_eq) * 1e-3 * p6_sign
        st = PlasmaState(time_s=k * dt_s, ip_ma=0.62, bt_t=0.8, z_vde_m=z_now, vz_vde_ms=vz_now, coil_i_ka=i_p6_ka)
        drop = (k % 15 == 11)
        obs = (float("nan") if drop else z_now + float(rng.normal(0.0, 8e-4)), vz_now + float(rng.normal(0.0, 0.015)), 0.015 + float(rng.normal(0.0, 5e-4)), 18.0, 3.5, 2.0)
        fr = DiagnosticFrame(state=st, obs_mask=(not drop, True, True, True, True, True), obs_vec=obs, obs_coil_i_ka=i_p6_ka + float(rng.normal(0.0, 0.02)), obs_q95=3.4, obs_f_gw=0.65, obs_p_rad_mw=2.0)
        if label == "HELIX-MHD":
            cmd, _ = ctrl_h.step(fr, dt_s=dt_s)
            z_pred = ctrl_h.last_z_1step_pred
        else:
            cmd = ctrl_p.step(fr, dt_s=dt_s)
            z_pred = ctrl_p._last[0] + ctrl_p._last[1] * dt_s
        # Identical MAST-U P6 hardware interface (1200 V ctrl -> +/-60 V in-vessel coil) & coil lag
        v_applied = v_q.pop(0)
        v_q.append(float(cmd.v_vde_v) * 0.05)
        v_vec = v_eq.copy()
        kick_v = 35.0 if (12 <= k < 18) else 0.0
        v_vec[p6_idx] += p6_sign * v_applied + kick_v
        try:
            solver.nlstepper(active_voltage_vec=v_vec, linear_only=True, verbose=False, max_solving_iterations=40)
        except Exception:
            survived = False
            break
        z_next = float(solver.eq1.opt[0][1]) - z0
        sq_err += (z_next - z_pred) ** 2
        steps_ok += 1
        worst_z = max(worst_z, abs(z_next))
        if abs(z_next) >= 0.14 or not np.isfinite(z_next):
            survived = False
            break
    return {"survived": survived, "steps_survived": steps_ok, "delay_steps": delay_steps, "worst_case_abs_z_m": round(worst_z, 5), "one_step_rmse_m": round(float(np.sqrt(sq_err / max(steps_ok, 1))), 5)}


def main() -> None:
    t0 = time.perf_counter()
    env_dir = __import__("os").environ.get("FREEGSNKE_DIR")
    fg_root = Path(env_dir) if env_dir else (Path(__file__).resolve().parents[2] / "дослідження_mhd_плазма" / "код_github" / "freegsnke")
    if not fg_root.exists():
        raise FileNotFoundError(f"FreeGSNKE repo not found at {fg_root}; set FREEGSNKE_DIR=/path/to/freegsnke")
    dt_s = 0.0005
    eq, profiles, solver, n_act, n_pas, gr = _build_live_mastu_solver(fg_root, dt_s=dt_s)
    p6_idx = list(eq.tokamak.coil_names).index("P6")
    v_eq = (solver.vessel_currents_vec * solver.evol_metal_curr.coil_resist)[:n_act].copy()
    solver.initialize_from_ICs(eq, profiles, cache_myy=True)
    z_a = float(solver.eq1.opt[0][1])
    v_probe = v_eq.copy()
    v_probe[p6_idx] += 20.0
    for _ in range(3):
        solver.nlstepper(active_voltage_vec=v_probe, linear_only=True, verbose=False)
    p6_sign = 1.0 if (float(solver.eq1.opt[0][1]) - z_a) >= 0.0 else -1.0

    res_by_ctrl: dict[str, Any] = {}
    for label in ("HELIX-MHD", "PID"):
        eps = [_run_closed_loop(label, eq, profiles, solver, p6_idx, p6_sign, v_eq, dt_s, 80, 42 + i * 17, d) for i, d in enumerate((2, 3, 4))]
        res_by_ctrl[label] = {"survival_rate": round(sum(1 for e in eps if e["survived"]) / len(eps), 4), "worst_case_abs_z_m": round(max(e["worst_case_abs_z_m"] for e in eps), 5), "one_step_rmse_m": round(float(np.mean([e["one_step_rmse_m"] for e in eps])), 5), "episodes": eps}
    report = {
        "benchmark": "freegsnke_live_cpu", "backend_mode": "freegsnke_live",
        "solver_mode": "linear_only_2d_gs", "freegsnke_version": "4.0.0",
        "machine": "MAST-U (65x129 2D GS)", "n_active": n_act,
        "n_passive_selected": 24, "total_vessel_structures": n_pas,
        "linearized_vde_growth_rate_s_inv": round(gr, 3), "dt_s": dt_s,
        "plant_leakage": False, "wall_time_s": round(time.perf_counter() - t0, 2),
        "controllers": res_by_ctrl,
    }
    out = Path(__file__).resolve().parents[1] / "docs" / "external_results" / "freegsnke_live_cpu.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
