"""FreeGSNKE-compatible multi-mode passive-wall (SPARC 2 VS1 + 18 passive) VDE benchmark."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from helix_mhd.benchmarks.freegsnke_circuits import (
    MachineCircuitConfig,
    build_sparc_circuit_config,
)
from helix_mhd.control.baselines import PIDController
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState
from helix_mhd.core.device import make_rng


@dataclass(slots=True)
class MultiModeWallPlant:
    """2D free-boundary VDE circuit plant with 2 active VS1 + 18 passive vessel eddy modes."""

    seed: int = 42
    dt_s: float = 0.002
    gamma_vde: float = 24.0
    delay_steps: int = 2
    config: MachineCircuitConfig | None = None
    z_curr: float = 0.0
    vz_curr: float = 0.0
    coil_currents: np.ndarray = None  # type: ignore[assignment]
    _rng: np.random.Generator = None  # type: ignore[assignment]
    _cfg: MachineCircuitConfig = None  # type: ignore[assignment]
    _l_inv: np.ndarray = None  # type: ignore[assignment]
    _v_queue: deque[tuple[float, float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._rng = make_rng(self.seed)
        self._cfg = self.config if self.config is not None else build_sparc_circuit_config()
        n = self._cfg.n_active + self._cfg.n_passive
        self.coil_currents = np.zeros(n, dtype=np.float64)
        self._l_inv = np.linalg.inv(self._cfg.l_mat)
        self._v_queue = deque([(0.0, 0.0)] * max(1, self.delay_steps), maxlen=max(1, self.delay_steps))

    def step(self, coil_voltages_kv: np.ndarray, kick_vz: float = 0.0) -> tuple[float, float, bool]:
        v_u, v_l = self._v_queue[0]
        self._v_queue.append((float(coil_voltages_kv[0]), float(coil_voltages_kv[1])))
        rhs = -self._cfg.r_diag * self.coil_currents - self._cfg.m_zp * self.vz_curr
        rhs[0] += v_u
        rhs[1] += v_l
        di_dt = self._l_inv @ rhs
        self.coil_currents = np.clip(self.coil_currents + di_dt * self.dt_s, -45.0, 45.0)
        # Active VS1 coils drive vertical stabilization; passive wall currents oppose motion via Lenz law
        f_mag = float(np.dot(self._cfg.f_z_gain, self.coil_currents))
        acc = (self.gamma_vde * self.gamma_vde) * self.z_curr + f_mag
        self.vz_curr = float(self.vz_curr + kick_vz + acc * self.dt_s + self._rng.normal(0.0, 0.005))
        self.z_curr = float(self.z_curr + self.vz_curr * self.dt_s)
        return self.z_curr, self.vz_curr, abs(self.z_curr) >= 0.14


FreeGSNKECircuitPlant = MultiModeWallPlant


def run_freegsnke_benchmark(seed: int = 42, n_episodes: int = 8) -> dict[str, Any]:
    """Measure SPARC 18-passive VDE survival & zero-leakage 1-step RMSE (unknown delay & gamma)."""
    cfg = build_sparc_circuit_config()
    delays = (2, 3, 4)
    summary: dict[str, dict[str, float]] = {}
    for label in ("HELIX-MHD", "PID"):
        survived, rmse_list, worst_z = 0, [], 0.0
        for ep in range(n_episodes):
            gamma_ep = 22.0 + (16.0 * ep / max(n_episodes - 1, 1))
            delay_ep = delays[ep % len(delays)]
            plant = MultiModeWallPlant(seed=seed + ep * 13, gamma_vde=gamma_ep, delay_steps=delay_ep, config=cfg)
            # ZERO leakage of plant L, R, gamma_vde, or delay_steps into HelixMHDController!
            ctrl_h = HelixMHDController(deterministic_fuel=True)
            ctrl_p = PIDController()
            ep_ok, sq_err, n_steps = True, 0.0, 0
            for t_i in range(100):
                i_diff = float(plant.coil_currents[0] - plant.coil_currents[1])
                st = PlasmaState(time_s=t_i * plant.dt_s, z_vde_m=plant.z_curr, vz_vde_ms=plant.vz_curr, coil_i_ka=i_diff)
                mask = (t_i % 15 != 11, True, True, True, True, True)
                r_n = plant._rng.normal
                raw_obs = (
                    plant.z_curr + float(r_n(0.0, 1.0e-3)), plant.vz_curr + float(r_n(0.0, 0.015)),
                    max(0.0, st.w_21_m + float(r_n(0.0, 1e-3))), max(0.2, st.omega_rot_krad + float(r_n(0.0, 0.2))),
                    max(0.5, st.te_kev + float(r_n(0.0, 0.08))), max(0.2, st.beta_n + float(r_n(0.0, 0.02))),
                )
                noisy_obs = tuple(raw_obs[k] if mask[k] else float("nan") for k in range(6))
                frame = DiagnosticFrame(
                    state=st, obs_mask=mask, obs_vec=noisy_obs,
                    obs_coil_i_ka=i_diff + float(r_n(0.0, 0.05)), obs_q95=max(1.0, st.q95 + float(r_n(0.0, 0.02))),
                    obs_f_gw=max(0.1, st.f_gw + float(r_n(0.0, 0.01))), obs_p_rad_mw=max(0.5, st.p_rad_mw + float(r_n(0.0, 0.3))),
                )
                if label == "HELIX-MHD":
                    cmd, _ = ctrl_h.step(frame, dt_s=plant.dt_s)
                    z_pred = ctrl_h.last_z_1step_pred
                else:
                    cmd = ctrl_p.step(frame, dt_s=plant.dt_s)
                    z_pred = ctrl_p._last[0] + ctrl_p._last[1] * plant.dt_s
                v_v = cmd.v_vde_v
                z_new, _, hit = plant.step(np.array([v_v, -v_v]), kick_vz=0.42 if t_i == 18 else 0.0)
                sq_err += (z_new - z_pred) ** 2
                n_steps += 1
                worst_z = max(worst_z, abs(z_new))
                if hit:
                    ep_ok = False
                    break
            rmse_list.append(float(np.sqrt(sq_err / max(n_steps, 1))))
            if ep_ok:
                survived += 1
        summary[label] = {
            "closed_loop_survival_rate": round(survived / n_episodes, 4),
            "controller_1step_rmse_m": round(float(np.mean(rmse_list)), 5),
            "worst_case_abs_z_m": round(worst_z, 4),
        }
    return {
        "benchmark": "freegsnke_adapter",
        "backend_mode": "proxy",
        "machine_config": cfg.name,
        "seed": seed,
        "episodes": n_episodes,
        "gamma_leakage": False,
        "forecasting_to_feedback_gap": summary,
    }
