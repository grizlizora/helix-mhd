"""QARZITE-style deterministic RT envelope: CoW rollback, Bounded-Fuel, Dual-Clock resync."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from helix_mhd.core.adaptive_stats import RobustWindowStats, ThreeFactorHysteresis
from helix_mhd.core.contracts import ActuatorCommand, ActuatorLimits
from helix_mhd.layer34.rust_ffi import (
    fast_cbf_project_1d,
    fast_cow_step_ok,
    fast_ep2_kappa,
    rust_kernel_loaded,
)


@dataclass(slots=True)
class CoWSnapshot:
    """O(Delta) Copy-on-Write speculative snapshot storing only modified scalar keys."""

    base: dict[str, float]
    delta: dict[str, float] = field(default_factory=dict)

    def write(self, key: str, value: float) -> None:
        self.delta[key] = float(value)

    def commit(self) -> dict[str, float]:
        self.base.update(self.delta)
        self.delta.clear()
        return self.base

    def rollback(self) -> dict[str, float]:
        self.delta.clear()
        return self.base


@dataclass(slots=True)
class RealTimeSafetyEnvelope:
    """Bounded-Fuel (1 ms), Dual-Clock Ratchet with forward-jump resync, adaptive hysteresis."""

    fuel_budget_us: float = 1000.0
    max_ptp_jump_s: float = 0.05
    deterministic_fuel: bool = False
    _last_sim_t: float = -1.0
    _last_mono_ns: int = 0
    _step_start_ns: int = 0
    _ratchet_ok: bool = True
    _safe_cmd: ActuatorCommand = field(default_factory=lambda: ActuatorCommand(p_nbi_mw=0.0))
    hysteresis: ThreeFactorHysteresis = field(default_factory=ThreeFactorHysteresis)
    _risk_stats: RobustWindowStats = field(default_factory=lambda: RobustWindowStats(maxlen=16, floor=0.08))

    def begin_step(self, sim_time_s: float) -> bool:
        """Start Bounded-Fuel timer and verify Dual-Clock Ratchet (resyncs on forward jump)."""
        now_ns = time.perf_counter_ns()
        self._step_start_ns = now_ns
        if not math.isfinite(sim_time_s):
            self._ratchet_ok = False
            return False
        ratchet_ok = True
        if self._last_sim_t >= 0.0:
            dt_sim = sim_time_s - self._last_sim_t
            if dt_sim < -1e-9:
                ratchet_ok = False  # backward clock jump: reject without updating _last_sim_t
            elif dt_sim > self.max_ptp_jump_s:
                # Forward PTP step jump: trigger 1-step rollback AND resync _last_sim_t so it recovers
                ratchet_ok = False
                self._last_sim_t = sim_time_s
        if ratchet_ok:
            self._last_sim_t = sim_time_s
        self._ratchet_ok = ratchet_ok
        self._last_mono_ns = now_ns
        return ratchet_ok

    def fuel_remaining_us(self) -> float:
        elapsed_us = (time.perf_counter_ns() - self._step_start_ns) / 1000.0
        return float(self.fuel_budget_us - elapsed_us)

    def finalize_command(
        self,
        candidate: ActuatorCommand,
        limits: ActuatorLimits,
        hj_value: float,
        risk_score: float,
        cow: CoWSnapshot | None = None,
    ) -> tuple[ActuatorCommand, float, bool]:
        """Enforce Dual-Clock Ratchet, Rust Bounded-Fuel CoW rollback, adaptive hysteresis, SPI."""
        elapsed_us = (time.perf_counter_ns() - self._step_start_ns) / 1000.0
        rem_us = self.fuel_budget_us - elapsed_us
        check_us = 0.0 if self.deterministic_fuel else elapsed_us
        gate = fast_cow_step_ok(check_us, self.fuel_budget_us, hj_value)
        kill = candidate.kill_switch_spi or (gate == -1)
        rolled_back = False
        if ((gate == 0) or (not self._ratchet_ok)) and not kill:
            if cow is not None:
                cow.rollback()
            rolled_back = True
            out = self._safe_cmd.clamp(limits)
        else:
            # Single median_and_mad pass; skip sort when risk_score is strictly below min dyn_thresh (0.35)
            self._risk_stats.push(risk_score)
            if risk_score < 0.35 and not self.hysteresis.active:
                alert = self.hysteresis.update(risk_score, threshold=0.35)
            else:
                med, mad = self._risk_stats.median_and_mad()
                dt_raw = med + 2.0 * mad
                dyn_thresh = 0.35 if dt_raw < 0.35 else (0.75 if dt_raw > 0.75 else dt_raw)
                alert = self.hysteresis.update(risk_score, threshold=dyn_thresh)
            if (not alert or candidate.p_ecrh_mw >= 10.0) and kill == candidate.kill_switch_spi:
                out = candidate
            else:
                out = ActuatorCommand(
                    v_vde_v=candidate.v_vde_v, v_rwm_v=candidate.v_rwm_v,
                    p_ecrh_mw=max(candidate.p_ecrh_mw, 10.0 if alert else candidate.p_ecrh_mw),
                    ecrh_fadis_duty=candidate.ecrh_fadis_duty, p_nbi_mw=candidate.p_nbi_mw,
                    nbi_torque_frac=candidate.nbi_torque_frac, delta_f_t=candidate.delta_f_t,
                    pellet_rate=candidate.pellet_rate, trigger_hl_screen=candidate.trigger_hl_screen,
                    kill_switch_spi=kill,
                ).clamp(limits)
            if cow is not None:
                cow.commit()
            self._safe_cmd = out
        return out, rem_us, rolled_back


__all__ = [
    "CoWSnapshot",
    "RealTimeSafetyEnvelope",
    "fast_cbf_project_1d",
    "fast_cow_step_ok",
    "fast_ep2_kappa",
    "rust_kernel_loaded",
]
