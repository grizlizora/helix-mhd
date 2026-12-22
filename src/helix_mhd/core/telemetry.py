"""Diagnostic frames (zero oracle fields), safety verdicts, and per-step telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from helix_mhd.core.contracts import PlasmaState


@dataclass(frozen=True, slots=True)
class DiagnosticFrame:
    """Observable sensor frame with real noise/NaN dropouts and zero oracle UFO fields."""

    state: PlasmaState
    obs_mask: tuple[bool, ...] = (True, True, True, True, True, True)
    obs_vec: tuple[float, ...] = ()
    mirnov_br_t: tuple[float, ...] = ()
    inline_ece_kev: tuple[float, ...] = ()
    te_window_kev: tuple[float, ...] = ()
    sheaf_w21_channels: tuple[float, ...] = ()
    w_i_400nm: float = 0.0
    rf_arc_burst: float = 0.0
    wall_temp_k: float = 1200.0
    neutron_rate_1e17: float = 1.0
    obs_p_rad_mw: float | None = None
    obs_q95: float | None = None
    obs_f_gw: float | None = None
    obs_coil_i_ka: float | None = None


@dataclass(frozen=True, slots=True)
class SafetyVerdict:
    """Formal safety shield verdict emitted on every control step."""

    viable: bool
    hj_value: float
    aci_quantile: float
    ep_kappa: float
    chirikov: float
    sheaf_energy: float
    mcav: float
    ufo_r_mm: float
    ufo_r_crit_mm: float
    kill_switch_spi: bool
    fuel_remaining_us: float
    rollback_triggered: bool = False


@dataclass(frozen=True, slots=True)
class StepTelemetry:
    """Per-step structured telemetry for atomic logging (K8) and MCP/serve outputs."""

    time_s: float
    latency_us: float
    ep_petermann_k: float
    ep_kappa: float
    local_helicity: float
    chirikov: float
    r_s_est_m: float
    burn_k: float
    horizon_steps: int
    verdict: SafetyVerdict
    extra: dict[str, Any] = field(default_factory=dict)
