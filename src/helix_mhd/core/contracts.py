"""Canonical IMAS/IDS-compatible plasma state and actuator contracts."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from helix_mhd.core.telemetry import DiagnosticFrame, SafetyVerdict, StepTelemetry


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite contract field '{name}': {value!r}")


@dataclass(frozen=True, slots=True)
class PlasmaState:
    """Canonical physical plasma state vector (FP64 scalars, IMAS/IDS aligned)."""

    time_s: float = 0.0
    ip_ma: float = 10.0
    bt_t: float = 5.3
    beta_n: float = 2.2
    q95: float = 3.4
    li: float = 0.85
    f_gw: float = 0.72
    te_kev: float = 12.0
    ti_kev: float = 11.5
    ne_1e20: float = 0.85
    omega_rot_krad: float = 18.0
    z_vde_m: float = 0.0
    vz_vde_ms: float = 0.0
    w_21_m: float = 0.015
    w_32_m: float = 0.010
    r_s_m: float = 0.62
    phi_mode_rad: float = 0.0
    w_alpha_mj: float = 18.0
    w_imp_frac: float = 1e-5
    coil_i_ka: float = 0.0
    wall_eddy_ka: float = 0.0
    p_rad_mw: float = 12.0

    def validate(self) -> None:
        # Fast direct sum finiteness check (IEEE-754: any NaN/Inf makes sum non-finite!)
        s_all = (
            self.time_s + self.ip_ma + self.bt_t + self.beta_n + self.q95 + self.li + self.f_gw
            + self.te_kev + self.ti_kev + self.ne_1e20 + self.omega_rot_krad + self.z_vde_m
            + self.vz_vde_ms + self.w_21_m + self.w_32_m + self.r_s_m + self.phi_mode_rad
            + self.w_alpha_mj + self.w_imp_frac + self.coil_i_ka + self.wall_eddy_ka + self.p_rad_mw
        )
        if not math.isfinite(s_all):
            raise ValueError("Non-finite PlasmaState field")
        if self.ip_ma <= 0.0 or self.bt_t <= 0.0 or self.q95 <= 0.5:
            raise ValueError("Invalid equilibrium bounds: ip_ma, bt_t > 0 and q95 > 0.5 required")
        if self.te_kev <= 0.0 or self.ti_kev <= 0.0 or self.ne_1e20 <= 0.0:
            raise ValueError("Temperatures and density must be strictly positive")
        if self.w_21_m < 0.0 or self.w_32_m < 0.0 or self.w_imp_frac < 0.0:
            raise ValueError("Island widths and impurity fraction must be non-negative")

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True, slots=True)
class ActuatorLimits:
    """Physical actuator hardware bounds (coils, ECRH/ECCD, NBI, pellets)."""

    v_vde_max_v: float = 1200.0
    v_rwm_max_v: float = 600.0
    p_ecrh_max_mw: float = 20.0
    p_nbi_max_mw: float = 33.0
    delta_f_t_max: float = 0.35
    pellet_max_rate: float = 5.0
    coil_i_max_ka: float = 45.0


@dataclass(frozen=True, slots=True)
class ActuatorCommand:
    """Bounded control command issued at each sub-ms PCS cycle."""

    v_vde_v: float = 0.0
    v_rwm_v: float = 0.0
    p_ecrh_mw: float = 2.0
    ecrh_fadis_duty: float = 0.5
    p_nbi_mw: float = 15.0
    nbi_torque_frac: float = 0.6
    delta_f_t: float = 0.0
    pellet_rate: float = 0.5
    trigger_hl_screen: bool = False
    kill_switch_spi: bool = False

    def clamp(self, limits: ActuatorLimits) -> ActuatorCommand:
        vv, vr, pe, fd = self.v_vde_v, self.v_rwm_v, self.p_ecrh_mw, self.ecrh_fadis_duty
        pn, nt, df, pr = self.p_nbi_mw, self.nbi_torque_frac, self.delta_f_t, self.pellet_rate
        if not math.isfinite(vv + vr + pe + fd + pn + nt + df + pr):
            raise ValueError("Non-finite ActuatorCommand field")
        mv, mr, me = limits.v_vde_max_v, limits.v_rwm_max_v, limits.p_ecrh_max_mw
        mn, md, mp = limits.p_nbi_max_mw, limits.delta_f_t_max, limits.pellet_max_rate
        if (
            -mv <= vv <= mv and -mr <= vr <= mr and 0.0 <= pe <= me and 0.0 <= fd <= 1.0
            and 0.0 <= pn <= mn and 0.0 <= nt <= 1.0 and -md <= df <= md and 0.0 <= pr <= mp
        ):
            return self
        return ActuatorCommand(
            v_vde_v=-mv if vv < -mv else (mv if vv > mv else vv),
            v_rwm_v=-mr if vr < -mr else (mr if vr > mr else vr),
            p_ecrh_mw=0.0 if pe < 0.0 else (me if pe > me else pe),
            ecrh_fadis_duty=0.0 if fd < 0.0 else (1.0 if fd > 1.0 else fd),
            p_nbi_mw=0.0 if pn < 0.0 else (mn if pn > mn else pn),
            nbi_torque_frac=0.0 if nt < 0.0 else (1.0 if nt > 1.0 else nt),
            delta_f_t=-md if df < -md else (md if df > md else df),
            pellet_rate=0.0 if pr < 0.0 else (mp if pr > mp else pr),
            trigger_hl_screen=self.trigger_hl_screen,
            kill_switch_spi=self.kill_switch_spi,
        )


__all__ = [
    "ActuatorCommand",
    "ActuatorLimits",
    "DiagnosticFrame",
    "PlasmaState",
    "SafetyVerdict",
    "StepTelemetry",
]
