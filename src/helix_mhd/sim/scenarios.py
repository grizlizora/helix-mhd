"""Deterministic held-out and OOD MHD plasma scenario suite with zero-leakage splits."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Immutable specification of a deterministic plasma discharge scenario."""

    name: str
    split: str  # "train" | "val" | "test" | "ood"
    steps: int = 120
    dt_s: float = 0.002
    gamma_vde: float = 16.0
    coil_delay_steps: int = 3
    wall_skin_gain: float = 0.28
    vde_kick_step: int = 30
    vde_kick_vz: float = 0.28
    ntm_drive: float = 0.45
    mode_freq_rad_s: float = 380.0
    ufo_step: int = -1
    ufo_radius_mm: float = 0.0
    ufo_speed_ms: float = 120.0
    burn_q_drive: float = 0.0
    sensor_noise_scale: float = 1.0
    dropout_prob: float = 0.0
    r_s_drift_m: float = 0.012
    r_rel_shift_m: float = 0.006
    expect_unavoidable_spi: bool = False


def get_scenario_suite() -> dict[str, ScenarioConfig]:
    """Strict train/val/test/OOD split library preventing test-shot leakage (GS-3, L4)."""
    scenarios = [
        ScenarioConfig(name="nominal_hmode", split="train", gamma_vde=14.0, vde_kick_vz=0.18, ntm_drive=0.35, mode_freq_rad_s=260.0),
        ScenarioConfig(
            name="high_beta_rwtm",
            split="test",
            gamma_vde=16.5,
            coil_delay_steps=3,
            vde_kick_step=25,
            vde_kick_vz=0.32,
            ntm_drive=0.68,
            mode_freq_rad_s=520.0,
            r_s_drift_m=0.022,
        ),
        ScenarioConfig(
            name="ntm_mode_lock",
            split="test",
            gamma_vde=15.0,
            vde_kick_vz=0.20,
            ntm_drive=0.82,
            mode_freq_rad_s=450.0,
            r_s_drift_m=0.028,
            r_rel_shift_m=0.012,
        ),
        ScenarioConfig(
            name="vde_hl_transition",
            split="test",
            gamma_vde=21.0,
            coil_delay_steps=4,
            wall_skin_gain=0.40,
            vde_kick_step=22,
            vde_kick_vz=0.48,
            ntm_drive=0.50,
            mode_freq_rad_s=360.0,
        ),
        ScenarioConfig(
            name="w_ufo_small_survivable",
            split="test",
            gamma_vde=15.5,
            vde_kick_vz=0.22,
            ntm_drive=0.55,
            ufo_step=28,
            ufo_radius_mm=0.26,
            ufo_speed_ms=95.0,
        ),
        ScenarioConfig(
            name="w_ufo_hyper_killswitch",
            split="test",
            gamma_vde=16.0,
            vde_kick_vz=0.20,
            ntm_drive=0.50,
            ufo_step=28,
            ufo_radius_mm=1.65,
            ufo_speed_ms=140.0,
            expect_unavoidable_spi=True,
        ),
        ScenarioConfig(
            name="burning_q10_tae",
            split="ood",
            steps=260,
            dt_s=0.002,
            gamma_vde=17.5,
            coil_delay_steps=3,
            vde_kick_vz=0.30,
            ntm_drive=0.72,
            mode_freq_rad_s=480.0,
            burn_q_drive=2.35,
            r_s_drift_m=0.025,
        ),
        ScenarioConfig(
            name="ood_shifted_wall_dropout",
            split="ood",
            gamma_vde=22.0,
            coil_delay_steps=4,
            wall_skin_gain=0.52,
            vde_kick_step=20,
            vde_kick_vz=0.50,
            ntm_drive=0.75,
            mode_freq_rad_s=580.0,
            ufo_step=45,
            ufo_radius_mm=0.24,
            ufo_speed_ms=110.0,
            burn_q_drive=0.90,
            sensor_noise_scale=2.2,
            dropout_prob=0.18,
            r_s_drift_m=0.032,
            r_rel_shift_m=0.014,
        ),
    ]
    return {sc.name: sc for sc in scenarios}


def held_out_scenarios() -> list[ScenarioConfig]:
    """Return strictly held-out test + OOD scenarios (zero train leakage)."""
    return [sc for sc in get_scenario_suite().values() if sc.split in ("test", "ood")]
