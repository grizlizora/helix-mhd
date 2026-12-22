"""disruption-py schema rows, multi-rate/dropout/hard-negative generator, and loader."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from helix_mhd.benchmarks.disruption_loaders import (
    is_cmod_event_catalog,
    normalize_disruption_record,
)
from helix_mhd.core.contracts import PlasmaState
from helix_mhd.core.device import make_rng
from helix_mhd.protocols.tabular_io import read_tabular_records

DISRUPTION_PY_COLUMNS: tuple[str, ...] = (
    "shot", "time", "ip", "ip_error", "z_error", "v_loop", "n_e",
    "greenwald_fraction", "bt", "beta_n", "li", "q95", "n1rms",
    "prad_peaking", "v_0", "kappa_area", "time_until_disrupt",
)


@dataclass(frozen=True, slots=True)
class DisruptionShotRow:
    """Exact column contract aligned with MIT PSFC disruption-py machine outputs."""

    shot: int
    time: float
    ip: float
    ip_error: float
    z_error: float
    v_loop: float
    n_e: float
    greenwald_fraction: float
    bt: float
    beta_n: float
    li: float
    q95: float
    n1rms: float
    prad_peaking: float
    v_0: float
    kappa_area: float
    time_until_disrupt: float


def row_to_plasma_state(row: DisruptionShotRow) -> PlasmaState:
    """Convert disruption-py row (with NaN-safe finite fallback) to canonical PlasmaState."""
    n1 = row.n1rms if math.isfinite(row.n1rms) else 0.003
    w21 = max(0.002, min(0.22, n1 * 4.5))
    prad = row.prad_peaking if math.isfinite(row.prad_peaking) else 1.1
    q95 = row.q95 if math.isfinite(row.q95) else 3.4
    bn = row.beta_n if math.isfinite(row.beta_n) else 2.0
    li = row.li if math.isfinite(row.li) else 0.95
    z_err = row.z_error if math.isfinite(row.z_error) else 0.0
    fgw = row.greenwald_fraction if math.isfinite(row.greenwald_fraction) else 0.65
    return PlasmaState(
        time_s=max(row.time, 0.0),
        ip_ma=max(abs(row.ip) * 1e-6 if abs(row.ip) > 50.0 else abs(row.ip), 0.1),
        bt_t=max(abs(row.bt), 0.2), beta_n=max(bn, 0.1), q95=max(q95, 1.0), li=max(li, 0.3),
        f_gw=max(fgw, 0.05), te_kev=max(6.0 / max(prad, 0.5), 0.5), ti_kev=max(5.5 / max(prad, 0.5), 0.5),
        ne_1e20=max(row.n_e * 1e-20 if row.n_e > 100.0 else row.n_e, 0.05),
        omega_rot_krad=max(abs(row.v_0), 0.2), z_vde_m=z_err, w_21_m=w21, w_32_m=w21 * 0.6,
        p_rad_mw=max(4.0 * prad, 0.5),
    )


def _dict_to_row(norm: dict[str, float]) -> DisruptionShotRow:
    return DisruptionShotRow(
        shot=int(norm["shot"]),
        **{k: norm[k] for k in DISRUPTION_PY_COLUMNS[1:]},
    )


def load_disruption_rows_with_mode(path: Path) -> tuple[list[DisruptionShotRow], str]:
    """Load disruption-py CSV/JSON/Parquet/HDF5; refuse synthetic ramps for event-only catalogs."""
    records = read_tabular_records(path)
    if is_cmod_event_catalog(records):
        raise ValueError(f"Event catalog '{path.name}' has no time-series trajectories; use '--suite external --data-path {path}'.")
    return [_dict_to_row(normalize_disruption_record(rec)) for rec in records], "disruption_py_table"


def load_disruption_rows(path: Path) -> list[DisruptionShotRow]:
    """Load real disruption-py CSV, JSON, Parquet, or HDF5 shot data safely."""
    rows, _ = load_disruption_rows_with_mode(path)
    return rows


def generate_schema_exact_held_out_shots(seed: int = 42, n_shots: int = 16) -> list[DisruptionShotRow]:
    """Generate 4 realistic shot classes: multi-rate disruptive + EFIT dropouts, hard non-disruptive, ramp-down, ELM spike."""
    rng = make_rng(seed)
    rows: list[DisruptionShotRow] = []
    # Multi-rate timestamps: 25 ms far out (0.0..0.475 s) -> 2 ms in final 120 ms (0.480..0.598 s)
    times_mr = [i * 0.025 for i in range(20)] + [0.480 + j * 0.002 for j in range(60)]
    for s_idx in range(n_shots):
        shot_id = 1150000 + s_idx
        disruptive = (s_idx % 2 == 0)
        neg_class = (s_idx // 2) % 3  # 0: hard high-f_gw/low-q95, 1: benign ramp-down VDE, 2: transient ELM/Mo spike
        drop_start = int(rng.integers(24, 38)) if disruptive else -10
        drop_len = int(rng.integers(3, 6)) if disruptive else 0
        for step, t in enumerate(times_mr):
            ramp = max(0.0, (t - 0.36) / 0.24) if disruptive else 0.0
            in_drop = disruptive and (drop_start <= step < drop_start + drop_len)
            z_e = 0.004 + 0.072 * (ramp**2) + float(rng.normal(0.0, 0.003))
            fgw = 0.65 + 0.35 * ramp + float(rng.normal(0.0, 0.015))
            q95, bn, li = max(1.85, 3.6 - 1.5 * ramp), 1.9 + 1.25 * ramp, 0.95 + 0.35 * ramp
            n1 = 0.003 + 0.024 * (ramp**1.5) + abs(float(rng.normal(0.0, 0.0008)))
            prad, v0, ip_val = 1.1 + 3.4 * (ramp**2), max(0.5, 16.0 - 13.5 * ramp), 1.1e6
            if not disruptive:
                if neg_class == 0:  # Hard non-disruptive high-performance flattop
                    fgw = 0.82 + float(rng.normal(0.0, 0.015))
                    q95 = 2.72 + float(rng.normal(0.0, 0.03))
                    bn, n1 = 2.45 + float(rng.normal(0.0, 0.04)), 0.0055 + abs(float(rng.normal(0.0, 0.0008)))
                elif neg_class == 1:  # Benign ramp-down with ~2.2 cm VDE swing
                    rd = max(0.0, (t - 0.30) / 0.30)
                    ip_val = 1.1e6 * (1.0 - 0.35 * rd)
                    z_e = 0.022 * math.sin(math.pi * rd) + float(rng.normal(0.0, 0.002))
                    q95 = 3.5 + 0.8 * rd
                else:  # Transient 3-step (6 ms) ELM / Mo-puff spike stressing persistence & EMA
                    if 41 <= step <= 43:
                        prad, n1, fgw = 3.6, 0.014, 0.85
            nan = float("nan")
            rows.append(DisruptionShotRow(
                shot=shot_id, time=t, ip=ip_val, ip_error=0.02 * ramp,
                z_error=nan if in_drop else z_e, v_loop=1.2 + 2.5 * ramp, n_e=0.8e20,
                greenwald_fraction=fgw, bt=5.4, beta_n=nan if in_drop else bn,
                li=nan if in_drop else li, q95=nan if in_drop else q95,
                n1rms=n1, prad_peaking=prad, v_0=v0, kappa_area=1.65,
                time_until_disrupt=max(0.0, 0.60 - t) if disruptive else 999.0,
            ))
    return rows
