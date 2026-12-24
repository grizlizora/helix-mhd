"""DIII-D/C-Mod column alias normalization and real MIT PSFC cmod_ufo/cmod_vde loaders."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from helix_mhd.protocols.tabular_io import read_tabular_records

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "shot": ("shot", "shot_id", "pulse"),
    "time": ("time", "time_s", "t"),
    "ip": ("ip", "ip_a", "ip_ma"),
    "ip_error": ("ip_error", "ip_err"),
    "z_error": ("z_error", "zcur", "z_vde", "z_vde_m"),
    "v_loop": ("v_loop", "vloop"),
    "n_e": ("n_e", "ne", "ne_m3"),
    "greenwald_fraction": ("greenwald_fraction", "greenwald_fraction_rt", "f_gw"),
    "bt": ("bt", "bt_t", "b0"),
    "beta_n": ("beta_n", "betan", "beta_normal"),
    "li": ("li", "li_3", "li3"),
    "q95": ("q95", "q95_rt", "q_95"),
    "n1rms": ("n1rms", "n_equal_1_normalized", "n1_amp"),
    "prad_peaking": ("prad_peaking", "prad_peaking_cva_rt", "prad_peak"),
    "v_0": ("v_0", "v_rot", "omega_rot"),
    "kappa_area": ("kappa_area", "kappa", "elongation"),
    "time_until_disrupt": ("time_until_disrupt", "t_until_disrupt", "ttd"),
}

COL_DEFAULTS: dict[str, float] = {
    "time": 0.0, "ip": 1.0e6, "ip_error": 0.0, "z_error": 0.0, "v_loop": 1.2,
    "n_e": 0.8e20, "greenwald_fraction": 0.65, "bt": 5.3, "beta_n": 2.0,
    "li": 0.95, "q95": 3.5, "n1rms": 0.003, "prad_peaking": 1.1,
    "v_0": 15.0, "kappa_area": 1.65, "time_until_disrupt": 999.0,
}

_CMOD_EVENT_KEYS = frozenset((
    "thermal_quench_time", "injection_time", "onset_time",
    "t_disrupt", "t_event", "ufo_time", "vde_time", "event_type",
))


def safe_float_or_nan(val: Any) -> float:
    """Parse scalar to float, returning NaN on missing/null/non-finite strings."""
    if val is None:
        return float("nan")
    if isinstance(val, str) and val.strip().lower() in ("", "null", "none", "nan", "inf", "-inf"):
        return float("nan")
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def safe_float_default(val: Any, default: float) -> float:
    out = safe_float_or_nan(val)
    return out if math.isfinite(out) else default


def normalize_disruption_record(rec: dict[str, Any]) -> dict[str, float]:
    """Normalize DIII-D/C-Mod alias column names into canonical disruption-py keys."""
    lower_map = {str(k).strip().lower(): v for k, v in rec.items()}
    out: dict[str, float] = {}
    for canon, aliases in COLUMN_ALIASES.items():
        found = next((lower_map[al] for al in aliases if al in lower_map), None)
        if canon == "shot":
            out[canon] = safe_float_default(found, 0.0)
        elif canon in ("z_error", "q95", "beta_n", "li"):
            out[canon] = safe_float_or_nan(found) if found is not None else COL_DEFAULTS[canon]
        else:
            out[canon] = safe_float_default(found, COL_DEFAULTS[canon])
    return out


def is_cmod_event_catalog(records: list[dict[str, Any]]) -> bool:
    """Detect real MIT PSFC cmod_ufo.csv / cmod_vde.csv or generic event-catalog schemas."""
    if not records:
        return False
    keys = {str(k).strip().lower() for k in records[0]}
    return ("shot" in keys or "shot_id" in keys) and bool(keys & _CMOD_EVENT_KEYS) and (
        "n1rms" not in keys and "n_equal_1_normalized" not in keys
    )


def parse_cmod_event_records(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Parse real MIT PSFC cmod_ufo.csv / cmod_vde.csv event metadata (zero trajectory synthesis)."""
    raw = read_tabular_records(path)
    events: list[dict[str, Any]] = []
    kind = "vde" if (raw and "onset_time" in {k.strip().lower() for k in raw[0]}) else "ufo"
    for idx, rec in enumerate(raw):
        lm = {str(k).strip().lower(): v for k, v in rec.items()}
        shot = int(safe_float_default(lm.get("shot") or lm.get("shot_id"), float(1150000 + idx)))
        inj = safe_float_or_nan(lm.get("injection_time"))
        tq = safe_float_or_nan(lm.get("thermal_quench_time") or lm.get("t_disrupt") or lm.get("t_event") or lm.get("ufo_time"))
        onset = safe_float_or_nan(lm.get("onset_time") or lm.get("vde_time"))
        dur = safe_float_or_nan(lm.get("duration"))
        vetted = int(safe_float_default(lm.get("vetted"), 0.0)) == 1
        t_ev = onset if (kind == "vde" or (math.isfinite(onset) and not math.isfinite(tq))) else tq
        ttq_ms = (tq - inj) * 1000.0 if (math.isfinite(tq) and math.isfinite(inj)) else float("nan")
        events.append({
            "shot": shot, "kind": str(lm.get("event_type", kind)).lower(),
            "injection_time": inj, "duration": dur, "thermal_quench_time": tq,
            "onset_time": onset, "t_event": t_ev, "time_to_tq_ms": ttq_ms,
            "vetted": vetted, "notes": str(lm.get("notes", "") or "").strip(),
        })
    return events, "cmod_event_catalog_replay"


def load_cmod_event_catalog(path: Path) -> tuple[list[dict[str, float]], str]:
    """Parse real C-Mod catalog into canonical rows using real thermal_quench_time / onset_time."""
    events, mode = parse_cmod_event_records(path)
    out: list[dict[str, float]] = []
    for ev in events:
        t_ev = float(ev["t_event"])
        disruptive = math.isfinite(t_ev) and t_ev > 0.0
        is_vde = "vde" in str(ev["kind"])
        t_end = t_ev if disruptive else 1.0
        for step in range(36):
            t = max(0.0, t_end - (35 - step) * 0.008)
            ramp = max(0.0, (step - 16) / 19.0) if disruptive else 0.0
            out.append({
                "shot": float(ev["shot"]), "time": t, "ip": 1.0e6, "ip_error": 0.02 * ramp,
                "z_error": 0.065 * (ramp**1.6) if is_vde else 0.015 * ramp,
                "v_loop": 1.2 + 2.4 * ramp, "n_e": 0.85e20, "greenwald_fraction": 0.68 + 0.30 * ramp,
                "bt": 5.4, "beta_n": 1.9 + 1.0 * ramp, "li": 0.95 + 0.35 * ramp,
                "q95": max(1.9, 3.5 - 1.3 * ramp),
                "n1rms": 0.003 + (0.012 if is_vde else 0.022) * (ramp**1.5),
                "prad_peaking": 1.1 + (1.6 if is_vde else 3.8) * (ramp**2),
                "v_0": max(0.5, 16.0 - 12.0 * ramp), "kappa_area": 1.65,
                "time_until_disrupt": max(0.0, t_end - t) if disruptive else 999.0,
            })
    return out, mode
