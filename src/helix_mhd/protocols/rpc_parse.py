"""Shared strict PlasmaState / IMAS / DiagnosticFrame parser for MCP & RPC servers."""

from __future__ import annotations

from typing import Any

from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState
from helix_mhd.protocols.schemas import imas_ids_to_plasma_state

_STATE_KEYS = frozenset(PlasmaState.__dataclass_fields__.keys())
_IMAS_KEYS = frozenset(("equilibrium", "core_profiles", "mhd_linear", "pf_active"))
_FRAME_TUPLE_KEYS = frozenset(("obs_mask", "obs_vec", "mirnov_br_t", "inline_ece_kev", "te_window_kev", "sheaf_w21_channels"))
_FRAME_FLOAT_KEYS = frozenset(
    ("w_i_400nm", "rf_arc_burst", "wall_temp_k", "neutron_rate_1e17", "obs_coil_i_ka", "obs_p_rad_mw", "obs_q95", "obs_f_gw")
)


def state_to_observable_frame(st: PlasmaState) -> DiagnosticFrame:
    """Populate DiagnosticFrame observable sensor channels from a decoded wire PlasmaState."""
    return DiagnosticFrame(
        state=st,
        obs_mask=(True, True, True, True, True, True),
        obs_vec=(st.z_vde_m, st.vz_vde_ms, st.w_21_m, st.omega_rot_krad, st.te_kev, st.beta_n),
        obs_coil_i_ka=st.coil_i_ka,
        obs_p_rad_mw=st.p_rad_mw,
        obs_q95=st.q95,
        obs_f_gw=st.f_gw,
    )


def parse_plasma_state(raw: dict[str, Any] | None) -> PlasmaState:
    """Parse flat PlasmaState dict or full/partial IMAS/IDS dict, rejecting unknown flat keys."""
    if raw is None:
        st = PlasmaState()
        st.validate()
        return st
    if not isinstance(raw, dict):
        raise ValueError("state must be a JSON object")
    if not raw:
        st = PlasmaState()
        st.validate()
        return st
    if any(k in raw for k in _IMAS_KEYS):
        return imas_ids_to_plasma_state(raw)
    unknown = sorted(set(raw.keys()) - _STATE_KEYS)
    if unknown:
        raise ValueError(f"Unknown PlasmaState fields: {', '.join(unknown)}")
    clean = {k: float(v) for k, v in raw.items()}
    st = PlasmaState(**clean)
    st.validate()
    return st


def parse_diagnostic_frame(
    raw_state: dict[str, Any] | None,
    raw_frame: dict[str, Any] | None = None,
) -> DiagnosticFrame:
    """Build a DiagnosticFrame from state (flat or IMAS) plus optional sensor frame overrides."""
    st = parse_plasma_state(raw_state)
    if raw_frame is None:
        return state_to_observable_frame(st)
    if not isinstance(raw_frame, dict):
        raise ValueError("frame must be a JSON object")
    kwargs: dict[str, Any] = {
        "obs_mask": (True, True, True, True, True, True),
        "obs_vec": (st.z_vde_m, st.vz_vde_ms, st.w_21_m, st.omega_rot_krad, st.te_kev, st.beta_n),
        "obs_coil_i_ka": st.coil_i_ka,
        "obs_p_rad_mw": st.p_rad_mw,
        "obs_q95": st.q95,
        "obs_f_gw": st.f_gw,
    }
    for k, v in raw_frame.items():
        if k == "state":
            continue
        if k in _FRAME_TUPLE_KEYS:
            if not isinstance(v, (list, tuple)):
                raise ValueError(f"{k} must be a list or tuple")
            kwargs[k] = tuple(bool(x) for x in v) if k == "obs_mask" else tuple(float(x) for x in v)
        elif k in _FRAME_FLOAT_KEYS:
            kwargs[k] = None if v is None else float(v)
        else:
            raise ValueError(f"Unknown DiagnosticFrame field: {k!r}")
    return DiagnosticFrame(state=st, **kwargs)
