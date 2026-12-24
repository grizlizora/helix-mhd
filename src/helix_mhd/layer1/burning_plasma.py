"""Analytical burning plasma (Q>1), equilibrium-init semi-implicit W_alpha, He-ash, TAE."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BurnDiagnostics:
    """Analytical burning-plasma diagnostics, stability K_burn, TAE loss, and He-ash."""

    sigma_v_m3s: float
    tau_sd_s: float
    p_alpha_dep_mw: float
    j_bootstrap_ma_m2: float
    k_burn: float
    tae_alpha_loss_mw: float
    tae_continuum_damping: float
    em_stabilization: float
    he_ash_clearance_rate: float
    he_ash_frac: float


def bosch_hale_dt_reactivity(ti_kev: float) -> float:
    """Bosch-Hale (1992) analytical D-T fusion reactivity <sigma*v> in m^3/s."""
    t_in = ti_kev if math.isfinite(ti_kev) else 10.0
    t = 0.5 if t_in < 0.5 else (100.0 if t_in > 100.0 else t_in)
    bg, mrc2 = 34.3827, 1.124656e6
    c1, c2, c3 = 1.17302e-9, 1.51361e-2, 7.51886e-2
    c4, c5, c6, c7 = 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5
    num = t * (c2 + t * (c4 + t * c6))
    den = 1.0 + t * (c3 + t * (c5 + t * c7))
    theta = t / (1.0 - num / den)
    xi = (bg * bg / (4.0 * theta)) ** (1.0 / 3.0)
    sv_cm3s = c1 * theta * math.sqrt(xi / (mrc2 * (t * t * t))) * math.exp(-3.0 * xi)
    return sv_cm3s * 1e-6


def spitzer_slowing_down_time(te_kev: float, ne_1e20: float, ln_lambda: float = 17.0) -> float:
    """Alpha-particle Spitzer slowing-down time tau_sd (s) ~ 0.012 * Te^(3/2) / (ne * lnL/17)."""
    te = max(float(te_kev) if math.isfinite(te_kev) else 10.0, 0.5)
    ne = max(float(ne_1e20) if math.isfinite(ne_1e20) else 0.85, 0.05)
    return float(0.012 * (te**1.5) / (ne * (ln_lambda / 17.0)))


def sauter_bootstrap_current(
    beta_n: float, q95: float, eps_inv: float = 0.32, nu_star: float = 0.08
) -> float:
    """Reduced Sauter bootstrap current density proxy j_bs (MA/m^2)."""
    bn = max(float(beta_n), 0.0) if math.isfinite(beta_n) else 0.0
    q = max(float(q95), 0.5) if math.isfinite(q95) else 3.0
    e_c = 0.05 if eps_inv < 0.05 else (0.6 if eps_inv > 0.6 else eps_inv)
    ft = math.sqrt(e_c)
    coll = 1.0 / (1.0 + 0.55 * math.sqrt(max(nu_star, 1e-4)) + 0.31 * nu_star)
    return 0.42 * ft * coll * bn * (q / 3.0)


_GAMMA_T_CACHE: dict[int, float] = {}


def _bosch_hale_gamma_t(ti: float) -> float:
    key = round(ti * 20.0)
    val = _GAMMA_T_CACHE.get(key)
    if val is None:
        t_c = max(0.5, min(95.0, key * 0.05))
        t_lo, t_hi = max(0.5, t_c * 0.975), min(99.5, t_c * 1.025)
        sv_lo, sv_hi = bosch_hale_dt_reactivity(t_lo), bosch_hale_dt_reactivity(t_hi)
        val = math.log(max(sv_hi, 1e-30) / max(sv_lo, 1e-30)) / max(math.log(t_hi / t_lo), 1e-4)
        if len(_GAMMA_T_CACHE) < 2048:
            _GAMMA_T_CACHE[key] = val
    return val


@dataclass(slots=True)
class BurningPlasmaObserver:
    """Semi-implicit fast-alpha W_alpha observer with equilibrium init & He-ash dilution."""

    w_alpha_mj: float | None = None
    he_ash_frac: float = 0.03
    hil_alpha_scale: float = 1.0
    volume_m3: float = 800.0

    def step(
        self, dt_s: float, te_kev: float, ti_kev: float, ne_1e20: float, beta_n: float,
        q95: float, neutron_rate_1e17: float, p_aux_mw: float, delta_f_t: float,
        eccd_shear_hat: float, pellet_rate: float,
    ) -> BurnDiagnostics:
        dt = max(float(dt_s), 1e-5) if math.isfinite(dt_s) else 0.002
        ti_in = ti_kev if math.isfinite(ti_kev) else 10.0
        ti = 0.5 if ti_in < 0.5 else (95.0 if ti_in > 95.0 else ti_in)
        sv = bosch_hale_dt_reactivity(ti)
        tau_sd = spitzer_slowing_down_time(te_kev, ne_1e20)
        df_t = float(delta_f_t) if math.isfinite(delta_f_t) else 0.0
        y_n = max(float(neutron_rate_1e17), 0.0) if math.isfinite(neutron_rate_1e17) else 0.0
        he_dil = max(0.0, 1.0 - 2.0 * self.he_ash_frac)
        he_dilution = he_dil * he_dil
        iso_factor = max(0.0, 1.0 - 4.0 * (df_t * df_t))
        p_alpha_birth_mw = self.hil_alpha_scale * 0.056397 * y_n * iso_factor * he_dilution

        if self.w_alpha_mj is None:
            self.w_alpha_mj = p_alpha_birth_mw * tau_sd
        w_cur = self.w_alpha_mj
        ba_raw = w_cur / max(self.volume_m3 * 0.25, 1.0)
        beta_alpha = 0.0 if ba_raw < 0.0 else (0.2 if ba_raw > 0.2 else ba_raw)
        sh_in = float(eccd_shear_hat) if math.isfinite(eccd_shear_hat) else 1.0
        sh = max(sh_in, 0.2)
        tae_damp = 0.08 * (sh * sh) * (0.32**1.5)
        tae_drive = max(0.0, 1.45 * beta_alpha - tae_damp)
        ae_rate = 18.0 * (tae_drive**1.5)
        inv_tau = 1.0 / max(tau_sd, 0.02)
        w_nxt = max(0.0, (w_cur + p_alpha_birth_mw * dt) / (1.0 + (inv_tau + ae_rate) * dt))
        self.w_alpha_mj = w_nxt
        p_dep_mw = w_nxt * inv_tau
        tae_loss_mw = w_nxt * ae_rate

        if p_dep_mw > 1e-9:
            gamma_t = _bosch_hale_gamma_t(ti)
            p_aux_safe = max(float(p_aux_mw) if math.isfinite(p_aux_mw) else 10.0, 0.5)
            q_gain = (5.0 * p_dep_mw) / p_aux_safe
            k_burn = max(0.0, gamma_t * (q_gain / (q_gain + 5.0)) / 1.85)
        else:
            k_burn = 0.0

        pr = max(float(pellet_rate), 0.0) if math.isfinite(pellet_rate) else 0.0
        he_clear = 0.15 + 0.28 * pr + 0.12 * max(sh_in - 1.0, 0.0)
        ha_nxt = (self.he_ash_frac + 0.008 * (p_dep_mw / 50.0) * dt) / (1.0 + he_clear * dt)
        self.he_ash_frac = 0.0 if ha_nxt < 0.0 else (0.25 if ha_nxt > 0.25 else ha_nxt)
        return BurnDiagnostics(
            sv, tau_sd, p_dep_mw, sauter_bootstrap_current(beta_n, q95),
            k_burn, tae_loss_mw, tae_damp, 1.0 / (1.0 + 3.5 * beta_alpha), he_clear, self.he_ash_frac,
        )
