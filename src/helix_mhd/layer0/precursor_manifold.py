"""Zero-dataset scale-free multidimensional & quantum/bio disruption precursor manifold (v0.1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from helix_mhd.core.manifold_calibration import BASELINE_MANIFOLD_PARAMS, ManifoldRiskParams
from helix_mhd.core.math_guards import schur_residual_entropy
from helix_mhd.layer0.precursor_fast import FastQuantumRing

_MIN_SIG = (0.35, 0.02, 0.40, 0.006, 0.25)


@dataclass(frozen=True, slots=True)
class PrecursorSignals:
    """Scale-free, static-offset-invariant physical, HF/1D & quantum/bio precursor signals."""

    dvloop: float; dbetan: float; dzdt: float; n1_asym: float; prad_rel: float  # noqa: E702
    svn_collapse: float; chi_f: float; pe_csd: float; allostatic_load: float  # noqa: E702
    ep_active: bool; raw_risk: float; risk_score: float; alarm_triggered: bool  # noqa: E702
    b_phys: float = 0.0; dz_rel: float = 0.0  # noqa: E702


def _clean(val: float, fallback: float) -> float:
    return float(val) if math.isfinite(val) else fallback


def _median_list(vals: list[float]) -> float:
    s = sorted(vals)
    m = len(s) >> 1
    return s[m] if (len(s) & 1) else 0.5 * (s[m - 1] + s[m])


@dataclass(slots=True)
class PrecursorManifold:
    """Fast (<22 us) causal within-shot precursor (fast/slow EMAs + B_phys + HF/1D + O(1) Q-ring)."""

    params: ManifoldRiskParams = field(default_factory=lambda: BASELINE_MANIFOLD_PARAMS)
    k0_init: int = 8; win_len: int = 10; _step: int = 0  # noqa: E702
    _vl_f: float = 1.2; _vl_s: float = 1.2; _bn_f: float = 1.5; _bn_s: float = 1.5  # noqa: E702
    _pr_f: float = 1.0; _pr_s: float = 1.0; _z_f: float = 0.0; _z_s: float = 0.0; _z0: float = 0.0  # noqa: E702
    _prev_z: float = 0.0; _has_z: bool = False; _has_vl: bool = False; _has_bn: bool = False; _has_pr: bool = False  # noqa: E702
    _z_hist: list[float] = field(default_factory=list)
    _mu0: list[float] = field(default_factory=lambda: [0.0] * 5)
    _sig0: list[float] = field(default_factory=lambda: [1.0] * 5)
    _m0_buf: list[list[float]] = field(default_factory=list); _m0_frozen: bool = False  # noqa: E702
    _qring: FastQuantumRing = field(default_factory=FastQuantumRing)
    _allo: float = 0.0; _ema: float = 0.0; _persist: int = 0  # noqa: E702

    def step(
        self, v_loop: float, beta_n: float, z_m: float, n1_std: float, prad: float, dt_s: float,
        f_gw: float = 0.0, q95: float = 4.0,
        mirnov_hf: float = 0.0, mirnov_ac: float = 0.0,
        sxr_col: float = 0.0, sxr_hf: float = 0.0,
        te_core_drop: float = 0.0, te_hollow: float = 0.0,
    ) -> PrecursorSignals:
        """Process one causal timestep (<22 us CPU, static z-offset invariant, NaN-safe)."""
        dt = max(float(dt_s), 1e-4) if math.isfinite(dt_s) else 0.005
        af, as_ = math.exp(-dt / 0.015), math.exp(-dt / 0.150)
        vl_ok, bn_ok, zm_ok, pr_ok = math.isfinite(v_loop), math.isfinite(beta_n), math.isfinite(z_m), math.isfinite(prad)
        n1 = max(_clean(n1_std, 0.0), 0.0)
        fgw, q95_v = max(_clean(f_gw, 0.0), 0.0), max(_clean(q95, 4.0), 1.0)
        mhf, mac = max(_clean(mirnov_hf, 0.0), 0.0), max(_clean(mirnov_ac, 0.0), 0.0)
        scol, shf = max(_clean(sxr_col, 0.0), 0.0), max(_clean(sxr_hf, 0.0), 0.0)
        ted, teh = max(_clean(te_core_drop, 0.0), 0.0), max(_clean(te_hollow, 0.0), 0.0)
        self._step += 1

        if vl_ok:
            v = float(v_loop)
            self._vl_f, self._vl_s = (v, v) if not self._has_vl else (af * self._vl_f + (1.0 - af) * v, as_ * self._vl_s + (1.0 - as_) * v)
            self._has_vl = True
        if bn_ok:
            b = max(float(beta_n), 0.05)
            self._bn_f, self._bn_s = (b, b) if not self._has_bn else (af * self._bn_f + (1.0 - af) * b, as_ * self._bn_s + (1.0 - as_) * b)
            self._has_bn = True
        if pr_ok:
            p = max(float(prad), 0.0)
            self._pr_f, self._pr_s = (p, p) if not self._has_pr else (af * self._pr_f + (1.0 - af) * p, as_ * self._pr_s + (1.0 - as_) * p)
            self._has_pr = True
        if zm_ok:
            zm = float(z_m)
            if not self._has_z:
                self._prev_z = self._z_f = self._z_s = self._z0 = zm
                self._has_z, dzdt = True, 0.0
            else:
                dzdt = min(abs(zm - self._prev_z) / dt, 15.0)
                self._z_f, self._z_s, self._prev_z = af * self._z_f + (1.0 - af) * zm, as_ * self._z_s + (1.0 - as_) * zm, zm
            if len(self._z_hist) < self.k0_init:
                self._z_hist.append(zm)
                self._z0 = _median_list(self._z_hist)
        else:
            dzdt = 0.0

        dvloop = min(max(0.0, abs(self._vl_f) - max(abs(self._vl_s), 0.3)), 12.0)
        dbetan = min(max(0.0, (self._bn_s - self._bn_f) / max(self._bn_s, 0.5)), 2.0)
        prad_rel = min(max(0.0, self._pr_f / max(self._pr_s, 0.15) - 1.0), 10.0)
        dz_rel = abs(self._z_f - self._z0) if self._has_z else 0.0
        dz_fast = abs(self._z_f - self._z_s) if self._has_z else 0.0
        raw_v = [dvloop, dbetan, dzdt, n1, prad_rel]

        svn_col = chi_f = pe_csd = 0.0
        if not self._m0_frozen:
            self._m0_buf.append(raw_v)
            if len(self._m0_buf) >= self.k0_init:
                nb = len(self._m0_buf)
                mu0 = [_median_list([self._m0_buf[r][c] for r in range(nb)]) for c in range(5)]
                sig0 = [max(_median_list([abs(self._m0_buf[r][c] - mu0[c]) for r in range(nb)]) * 1.4826, _MIN_SIG[c]) for c in range(5)]
                self._mu0, self._sig0, self._m0_frozen = mu0, sig0, True
                z0_rows = [[max(-8.0, min(8.0, (row[c] - mu0[c]) / sig0[c])) for c in range(5)] for row in self._m0_buf]
                self._qring.seed_from_z0(z0_rows[:-1])
                svn_col, chi_f, pe_csd = self._qring.push_and_eval(z0_rows[-1])
        else:
            z_cur = [max(-8.0, min(8.0, (raw_v[c] - self._mu0[c]) / self._sig0[c])) for c in range(5)]
            svn_col, chi_f, pe_csd = self._qring.push_and_eval(z_cur)

        b_phys = (
            0.28 * max(0.0, fgw - 0.65) + 1.65 * max(0.0, fgw - 0.82)
            + 0.15 * max(0.0, 3.6 - q95_v) + 2.5 * max(0.0, dz_fast - 0.022)
        )
        base_s = max(0.0, dvloop / 1.5 + prad_rel / 1.5 + dbetan / 0.50 + mhf / 2.2 - 0.30)
        self._allo = af * self._allo + (1.0 - af) * math.tanh((base_s + 1.2 * b_phys) / 1.1)
        raw_r = self.params.score_features(
            b_phys, mhf, mac, scol, shf, ted, teh, dvloop, dbetan, dzdt, n1, prad_rel, svn_col, chi_f, pe_csd, self._allo,
        ) if self._step >= 3 else 0.0
        a_e = self.params.ema_alpha(dt)
        self._ema = a_e * self._ema + (1.0 - a_e) * raw_r
        self._persist = (self._persist + 1) if self._ema >= self.params.alarm_thr else 0
        return PrecursorSignals(dvloop, dbetan, dzdt, n1, prad_rel, svn_col, chi_f, pe_csd, self._allo, dt < 0.004, raw_r, self._ema, self._persist >= 2, b_phys, dz_rel)

    def residual_entropy(self, inv_dim: int = 2) -> tuple[float, float]:
        """Optional Schur-complement conditional entropy H(P|R) on active 5x5 correlation matrix (0 hot-path cost)."""
        return schur_residual_entropy(self._qring._rho, inv_dim) if self._m0_frozen else (0.0, 0.0)
