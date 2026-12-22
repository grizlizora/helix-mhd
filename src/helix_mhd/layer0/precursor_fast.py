"""O(1) incremental 5D quantum/bio correlation ring buffer (< 15 us/step pure Python+NumPy)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

_LN5, _LN6 = math.log(5.0), math.log(6.0)


def perm_entropy_d3_list(seq: list[float], n: int) -> float:
    """Fast pure-Python Bandt-Pompe d=3 permutation entropy in [0, 1]; flat -> 1.0."""
    if n < 4 or (max(seq) - min(seq)) < 1e-9:
        return 1.0
    counts = [0, 0, 0, 0, 0, 0]
    for i in range(n - 2):
        a, b, c = seq[i], seq[i + 1], seq[i + 2]
        counts[(0 if b <= c else 1) if (a <= b and a <= c) else ((2 if a <= c else 3) if (b <= a and b <= c) else (4 if a <= b else 5))] += 1
    tot = float(n - 2)
    h = sum(-(cnt / tot) * math.log(cnt / tot) for cnt in counts if cnt > 0)
    return max(0.0, min(1.0, h / _LN6))


@dataclass(slots=True)
class FastQuantumRing:
    """Incremental O(1) 5D correlation matrix, S_vN collapse, chi_F & PE/CSD tracker."""

    win_len: int = 10
    _buf: list[list[float]] = field(default_factory=lambda: [[0.0] * 5 for _ in range(10)])
    _dom: list[float] = field(default_factory=lambda: [0.0] * 10)
    _sx: list[float] = field(default_factory=lambda: [0.0] * 5)
    _sxx: list[list[float]] = field(default_factory=lambda: [[0.0] * 5 for _ in range(5)])
    _rho: np.ndarray = field(default_factory=lambda: np.empty((5, 5), dtype=np.float64))
    _rho_p: list[float] = field(default_factory=lambda: [0.0] * 10)
    _rho_c: list[float] = field(default_factory=lambda: [0.0] * 10)
    _has_prev_rho: bool = False; _n: int = 0; _head: int = 0; _ops: int = 0; var_base: float = 0.04  # noqa: E702

    def _recompute_sums(self) -> None:
        sx = [0.0, 0.0, 0.0, 0.0, 0.0]
        sxx = [[0.0] * 5 for _ in range(5)]
        for k in range(self._n):
            v = self._buf[k]
            for i in range(5):
                vi = v[i]
                sx[i] += vi
                row = sxx[i]
                for j in range(i, 5):
                    row[j] += vi * v[j]
        self._sx, self._sxx = sx, sxx

    def seed_from_z0(self, rows: list[list[float]]) -> None:
        """Seed normalized M_0 rows into ring buffer and compute baseline dom variance."""
        n0 = min(len(rows), self.win_len)
        tail = rows[-n0:]
        dm = 0.0
        for k in range(n0):
            r = tail[k]
            self._buf[k] = r
            d = 0.2 * (r[0] + r[1] + r[2] + r[3] + r[4])
            self._dom[k] = d
            dm += d
        dm /= max(n0, 1)
        self.var_base = max(sum((self._dom[k] - dm) ** 2 for k in range(n0)) / max(n0, 1), 0.04)
        self._n, self._head, self._ops = n0, n0 % self.win_len, 0
        self._recompute_sums()

    def push_and_eval(self, z: list[float]) -> tuple[float, float, float]:
        """Push one 5D normalized vector and return (svn_collapse, chi_f, pe_csd) in O(1)."""
        h = self._head
        if self._n == self.win_len:
            old = self._buf[h]
            for i in range(5):
                oi = old[i]
                self._sx[i] -= oi
                row = self._sxx[i]
                for j in range(i, 5):
                    row[j] -= oi * old[j]
        else:
            self._n += 1
        self._buf[h] = z
        self._dom[h] = 0.2 * (z[0] + z[1] + z[2] + z[3] + z[4])
        for i in range(5):
            zi = z[i]
            self._sx[i] += zi
            row = self._sxx[i]
            for j in range(i, 5):
                row[j] += zi * z[j]
        self._head = (h + 1) % self.win_len
        self._ops += 1
        if (self._ops & 63) == 0:
            self._recompute_sums()
        if self._n < 5:
            return 0.0, 0.0, 0.0
        inv_n = 1.0 / float(self._n)
        mu = [self._sx[i] * inv_n for i in range(5)]
        inv_s = [1.0 / math.sqrt(max(self._sxx[i][i] * inv_n - mu[i] * mu[i] + 0.05, 1e-9)) for i in range(5)]
        rho, rc, idx_u = self._rho, self._rho_c, 0
        for i in range(5):
            rho[i, i] = 0.2
            mi, isi, srow = mu[i], inv_s[i], self._sxx[i]
            for j in range(i + 1, 5):
                val = 0.2 * (srow[j] * inv_n - mi * mu[j]) * isi * inv_s[j]
                rho[i, j] = rho[j, i] = val
                rc[idx_u] = val
                idx_u += 1
        eigs = np.linalg.eigvalsh(rho)
        ent = sum(-float(e) * math.log(float(e)) for e in eigs if float(e) > 1e-12)
        svn_col = max(0.0, min(1.0, 1.0 - ent / _LN5))
        chi_f = 0.0
        if self._has_prev_rho:
            rp = self._rho_p
            dot_ab = 0.2 + 2.0 * sum(rc[k] * rp[k] for k in range(10))
            na = 0.2 + 2.0 * sum(rc[k] * rc[k] for k in range(10))
            nb = 0.2 + 2.0 * sum(rp[k] * rp[k] for k in range(10))
            denom = math.sqrt(na * nb)
            chi_f = 0.0 if denom <= 1e-12 else max(0.0, min(1.0, 1.0 - dot_ab / denom))
        self._rho_p[:] = rc
        self._has_prev_rho = True
        start = self._head if self._n == self.win_len else 0
        seq = [self._dom[(start + k) % self.win_len] for k in range(self._n)]
        dm = sum(seq) * inv_n
        dc = [v - dm for v in seq]
        ss = sum(v * v for v in dc)
        rho1 = sum(dc[k] * dc[k + 1] for k in range(self._n - 1)) / max(ss, 1e-9)
        pe_csd = min((1.0 - perm_entropy_d3_list(seq, self._n)) + max(0.0, rho1 - 0.55) * math.log1p(max(0.0, ss * inv_n / self.var_base)), 3.0)
        return svn_col, chi_f, pe_csd
