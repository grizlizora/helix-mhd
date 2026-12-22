//! Adaptive NIS + exact Joseph covariance update helper for 6D UKF.

use crate::linalg_small::solve_dyn;

pub fn ukf6_joseph_update(
    x_pred: &[f64; 6],
    p_pred: &[f64; 36],
    r_diag: &[f64],
    obs: &[f64],
    mask: &[u8],
    adapt_rate: f64,
    x_out: &mut [f64],
    p_out: &mut [f64],
) -> i32 {
    if !adapt_rate.is_finite() || adapt_rate < 0.0 || r_diag.iter().take(6).any(|v| !v.is_finite() || *v < 0.0) {
        return -1;
    }
    let mut active = [0usize; 6];
    let mut m = 0usize;
    for i in 0..6 {
        if mask[i] != 0 && obs[i].is_finite() {
            active[m] = i;
            m += 1;
        }
    }
    if x_pred.iter().any(|v| !v.is_finite()) || p_pred.iter().any(|v| !v.is_finite()) {
        return -1;
    }
    if m == 0 {
        x_out.copy_from_slice(x_pred);
        p_out.copy_from_slice(p_pred);
        return 0;
    }
    let mut innov = [0.0_f64; 6];
    let mut s_nom = [0.0_f64; 36];
    for a in 0..m {
        let ia = active[a];
        innov[a] = obs[ia] - x_pred[ia];
        for b in 0..m {
            s_nom[a * 6 + b] = p_pred[ia * 6 + active[b]] + if a == b { r_diag[ia] + 1e-9 } else { 0.0 };
        }
    }
    let tmp = match solve_dyn(m, &s_nom, &innov) { Some(v) => v, None => return -1 };
    let mut nis = 0.0_f64;
    for a in 0..m { nis += innov[a] * tmp[a]; }
    let r_raw = 1.0 + adapt_rate * (nis / (m as f64) - 1.0).max(0.0);
    let r_scale = if r_raw.is_finite() { r_raw.clamp(1.0, 12.0) } else { 12.0 };
    let mut s_mat = [0.0_f64; 36];
    let mut r_eff = [0.0_f64; 6];
    for a in 0..m {
        let ia = active[a];
        r_eff[a] = r_diag[ia] * r_scale;
        for b in 0..m {
            s_mat[a * 6 + b] = p_pred[ia * 6 + active[b]] + if a == b { r_eff[a] + 1e-9 } else { 0.0 };
        }
    }
    let mut k_gain = [0.0_f64; 36];
    for j in 0..6 {
        let mut rhs = [0.0_f64; 6];
        for a in 0..m { rhs[a] = p_pred[active[a] * 6 + j]; }
        let col = match solve_dyn(m, &s_mat, &rhs) { Some(v) => v, None => return -1 };
        for a in 0..m { k_gain[j * 6 + a] = col[a]; }
    }
    let mut x_new = [0.0_f64; 6];
    for j in 0..6 {
        let mut dx = 0.0_f64;
        for a in 0..m { dx += k_gain[j * 6 + a] * innov[a]; }
        x_new[j] = x_pred[j] + dx;
    }
    let mut i_kh = [0.0_f64; 36];
    for i in 0..6 {
        i_kh[i * 6 + i] = 1.0;
        for a in 0..m { i_kh[i * 6 + active[a]] -= k_gain[i * 6 + a]; }
    }
    let mut tmp_p = [0.0_f64; 36];
    for i in 0..6 {
        for k in 0..6 {
            let mut s = 0.0_f64;
            for l in 0..6 { s += i_kh[i * 6 + l] * p_pred[l * 6 + k]; }
            tmp_p[i * 6 + k] = s;
        }
    }
    let mut p_new = [0.0_f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0_f64;
            for k in 0..6 { s += tmp_p[i * 6 + k] * i_kh[j * 6 + k]; }
            for a in 0..m { s += k_gain[i * 6 + a] * r_eff[a] * k_gain[j * 6 + a]; }
            p_new[i * 6 + j] = s;
        }
    }
    if x_new.iter().any(|v| !v.is_finite()) || p_new.iter().any(|v| !v.is_finite()) {
        return -1;
    }
    x_out.copy_from_slice(&x_new);
    for i in 0..6 {
        for j in 0..6 { p_out[i * 6 + j] = 0.5 * (p_new[i * 6 + j] + p_new[j * 6 + i]); }
    }
    m as i32
}
