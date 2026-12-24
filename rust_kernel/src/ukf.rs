//! Stack-allocated 6D VDE UKF-Joseph step with SPD Jacobi fallback.

use crate::jacobi::jacobi_eigh_sym;
use crate::linalg_small::cholesky_6x6;
use crate::ukf_update::ukf6_joseph_update;

/// # Safety
/// All pointers must be valid contiguous buffers (`x:6`, `p:36`, `q:6`, `r:6`, `obs:6`, `mask:6`).
#[no_mangle]
pub unsafe extern "C" fn helix_ukf6_vde_step(
    x_ptr: *mut f64, p_ptr: *mut f64, q_diag_ptr: *const f64, r_diag_ptr: *const f64,
    obs_ptr: *const f64, mask_ptr: *const u8, dt_s: f64, coil_i_obs: f64, gamma_vde_sq: f64, adapt_rate: f64,
) -> i32 {
    if x_ptr.is_null() || p_ptr.is_null() || q_diag_ptr.is_null() || r_diag_ptr.is_null()
        || obs_ptr.is_null() || mask_ptr.is_null()
        || !dt_s.is_finite() || dt_s <= 0.0 || !coil_i_obs.is_finite()
        || !gamma_vde_sq.is_finite() || gamma_vde_sq < 0.0
        || !adapt_rate.is_finite() || adapt_rate < 0.0
    {
        return -1;
    }
    let x_sl = std::slice::from_raw_parts_mut(x_ptr, 6);
    let p_sl = std::slice::from_raw_parts_mut(p_ptr, 36);
    let q_diag = std::slice::from_raw_parts(q_diag_ptr, 6);
    let r_diag = std::slice::from_raw_parts(r_diag_ptr, 6);
    let obs = std::slice::from_raw_parts(obs_ptr, 6);
    let mask = std::slice::from_raw_parts(mask_ptr, 6);
    for i in 0..6 {
        if !x_sl[i].is_finite() || !q_diag[i].is_finite() || q_diag[i] < 0.0
            || !r_diag[i].is_finite() || r_diag[i] < 0.0
        {
            return -1;
        }
    }

    let mut sym_p = [0.0_f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            let v = 0.5 * (p_sl[i * 6 + j] + p_sl[j * 6 + i]) + if i == j { 1e-9 } else { 0.0 };
            if !v.is_finite() { return -1; }
            sym_p[i * 6 + j] = v;
        }
    }
    let chol = match cholesky_6x6(&sym_p) {
        Some(l) => l,
        None => {
            let mut m6 = [[0.0_f64; 6]; 6];
            for i in 0..6 { for j in 0..6 { m6[i][j] = sym_p[i * 6 + j]; } }
            let (ev, vecs) = jacobi_eigh_sym::<6>(&m6);
            let mut c = [0.0_f64; 36];
            for j in 0..6 {
                let s = ev[j].max(1e-9).sqrt();
                for i in 0..6 { c[i * 6 + j] = vecs[i][j] * s; }
            }
            c
        }
    };
    let (gamma, w0, wi) = (7.0_f64.sqrt(), 1.0_f64 / 7.0, 0.5_f64 / 7.0);
    let mut pts = [[0.0_f64; 6]; 13];
    for j in 0..6 { pts[0][j] = x_sl[j]; }
    for k in 0..6 {
        for j in 0..6 {
            let sc = gamma * chol[j * 6 + k];
            pts[1 + k][j] = x_sl[j] + sc;
            pts[7 + k][j] = x_sl[j] - sc;
        }
    }
    for pt in &mut pts {
        let (x0_old, x1_old) = (pt[0], pt[1]);
        pt[0] = x0_old + x1_old * dt_s;
        pt[1] = x1_old + (gamma_vde_sq * x0_old + 18.0 * coil_i_obs) * dt_s;
    }
    let mut x_pred = [0.0_f64; 6];
    for (k, pt) in pts.iter().enumerate() {
        let w = if k == 0 { w0 } else { wi };
        for j in 0..6 { x_pred[j] += w * pt[j]; }
    }
    let mut p_pred = [0.0_f64; 36];
    for (k, pt) in pts.iter().enumerate() {
        let w = if k == 0 { w0 } else { wi };
        let mut d = [0.0_f64; 6];
        for j in 0..6 { d[j] = pt[j] - x_pred[j]; }
        for i in 0..6 { for j in 0..6 { p_pred[i * 6 + j] += w * d[i] * d[j]; } }
    }
    for i in 0..6 { p_pred[i * 6 + i] += q_diag[i]; }
    for i in 0..6 {
        for j in (i + 1)..6 {
            let s = 0.5 * (p_pred[i * 6 + j] + p_pred[j * 6 + i]);
            p_pred[i * 6 + j] = s;
            p_pred[j * 6 + i] = s;
        }
    }
    ukf6_joseph_update(&x_pred, &p_pred, r_diag, obs, mask, adapt_rate, x_sl, p_sl)
}
