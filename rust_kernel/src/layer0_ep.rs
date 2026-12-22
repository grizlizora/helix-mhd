//! Real-time 3x3 SSI-DMD generator and circular ring EP2/EP3 driver.

use crate::helix_ep2_kappa;
use crate::layer0_ep3::ep3_prox_pure_imag;
use crate::linalg_small::solve_nxn;

fn ssi_dmd_3x3_inner(y: &[[f64; 32]; 3], n_t: usize, dt_s: f64, reg: f64) -> Option<[[f64; 3]; 3]> {
    let mut mean = [0.0_f64; 3];
    for r in 0..3 {
        let mut s = 0.0_f64;
        for t in 0..n_t {
            let v = y[r][t];
            if !v.is_finite() { return None; }
            s += v;
        }
        mean[r] = s / (n_t as f64);
    }
    let m = (n_t - 1) as f64;
    let (mut c0, mut c1) = ([[0.0_f64; 3]; 3], [[0.0_f64; 3]; 3]);
    for t in 0..(n_t - 1) {
        let y0 = [y[0][t] - mean[0], y[1][t] - mean[1], y[2][t] - mean[2]];
        let y1 = [y[0][t + 1] - mean[0], y[1][t + 1] - mean[1], y[2][t + 1] - mean[2]];
        for r in 0..3 {
            for c in 0..3 { c0[r][c] += y0[r] * y0[c]; c1[r][c] += y1[r] * y0[c]; }
        }
    }
    for r in 0..3 {
        for c in 0..3 { c0[r][c] /= m; c1[r][c] /= m; }
    }
    let mut a_p = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 { a_p[r][c] = c0[c][r] + if r == c { reg } else { 0.0 }; }
    }
    let mut prop = [[0.0_f64; 3]; 3];
    for row in 0..3 { prop[row] = solve_nxn::<3>(&a_p, &c1[row])?; }
    let mut a_c = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 { a_c[r][c] = prop[c][r] + if r == c { 1.0 + reg } else { 0.0 }; }
    }
    let scale = -2.0 / dt_s;
    let mut h_im = [[0.0_f64; 3]; 3];
    for row in 0..3 {
        let rhs = [
            (if row == 0 { 1.0 } else { 0.0 }) - prop[row][0],
            (if row == 1 { 1.0 } else { 0.0 }) - prop[row][1],
            (if row == 2 { 1.0 } else { 0.0 }) - prop[row][2],
        ];
        let sol = solve_nxn::<3>(&a_c, &rhs)?;
        for c in 0..3 { h_im[row][c] = scale * sol[c]; }
    }
    Some(h_im)
}

/// # Safety
/// `samples_ptr` must have `3 * n_samples` f64s (row-major); `h_im_out` must have 9 f64s.
#[no_mangle]
pub unsafe extern "C" fn helix_ssi_dmd_3x3(
    samples_ptr: *const f64, n_samples: i32, dt_s: f64, reg: f64, h_im_out: *mut f64,
) -> i32 {
    if samples_ptr.is_null() || h_im_out.is_null() || !(4..=32).contains(&n_samples)
        || !dt_s.is_finite() || dt_s <= 0.0 || !reg.is_finite() || reg < 0.0
    {
        return -1;
    }
    let n_t = n_samples as usize;
    let src = std::slice::from_raw_parts(samples_ptr, 3 * n_t);
    let mut y = [[0.0_f64; 32]; 3];
    for r in 0..3 { for t in 0..n_t { y[r][t] = src[r * n_t + t]; } }
    let out = std::slice::from_raw_parts_mut(h_im_out, 9);
    match ssi_dmd_3x3_inner(&y, n_t, dt_s, reg) {
        Some(b) => {
            for r in 0..3 { for c in 0..3 { out[r * 3 + c] = b[r][c]; } }
            0
        }
        None => -1,
    }
}

/// # Safety
/// Pointers must be non-null; `ring_ptr` must hold `cap * 3` f64s (`6 <= cap <= 32`).
#[no_mangle]
pub unsafe extern "C" fn helix_ssi_ring_ep3(
    ring_ptr: *mut f64, count_ptr: *mut i32, head_ptr: *mut i32, cap: i32,
    s0: f64, s1: f64, s2: f64, dt_s: f64, reg: f64, sigma_delta: f64,
    out_ep_kappa: *mut f64, out_ep_k: *mut f64, out_ep3_prox: *mut f64,
) -> i32 {
    if ring_ptr.is_null() || count_ptr.is_null() || head_ptr.is_null()
        || out_ep_kappa.is_null() || out_ep_k.is_null() || out_ep3_prox.is_null()
        || !(6..=32).contains(&cap) || !dt_s.is_finite() || dt_s <= 0.0
        || !reg.is_finite() || reg < 0.0 || !sigma_delta.is_finite()
        || !(s0.is_finite() && s1.is_finite() && s2.is_finite())
    {
        return -1;
    }
    let prev_cnt = *count_ptr;
    if prev_cnt < 0 || prev_cnt > cap {
        return -1;
    }
    let cap_u = cap as usize;
    let ring = std::slice::from_raw_parts_mut(ring_ptr, cap_u * 3);
    let mut head = (*head_ptr).rem_euclid(cap) as usize;
    ring[head * 3] = s0;
    ring[head * 3 + 1] = s1;
    ring[head * 3 + 2] = s2;
    head = (head + 1) % cap_u;
    let count = (prev_cnt + 1).min(cap) as usize;
    *head_ptr = head as i32;
    *count_ptr = count as i32;
    if count < 6 {
        *out_ep_kappa = 1.0; *out_ep_k = 1.0; *out_ep3_prox = 0.0;
        return 0;
    }
    let start = if count == cap_u { head } else { 0 };
    let mut y = [[0.0_f64; 32]; 3];
    for t in 0..count {
        let idx = (start + t) % cap_u;
        y[0][t] = ring[idx * 3]; y[1][t] = ring[idx * 3 + 1]; y[2][t] = ring[idx * 3 + 2];
    }
    match ssi_dmd_3x3_inner(&y, count, dt_s, reg) {
        Some(b) => {
            let ek = helix_ep2_kappa(0.0, b[0][0], 0.0, b[0][1], 0.0, b[1][0], 0.0, b[1][1], sigma_delta);
            *out_ep_kappa = ek;
            *out_ep_k = 1.0 / ek.max(1e-6);
            *out_ep3_prox = ep3_prox_pure_imag(&b);
            1
        }
        None => { *out_ep_kappa = 1.0; *out_ep_k = 1.0; *out_ep3_prox = 0.0; 0 }
    }
}
