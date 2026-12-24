//! Real-time 4-channel SVD Latent Confounder Synthesizer (ring push + 4x4 Jacobi).

use crate::jacobi::jacobi_eigh_sym;
use crate::linalg_small::{median_sorted, sort_slice};

/// # Safety
/// `ring_ptr` must hold `win * 4` f64s (`4 <= win <= 32`); all pointers non-null.
#[no_mangle]
pub unsafe extern "C" fn helix_confounder_push_update(
    ring_ptr: *mut f64, count_ptr: *mut i32, idx_ptr: *mut i32, win: i32,
    r0: f64, r1: f64, r2: f64, r3: f64,
    out_detected: *mut i32, out_dom_ratio: *mut f64, out_mad_z: *mut f64, out_loading: *mut f64,
) -> i32 {
    if ring_ptr.is_null() || count_ptr.is_null() || idx_ptr.is_null()
        || out_detected.is_null() || out_dom_ratio.is_null()
        || out_mad_z.is_null() || out_loading.is_null() || !(4..=32).contains(&win)
    {
        return -1;
    }
    let prev_cnt = *count_ptr;
    if prev_cnt < 0 || prev_cnt > win {
        return -1;
    }
    if !(r0.is_finite() && r1.is_finite() && r2.is_finite() && r3.is_finite()) {
        *out_detected = 0; *out_dom_ratio = 0.0; *out_mad_z = 0.0; *out_loading = 0.0;
        return 0;
    }
    let w_u = win as usize;
    let ring = std::slice::from_raw_parts_mut(ring_ptr, w_u * 4);
    let idx = (*idx_ptr).rem_euclid(win) as usize;
    ring[idx * 4] = r0; ring[idx * 4 + 1] = r1; ring[idx * 4 + 2] = r2; ring[idx * 4 + 3] = r3;
    let next_idx = (idx + 1) % w_u;
    let count = (prev_cnt + 1).min(win) as usize;
    *idx_ptr = next_idx as i32;
    *count_ptr = count as i32;
    if count < 4 {
        *out_detected = 0; *out_dom_ratio = 0.0; *out_mad_z = 0.0; *out_loading = 0.0;
        return 0;
    }
    let mut col_med = [0.0_f64; 4];
    for c in 0..4 {
        let mut col = [0.0_f64; 32];
        for r in 0..count { col[r] = ring[r * 4 + c]; }
        sort_slice(&mut col[..count]);
        col_med[c] = median_sorted(&col[..count]);
    }
    let mut cent = [[0.0_f64; 4]; 32];
    let mut gram = [[0.0_f64; 4]; 4];
    for r in 0..count {
        for c in 0..4 { cent[r][c] = ring[r * 4 + c] - col_med[c]; }
        for i in 0..4 { for j in 0..4 { gram[i][j] += cent[r][i] * cent[r][j]; } }
    }
    let (evals, evecs) = jacobi_eigh_sym::<4>(&gram);
    let s2 = [evals[3].max(0.0), evals[2].max(0.0), evals[1].max(0.0), evals[0].max(0.0)];
    let energy = s2[0] + s2[1] + s2[2] + s2[3];
    if !energy.is_finite() || energy <= 1e-12 {
        *out_detected = 0; *out_dom_ratio = 0.0; *out_mad_z = 0.0; *out_loading = 0.0;
        return 0;
    }
    let dom_ratio = s2[0] / energy;
    let gap_ratio = s2[0].sqrt() / s2[1].sqrt().max(1e-6);
    let mut v0 = [evecs[0][3], evecs[1][3], evecs[2][3], evecs[3][3]];
    let (mut max_k, mut coherence) = (0usize, v0[0].abs());
    for k in 1..4 {
        if v0[k].abs() > coherence { coherence = v0[k].abs(); max_k = k; }
    }
    if v0[max_k] < 0.0 { for v in &mut v0 { *v = -*v; } }
    let mut proj = [0.0_f64; 32];
    for r in 0..count {
        proj[r] = cent[r][0] * v0[0] + cent[r][1] * v0[1] + cent[r][2] * v0[2] + cent[r][3] * v0[3];
    }
    let last_proj = proj[(next_idx + count - 1) % count];
    let mut p_sorted = proj;
    sort_slice(&mut p_sorted[..count]);
    let med_p = median_sorted(&p_sorted[..count]);
    let mut devs = [0.0_f64; 32];
    for r in 0..count { devs[r] = (proj[r] - med_p).abs(); }
    sort_slice(&mut devs[..count]);
    let mad = (median_sorted(&devs[..count]) * 1.4826).max(1e-5);
    let mad_z = (last_proj - med_p).abs() / mad;
    if !(dom_ratio.is_finite() && gap_ratio.is_finite() && mad_z.is_finite() && last_proj.is_finite()) {
        *out_detected = 0; *out_dom_ratio = 0.0; *out_mad_z = 0.0; *out_loading = 0.0;
        return 0;
    }
    *out_detected = if dom_ratio > 0.62 && gap_ratio > 1.8 && mad_z > 2.5 && coherence < 0.96 { 1 } else { 0 };
    *out_dom_ratio = dom_ratio;
    *out_mad_z = mad_z;
    *out_loading = last_proj;
    1
}
