//! Real-time 4-sensor Sheaf Laplacian fuser with 50/50 split-attack rejection.

use crate::linalg_small::{median_sorted, sort_slice};

/// # Safety
/// `readings_ptr` must have 4 f64s; output pointers must be non-null.
#[no_mangle]
pub unsafe extern "C" fn helix_sheaf_fuse4(
    readings_ptr: *const f64, expected_scale: f64,
    out_fused: *mut f64, out_energy: *mut f64, out_quorum: *mut i32,
) -> i32 {
    if readings_ptr.is_null() || out_fused.is_null() || out_energy.is_null() || out_quorum.is_null()
        || !expected_scale.is_finite() || expected_scale <= 0.0
    {
        return -1;
    }
    let x = std::slice::from_raw_parts(readings_ptr, 4);
    let mut fin = [0.0_f64; 4];
    let mut n_fin = 0usize;
    for &v in x {
        if v.is_finite() { fin[n_fin] = v; n_fin += 1; }
    }
    if n_fin == 0 {
        *out_fused = 0.0; *out_energy = 0.0; *out_quorum = 0;
        return 0;
    }
    sort_slice(&mut fin[..n_fin]);
    let med = median_sorted(&fin[..n_fin]);
    let mut xc = [0.0_f64; 4];
    for i in 0..4 { xc[i] = if x[i].is_finite() { x[i] } else { med }; }
    let sum_xc = xc[0] + xc[1] + xc[2] + xc[3];
    let sum_sq = xc[0] * xc[0] + xc[1] * xc[1] + xc[2] * xc[2] + xc[3] * xc[3];
    let raw_e = (4.0 / 3.0) * sum_sq - (1.0 / 3.0) * sum_xc * sum_xc;
    let energy = if raw_e.is_finite() { raw_e.max(0.0) } else { 0.0 };
    let mut devs = [0.0_f64; 4];
    for i in 0..n_fin { devs[i] = (fin[i] - med).abs(); }
    sort_slice(&mut devs[..n_fin]);
    let mad = (median_sorted(&devs[..n_fin]) * 1.4826).max(expected_scale);

    let mut valid = [0.0_f64; 4];
    let mut n_val = 0usize;
    for &v in x {
        if v.is_finite() && (v - med).abs() / mad <= 3.5 { valid[n_val] = v; n_val += 1; }
    }
    *out_energy = energy;
    if n_val >= 2 {
        let (mut vmin, mut vmax, mut vsum) = (valid[0], valid[0], 0.0_f64);
        for &v in &valid[..n_val] {
            if v < vmin { vmin = v; }
            if v > vmax { vmax = v; }
            vsum += v;
        }
        let lim = (6.0 * expected_scale).max(0.35 * med.abs().max(1e-6));
        *out_quorum = if (vmax - vmin) <= lim { 1 } else { 0 };
        *out_fused = vsum / (n_val as f64);
    } else {
        *out_quorum = 0;
        *out_fused = med;
    }
    0
}
