//! Zero-panic Rust C ABI hot-path for 2D CameraPdeDetector (fog-invariant PDE + patch EVT + argmax).

use core::slice;

use crate::camera_stats::{clean_dead_pixels, edge_idx, median_mut, patch_evt_stats, percentile_mut};

/// Clean dead/NaN pixels & compute fog-invariant 2D PDE residual, toroidal backgrounds & stats.
/// `params` (len 6): [dt, t0_k, theta_min_k, alpha_th, inv_dx2, rad_coeff].
/// `out_scalars` (len 18): [t_bg, q0..q3, s_th, p_med, p_mad, r_med0, r_mad0, z_evt, act_f, tau_evt, z_thr, marfe_cnt, marfe_max, iy_q, ix_q].
#[no_mangle]
pub unsafe extern "C" fn helix_camera_pde_step(
    raw_ptr: *const f64, prev_f_ptr: *const f64, prev_th_ptr: *const f64,
    h_i: i32, w_i: i32, has_prev: i32, params_ptr: *const f64,
    out_clean_ptr: *mut f64, out_theta_ptr: *mut f64, out_q_tor_ptr: *mut f64,
    out_th_tor_ptr: *mut f64, out_dt_ptr: *mut f64, out_lap_ptr: *mut f64,
    out_rad_ptr: *mut f64, out_row_med_ptr: *mut f64, out_scalars_ptr: *mut f64,
) -> i32 {
    if raw_ptr.is_null() || params_ptr.is_null() || out_clean_ptr.is_null() || out_theta_ptr.is_null()
        || out_q_tor_ptr.is_null() || out_th_tor_ptr.is_null() || out_dt_ptr.is_null()
        || out_lap_ptr.is_null() || out_rad_ptr.is_null() || out_row_med_ptr.is_null() || out_scalars_ptr.is_null()
    {
        return -1;
    }
    if h_i < 8 || w_i < 8 || h_i > 512 || w_i > 512 {
        return -1;
    }
    if has_prev != 0 && (prev_f_ptr.is_null() || prev_th_ptr.is_null()) {
        return -1;
    }
    let (h, w, n) = (h_i as usize, w_i as usize, (h_i as usize) * (w_i as usize));
    let params = slice::from_raw_parts(params_ptr, 6);
    if params.iter().any(|v| !v.is_finite()) || params[0] <= 0.0 || params[2] <= 0.0 {
        return -1;
    }
    let (dt, t0_k, th_min, alpha_th, inv_dx2, rad_c) = (params[0], params[1], params[2], params[3], params[4], params[5]);
    let raw = slice::from_raw_parts(raw_ptr, n);
    let clean = slice::from_raw_parts_mut(out_clean_ptr, n);
    let theta = slice::from_raw_parts_mut(out_theta_ptr, n);
    let prev_f_opt = if has_prev != 0 { Some(slice::from_raw_parts(prev_f_ptr, n)) } else { None };
    clean_dead_pixels(raw, prev_f_opt, h, w, t0_k, clean);

    let (mut min_c, mut sort_stk) = (f64::INFINITY, [0.0_f64; 4096]);
    for &x in clean.iter() { if x < min_c { min_c = x; } }
    let mut sort_vec;
    let t_bg = if min_c >= t0_k { t0_k } else {
        let sc_s: &mut [f64] = if n <= 4096 { sort_stk[..n].copy_from_slice(clean); &mut sort_stk[..n] } else { sort_vec = clean.to_vec(); &mut sort_vec };
        t0_k.min(percentile_mut(sc_s, 0.02))
    };
    let mut th_max = th_min;
    for i in 0..n {
        let tv = (clean[i] - t_bg).max(th_min);
        theta[i] = tv;
        if tv > th_max { th_max = tv; }
    }
    let sc = slice::from_raw_parts_mut(out_scalars_ptr, 18);
    sc.fill(0.0);
    let s_th = (th_max - th_min).max(th_min);
    sc[0] = t_bg; sc[5] = s_th;
    if has_prev == 0 { return 0; }
    let prev_f = prev_f_opt.unwrap();
    let prev_th = slice::from_raw_parts(prev_th_ptr, n);
    let step_q = if h.min(w) >= 32 { 2 } else { 1 };
    let (dh, dw) = ((h + step_q - 1) / step_q, (w + step_q - 1) / step_q);
    let (hy, hx) = (dh / 2, dw / 2);
    if dh * dw <= 1024 {
        let mut qb = [[0.0_f64; 289]; 4];
        let mut qc = [0usize; 4];
        for dy in 0..dh {
            let (y, qy) = (dy * step_q, if dy < hy { 0 } else { 2 });
            for dx in 0..dw {
                let k = qy + if dx < hx { 0 } else { 1 };
                qb[k][qc[k]] = clean[y * w + dx * step_q] - prev_f[y * w + dx * step_q];
                qc[k] += 1;
            }
        }
        for k in 0..4 { sc[1 + k] = median_mut(&mut qb[k][..qc[k]]); }
    } else {
        let mut qbuf = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for dy in 0..dh {
            let (y, qy) = (dy * step_q, if dy < hy { 0 } else { 2 });
            for dx in 0..dw { qbuf[qy + if dx < hx { 0 } else { 1 }].push(clean[y * w + dx * step_q] - prev_f[y * w + dx * step_q]); }
        }
        for k in 0..4 { sc[1 + k] = median_mut(&mut qbuf[k]); }
    }

    let (dt_o, lap_o, rad_o) = (slice::from_raw_parts_mut(out_dt_ptr, n), slice::from_raw_parts_mut(out_lap_ptr, n), slice::from_raw_parts_mut(out_rad_ptr, n));
    let (q_tor, th_tor, row_med) = (slice::from_raw_parts_mut(out_q_tor_ptr, n), slice::from_raw_parts_mut(out_th_tor_ptr, n), slice::from_raw_parts_mut(out_row_med_ptr, h));
    let tb0 = t_bg.max(0.0);
    let tbg4 = { let t2 = tb0 * tb0; t2 * t2 };
    let (inv_dts, lap_c, rad_s, sx) = (1.0 / (dt * s_th), alpha_th * inv_dx2 / s_th, rad_c / s_th, if w >= 32 { 2 } else { 1 });
    let mut rq = [0.0_f64; 512];
    let mut rt = [0.0_f64; 512];
    let mut rd = [0.0_f64; 512];
    let (mut best_q, mut best_qi) = (f64::NEG_INFINITY, 0usize);
    for y in 0..h {
        let (ym, yp) = (edge_idx(y as isize - 1, h), edge_idx(y as isize + 1, h));
        let mut rc = 0usize;
        for x in 0..w {
            let (xm, xp) = (edge_idx(x as isize - 1, w), edge_idx(x as isize + 1, w));
            let i = y * w + x;
            let dtn = (theta[i] - prev_th[i]) * inv_dts;
            let lap = lap_c * (theta[ym * w + x] + theta[yp * w + x] + theta[y * w + xm] + theta[y * w + xp] - 4.0 * theta[i]);
            let c0 = clean[i].max(0.0);
            let c2 = c0 * c0;
            let rad = rad_s * (c2 * c2 - tbg4);
            dt_o[i] = dtn; lap_o[i] = lap; rad_o[i] = rad;
            let qv = dtn - lap + rad;
            q_tor[i] = qv;
            if x % sx == 0 { rq[rc] = qv; rt[rc] = theta[i]; rd[rc] = dtn; rc += 1; }
        }
        let (mq, mt, md) = (median_mut(&mut rq[..rc]), median_mut(&mut rt[..rc]), median_mut(&mut rd[..rc]));
        row_med[y] = md;
        for x in 0..w {
            let i = y * w + x;
            let qt = q_tor[i] - mq;
            q_tor[i] = qt;
            th_tor[i] = theta[i] - mt;
            if qt > best_q { best_q = qt; best_qi = i; }
        }
    }
    let (p_med, p_mad, z_evt, act_f, tau_evt, z_thr) = patch_evt_stats(q_tor, h, w);
    sc[6] = p_med; sc[7] = p_mad; sc[10] = z_evt; sc[11] = act_f; sc[12] = tau_evt; sc[13] = z_thr;
    let mut rm_s = [0.0_f64; 512];
    rm_s[..h].copy_from_slice(row_med);
    sc[8] = median_mut(&mut rm_s[..h]);
    for v in &mut rm_s[..h] { *v = (*v - sc[8]).abs(); }
    sc[9] = (median_mut(&mut rm_s[..h]) * 1.4826).max(0.06);
    let (mut m_cnt, mut m_max) = (0usize, f64::NEG_INFINITY);
    for &rm in row_med.iter() {
        if rm > m_max { m_max = rm; }
        if (rm - sc[8]) / sc[9] > z_thr { m_cnt += 1; }
    }
    sc[14] = m_cnt as f64; sc[15] = m_max; sc[16] = (best_qi / w) as f64; sc[17] = (best_qi % w) as f64;
    0
}
