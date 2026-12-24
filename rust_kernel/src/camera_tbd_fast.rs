//! Zero-panic Rust C ABI hot-path for 32x32 12-direction cone DP-TBD (SubSnrTrackBeforeDetect).

use core::slice;

use crate::camera_stats::median_mut;

const DIRS_12: [(isize, isize); 12] = [
    (0, 1), (1, 2), (1, 1), (1, 0), (1, -1), (1, -2),
    (0, -1), (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
];

/// Accumulate one 2D residual frame through 3x3 binomial -> 2x2 maxpool -> MAD -> 12-dir cone DP.
/// Reads `dp_ptr`, writes updated DP to `dp_next_ptr` (caller swaps buffers — zero memcpy!).
/// `out_res` (len 3): [peak_score, peak_py_full, peak_px_full].
#[no_mangle]
pub unsafe extern "C" fn helix_camera_tbd_step(
    res_ptr: *const f64, h_i: i32, w_i: i32, gamma: f64,
    dp_ptr: *const f64, dp_next_ptr: *mut f64, out_res_ptr: *mut f64,
) -> i32 {
    if res_ptr.is_null() || dp_ptr.is_null() || dp_next_ptr.is_null() || out_res_ptr.is_null() {
        return -1;
    }
    if h_i < 8 || w_i < 8 || h_i > 512 || w_i > 512 || !gamma.is_finite() || gamma < 0.0 || gamma > 1.0 {
        return -1;
    }
    let (h, w) = (h_i as usize, w_i as usize);
    let (h2, w2) = (h / 2, w / 2);
    let n = h * w;
    let res = slice::from_raw_parts(res_ptr, n);
    if res.iter().any(|v| !v.is_finite()) {
        return -1;
    }
    let bh_n = (h + 2) * w;
    let mut bh_stk = [0.0_f64; 4224];
    let mut bh_vec = Vec::new();
    let bh: &mut [f64] = if bh_n <= 4224 { &mut bh_stk[..bh_n] } else { bh_vec.resize(bh_n, 0.0); &mut bh_vec };
    for py in 0..(h + 2) {
        let sy = if py == 0 { 0 } else if py > h { h - 1 } else { py - 1 };
        let row = &res[sy * w..(sy + 1) * w];
        let out_r = &mut bh[py * w..(py + 1) * w];
        out_r[0] = 0.75 * row[0] + 0.25 * row[1];
        for x in 1..(w - 1) {
            out_r[x] = 0.25 * row[x - 1] + 0.50 * row[x] + 0.25 * row[x + 1];
        }
        out_r[w - 1] = 0.25 * row[w - 2] + 0.75 * row[w - 1];
    }
    let n2 = h2 * w2;
    let mut mp_stk = [0.0_f64; 1024];
    let mut mp_vec = Vec::new();
    let mp: &mut [f64] = if n2 <= 1024 { &mut mp_stk[..n2] } else { mp_vec.resize(n2, 0.0); &mut mp_vec };
    let (mut r_top, mut r_bot) = ([0.0_f64; 512], [0.0_f64; 512]);
    let w_even = w2 * 2;
    for y2 in 0..h2 {
        let (y0, y1) = (2 * y2, 2 * y2 + 1);
        for x in 0..w_even {
            r_top[x] = 0.25 * bh[y0 * w + x] + 0.50 * bh[(y0 + 1) * w + x] + 0.25 * bh[(y0 + 2) * w + x];
            r_bot[x] = 0.25 * bh[y1 * w + x] + 0.50 * bh[(y1 + 1) * w + x] + 0.25 * bh[(y1 + 2) * w + x];
        }
        for x2 in 0..w2 {
            mp[y2 * w2 + x2] = r_top[2 * x2].max(r_top[2 * x2 + 1]).max(r_bot[2 * x2].max(r_bot[2 * x2 + 1]));
        }
    }
    let st = if h2.min(w2) >= 16 { 2 } else { 1 };
    let mut ms_stk = [0.0_f64; 289];
    let mut ms_vec = Vec::new();
    let mn = (h2 / st + 1) * (w2 / st + 1);
    let ms: &mut [f64] = if mn <= 289 { &mut ms_stk[..mn] } else { ms_vec.resize(mn, 0.0); &mut ms_vec };
    let (mut mc, mut y) = (0usize, 0usize);
    while y < h2 {
        let mut x = 0;
        while x < w2 { ms[mc] = mp[y * w2 + x]; mc += 1; x += st; }
        y += st;
    }
    let med = median_mut(&mut ms[..mc]);
    for v in &mut ms[..mc] { *v = (*v - med).abs(); }
    let inv_mad = 1.0 / (median_mut(&mut ms[..mc]) * 1.4826).max(0.06);
    let mut z_stk = [0.0_f64; 1024];
    let mut z_vec = Vec::new();
    let z: &mut [f64] = if n2 <= 1024 { &mut z_stk[..n2] } else { z_vec.resize(n2, 0.0); &mut z_vec };
    for i in 0..n2 {
        z[i] = ((mp[i] - med) * inv_mad - 1.03).clamp(-1.5, 6.0);
    }

    let dp = slice::from_raw_parts(dp_ptr, 12 * n2);
    let dpn = slice::from_raw_parts_mut(dp_next_ptr, 12 * n2);
    let mut best_score = -1.0_f64;
    let (mut best_py, mut best_px) = (0usize, 0usize);
    for (d, &(dy, dx)) in DIRS_12.iter().enumerate() {
        let (o_m, o_0, o_p, o_d) = (((d + 11) % 12) * n2, d * n2, ((d + 1) % 12) * n2, d * n2);
        let y_lo = dy.max(0) as usize;
        let y_hi = (h2 as isize + dy.min(0)).max(0) as usize;
        let x_lo = dx.max(0) as usize;
        let x_hi = (w2 as isize + dx.min(0)).max(0) as usize;
        for yy in 0..h2 {
            let row_d = &mut dpn[o_d + yy * w2..o_d + (yy + 1) * w2];
            let z_r = &z[yy * w2..(yy + 1) * w2];
            if yy < y_lo || yy >= y_hi {
                for xx in 0..w2 {
                    let nv = z_r[xx].max(0.0);
                    row_d[xx] = nv;
                    if nv > best_score { best_score = nv; best_py = yy; best_px = xx; }
                }
                continue;
            }
            let sy = (yy as isize - dy) as usize;
            let (sm, s0, sp) = (&dp[o_m + sy * w2..], &dp[o_0 + sy * w2..], &dp[o_p + sy * w2..]);
            for xx in 0..x_lo {
                let nv = z_r[xx].max(0.0);
                row_d[xx] = nv;
                if nv > best_score { best_score = nv; best_py = yy; best_px = xx; }
            }
            for xx in x_lo..x_hi {
                let sx = (xx as isize - dx) as usize;
                let pv = sm[sx].max(s0[sx].max(sp[sx]));
                let nv = (z_r[xx] + gamma * pv).max(0.0);
                row_d[xx] = nv;
                if nv > best_score { best_score = nv; best_py = yy; best_px = xx; }
            }
            for xx in x_hi..w2 {
                let nv = z_r[xx].max(0.0);
                row_d[xx] = nv;
                if nv > best_score { best_score = nv; best_py = yy; best_px = xx; }
            }
        }
    }
    let out = slice::from_raw_parts_mut(out_res_ptr, 3);
    out[0] = best_score.max(0.0);
    out[1] = 2.0 * (best_py as f64) + 0.5;
    out[2] = 2.0 * (best_px as f64) + 0.5;
    0
}
