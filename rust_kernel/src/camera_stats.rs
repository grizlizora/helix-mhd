//! Shared zero-panic 2D camera statistics & dead-pixel sanitizer for Rust CameraPde/DP-TBD.

use core::cmp::Ordering;

#[inline]
fn fcmp(a: &f64, b: &f64) -> Ordering {
    if a < b { Ordering::Less } else if a > b { Ordering::Greater } else { Ordering::Equal }
}

pub fn median_mut(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 { return 0.0; }
    let m = n >> 1;
    let (_, mid, _) = v.select_nth_unstable_by(m, fcmp);
    let hi = *mid;
    if (n & 1) == 1 { return hi; }
    let mut lo = f64::NEG_INFINITY;
    for &x in &v[..m] { if x > lo { lo = x; } }
    0.5 * (lo + hi)
}

pub fn percentile_mut(v: &mut [f64], q: f64) -> f64 {
    let n = v.len();
    if n == 0 { return 0.0; }
    let pos = q * ((n - 1) as f64);
    let (lo_i, hi_i) = ((pos.floor() as usize).min(n - 1), ((pos.floor() as usize) + 1).min(n - 1));
    let (_, lo_ref, right) = v.select_nth_unstable_by(lo_i, fcmp);
    let lo = *lo_ref;
    if hi_i == lo_i { return lo; }
    let mut hi = f64::INFINITY;
    for &x in right.iter() { if x < hi { hi = x; } }
    lo + (pos - lo_i as f64) * (hi - lo)
}

#[inline]
pub fn refl_idx(i: isize, n: usize) -> usize {
    if i < 0 { 1.min(n - 1) } else if (i as usize) >= n { n.saturating_sub(2) } else { i as usize }
}

#[inline]
pub fn edge_idx(i: isize, n: usize) -> usize {
    if i < 0 { 0 } else if (i as usize) >= n { n - 1 } else { i as usize }
}

pub fn clean_dead_pixels(raw: &[f64], prev_f: Option<&[f64]>, h: usize, w: usize, t0_k: f64, clean: &mut [f64]) {
    let n = h * w;
    let any_bad = raw.iter().any(|x| !x.is_finite());
    let mut bad_nf = vec![false; if any_bad { n } else { 0 }];
    let mut arr_owned = Vec::new();
    let arr: &[f64] = if any_bad {
        let mut fin_vals = Vec::with_capacity(n);
        for i in 0..n {
            if raw[i].is_finite() { fin_vals.push(raw[i]); } else { bad_nf[i] = true; }
        }
        let fill = if fin_vals.is_empty() { t0_k } else { median_mut(&mut fin_vals) };
        arr_owned.resize(n, fill);
        for i in 0..n { if !bad_nf[i] { arr_owned[i] = raw[i]; } }
        &arr_owned
    } else {
        raw
    };

    let dn = (h / 2 + 1) * (w / 2 + 1);
    let mut diff_stk = [0.0_f64; 1089];
    let mut diff_vec = Vec::new();
    let diff_s: &mut [f64] = if dn <= 1089 { &mut diff_stk[..dn] } else { diff_vec.resize(dn, 0.0); &mut diff_vec };
    let (mut dc, mut y) = (0usize, 0usize);
    while y < h {
        let (ym, yp) = (refl_idx(y as isize - 1, h) * w, refl_idx(y as isize + 1, h) * w);
        let (yr, mut x) = (y * w, 0usize);
        while x < w {
            let (xm, xp) = (refl_idx(x as isize - 1, w), refl_idx(x as isize + 1, w));
            let nb = 0.25 * (arr[ym + x] + arr[yp + x] + arr[yr + xm] + arr[yr + xp]);
            diff_s[dc] = (arr[yr + x] - nb).abs();
            dc += 1;
            x += 2;
        }
        y += 2;
    }
    let mad = (median_mut(&mut diff_s[..dc]) * 1.4826).max(1.0);
    let (thr6, thr4) = (6.0 * mad, 4.0 * mad);
    for yy in 0..h {
        let (ym, yp, yr) = (refl_idx(yy as isize - 1, h) * w, refl_idx(yy as isize + 1, h) * w, yy * w);
        for xx in 0..w {
            let (xm, xp) = (refl_idx(xx as isize - 1, w), refl_idx(xx as isize + 1, w));
            let idx = yr + xx;
            let (v, n0, n1, n2, n3) = (arr[idx], arr[ym + xx], arr[yp + xx], arr[yr + xm], arr[yr + xp]);
            let nb = 0.25 * (n0 + n1 + n2 + n3);
            let d = (v - nb).abs();
            let mut stuck = any_bad && bad_nf[idx];
            if !stuck && (d > thr6 || (prev_f.is_some() && d > thr4)) {
                let hi = n0.max(n1).max(n2.max(n3));
                let lo = n0.min(n1).min(n2.min(n3));
                let iso = (v - hi) > 0.65 * (v - nb).max(0.0) || (lo - v) > 0.65 * (nb - v).max(0.0);
                if iso && (d > thr6 || prev_f.map_or(false, |pf| (v - pf[idx]).abs() < 1e-9)) {
                    stuck = true;
                }
            }
            clean[idx] = if stuck { nb } else { v };
        }
    }
}

pub fn patch_evt_stats(q_tor: &[f64], h: usize, w: usize) -> (f64, f64, f64, f64, f64, f64) {
    let ps = if h.min(w) >= 16 { 8 } else { 2 };
    let (ph, pw) = ((ps - h % ps) % ps, (ps - w % ps) % ps);
    let (py, px) = ((h + ph) / ps, (w + pw) / ps);
    let np = py * px;
    let (mut p_stk, mut pm_stk) = ([0.0_f64; 64], [0.0_f64; 64]);
    let (mut p_vec, mut pm_vec) = (Vec::new(), Vec::new());
    let patches: &mut [f64] = if np <= 64 { &mut p_stk[..np] } else { p_vec.resize(np, 0.0); &mut p_vec };
    let pm: &mut [f64] = if np <= 64 { &mut pm_stk[..np] } else { pm_vec.resize(np, 0.0); &mut pm_vec };
    for by in 0..py {
        for bx in 0..px {
            let mut mx = f64::NEG_INFINITY;
            for oy in 0..ps {
                let y = (by * ps + oy).min(h - 1);
                for ox in 0..ps {
                    let v = q_tor[y * w + (bx * ps + ox).min(w - 1)];
                    if v > mx { mx = v; }
                }
            }
            let k = by * px + bx;
            patches[k] = mx;
            pm[k] = mx;
        }
    }
    let p_med = median_mut(pm);
    for i in 0..np { pm[i] = (patches[i] - p_med).abs(); }
    let p_mad = (median_mut(pm) * 1.4826).max(0.06);
    let tau_evt = (2.0 * (np.max(2) as f64).ln()).sqrt();
    let z_thr = tau_evt + if p_mad > 1.8 && h.min(w) >= 16 { 3.2 } else { 0.0 };
    let (mut z_max, mut act_cnt) = (f64::NEG_INFINITY, 0usize);
    for &p in patches.iter() {
        let z = (p - p_med) / p_mad;
        if z > z_max { z_max = z; }
        if z > z_thr { act_cnt += 1; }
    }
    (p_med, p_mad, z_max, (act_cnt as f64) / (np.max(1) as f64), tau_evt, z_thr)
}
