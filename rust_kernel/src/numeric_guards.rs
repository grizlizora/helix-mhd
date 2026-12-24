//! Zero-panic, zero-alloc numeric & control guards (FTZ, NaN-max, McCormick, Hodge, AIF, Freivalds, i128).

#[inline]
pub fn flush_subnormal_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    if ((bits >> 52) & 0x7ff) == 0 { f64::from_bits(bits & (1u64 << 63)) } else { x }
}

#[inline]
pub fn nan_fmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if a >= b { a } else { b }
}

#[inline]
pub fn mccormick_bilinear(x: f64, y: f64, xl: f64, xu: f64, yl: f64, yu: f64) -> (f64, f64) {
    let w_lo = nan_fmax(xl * y + x * yl - xl * yl, xu * y + x * yu - xu * yu);
    let w_hi = -nan_fmax(-(xu * y + x * yl - xu * yl), -(xl * y + x * yu - xl * yu));
    (w_lo, w_hi)
}

pub fn hodge_cycle_h1(flows: &[f64], weights: &[f64]) -> f64 {
    if flows.is_empty() || flows.len() != weights.len() { return 0.0; }
    let (mut sum_f, mut sum_inv_w) = (0.0_f64, 0.0_f64);
    for (&f, &w) in flows.iter().zip(weights.iter()) {
        if !f.is_finite() || !w.is_finite() || w <= 0.0 { return 0.0; }
        sum_f += f;
        sum_inv_w += 1.0 / w;
    }
    if sum_inv_w <= 1e-18 { 0.0 } else { sum_f.abs() / sum_inv_w.sqrt() }
}

pub fn cbf_aci_aif_step(
    h_cur: f64, h_prev: f64, gamma: f64, lh_tau: f64,
    z1: f64, z2: f64, theta_ref: f64, mu: f64, dt: f64,
) -> (f64, f64, f64) {
    let z1_0 = if z1.is_finite() { z1.clamp(0.0, 20.0) } else { 0.0 };
    let z2_0 = if z2.is_finite() { z2.clamp(0.0, 20.0) } else { 0.0 };
    if ![h_cur, h_prev, gamma, lh_tau, theta_ref, mu, dt].iter().all(|v| v.is_finite()) || dt <= 0.0 {
        return (z1_0, z2_0, 1.0);
    }
    let viol = ((1.0 - gamma.clamp(0.0, 1.0)) * h_prev + lh_tau.max(0.0) - h_cur).max(0.0);
    let (ann, m) = (z1_0 * z2_0, mu.max(0.0));
    let z1_n = (z1_0 + dt * (m * (theta_ref.max(0.0) + viol) - ann)).clamp(0.0, 20.0);
    let z2_n = (z2_0 + dt * (m * (1.0 + h_cur.max(0.0)) - ann)).clamp(0.0, 20.0);
    (z1_n, z2_n, (1.0 + 0.35 * (z1_n - z2_n).max(0.0) + 0.5 * viol).clamp(1.0, 2.5))
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

pub fn higham_freivalds_3x3(a: &[f64; 9], b: &[f64; 9], c: &[f64; 9], seed: u64) -> bool {
    if !a.iter().chain(b.iter()).chain(c.iter()).all(|v| v.is_finite()) { return false; }
    let mut st = seed;
    for _ in 0..4 {
        let r = [
            if (splitmix64(&mut st) & 1) == 0 { 1.0 } else { -1.0 },
            if (splitmix64(&mut st) & 1) == 0 { 1.0 } else { -1.0 },
            if (splitmix64(&mut st) & 1) == 0 { 1.0 } else { -1.0 },
        ];
        let (mut br, mut abr, mut cr, mut abs_br) = ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
        for i in 0..3 {
            for j in 0..3 {
                br[i] += b[i * 3 + j] * r[j];
                abs_br[i] += b[i * 3 + j].abs();
                cr[i] += c[i * 3 + j] * r[j];
            }
        }
        for i in 0..3 {
            let mut bound = 0.0_f64;
            for j in 0..3 {
                abr[i] += a[i * 3 + j] * br[j];
                bound += a[i * 3 + j].abs() * abs_br[j];
            }
            if !abr[i].is_finite() || !cr[i].is_finite() || !bound.is_finite()
                || (abr[i] - cr[i]).abs() > 16.0 * f64::EPSILON * bound + 1e-12
            { return false; }
        }
    }
    true
}

#[inline]
fn half_even_div(num: i128, den: i128) -> i128 {
    let (q, r2) = (num / den, (num % den).abs().saturating_mul(2));
    if r2 > den.abs() || (r2 == den.abs() && (q & 1) != 0) {
        if (num ^ den) >= 0 { q + 1 } else { q - 1 }
    } else { q }
}

pub fn reconcile_sum_exact_i128(vals: &mut [f64], target_sum: f64, scale: f64) -> bool {
    const MAX_SCALED: f64 = 1e30;
    if vals.is_empty() || !target_sum.is_finite() || !scale.is_finite() || scale <= 0.0
        || (target_sum * scale).abs() > MAX_SCALED
        || !vals.iter().all(|v| v.is_finite() && (*v * scale).abs() <= MAX_SCALED)
    {
        return false;
    }
    let n = vals.len() as i128;
    let mut sum_q: i128 = 0;
    for v in vals.iter() {
        let Some(next) = sum_q.checked_add((*v * scale).round_ties_even() as i128) else { return false; };
        sum_q = next;
    }
    let Some(diff) = ((target_sum * scale).round_ties_even() as i128).checked_sub(sum_q) else { return false; };
    let base = half_even_div(diff, n);
    let Some(mut rem) = base.checked_mul(n).and_then(|bn| diff.checked_sub(bn)) else { return false; };
    for v in vals.iter_mut() {
        let step = if rem > 0 { rem -= 1; 1 } else if rem < 0 { rem += 1; -1 } else { 0 };
        let q = ((*v * scale).round_ties_even() as i128).saturating_add(base + step);
        *v = (q as f64) / scale;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numeric_guards_verify() {
        assert_eq!(flush_subnormal_f64(-1e-320).to_bits(), (-0.0_f64).to_bits());
        assert!(nan_fmax(f64::NAN, 2.0).is_nan() && flush_subnormal_f64(1.5) == 1.5);
        let (lo, hi) = mccormick_bilinear(1.5, 2.5, 1.0, 2.0, 2.0, 3.0);
        assert!(lo <= 3.75 && 3.75 <= hi && hodge_cycle_h1(&[1.0, -0.4, -0.6], &[1.0, 2.0, 3.0]).abs() < 1e-12);
        assert!(hodge_cycle_h1(&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]) > 1.0);
        assert!((1.0..=2.5).contains(&cbf_aci_aif_step(-0.2, 0.1, 0.2, 0.05, 0.5, 0.2, 1.0, 2.0, 0.01).2));
        let (id, b) = ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [2.0, -1.0, 0.5, 0.0, 3.0, 1.0, -2.0, 4.0, 0.25]);
        assert!(higham_freivalds_3x3(&id, &b, &b, 42) && !higham_freivalds_3x3(&[1e155; 9], &[1e155; 9], &[0.0; 9], 7));
        let mut v = [0.3333, 0.3333, 0.3333];
        assert!(reconcile_sum_exact_i128(&mut v, 1.0, 1e6) && (v.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        let mut big = [1e40, 1.0];
        assert!(!reconcile_sum_exact_i128(&mut big, 1e40, 1.0) && big[0] == 1e40);
    }
}
