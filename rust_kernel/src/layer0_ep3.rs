//! Vector-free 3x3 Faddeev-LeVerrier EP3 proximity for purely imaginary H = i * B.

pub fn ep3_prox_pure_imag(b: &[[f64; 3]; 3]) -> f64 {
    let tr_3 = (b[0][0] + b[1][1] + b[2][2]) / 3.0;
    let mut a = *b;
    let mut frob2 = 0.0_f64;
    for i in 0..3 {
        a[i][i] -= tr_3;
        for j in 0..3 { frob2 += a[i][j] * a[i][j]; }
    }
    if !frob2.is_finite() || frob2 <= 1e-24 { return 0.0; }
    let inv_f = 1.0 / frob2.sqrt().max(1e-12);
    let mut an = [[0.0_f64; 3]; 3];
    let mut an_frob2 = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            an[i][j] = a[i][j] * inv_f;
            an_frob2 += an[i][j] * an[i][j];
        }
    }
    let mut a2 = [[0.0_f64; 3]; 3];
    let mut p2_r = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            a2[i][j] = an[i][0] * an[0][j] + an[i][1] * an[1][j] + an[i][2] * an[2][j];
        }
        p2_r += a2[i][i];
    }
    let mut p3_r = 0.0_f64;
    for i in 0..3 {
        p3_r += a2[i][0] * an[0][i] + a2[i][1] * an[1][i] + a2[i][2] * an[2][i];
    }
    let c2 = 0.5 * p2_r;
    let disc = (-4.0 * c2 * c2 * c2 + 3.0 * p3_r * p3_r).abs();
    let mut comm2 = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let (mut aat, mut ata) = (0.0_f64, 0.0_f64);
            for k in 0..3 {
                aat += an[i][k] * an[j][k];
                ata += an[k][i] * an[k][j];
            }
            let d = aat - ata;
            comm2 += d * d;
        }
    }
    let eta_nn = if an_frob2 <= 1e-15 { 0.0 } else { comm2.sqrt() / an_frob2 };
    if eta_nn <= 1e-9 { return 0.0; }
    let gate = eta_nn / (eta_nn + 0.05);
    let out = gate * (1.0 - disc / (disc + 0.05 + 0.5 * eta_nn));
    if !out.is_finite() { 0.0 } else { out.clamp(0.0, 1.0) }
}
