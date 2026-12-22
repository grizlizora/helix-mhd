//! Cyclic Jacobi symmetric eigensolver (N <= 6) with ascending eigenvalue sort.

pub fn jacobi_eigh_sym<const N: usize>(mat: &[[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut a = *mat;
    let mut v = [[0.0_f64; N]; N];
    for i in 0..N { v[i][i] = 1.0; }
    for _ in 0..24 {
        let mut max_off = 0.0_f64;
        for p in 0..N {
            for q in (p + 1)..N {
                let apq = a[p][q];
                if apq.abs() > max_off { max_off = apq.abs(); }
                if apq.abs() <= 1e-15 { continue; }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] -= t * apq;
                a[q][q] += t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..N {
                    if k != p && k != q {
                        let (akp, akq) = (a[k][p], a[k][q]);
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                    let (vkp, vkq) = (v[k][p], v[k][q]);
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= 1e-15 { break; }
    }
    let mut evals = [0.0_f64; N];
    for i in 0..N { evals[i] = a[i][i]; }
    for i in 0..N {
        for j in (i + 1)..N {
            if evals[j] < evals[i] {
                evals.swap(i, j);
                for k in 0..N { v[k].swap(i, j); }
            }
        }
    }
    (evals, v)
}
