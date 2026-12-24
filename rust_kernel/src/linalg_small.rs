//! Stack-allocated small linear algebra (n <= 6) for zero-heap-alloc real-time kernels.

pub fn sort_slice(vals: &mut [f64]) {
    for i in 1..vals.len() {
        let key = vals[i];
        let mut j = i;
        while j > 0 && vals[j - 1] > key {
            vals[j] = vals[j - 1];
            j -= 1;
        }
        vals[j] = key;
    }
}

pub fn median_sorted(s: &[f64]) -> f64 {
    let n = s.len();
    if n == 0 { return 0.0; }
    let mid = n / 2;
    if (n & 1) == 1 { s[mid] } else { 0.5 * (s[mid - 1] + s[mid]) }
}

pub fn solve_nxn<const N: usize>(a_in: &[[f64; N]; N], b_in: &[f64; N]) -> Option<[f64; N]> {
    let (mut a, mut b) = (*a_in, *b_in);
    for col in 0..N {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..N {
            let v = a[r][col].abs();
            if v > best { best = v; piv = r; }
        }
        if !best.is_finite() || best <= 1e-14 { return None; }
        if piv != col { a.swap(col, piv); b.swap(col, piv); }
        let diag = a[col][col];
        for r in (col + 1)..N {
            let f = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..N { a[r][c] -= f * a[col][c]; }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; N];
    for r in (0..N).rev() {
        let mut sum = b[r];
        for c in (r + 1)..N { sum -= a[r][c] * x[c]; }
        let val = sum / a[r][r];
        if !val.is_finite() { return None; }
        x[r] = val;
    }
    Some(x)
}

pub fn solve_dyn(n: usize, a_in: &[f64; 36], b_in: &[f64; 6]) -> Option<[f64; 6]> {
    let (mut a, mut b) = (*a_in, *b_in);
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col * 6 + col].abs();
        for r in (col + 1)..n {
            let v = a[r * 6 + col].abs();
            if v > best { best = v; piv = r; }
        }
        if !best.is_finite() || best <= 1e-14 { return None; }
        if piv != col {
            for c in col..n { a.swap(col * 6 + c, piv * 6 + c); }
            b.swap(col, piv);
        }
        let diag = a[col * 6 + col];
        for r in (col + 1)..n {
            let f = a[r * 6 + col] / diag;
            for c in (col + 1)..n { a[r * 6 + c] -= f * a[col * 6 + c]; }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 6];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n { sum -= a[r * 6 + c] * x[c]; }
        let val = sum / a[r * 6 + r];
        if !val.is_finite() { return None; }
        x[r] = val;
    }
    Some(x)
}

pub fn cholesky_6x6(a: &[f64; 36]) -> Option<[f64; 36]> {
    let mut l = [0.0_f64; 36];
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = a[i * 6 + j];
            for k in 0..j { sum -= l[i * 6 + k] * l[j * 6 + k]; }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 { return None; }
                l[i * 6 + j] = sum.sqrt();
            } else {
                l[i * 6 + j] = sum / l[j * 6 + j];
            }
        }
    }
    Some(l)
}
