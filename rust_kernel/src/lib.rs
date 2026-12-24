//! Real-time sub-millisecond C ABI kernel for HELIX-MHD (zero-panic FFI).

mod camera_pde_fast;
mod camera_stats;
mod camera_tbd_fast;
mod jacobi;
mod layer0_ep;
mod layer0_ep3;
mod layer0_fusion;
mod layer0_sheaf;
mod linalg_small;
pub mod numeric_guards;
mod ukf;
mod ukf_update;

pub use camera_pde_fast::helix_camera_pde_step;
pub use camera_tbd_fast::helix_camera_tbd_step;
pub use layer0_ep::{helix_ssi_dmd_3x3, helix_ssi_ring_ep3};
pub use layer0_fusion::helix_confounder_push_update;
pub use layer0_sheaf::helix_sheaf_fuse4;
pub use ukf::helix_ukf6_vde_step;

#[no_mangle]
pub extern "C" fn helix_ep2_kappa(
    h00_re: f64, h00_im: f64, h01_re: f64, h01_im: f64,
    h10_re: f64, h10_im: f64, h11_re: f64, h11_im: f64, sigma_delta: f64,
) -> f64 {
    let inputs = [h00_re, h00_im, h01_re, h01_im, h10_re, h10_im, h11_re, h11_im, sigma_delta];
    if inputs.iter().any(|v| !v.is_finite()) {
        return 1.0;
    }
    let half_re = 0.5 * (h00_re + h11_re);
    let half_im = 0.5 * (h00_im + h11_im);
    let a00_re = h00_re - half_re;
    let a00_im = h00_im - half_im;
    let a11_re = h11_re - half_re;
    let a11_im = h11_im - half_im;
    let tr_a2_re = (a00_re * a00_re - a00_im * a00_im)
        + (a11_re * a11_re - a11_im * a11_im)
        + 2.0 * (h01_re * h10_re - h01_im * h10_im);
    let tr_a2_im = 2.0 * (a00_re * a00_im + a11_re * a11_im)
        + 2.0 * (h01_re * h10_im + h01_im * h10_re);
    let tr_a2_abs = tr_a2_re.hypot(tr_a2_im);
    let tr_aha = a00_re * a00_re + a00_im * a00_im + h01_re * h01_re + h01_im * h01_im
        + h10_re * h10_re + h10_im * h10_im + a11_re * a11_re + a11_im * a11_im;
    if !tr_a2_abs.is_finite() || !tr_aha.is_finite() || tr_aha <= 1e-15 {
        return 1.0;
    }
    let reg = tr_a2_abs.hypot(sigma_delta.abs());
    let val = (2.0 * reg) / (reg + tr_aha).max(1e-12);
    if !val.is_finite() { 1.0 } else { val.clamp(0.0, 1.0) }
}

#[no_mangle]
pub extern "C" fn helix_cbf_project_1d(
    u_nom: f64, z_eff: f64, vz_pred: f64, req_acc: f64, v_max: f64,
) -> f64 {
    if !v_max.is_finite() || v_max <= 0.0 || !u_nom.is_finite() || !z_eff.is_finite()
        || !vz_pred.is_finite() || !req_acc.is_finite()
    {
        return 0.0;
    }
    if z_eff.abs() <= 1e-4 {
        return u_nom.clamp(-v_max, v_max);
    }
    let g_v = 0.0018_f64;
    if -2.0 * z_eff * (vz_pred + g_v * u_nom) >= req_acc {
        return u_nom.clamp(-v_max, v_max);
    }
    let v_needed = (req_acc + 2.0 * z_eff * vz_pred) / (-2.0 * z_eff * g_v);
    if !v_needed.is_finite() { 0.0 } else { v_needed.clamp(-v_max, v_max) }
}

#[no_mangle]
pub extern "C" fn helix_cow_step_ok(elapsed_us: f64, budget_us: f64, hj_value: f64) -> i32 {
    if !hj_value.is_finite() || hj_value < -0.15 {
        return -1;
    }
    if !elapsed_us.is_finite() || !budget_us.is_finite() || elapsed_us > budget_us {
        return 0;
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ep2_complex_and_degenerate_normal() {
        assert!((helix_ep2_kappa(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1e-6) - 1.0).abs() < 1e-6);
        assert!(helix_ep2_kappa(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-4) < 1e-3);
        assert!((helix_ep2_kappa(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1e-4) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cbf_zero_panic_and_cow_budget() {
        let v = helix_cbf_project_1d(0.0, 0.11, 1.0, 0.05, 1200.0);
        assert!(v < -500.0 && v >= -1200.0);
        assert_eq!(helix_cbf_project_1d(10.0, 0.1, 1.0, 0.05, -5.0), 0.0);
        assert_eq!(helix_cbf_project_1d(10.0, 0.1, 1.0, 0.05, f64::NAN), 0.0);
        assert_eq!(helix_cow_step_ok(200.0, 1000.0, 0.5), 1);
        assert_eq!(helix_cow_step_ok(1200.0, 1000.0, 0.5), 0);
        assert_eq!(helix_cow_step_ok(200.0, 1000.0, -0.2), -1);
    }

    #[test]
    fn ukf_sheaf_and_ssi_smoke() {
        let mut x = [0.0, 0.0, 0.015, 18.0, 12.0, 2.2];
        let mut p = [0.0_f64; 36];
        for i in 0..6 { p[i * 6 + i] = 0.01; }
        let q = [2e-5, 2e-3, 1e-5, 0.1, 0.05, 0.01];
        let r = [4e-5, 4e-3, 2e-5, 0.2, 0.1, 0.02];
        let obs = [0.01, f64::NAN, 0.02, 18.0, 12.0, 2.2];
        let mask = [1u8, 0, 1, 1, 1, 1];
        let m = unsafe { helix_ukf6_vde_step(x.as_mut_ptr(), p.as_mut_ptr(), q.as_ptr(), r.as_ptr(), obs.as_ptr(), mask.as_ptr(), 0.002, 0.5, 256.0, 0.12) };
        assert_eq!(m, 5);
        assert!(x.iter().all(|v| v.is_finite()));
        let (mut fused, mut energy, mut quorum) = (0.0, 0.0, 0);
        let split = [0.04, 0.04, 0.95, 0.95];
        unsafe { helix_sheaf_fuse4(split.as_ptr(), 0.008, &mut fused, &mut energy, &mut quorum); }
        assert_eq!(quorum, 0);
    }

    #[test]
    fn camera_pde_and_tbd_guards() {
        let frame = vec![500.0_f64; 16 * 16];
        let (mut cl, mut th, mut qt, mut tt) = (vec![0.0; 256], vec![0.0; 256], vec![0.0; 256], vec![0.0; 256]);
        let (mut dtn, mut lap, mut rad, mut rm) = (vec![0.0; 256], vec![0.0; 256], vec![0.0; 256], vec![0.0; 16]);
        let mut sc = [0.0_f64; 18];
        let prm = [0.005, 500.0, 1.0, 130.0 / 2.55e6, 1.0 / (1.5e-3 * 1.5e-3), 0.25 * 5.670374419e-8 / (2.55e6 * 5e-4)];
        let rc = unsafe { helix_camera_pde_step(frame.as_ptr(), core::ptr::null(), core::ptr::null(), 16, 16, 0, prm.as_ptr(), cl.as_mut_ptr(), th.as_mut_ptr(), qt.as_mut_ptr(), tt.as_mut_ptr(), dtn.as_mut_ptr(), lap.as_mut_ptr(), rad.as_mut_ptr(), rm.as_mut_ptr(), sc.as_mut_ptr()) };
        assert_eq!(rc, 0);
        assert_eq!(unsafe { helix_camera_pde_step(core::ptr::null(), core::ptr::null(), core::ptr::null(), 16, 16, 0, prm.as_ptr(), cl.as_mut_ptr(), th.as_mut_ptr(), qt.as_mut_ptr(), tt.as_mut_ptr(), dtn.as_mut_ptr(), lap.as_mut_ptr(), rad.as_mut_ptr(), rm.as_mut_ptr(), sc.as_mut_ptr()) }, -1);
        let (mut dp, mut dpn, mut out) = (vec![0.0; 12 * 64], vec![0.0; 12 * 64], [0.0; 3]);
        assert_eq!(unsafe { helix_camera_tbd_step(tt.as_ptr(), 16, 16, 2.0 / 3.0, dp.as_mut_ptr(), dpn.as_mut_ptr(), out.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { helix_camera_tbd_step(tt.as_ptr(), 4, 4, 0.5, dp.as_mut_ptr(), dpn.as_mut_ptr(), out.as_mut_ptr()) }, -1);
    }
}
