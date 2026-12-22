/* Official C99/C++17 MARTe2 GAM & C ABI header for libhelix_mhd_kernel (v0.1.0). */
#ifndef HELIX_MHD_KERNEL_H
#define HELIX_MHD_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HELIX_MHD_VERSION_MAJOR 0
#define HELIX_MHD_VERSION_MINOR 1
#define HELIX_MHD_VERSION_PATCH 0
#define HELIX_MAGIC_HMHD "HMHD"
#define HELIX_MAGIC_HMH2 "HMH2"
#define HELIX_FLAG_HL_SCREEN 0x01u
#define HELIX_FLAG_SPI_KILL  0x02u

#pragma pack(push, 1)
/* Legacy HMHD wire state packet: <4sQ8dI (80 bytes, IEEE 1588 PTP + CRC32) */
typedef struct HelixMarte2StateV1 {
    char magic[4]; uint64_t ptp_ns;
    double z_vde_m, vz_vde_ms, w_21_m, phi_mode_rad, beta_n, q95, te_kev, w_imp_frac;
    uint32_t crc32;
} HelixMarte2StateV1;

/* Legacy HMHD wire command packet: <4sQ6dBI (65 bytes) */
typedef struct HelixMarte2CmdV1 {
    char magic[4]; uint64_t ptp_ns;
    double v_vde_v, v_rwm_v, p_ecrh_mw, ecrh_fadis_duty, p_nbi_mw, delta_f_t;
    uint8_t flags; uint32_t crc32;
} HelixMarte2CmdV1;

/* Extended HMH2 wire state packet: <4sQ15dI (136 bytes, full PCS telemetry) */
typedef struct HelixMarte2StateV2 {
    char magic[4]; uint64_t ptp_ns;
    double z_vde_m, vz_vde_ms, w_21_m, phi_mode_rad, beta_n, q95, te_kev, w_imp_frac;
    double coil_i_ka, p_rad_mw, omega_rot_krad, ip_ma, bt_t, ne_1e20, f_gw;
    uint32_t crc32;
} HelixMarte2StateV2;

/* Extended HMH2 wire command packet: <4sQ8dBI (81 bytes) */
typedef struct HelixMarte2CmdV2 {
    char magic[4]; uint64_t ptp_ns;
    double v_vde_v, v_rwm_v, p_ecrh_mw, ecrh_fadis_duty, p_nbi_mw, delta_f_t;
    double nbi_torque_frac, pellet_rate;
    uint8_t flags; uint32_t crc32;
} HelixMarte2CmdV2;
#pragma pack(pop)

/* Compile-time wire size guarantees matching protocols/marte2_codec.py */
typedef char helix_assert_s1[sizeof(HelixMarte2StateV1) == 80 ? 1 : -1];
typedef char helix_assert_c1[sizeof(HelixMarte2CmdV1) == 65 ? 1 : -1];
typedef char helix_assert_s2[sizeof(HelixMarte2StateV2) == 136 ? 1 : -1];
typedef char helix_assert_c2[sizeof(HelixMarte2CmdV2) == 81 ? 1 : -1];

/* Zero-panic Rust C ABI exports (negative i32 return codes denote guarded invalid input) */
double helix_ep2_kappa(
    double h00_re, double h00_im, double h01_re, double h01_im,
    double h10_re, double h10_im, double h11_re, double h11_im, double sigma_delta);

double helix_cbf_project_1d(
    double u_nom, double z_eff, double vz_pred, double req_acc, double v_max);

int32_t helix_cow_step_ok(double elapsed_us, double budget_us, double hj_value);

int32_t helix_ukf6_vde_step(
    double *x_ptr, double *p_ptr, const double *q_diag_ptr, const double *r_diag_ptr,
    const double *obs_ptr, const uint8_t *mask_ptr,
    double dt_s, double coil_i, double gamma_vde_sq, double adapt_rate);

int32_t helix_ssi_dmd_3x3(
    const double *signals_ptr, int32_t n_cols, double dt_s, double reg, double *out_b_ptr);

int32_t helix_ssi_ring_ep3(
    double *ring_ptr, int32_t *count_ptr, int32_t *head_ptr, int32_t cap,
    double s0, double s1, double s2, double dt_s, double reg, double sigma_delta,
    double *out_kappa, double *out_k, double *out_ep3);

int32_t helix_sheaf_fuse4(
    const double *x_ptr, double expected_scale,
    double *out_fused, double *out_energy, int32_t *out_quorum);

int32_t helix_confounder_push_update(
    double *ring_ptr, int32_t *count_ptr, int32_t *idx_ptr, int32_t win,
    double r0, double r1, double r2, double r3,
    int32_t *out_det, double *out_z, double *out_dir, double *out_ratio);

int32_t helix_camera_pde_step(
    const double *raw_ptr, const double *prev_f_ptr, const double *prev_th_ptr,
    int32_t h, int32_t w, int32_t has_prev, const double *params_ptr,
    double *out_clean_ptr, double *out_theta_ptr, double *out_q_tor_ptr,
    double *out_th_tor_ptr, double *out_dt_ptr, double *out_lap_ptr,
    double *out_rad_ptr, double *out_row_med_ptr, double *out_scalars_ptr);

int32_t helix_camera_tbd_step(
    const double *res_ptr, int32_t h, int32_t w, double gamma,
    const double *dp_ptr, double *dp_next_ptr, double *out_res_ptr);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_MHD_KERNEL_H */
