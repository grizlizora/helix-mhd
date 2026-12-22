# HELIX-MHD

`HELIX-MHD` (`v0.1.0`, MIT License) is an open-source, deterministic real-time fusion plasma control and disruption-avoidance engine written in Python (`numpy>=1.26` only) with a zero-panic Rust C ABI hot-path (`cdylib` + `staticlib`, C99/C++17 header). It solves millisecond-scale tokamak magnetohydrodynamic (MHD) instability control—filtering noisy sensors, estimating unknown coil delays and Vertical Displacement Event (VDE) growth rates online, scoring disruption precursors and 2D IR cameras without neural networks, and enforcing conformal safety barriers in **~49–55 us** on a single CPU core.

[![CI](https://github.com/grizlizora/helix-mhd/actions/workflows/ci.yml/badge.svg)](https://github.com/grizlizora/helix-mhd/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v0.1.0-green.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Rust](https://img.shields.io/badge/rust-cdylib%20%2B%20staticlib%20C%20ABI-orange.svg)](rust_kernel/Cargo.toml)

> **TL;DR (Plain English):** Inside a fusion tokamak, magnetic plasma hotter than the core of the Sun can lose stability and slam into the reactor wall in a few milliseconds. `HELIX-MHD` is an open-source, deterministic real-time controller (Python + zero-panic Rust C ABI) that filters noisy plasma sensors, estimates unknown coil delays and VDE growth rates online, and issues safe coil and heating commands in **~51 microseconds** — preventing avoidable crashes while firing an emergency shutdown 6 ms early in our reduced 5-loop simulator when an unavoidable tungsten dust impact hits.

---

## 1. What Is `HELIX-MHD`?

`HELIX-MHD` is a deterministic, auditable **5-layer hybrid plasma control and disruption-avoidance engine** designed for millisecond-scale magnetohydrodynamic (MHD) instabilities in tokamaks (~150M °C): Vertical Displacement Events (VDE), Neoclassical / Resistive Wall Tearing Modes (NTM / RWTM), tungsten macro-particle influxes (W-UFO), conducting-wall skin-effect lag ($D_t^{1/2}$), and burning-plasma ($Q > 1$) fast-$\alpha$ thermal/TAE dynamics.

Rather than forcing a single paradigm (only PID, only linear MPC, or only black-box RL), `HELIX-MHD` composes **10 orthogonal, independently toggleable mathematical puzzles** inside a typed registry (`PuzzleRegistry`) backed by a modular zero-panic Rust C ABI hot-path (`helix_mhd_kernel`, packaged inside `_native/` with verified `< 1e-12` FP64 NumPy fallback parity).

### How It Works (4 Simple Steps)

1. **Clean the sensors, track scale-free HF/1D precursors & inspect 2D IR cameras (Layer 0, Rust C ABI + NumPy):** Filter out noisy or dropped diagnostic channels (stack-allocated 6D SPD-guaranteed `UKF-Joseph` + 50/50-attack-safe `SheafLaplacian` quorum + `SPRT` residual monitor), watch for early non-Hermitian wave coupling (`3x3 SSI-DMD` + complex `EP2`/`EP3` invariants in Rust), score zero-dataset scale-free disruption precursors in **`~19–21 us`** (`PrecursorManifold`: fast/slow causal EMAs, static-offset-invariant fast-VDE `abs(z_f - z_s)`, unsaturated `B_phys`, causal HF Mirnov `dB_pol/B_pol`, 50 kHz SXR, optional 1D Thomson `T_e`, and `O(1)` incremental 5D `S_vN` / Hilbert–Schmidt `chi_f` quantum ring), classify 2D IR/fast-camera thermal anomalies with zero CNNs in **`~73–82 us`** via Rust C ABI (`CameraPdeDetector`: fog-invariant normalized heat PDE + optional Wien 2-color pyrometry, 3D specular wall reflection phase-lag rejection, vectorized 12-direction cone DP-TBD for sub-SNR curved UFO tracks, Stefan–Boltzmann inertia, $8\times 8$ patch EVT, Lee $\tau_{\text{TTC}}$, `< 1e-12` NumPy fallback parity), invert internal island amplitudes (`VCP-Boozer` + analytic O(k) ECE-gated Chirikov index), and listen at the plasma edge for incoming tungsten dust (`W I 400.9 nm`, RF arc spikes, smoothed $dP_{\text{rad}}/dt$, and pre-melt thermionic glow with cross-channel quorum).
2. **Identify unknown coil lag, VDE growth & island position (Layers 1–2):** Estimate unknown coil delay (`CoilDelayMMAE`, $d \in \{1..5\}$) and vertical growth rate $\hat{\gamma}_{\text{VDE}}$ online with zero oracle knowledge, predict vertical motion past coil and conducting-wall delay (`Oustaloup` $D_t^{1/2}$ + `Kolafa ASPC`), track fusion $\alpha$-heating and He-ash dilution ahead of thermalization via 14.1 MeV neutrons (`BurningPlasmaObserver`), and lock onto the magnetic island center to `< 0.2 cm` (`Inline-ECE` monopulse + NaN-safe `Kuramoto` + 8-step quadrature HPF `PDH-ESC` + `FADIS-PWM`).
3. **Split competing jobs cleanly (Layers 2–3):** Separate neutral-beam heating from plasma-spinning torque (signed `CausalBivectorSurgery`), spread coil load across toroidal sectors on saturation (`Regret-2`), and project slow profile adjustments into the normalized null space of the coupled fast coils (`(I - M_1^+ M_1)`).
4. **Enforce hard safety limits and a kill-switch (Layer 3–4):** Project every command through a conformal barrier filter (`HJ-CBVF-ACI` + unbiased `MondrianHTACI` under dropouts + Rust `helix_cbf_project_1d`), decide between fast ECRH tungsten flushing and emergency Shattered Pellet Injection using cross-channel quorum + physical survival radius ($r_{\text{total,crit}}$), and wrap each cycle in a `Bounded-Fuel` + resyncing `Dual-Clock Ratchet` rollback guard (`helix_cow_step_ok`). Core invariants are machine-verified in Z3 (`formal/helix_mhd_invariants.smt2`, `6 x unsat`).

### Software Engineer's Glossary

- **`z_vde_m`**: Vertical offset (meters) of the plasma center from midplane; hitting `0.14 m` means a wall-damaging Vertical Displacement Event (VDE).
- **`w_21`**: Width (meters) of the main magnetic island (`m=2, n=1` tearing mode) that degrades confinement and triggers mode locking.
- **`SPI`**: Shattered Pellet Injection — the emergency "airbag" kill-switch that injects cryogenic pellets to radiate energy safely before wall impact.
- **`ECRH / NBI`**: Electron Cyclotron Resonance Heating (steerable microwave beam for island suppression) and Neutral Beam Injection (bulk heating + plasma spin).
- **`W-UFO`**: Tungsten macro-particle ("Unidentified Flying Object") flaking off the metal wall into the hot plasma edge.
- **`q95 / f_gw`**: Edge safety factor (magnetic twist stability margin, unstable below `~2.0`) and Greenwald density fraction (density limit near `1.0`).
- **`time_to_tq`**: Milliseconds between impurity/instability onset and Thermal Quench (core heat collapse), setting the hard real-time valve deadline.

---

## 2. 30-Second Quickstart (With Real Output)

```bash
uv run helix-mhd doctor
```

Measured output on `macOS ARM64` (`Python 3.12.13`, packaged Rust `_native` `cdylib` loaded, `v0.1.0`):

```json
{
  "status": "HEALTHY",
  "compute_profile": {
    "backend": "cpu",
    "os_name": "darwin",
    "arch": "arm64",
    "python_version": "3.12.13",
    "fp_critical": "float64",
    "torch_available": false,
    "jax_available": false,
    "rust_kernel_available": true
  },
  "gs5_wall_time_s": 0.252,
  "helix_summary": {
    "name": "HELIX-MHD (Full)",
    "survival_rate": 1.0,
    "survivable_pass_rate": 1.0,
    "spi_correct_rate": 1.0,
    "miss_rate": 0.0,
    "false_alarm_rate": 0.0,
    "mean_lead_time_ms": 6.0,
    "mean_latency_us": 49.1,
    "p99_latency_us": 62.81,
    "actuator_energy_kj": 45.569,
    "survived_time_s": 1.772,
    "mean_power_mw": 25.716,
    "max_abs_z_m": 0.0291,
    "max_w21_m": 0.0163
  }
}
```

- `rust_kernel_available: true` — modular zero-panic Rust C ABI (`cdylib` + `staticlib`, official C99/C++17 header [rust_kernel/include/helix_mhd_kernel.h](rust_kernel/include/helix_mhd_kernel.h)) exporting all 10 kernels (`ukf6`, `sheaf_fuse4`, `ssi_dmd_3x3`, `ssi_ring_ep3`, `confounder_push_update`, `ep2_kappa`, `cbf_project_1d`, `cow_step_ok`, `camera_pde_step`, `camera_tbd_step`) with verified `< 1e-12` FP64 parity and strict NaN/range/overflow `-1` guards.
- `mean_latency_us: 49.1`, `p99_latency_us: 62.81` — unloaded `doctor` runs (80-step pre-shot warmup + `gc.disable()` during timed shot) achieve **`~49–55 us` mean** / **`~62–90 us` P99** (well under the `1000 us` sub-ms PCS budget).
- `max_w21_m: 0.0163`, `max_abs_z_m: 0.0291`, `mean_power_mw: 25.716` — `18.1%` lower survival-normalized mean power than PID (`31.392 MW`).

---

## 3. Three-Tier Evidence Status & Reliability Matrix (`W_rel`)

| Source Tier | Reliability Weight (`W_rel`) | Scope & Current Verified Status (`v0.1.0`) |
| :--- | :---: | :--- |
| **`UKAEA-IBM-STFC/tokamark-v1`** (Real MAST, `CC BY 4.0`) | **`1.00`** | **BLIND TEMPORAL TEST (unified strict ZOH `<= t_cut`, `208` real shots):** `train 11768–12264` (`104` shots, `79/25`) vs **100% blind `test 12388–12767`** (`104` shots, `70` dis / `34` non-dis, `zero_overlap=true`, `canary=0.4950`): **`Calibrated` (`promoted: true`, `sha256: b692ac27...`)** **`ROC-AUC = 0.8517`** (`PR-AUC 0.9060`, **`FPR@90%TPR = 23.53%`**, **`FPR@0.72 = 5.88%`**, `F1@0.72 = 0.3448`, `TPR@5%FPR = 18.57%`, `median_lead = 44.4 ms`); **Zero-Shot Prior** **`ROC-AUC = 0.8412`** (`PR-AUC 0.8905`, `FPR@0.72 = 0.0%`, `FPR@90%TPR = 32.35%`) vs **PID/MPC** `0.5861` (`+0.2656`) — [JSON](docs/external_results/calibrated_params.json) |
| **Columbia `HBT-EP` Multi-Tokamak LOMO** (Figshare NetCDF4) | **`0.90`** | **LIVE CROSS-TOKAMAK STREAM (`12` real shots, `4.75 s` CPU):** `zero_posthoc_offset=true`, `zero_hbtep_training=true`, ~10 ms tearing/sawtooth shots (`10.6084/m9.figshare.30020116`): `median_peak_risk = 0.7012`, `median_peak_mirnov_hf = 4.054`, **`mean_step_us = 20.75 us`**, `0/12` false `>= 0.72` alarms — [JSON](docs/external_results/hbtep_lomo_cpu.json) |
| **Live 2D `FreeGSNKE 4.0` & 1D `TORAX 2.0`** (CPU) | **`0.85`** | **EXECUTED ON CPU:** Live `FreeGSNKE` MAST-U (`109.2 s^-1`, `linear_only_2d_gs`, zero leakage): `100%` surv, **`worst abs(z) = 0.04223 m`** (`-24.6%` vs PID `0.05600 m`), sensor-anchored forecast cuts `1-step RMSE` **`-46.1%`** (`0.00960 -> 0.00517 m`); live `TORAX 2.0` W-collapse caught at `0.0 s` (`1195 ms` lead) with **`0%` false alarms on healthy ITER H-mode control** |
| **Peer-Reviewed Priors, Tier A Proofs & `UDP HMH2` Shadow PCS** | **`0.65`** | **VERIFIED (`55 passed` + Z3 `6 x unsat`):** Groups A–P incl. [formal/helix_mhd_invariants.smt2](formal/helix_mhd_invariants.smt2) (`QF_NRA` Z3), `core/math_guards.py` (`MondrianHTACI`, `marchenko_pastur_spike`, `quintic_c2_switch`, `schur_residual_entropy`), `core/regime_gate_np.py` (`MultiProtoImmuneGate`, `tikhonov_projector`, `binary_context_mi`), Rust `CameraPdeDetector` (`72.9–81.5 us`, `< 1e-12` parity), C99/C++17 `helix_mhd_kernel.h` (`10` ABI exports), `PrecursorManifold` (`~19 us`), `UDP HMH2` shadow replay (`240` frames, `0` drops, `128.51 / 307.59 us` RTT), SHA-256 fail-closed, 500-step fuzz, math & AST proofs |
| **MIT PSFC Alcator C-Mod Catalogs** (`cmod_ufo`/`vde`) | **`0.60`** | **REAL EVENT-TIMING FEASIBILITY (No Controller Execution):** `122` real UFOs (`20` vetted, median `time_to_tq = 6.123 ms` / vetted `3.181 ms`, `0.0% >= 10 ms`) + `99` real VDEs (`synthetic_trajectories: false`; synthetic ramps explicitly refused) |
| **Internal Reduced / Proxy Simulators** (`stress_5loops`, proxies) | **`0.25`** | **VERIFIED:** `stress_5loops` `100%` surv (`49.1 / 62.81 us`, `max_w21 = 0.0163 m`), `disruptionbench_adapter` (`AUC 1.00`, `67.5 ms` lead), `freegsnke_adapter` (`SPARC` 18-passive `0.0153 m` vs PID `0.0282 m`), `torax_adapter` (`2/2` PASS) |

---

## 4. Verified Results (Measured on `macOS ARM64`, `Python 3.12.13`, `rustc`, `seed=42`, `v0.1.0`)

### 4A. External Zero-Shot, Blind Temporal Calibration, Multi-Tokamak LOMO & Shadow PCS Results (Isolated CPU Venvs)

| External Benchmark | Mode / License | Measured Raw Results (Reproducible via [docs/EXTERNAL_VALIDATION.md](docs/EXTERNAL_VALIDATION.md)) |
| :--- | :---: | :--- |
| **`TokaMark-v1` Blind Temporal Audit** (`208` real MAST shots) | Unified strict ZOH `<= t_cut`, `zero_overlap=true`, `zero_posthoc_offset=true` (`CC BY 4.0`) | **100% Blind Test (`12388–12767`, `104` shots: `70` dis / `34` non-dis, `canary = 0.4950`):** **`Calibrated` (`promoted: true`, `train_oof_cv = 0.8775`, `sha256: b692ac27...`)** **`ROC-AUC = 0.8517`** (`PR-AUC 0.9060`, **`FPR@90%TPR = 23.53%`**, **`FPR@0.72 = 5.88%`**, `F1@0.72 = 0.3448`, `TPR@5%FPR = 18.57%`, `median_lead = 44.4 ms`) and **Zero-Shot Prior** **`ROC-AUC = 0.8412`** (`PR-AUC 0.8905`, `FPR@0.72 = 0.0%`, `FPR@90%TPR = 32.35%`, `median_lead = 32.3 ms`) vs **PID / LinearMPC** `0.5861` (`TPR@5% = 12.86%`, `F1@0.72 = 0.2250`, `FPR@90% = 100.0%`) vs legacy scalar prior `0.4599` — [JSON](docs/external_results/calibrated_params.json) |
| **`TokaMark-v1` Early Campaigns** (`104` real MAST shots) | Unified strict ZOH zero-shot (`batch_00000`–`00001`, `CC BY 4.0`) | `79` dis / `25` non-dis (`canary = 0.4958`, shots `11768–12264`): **HELIX-MHD Prior** **`ROC-AUC = 0.8699`** (**`PR-AUC = 0.9558`**, **`TPR@5%FPR = 55.70%`**, **`FPR@90%TPR = 44.0%`**, `median_lead = 14.4 ms`) vs **PID / LinearMPC** `0.6137` (`TPR@5% = 35.44%`, `FPR@90% = 100.0%`) — [JSON](docs/external_results/tokamark_v1_zero_shot.json) |
| **Columbia `HBT-EP` Multi-Tokamak LOMO** (`12` real NetCDF4 shots) | Zero-shot LOMO (`10.6084/m9.figshare.30020116`, `4.75 s` CPU) | `zero_posthoc_offset=true`, `zero_hbtep_training=true`, ~10 ms tearing/sawtooth shots (`117660–117775`): `median_peak_risk = 0.7012`, `median_peak_mirnov_hf = 4.054`, **`mean_step_us = 20.75 us`**, `shots_crossing_072 = 0` — [JSON](docs/external_results/hbtep_lomo_cpu.json) |
| **`UDP HMH2` Shadow-Mode PCS Replay** (`240` frames + 3 faults) | Loopback IEEE 1588 PTP + CRC32 (`echo_ptp=true`, `gc.disable()`) | `240` valid `HMH2` frames + bad-CRC / `NaN` / backward-PTP fault injections: **`dropped_frames = 0`**, **`ptp_echo_matches = 240/240`**, **`missed_1ms_deadlines = 0`**, **`mean_rtt_us = 128.51 us`**, **`p99_rtt_us = 307.59 us`**, `max_proc_us = 262.92 us`, `fault_injection_isolated = true` — [JSON](docs/external_results/shadow_pcs_replay.json) |
| **Live 2D `FreeGSNKE 4.0`** (`MAST-U` 65×129 GS) | `freegsnke_live` / `linear_only_2d_gs` (LGPL-3.0, `48.5 s` CPU) | `12` active + `24/138` passive modes, `109.2 s^-1` VDE, `plant_leakage=false`, `delay in {2,3,4}`: **HELIX-MHD** `100%` surv, **`worst abs(z) = 0.04223 m`** (`-24.6%` vs **PID** `0.05600 m`), **`1-step RMSE = 0.00517 m`** (`-46.1%` vs uncalibrated UKF baseline `0.00960 m`; PID `0.00425 m`); Group B PD gains kept at baseline after LOMO test — [JSON](docs/external_results/freegsnke_live_cpu.json) |
| **Live 1D JAX `TORAX 2.0`** (Collapse + Healthy ITER Control) | `torax_live` (Apache-2.0, `17.36 s` CPU) | W-collapse (`iterhybrid_radiation_collapse`, `max P_rad = 507.75 MW`, `T_e: 14.70 -> 6.93 keV`, ends `1.195 s`): **HELIX-MHD** warning & SPI at `0.0 s` (`1195.0 ms` lead, PID SPI `0.0 s`); **Healthy negative control** (`iterhybrid_predictor_corrector`, QLKNN, `5.0 s`, `T_e: 14.70 -> 34.11 keV`): **`false_alarm_on_healthy_control: false`** (`HELIX` warn/SPI `null`, PID `null`) — [JSON](docs/external_results/torax_live_cpu.json) |
| **Offline Domain-Shift & PU Audit (`BAR` + `SAR-nnPNU`)** | Pure-NumPy Bennett Acceptance Ratio + Hájek ESS | `MAST early vs blind` `bar_overlap = 0.9968` (`delta_g = 0.0`), `MAST vs HBT-EP` cross-tokamak `bar_overlap = 0.5243` (`delta_g = -0.0825`), `SAR-nnPNU` `e_clip_opt = 0.02`, `hajek_risk = 0.1466`, `ess = 219.28` (`gamma_ess = 0.9967`) — [JSON](docs/external_results/domain_shift_bar.json) |
| **MIT PSFC Alcator C-Mod Catalogs** (`cmod_ufo`/`cmod_vde`) | Real Event-Timing Feasibility (No Controller Execution) | `122` real UFOs (`20` vetted, median `time_to_tq = 6.123 ms` / vetted `3.181 ms`, `0.0% >= 10 ms`) + `99` real VDEs (`synthetic_trajectories: false`) |

### 4B. Reduced / Proxy Simulators & Local Verification Gates

| Local Gate / Reduced Benchmark | Result | Measured Details |
| :--- | :---: | :--- |
| **`pytest -q`** | **PASS** | `55 passed` (`< 10 s` `GS-5`, Groups A–P incl. Z3 `QF_NRA` `6 x unsat` proofs, `MultiProtoImmuneGate`/`tikhonov_projector`/`binary_context_mi`, `MondrianHTACI`/`Marchenko–Pastur`/`quintic_c2_switch`/`Schur`/`BAR`/`SAR-nnPNU`, Rust `CameraPdeDetector` `72.9–81.5 us` `< 1e-12` parity, C99/C++17 header ABI, `PrecursorManifold` `< 22 us`, `UDP HMH2` shadow-mode, SHA-256 fail-closed, 500-step fuzz, math & AST proofs) |
| **`mypy --strict src`** | **PASS** | `Success: no issues found in 70 source files` |
| **`ruff check src tests benchmarks scripts`** | **PASS** | `All checks passed!` (0 errors) |
| **`cargo test` (`rust_kernel`)** | **PASS** | `4 passed; 0 failed` (`cdylib` + `staticlib`, 0 warnings) |
| **`z3 formal/helix_mhd_invariants.smt2`** | **PASS** | `6 x unsat` (`QF_NRA`: quintic $C^2$, nullspace zero-leakage, CBF barrier, Marchenko–Pastur edge, HT weight bound, $C^1$ smoothstep bounds & monotonicity) |
| **`wc -l` (`K1` line cap)** | **PASS** | Max `src/` = `135L` (`<= 135L`), Max `tests/` = `148L` (`<= 150L`), Max `rust_kernel/src/` & `include/` = `140L` (`<= 140L`), Max `scripts/` = `135L` (`<= 135L`), `formal/` = `120L` (`<= 140L`) |
| **`stress_5loops` (reduced 5-loop simulator)** | **100.0%** | Beats fair `PID` (`57.14%`), `Strauss` (`57.14%`), `LinearMPC` (`42.86%`), `VanillaRL` (`42.86%`) (`doctor: 49.1 / 62.81 us`, **`max_w21 = 0.0163 m`**, `max_z = 0.0291 m`) |
| **`disruptionbench_adapter` (`16` synthetic shots)** | **AUC 1.00** | Multi-rate synthetic with `dt`-invariant EMA (`tau=4 ms`), EFIT dropouts + 3-step `6 ms` ELM spikes: `TPR = 1.0000`, `FPR = 0.0000`, `ROC-AUC = 1.0000`, **`mean_lead_ms = 67.5 ms`** |
| **`torax_adapter` (0D `proxy`)** | **2/2 PASS** | `iter_rampdown`: `76.685` vs PID `75.706`; `sparc_burn`: `76.653` vs PID `75.639` (5 actions incl. `GasPuffAction`, noisy `obs_mask`) |
| **`freegsnke_adapter` (`proxy` 18-passive RL circuit)** | **100.0%** | `8/8` SPARC VDE survival (`gamma_leakage=false`, `backend_mode: proxy`, unknown `delay in {2,3,4}`): **`worst abs(z) = 0.0153 m`** (PID `0.0282 m`), **`1-step RMSE = 0.00056 m`** (PID `0.00100 m`) |

Full 1:1 baseline metrics, honest 10-puzzle `GS-4` ablation deltas, and Tier B C-Mod statistics are recorded verbatim in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## 5. 7 Hybrid Control Design Trade-offs (Reduced-Physics Core)

| # | Baseline Limitation / Trade-off | `HELIX-MHD` Hybrid Approach | Core Modules |
| :---: | :--- | :--- | :--- |
| 1 | EP / Petermann $K$ needs 3D eigenvectors ($> 10\text{ ms}$) | Vector-free Rust `3x3 SSI-DMD` + complex `EP2` trace identity + non-normal-gated Faddeev–LeVerrier | `layer0/ep_invariants.py`, `rust_kernel/src/layer0_ep.rs` |
| 2 | Magnetic helicity requires slow 3D volume integrals | Local surface helicity $\widehat{h}_{\text{loc}}^{(m,n)}$ + analytic O(k) ECE Chirikov gate + cached `VCP-Boozer` | `layer0/local_helicity.py` |
| 3 | Sub-latency W-UFO is hopeless until core cooling | Cross-channel quorum SOL Pre-Horizon (smoothed $dP_{\text{rad}}/dt$, rejects ELM/RF spikes) $\to$ ECRH pinch reversal vs exact $r_{\text{total,crit}}$ SPI | `layer0/confounder_danger.py`, `layer34/ufo_shield.py` |
| 4 | $r_s$ localization via `RT-EFIT -> RT-TORBEAM` misses by 2–4 cm | Inline-ECE optical reciprocity ($\Delta\phi=\pi$ monopulse `1.8 mm` mean error) + Kuramoto + 8-step quadrature HPF PDH-ESC + FADIS-PWM | `layer2/island_locator.py`, `layer2/island_math.py` |
| 5 | Smith predictor / PID fails on unknown delay + wall skin lag | Online `CoilDelayMMAE` ($d \in \{1..5\}$) + online $\hat{\gamma}_{\text{VDE}}$ + cached Oustaloup $D_t^{1/2}$ + Kolafa ASPC | `layer2/delay_estimator.py`, `layer2/fractional_wall.py` |
| 6 | Slow profile & fast VDE/RWM loops fight over coils | Normalized coupled null-space projection $(I - M_1^\dagger M_1)$ + `Regret-2` + phase-safe `HJ-CBVF-ACI` | `layer34/safety_shield.py`, `control/nominal_stage.py` |
| 7 | Burning plasma ($Q > 1$) needs nonexistent $Q > 1$ training data | Analytical Bosch–Hale + Spitzer $\tau_{\text{sd}}$ + equilibrium-init semi-implicit $W_\alpha$ & He-ash dilution + 14.1 MeV neutron FF | `layer1/burning_plasma.py`, `layer1/dynamics_generic.py` |

---

## 6. Cross-OS Installation & Usage

Core runtime requires **only `numpy>=1.26`** (zero `scipy`, `torch`, `jax`, or `sklearn`). Optional `pyarrow`/`h5py` and `gymnasium` live in extras:

```bash
# Zero-install ephemeral run (uses packaged _native Rust kernel if built, else pure NumPy)
uvx --from . helix-mhd doctor

# Local editable dev install (macOS ARM64 / Linux x86_64/ARM64 / Windows)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Build & bundle native Rust C ABI hot-path kernel (~2 s)
cd rust_kernel && cargo test && cargo build --release && cd ..
# macOS / Linux:
cp rust_kernel/target/release/libhelix_mhd_kernel.{dylib,so} src/helix_mhd/_native/ 2>/dev/null || true
# Windows (PowerShell): Copy-Item rust_kernel/target/release/helix_mhd_kernel.dll src/helix_mhd/_native/
```

Five ways to run `HELIX-MHD`:
1. **Python SDK:** `HelixMHDController(deterministic_fuel=True).step(frame, dt_s=0.002)`.
2. **Headless CLI:** `helix-mhd doctor`, `helix-mhd bench --suite all|stress|disruption|torax|freegsnke|external --seed 42 [--data-path shots.csv] [--cmod-dir DIR]`.
3. **MCP Server (`stdio` JSON-RPC 2.0):** `uvx --from . helix-mhd mcp` (`mhd_step`, `mhd_simulate`, `mhd_bench`, `mhd_diagnose`, `mhd_doctor`).
4. **Real-Time PCS & Digital Twins:** `helix-mhd serve --proto udp|ws|tcp-framed|stdio --port 9000` (IEEE 1588 PTP `HMHD`/`HMH2` UDP + CRC32, RFC 6455 multi-frame WebSocket, persistent `tcp-framed`).
5. **Scientific Ecosystems:** Lossless `IMAS/IDS`, `MDSplus`/Xarray, CSV/JSON/Parquet/HDF5, real C-Mod event catalogs, and `HelixGymEnv` / `ToraxGymAdapter`. See [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md).

---

## 7. Current Limitations & Honest Physical Boundaries (`GS-3`, `L4`)

1. **Real C-Mod W-UFO Valve-Latency Ceiling:** On MIT PSFC's **122 real Alcator C-Mod UFO disruptions** (`cmod_ufo.csv`), `68.03%` have `time_to_tq >= 4 ms`, `53.28% >= 6 ms`, and **`0.0% >= 10 ms`** (among the `20` vetted fastest events, `30.0% >= 4 ms` and `0.0% >= 6 ms`). Sub-millisecond SOL pre-horizon detection helps maximize available lead time, but mechanical SPI/MGI valves with `>= 6–10 ms` flight latency cannot beat the fastest real UFOs — fast optical/ECRH mitigation and sub-4 ms valves remain essential.
2. **Hadamard Exponential Decay Wall:** High-$m$ internal core modes attenuate exponentially ($e^{-m\Delta\mu}$) at external magnetic sensors.
3. **5D Gyrokinetics in $Q > 1$ Burning Plasma:** Reduced 1D CGM + Berk–Breizman TAE loss captures bulk $\alpha$-transport and He-ash dilution, but full 5D cross-scale cascades require real $Q > 1$ experimental calibration.
4. **Proxy Adapters vs Full PDEs:** `torax_adapter` and `freegsnke_adapter` report `"backend_mode": "proxy"` unless optional native packages are installed in an isolated venv (see [docs/EXTERNAL_VALIDATION.md](docs/EXTERNAL_VALIDATION.md)).
5. **Honest Residual Physical & Deployment Boundaries:**
   - **MAST Disruption Predictor (`~7–12%` gap vs GPU / full-diagnostic models):** Zero-ML `PrecursorManifold` with unified strict ZOH causality (`<= t_cut`) achieves **`ROC-AUC = 0.8699` / `TPR@5%FPR = 55.70%`** on early MAST and **`ROC-AUC = 0.8517` / `FPR@90%TPR = 23.53%` / `FPR@0.72 = 5.88%`** on 100% blind future MAST shots in **`~19–21 us`/step** on CPU, yet blind `TPR@5%FPR` (`18.57%`) reflects 2 high-MHD non-disruptive shots (`n_non_dis = 34`); closing the final `~7–12%` AUC gap vs datacenter GPU models requires full high-resolution 1D Thomson/MSE/bolometry tomography.
   - **2D IR Camera PDE (`~4–6%` residual optical gap):** `CameraPdeDetector` runs in **`~73–82 us`** on `64x64` CPU via Rust C ABI (`< 1e-12` NumPy parity), adding fog-invariant normalization (`tau_win in [0.2, 0.7]`), 2%-quantile cold-defect immunity, optional Wien 2-color pyrometry, 3D specular reflection phase-lag rejection (`|dphi| < 0.22 rad`), and 12-direction cone DP-TBD (`SNR = 1.8`), leaving an honest **`~4–6%`** residual ambiguity under non-uniform partial-occluding steam/coating or multi-source phase-coherent glare without multi-view ray tracing.
   - **Multi-Tokamak LOMO & Hardware PCS Stand:** Columbia `HBT-EP` shots (`12` real NetCDF4 discharges) are short `~10 ms` tearing-mode/sawtooth experiments (not full ITER-scale current quenches), and `UDP HMH2` shadow-mode validation ran over local loopback (`128.51 us` mean / `307.59 us` P99 RTT) — deployment on a live physical RT-MARTe2 / FPGA hardware stand (using [rust_kernel/include/helix_mhd_kernel.h](rust_kernel/include/helix_mhd_kernel.h) + `libhelix_mhd_kernel.a`) remains an external hardware milestone.

---

## 8. Universal Protocol & Format Compatibility Matrix

| Interface | Wire / Data Format | Transport | Status |
| :--- | :--- | :--- | :---: |
| **MCP** | JSON-RPC 2.0 (`initialize`, `ping`, `tools/list`, `tools/call`, IMAS + `frame`) | `stdio` | Built-in |
| **MARTe2 / FPGA** | Legacy `HMHD` (`<4sQ8dI`/`<4sQ6dBI`) & Full `HMH2` (`<4sQ15dI`/`<4sQ8dBI`) + PTP + CRC32 | UDP | Built-in |
| **WebSocket** | RFC 6455 multi-frame (`FIN`/continuation, `text`, `ping`/`pong`, `close`, 400 validation) | TCP | Built-in |
| **Framed RPC** | Persistent 4-byte `!I` length-prefixed JSON-RPC (`--proto tcp-framed`) | TCP | Built-in |
| **gRPC / ZeroMQ** | Not bundled in core build (explicit error directing to `tcp-framed`) | — | External |
| **IMAS / MDSplus / Tabular / Gym** | Lossless IDS dicts, Xarray/NumPy 0-D/1-D, CSV/JSON + optional Parquet/HDF5, `reset()`/`step()` | In-process | Built-in |

---

## 9. Documentation Index, Standards & References

- [docs/FAQ.md](docs/FAQ.md) — Answers to common questions on performance, comparisons, MARTe2 integration, and physical boundaries.
- [VERIFY.md](VERIFY.md) — Exact reproducible verification commands & acceptance gates.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full 1:1 SOTA comparison, honest 10-puzzle `GS-4` ablation, and Tier B real C-Mod statistics.
- [docs/EXTERNAL_VALIDATION.md](docs/EXTERNAL_VALIDATION.md) — Isolated external validation guide (`TokaMark-v1`, `HBT-EP`, live `FreeGSNKE` & `TORAX`, `UDP HMH2` shadow replay).
- [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md) — Copy-paste guides for SDK, MCP, C99/C++17 MARTe2 header, UDP (`HMHD`/`HMH2`), WebSocket/TCP, IMAS, MDSplus, and Gymnasium.
- [llms.txt](llms.txt) — Concise Markdown index for AI crawlers and coding agents.
- [CITATION.cff](CITATION.cff) & [codemeta.json](codemeta.json) — Machine-readable CFF v1.2.0 citation and Schema.org JSON-LD metadata.
- [LICENSE](LICENSE) — MIT License.

### References & Primary Literature

- **Experimental Tokamak Datasets:** `UKAEA-IBM-STFC/tokamark-v1` (MAST, CC BY 4.0, HuggingFace rev `5de1dd5`); Columbia University `HBT-EP` sawtooth/tearing-mode NetCDF4 archive (`doi:10.6084/m9.figshare.30020116`); MIT PSFC `disruption-py` Alcator C-Mod UFO & VDE event catalogs.
- **Open Fusion Physics Simulators:** Amorisco et al., *FreeGSNKE: A Python-based dynamic free-boundary toroidal plasma equilibrium solver*, Phys. Plasmas (LGPL-3.0); Google DeepMind, *TORAX: A Fast and Differentiable Tokamak Transport Simulator in JAX* (Apache-2.0).
- **Core Physics & Control Foundations:** Bosch & Hale, *Improved formulas for fusion cross-sections and thermal reactivities*, Nucl. Fusion **32** (1992) 611; Sauter, Angioni & Lin-Liu, *Neoclassical conductivity and bootstrap current formulas*, Phys. Plasmas **6** (1999) 2834; Oustaloup et al., *Frequency-band complex noninteger differentiator*, IEEE TCAS-I **47** (2000); Kolafa, *Time-reversible always stable predictor–corrector*, J. Comput. Chem. **25** (2004).
- **Wire & Protocol Standards:** IEEE 1588-2008/2019 Precision Time Protocol (PTP), RFC 6455 (WebSocket), JSON-RPC 2.0 / Model Context Protocol (MCP), MARTe2 real-time framework C++ GAM interface.

```bibtex
@software{helix_mhd_2026,
  author  = {Roman and HELIX-MHD Contributors},
  title   = {HELIX-MHD: Deterministic Hybrid Fusion Plasma MHD Control Core and Real-Time Safety Shield},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/grizlizora/helix-mhd},
  license = {MIT}
}
```
