# HELIX-MHD Verification Guide (`VERIFY.md`)

Run every gate below from the `helix-mhd/` project root to reproduce all `GS-1..GS-5`, `K1–K16`, constructive mathematical proofs, and Tier B real C-Mod catalog checks offline in `< 10 s`.

## 1. Environment Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
(cd rust_kernel && cargo test && cargo build --release)
mkdir -p src/helix_mhd/_native
# macOS / Linux:
cp rust_kernel/target/release/libhelix_mhd_kernel.{dylib,so} src/helix_mhd/_native/ 2>/dev/null || true
# Windows (PowerShell): Copy-Item rust_kernel/target/release/helix_mhd_kernel.dll src/helix_mhd/_native/
```

## 2. Tier 1 — Static Analysis, Typing, Rust Tests & `K1` Line Cap

```bash
# Lint (expected: All checks passed!)
.venv/bin/ruff check src tests benchmarks scripts

# Strict static typing (expected: Success: no issues found in 72 source files)
.venv/bin/mypy src

# Rust kernel unit tests (expected: 5 passed; 0 failed)
(cd rust_kernel && cargo test)

# Formal SMT-LIB2 invariants (expected: 6 + 4 = 10 x unsat)
z3 formal/helix_mhd_invariants.smt2
z3 formal/helix_mhd_hybrid_invariants.smt2

# K1 line cap audit (expected: max src/ <= 135L, max tests/ <= 150L, max rust/ <= 140L, max scripts/ <= 135L, max formal/ <= 140L)
wc -l src/helix_mhd/*.py src/helix_mhd/*/*.py benchmarks/*.py scripts/*.py | sort -n | tail -n 10
wc -l rust_kernel/src/*.rs rust_kernel/include/*.h formal/*.smt2 | sort -n
wc -l tests/*.py | sort -n
```

## 3. Tier 2 — Orthogonal Group A–Q Quantitative, Proof, Fuzz, Calibration & Hardening Suite (`< 10 s`, `GS-5`)

```bash
.venv/bin/pytest -v
```

Expected: **58 passed** in `< 10 s` (0 flakes) covering:

- **Group A:** `V_max` clamping, `U4` NaN/Inf rejection, 13D `M13` $O(3)$ equivariance/parity, Hodge orthogonality, lossless `IMAS/IDS` + `MDSplus` round-trip, quantitative `ExplicitLatentFactorizer` invertibility, `HelixGymEnv` spaces, zero-leakage splits.
- **Group B:** Complex `EP2`/`EP3`/`EP4`, exact `SSI-DMD` $\pm 40\text{ rad/s}$ eigenvalue recovery, quantitative `VcpBoozerTransfer` mode recovery, `UKF-Joseph` + `Sheaf` NaN resilience, Tao symplectic gauge energy conservation with Lorentz force, GENERIC $\Delta E = 0, \Delta S > 0$, Spitzer $\tau_{\text{sd}}$ & semi-implicit neutron `0.056397` MW units, Kuramoto `+phi` sign, exact Kolafa ASPC `(2.8, -2.8, 1.2, -0.2)`, direct-error `FractionalPID`, exact `r_total,crit` dimensions, Dual-Clock Ratchet CoW rollback.
- **Group C:** Bit-exact `seed=42` determinism, honest `<= 8 ms` pre-impact SPI lead time, end-to-end masked `NaN` resilience through `HelixMHDController.step()`, fair zero-leakage baselines + 10-puzzle `GS-4` ablation + `DisruptionBench` (SSI-DMD + `ROC-AUC`) / `TORAX` (`proxy`) / `FreeGSNKE` (`SPARC 2 VS1 + 18 passive`, zero leakage).
- **Group D:** Live complex Rust FFI parity, monotonic `> 10 s` UDP-PTP without wrap-around, stateless `mhd_diagnose`, `req_id` preservation on JSON-RPC errors, honest `grpc`/`zmq` errors, strict Markdown table column-count lint across all `.md` files, and `K1` (`<= 135L` src, `<= 150L` tests, `<= 140L` rust) / `K12` / `K15` hygiene.
- **Group E:** Live loopback RFC 6455 WebSocket (`400` missing key + `FIN=0`/`OP_CONT` reassembly + `PING`/`PONG`), persistent multi-request `tcp-framed` (`-32700`/`-32602`), loopback UDP `HMH2` extended packet + NaN command rejection, CSV/JSON `disruption_data` with empty/`NaN` `time_until_disrupt`, `tabular_io` CSV round-trip, IMAS MCP auto-detect, 0-D `MDSplus`, and `HelixGymEnv` `np.ndarray` actions.
- **Group F:** Negative/edge math & safety guards — normal degenerate `EP2`/`EP3`, `Sheaf` 50/50 split & `n=1`, `DangerTheoryDDCA` safe-only, `detect_sol_pre_horizon` single-channel NaN resilience, `SprtChannelMonitor` NaN fault latch, `Dual-Clock Ratchet` forward-jump recovery resync, signed `CausalBivectorSurgery` direction, `He-ash` dilution, and `mirnov_br_t=(nan,)*8` E2E resilience.
- **Group G:** Rust C ABI vs NumPy `< 1e-12` FP64 parity (UKF, Sheaf, SSI/EP3, Confounder + non-SPD Jacobi fallback + complete negative/NaN FFI `-1` guards), online `CoilDelayMMAE` identification, decoy `frame.state` zero-leakage proof, W-UFO cross-channel quorum ELM/RF rejection, AGM elliptic integrals `< 1e-14`, `SPARC` 18-passive / `MAST-U` 12-passive SPD circuits, single-class `NaN` `ROC-AUC` guard, real MIT PSFC `cmod_ufo.csv`/`cmod_vde.csv` schema parsing, `te_window_kev`, and JSON dict/list/invalid error tests.
- **Group H (Constructive Mathematical Proofs):** Symplectic Jacobian $|\det(J)-1|<10^{-6}$ & 200-step Hamiltonian bound, GENERIC 1st/2nd laws, Jordan-2/Jordan-3 EP invariants + direct Rust `helix_ssi_dmd_3x3` `< 1e-12` parity, CBF forward-invariance grid sweep ($\dot{h}+\alpha h \ge -10^{-9}$), Sheaf consensus/50-50 & Oustaloup `+10 dB/dec` slope for $\alpha = 0.5$, static AST zero-oracle proof over every file in `src/helix_mhd/control/`, and label-shuffle canary AUC (`0.35..0.65`).
- **Group I (External Replay & MCP Parity):** `run_external_validation()` on shot CSV exports (`HELIX-MHD`/`PID`/`LinearMPC`/`label_shuffle_canary_auc`), direct event-catalog routing (`synthetic_trajectories: false`, zero silent synthetic ramps), real C-Mod `122` UFO / `99` VDE checks when present, and MCP `mhd_bench` `"external"` parity.
- **Group J (Adversarial Fuzz, E2E Canary & Analytical Invariants):** 500-step deterministic fuzzing (`NaN`, `±Inf`, `1e-308`, `±1e9`, `dt_s <= 0`, 100% dropouts) of `HelixMHDController.step()` and all 8 Rust C ABI entrypoints (0 crashes/panics, 100% finite `ActuatorLimits` compliance), true E2E `run_disruptionbench()` label-shuffle canary across 5 seeds (`0.35..0.65`), Jordan-2 trace identity, Jordan-3 Rust/NumPy `< 1e-12` parity, and exact cube-root dimensional scaling of `compute_r_total_crit_mm`.
- **Group K (SHA-256 Calibration & Blind Temporal Split Invariants):** Canonical `CalibratedPhysicsConfig.sha256()` & `CalibratedManifoldConfig.sha256()` determinism & tamper rejection, continuous-time `dt`-invariant `exp(-dt_s / tau_ema_s)` EMA decay, peer-reviewed physical prior bounds, and automated integrity audit of `docs/external_results/calibrated_params.json` (`sha256`, `zero_overlap`, `max(train) < min(test)`, `zero_posthoc_offset`, `0.35 <= canary_auc <= 0.65`).
- **Group L (Scale-Free `PrecursorManifold` & 2D `CameraPdeDetector`):** Exact static `z`-offset invariance (`+0.12 m` shift `< 1e-12` score delta), `S_vN` correlation-matrix entropy collapse on coherent locked modes, Hilbert–Schmidt fidelity susceptibility `chi_f` spike on basis rotation, `PE`/`CSD`/homeostatic allostatic load, `NaN`/`Inf` safety, `ManifoldRiskParams` SHA-256 verification, and 2D heat-equation PDE + Stefan–Boltzmann inertia `CameraPdeDetector` (`hot_spot`, `ufo_dust` + Lee `tau_TTC`, `marfe`, 0% false alarms on glare/global ELM flash/dead pixels/steady background, `< 500 us/frame` on `64x64` CPU).
- **Group M (Unified Gap-Closers — HF/1D, Fog/3D/DP-TBD & Shadow PCS):** `PrecursorManifold` (`O(1)` incremental quantum ring `< 22 us` CPU, causal HF Mirnov/SXR/1D `T_e` sensitivity, `schema_version = "3.0"`), `CameraPdeDetector` (fog `tau_win = 0.30` invariance, Wien 2-color pyrometry, 3D specular wall reflection phase-lag rejection vs `0.75 rad` real thermal lag, vectorized 12-direction cone DP-TBD detecting `SNR = 1.8` curved UFO tracks `>= 80%`), and `UDP HMH2` shadow-mode PCS `echo_ptp` + `ShadowStats` CRC/NaN/backward-PTP fault isolation.
- **Group N (Global Audit Hardening & Rust Camera Hot-Path):** `< 1e-12` Rust vs NumPy FP64 parity for `CameraPdeDetector` (`72.9–81.5 us` on `64x64` CPU), 2%-quantile cold-pixel immunity, clean zero-noise DP-TBD (`mad >= 0.06`), missing-`sha256` fail-closed & custom `prior_bounds` enforcement, C-Mod event-only anti-synthesis refusal in `load_disruption_rows_with_mode`, backward-PTP `_prev_ns` preservation, `UKF`/`Sheaf`/`VCP reg cache`/`obs_mask`/symmetric `dvloop` guards, and C99/C++17 `rust_kernel/include/helix_mhd_kernel.h` wire-size & 10-ABI export verification.
- **Group O (Formal Verification & Transferable Math Pack):** `quintic_c2_switch` + `quintic_blend` ($C^2$ endpoint derivatives & monotonicity), `marchenko_pastur_spike` + `LatentConfounderSynthesizer(use_mp_gate=True)` scale-free spike detection, `MondrianHTACI` 30%-dropout unbiased HT strata + `np.partition` parity, `schur_residual_entropy` + `PrecursorManifold.residual_entropy` chain-rule accuracy (`< 1e-9`), live Z3 execution of `formal/helix_mhd_invariants.smt2` (`6 x unsat`), and offline Bennett Acceptance Ratio + `SAR-nnPNU` Hájek diagnostic (`scripts/bar_domain_shift.py`).
- **Group P (Pure-NumPy Causal-Sheaf Transfers):** `MultiProtoImmuneGate` (`core/regime_gate_np.py`, adaptive coreset + LOO/MAD boundary, exact `0.0` on anchors, `> 0.85` on novel support, `NaN`/`Inf` safety, `< 50 us/call` CPU), `CoWFastLinear` Tikhonov full-rank rescue (`tikhonov_mu=1e-3`), `SprtChannelMonitor.is_regime_shift` + `binary_context_mi` (regime shift vs ELM/noise rejection), and Z3 Theorem T6 ($C^1$ smoothstep bounds & monotonicity, `6 x unsat`).
- **Group Q (9-Project Cross-Synthesis Hybrids & Anti-Vacuity):** `core/hybrid_precursor_guards.py` (`probe_outlier_split`, `global_collapse_triad`, `anti_latch_cusum_step`, `landau_cusp_hysteresis`, `frenet_coherence_step`, `log_iqr_normalize`, `mse_optimal_e_clip`), `layer0/camera_hybrid_guards.py` (`single_gram_tau_mat`, `unbalanced_wfr_patches`, `pga2d_motor_lie_residual`, `boundary_split_quorum`, `circular_floating_origin_t2`), and Z3 Theorems T7–T10 (`formal/helix_mhd_hybrid_invariants.smt2`, `4 x unsat`) + negative-mutant anti-vacuity (`sat`).

## 4. Tier 3 — CLI Health (Pre-Shot Warmup + Sub-ms P99), Benchmarks & Real C-Mod Feasibility

```bash
# Local venv with compiled Rust kernel (all 5/5 HEALTHY, rust=true, ~49–55 us median mean, sub-ms P99)
for i in 1 2 3 4 5; do .venv/bin/helix-mhd doctor; done

# Zero-install ephemeral wheel run
uvx --no-cache --from . helix-mhd doctor

# Full 4-suite reduced/proxy benchmark + 10-puzzle GS-4 ablation (expected: stress.wall_time_s ~ 1.14 s << 10 s)
.venv/bin/helix-mhd bench --suite all --seed 42

# Real MIT PSFC Alcator C-Mod event-timing feasibility (122 UFOs + 99 VDEs, zero synthesis, no controller execution)
.venv/bin/helix-mhd bench --suite external --seed 42
```

## 5. Tier 4 — Isolated CPU External Zero-Shot & Live Physics Engine Benchmarks (`~17–600 s` per script)

```bash
# 1) Real MAST shots zero-shot (UKAEA-IBM-STFC/tokamark-v1, CC BY 4.0, zero_posthoc_offset=true)
.venv-ext/bin/python scripts/run_tokamark_zero_shot.py

# 2) Live 2D FreeGSNKE 4.0 closed-loop VDE on MAST-U (65x129 GS, 109.2 s^-1 VDE, zero plant leakage)
.venv-freegsnke/bin/python scripts/run_freegsnke_live.py

# 3) Live 1D JAX TORAX 2.0 W-radiation collapse + healthy ITER H-mode negative control
.venv-torax/bin/python scripts/run_torax_live.py

# 4) Zero-leakage temporal Group-A calibration on TokaMark-v1 (batch 00000-00001 -> blind 00002-00003)
.venv-ext/bin/python scripts/calibrate_first_principles.py

# 5) Multi-tokamak open LOMO on Columbia HBT-EP (12 real NetCDF4 shots from Figshare, ~7 s CPU)
.venv-ext/bin/python scripts/run_hbtep_lomo.py

# 6) Loopback UDP HMH2 shadow-mode PCS replay + CRC/NaN/PTP fault injection (~0.2 s CPU)
.venv/bin/python scripts/run_shadow_pcs_replay.py

# 7) Offline Bennett Acceptance Ratio (BAR) + SAR-nnPNU domain-shift diagnostic (< 0.1 s CPU)
.venv/bin/python scripts/bar_domain_shift.py

# 8) Offline MultiProtoImmuneGate & ELM/Collapse Triad evaluations on TokaMark-v1 temporal split (zero leakage)
.venv/bin/python scripts/eval_multiproto_mast.py
.venv/bin/python scripts/eval_hybrid_mast.py
```
