# HELIX-MHD

[![CI](https://github.com/grizlizora/helix-mhd/actions/workflows/ci.yml/badge.svg)](https://github.com/grizlizora/helix-mhd/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![OS](https://img.shields.io/badge/OS-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-C%20ABI%20(cdylib%20%2B%20staticlib)-orange.svg?logo=rust&logoColor=white)](rust_kernel/Cargo.toml)
[![Z3 Proofs](https://img.shields.io/badge/Z3%20Formal%20Proofs-10%20x%20unsat-brightgreen.svg)](formal/helix_mhd_invariants.smt2)
[![Release](https://img.shields.io/badge/Release-v0.1.0-green.svg)](https://github.com/grizlizora/helix-mhd/releases/tag/v0.1.0)

> **TL;DR:** `HELIX-MHD` is a deterministic, zero-neural-network tokamak plasma controller and disruption-precursor scorer built in Python (`numpy`-only) with a zero-panic Rust C ABI hot-path. It runs a full closed-loop sensing, delay/VDE identification, precursor scoring, and conformal safety projection cycle in **~49–55 µs/step on a single CPU core**—well inside a 1 ms Plasma Control System (PCS) budget.

![HELIX-MHD Real-Time VDE Control & Blind TokaMark-v1](docs/assets/helix-mhd-vde.gif)

`HELIX-MHD` (`v0.1.0`, MIT License) is a deterministic real-time fusion plasma control and disruption-avoidance engine built in Python (`numpy>=1.26` only) with a zero-panic Rust C ABI hot-path (`cdylib` + `staticlib`, C99/C++17 header). It filters noisy/dropped tokamak diagnostics, estimates unknown coil delays and Vertical Displacement Event (VDE) growth rates online, scores disruption precursors and 2D IR cameras without neural networks, and projects commands through conformal safety barriers in **~49–55 us** on a single CPU core.

## Documentation Index

- [VERIFY.md](VERIFY.md) — Exact reproducible verification commands, acceptance gates, and Z3 `QF_NRA` checks (`10 x unsat` with anti-vacuity).
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full 1:1 SOTA comparison, 10-puzzle `GS-4` ablation, reliability weights (`W_rel`), and Alcator C-Mod timing statistics.
- [docs/EXTERNAL_VALIDATION.md](docs/EXTERNAL_VALIDATION.md) — Isolated CPU validation recipes (`TokaMark-v1`, `HBT-EP`, live `FreeGSNKE` & `TORAX`, `UDP HMH2` shadow replay) and raw JSON artifacts.
- [docs/INTEGRATION.md](docs/INTEGRATION.md) — Copy-paste integration guides for Python SDK, MCP JSON-RPC 2.0, C99/C++17 MARTe2 header, UDP (`HMHD`/`HMH2`), WebSocket/TCP, IMAS/IDS, MDSplus, and Gymnasium.
- [docs/FAQ.md](docs/FAQ.md) — Answers on CPU latency, comparisons vs PID/MPC/GPU ML, MARTe2 deployment, and physical boundaries.
- [llms.txt](llms.txt) — Concise machine-readable index for AI crawlers and agents (also see [CITATION.cff](CITATION.cff) and [codemeta.json](codemeta.json)).

## 1-Command Quickstart

Core runtime requires **only `numpy>=1.26`** (zero `scipy`, `torch`, `jax`, or `sklearn`). Run the self-contained diagnostic gate in `< 5 s` on CPU:

```bash
uv run helix-mhd doctor
```

Measured output on `macOS ARM64` (`Python 3.12.13`, packaged Rust `_native` `cdylib` loaded, `v0.1.0`):

```json
{
  "status": "HEALTHY",
  "compute_profile": { "backend": "cpu", "fp_critical": "float64", "torch_available": false, "rust_kernel_available": true },
  "gs5_wall_time_s": 0.252,
  "helix_summary": {
    "survival_rate": 1.0, "miss_rate": 0.0, "false_alarm_rate": 0.0,
    "mean_lead_time_ms": 6.0, "mean_latency_us": 49.1, "p99_latency_us": 62.81,
    "max_abs_z_m": 0.0291, "max_w21_m": 0.0163, "mean_power_mw": 25.716
  }
}
```

Local dev install and native Rust C ABI build (`Linux`, `macOS`, `Windows`):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
cd rust_kernel && cargo test && cargo build --release && cd ..
# Linux/macOS: cp rust_kernel/target/release/libhelix_mhd_kernel.{dylib,so} src/helix_mhd/_native/ 2>/dev/null || true
# Windows:     Copy-Item rust_kernel/target/release/helix_mhd_kernel.dll src/helix_mhd/_native/
```

Five built-in interfaces (full snippets in [docs/INTEGRATION.md](docs/INTEGRATION.md)):

| Interface | Wire / Data Format | Transport | Entry Point |
| :--- | :--- | :---: | :--- |
| **Python SDK** | Typed `PlasmaState` / `ActuatorCommand` (`numpy`-only) | In-process | `HelixMHDController().step(frame, dt_s)` |
| **C99 / C++17 ABI** | Zero-panic Rust `cdylib` + `staticlib` (`10` kernels) | FFI | [rust_kernel/include/helix_mhd_kernel.h](rust_kernel/include/helix_mhd_kernel.h) |
| **MARTe2 / FPGA** | Binary `HMHD` / `HMH2` + IEEE 1588 PTP + CRC32 | UDP | `helix-mhd serve --proto udp --port 9000` |
| **WebSocket / RPC** | RFC 6455 multi-frame WS & length-prefixed JSON-RPC | TCP | `helix-mhd serve --proto ws` / `tcp-framed` |
| **MCP & Ecosystem** | JSON-RPC 2.0 `stdio`, IMAS/IDS, MDSplus, Parquet/HDF5, Gym | `stdio` / I/O | `helix-mhd mcp` / `HelixGymEnv` |

Reproduce all local verification gates (full details in [VERIFY.md](VERIFY.md)):

```bash
uv run pytest -q && uv run mypy src && uv run ruff check src tests benchmarks scripts
z3 formal/helix_mhd_invariants.smt2         # expected: 6 x unsat (T1-T6)
z3 formal/helix_mhd_hybrid_invariants.smt2  # expected: 4 x unsat (T7-T10)
```

## Verified Highlights (`v0.1.0`, CPU-Only, `seed=42`)

| Benchmark / Gate | Scope & Protocol | Verified Raw Result (Full Tables in [BENCHMARKS.md](docs/BENCHMARKS.md) & [EXTERNAL_VALIDATION.md](docs/EXTERNAL_VALIDATION.md)) |
| :--- | :--- | :--- |
| **`TokaMark-v1` (Real MAST)** | 100% blind future split (`12388–12767`, `104` shots, unified strict ZOH `<= t_cut`, `zero_overlap=true`, `canary=0.4950`) | **Calibrated** (`sha256: b692ac27...`): **`ROC-AUC = 0.8517`**, `PR-AUC = 0.9060`, **`FPR@90%TPR = 23.53%`**, `FPR@0.72 = 5.88%`, `TPR@5%FPR = 18.57%`, `lead = 44.4 ms`; **Zero-Shot Prior**: **`0.8412`** vs **PID/MPC** `0.5861` (`~19–21 us/step`) — [JSON](docs/external_results/calibrated_params.json) |
| **Live 2D `FreeGSNKE 4.0`** | MAST-U 65×129 GS (`linear_only_2d_gs`, `109.2 s^-1` VDE, unknown `delay in {2,3,4}`, `plant_leakage=false`) | **`100%` survival**, **`worst abs(z) = 0.04223 m`** (`-24.6%` vs PID `0.05600 m`), **`1-step RMSE = 0.00517 m`** (`-46.1%` vs uncalibrated UKF baseline `0.00960 m`; PID `0.00425 m`) — [JSON](docs/external_results/freegsnke_live_cpu.json) |
| **Live 1D JAX `TORAX 2.0`** | ITER W-radiation collapse (`507.75 MW`) + healthy QLKNN H-mode negative control (`5.0 s`) | Collapse caught at `0.0 s` (**`1195.0 ms` lead**); **`false_alarm_on_healthy_control: false`** (`0%` false alarms) — [JSON](docs/external_results/torax_live_cpu.json) |
| **Columbia `HBT-EP` LOMO** | Cross-tokamak NetCDF4 stream (`12` real ~10 ms tearing/sawtooth shots, zero HBT-EP training) | `median_peak_risk = 0.7012`, **`mean_step_us = 20.75 us`**, `0/12` false `>= 0.72` alarms — [JSON](docs/external_results/hbtep_lomo_cpu.json) |
| **`UDP HMH2` Shadow PCS** | Loopback IEEE 1588 PTP + CRC32 (`240` frames + bad-CRC / `NaN` / backward-PTP faults) | **`0` drops**, `240/240` PTP echoes, **`0` missed `1 ms` deadlines**, `128.51 us` mean / `307.59 us` P99 RTT, `3/3` faults isolated — [JSON](docs/external_results/shadow_pcs_replay.json) |
| **Core Latency & Formal Gates** | Single CPU core, Rust C ABI (`10` exports, `< 1e-12` FP64 NumPy parity), `pytest` + `Z3` | **`~49–55 us` mean** (`~62–90 us` P99) closed-loop; `CameraPdeDetector` **`73–82 us`** (`64x64`); **`58 passed`**, `mypy --strict 0` (`72` files), `ruff 0`, `cargo test 5/5`, **`z3 10 x unsat`** ([T1–T6](formal/helix_mhd_invariants.smt2), [T7–T10](formal/helix_mhd_hybrid_invariants.smt2)) |

## Architecture Summary (5-Layer Hybrid Core)

```text
Magnetic / ECE / SXR / 2D IR Sensors
  -> Layer 0: 6D UKF-Joseph + Sheaf Sensor Fusion + 3x3 SSI-DMD (EP2/EP3) + PrecursorManifold + IR PDE/TBD
  -> Layer 1–2: Online CoilDelayMMAE & VDE Growth Estimator + Oustaloup Wall Lag + Inline-ECE + Causal Surgery
  -> Layer 3–4: Coupled Null-Space Split + Conformal HJ-CBVF-ACI / CBF Projection + Dual-Clock Ratchet
  -> Safe PF Coil / ECRH / NBI / SPI Command (~49–55 µs mean on 1 CPU core)
```

1. **Layer 0 (Sensing, Precursors & 2D IR):** 6D SPD `UKF-Joseph` + `SheafLaplacian` quorum + `SPRT` (with `binary_context_mi`), vector-free Rust `3x3 SSI-DMD` (`EP2`/`EP3`), zero-ML `PrecursorManifold` + `hybrid_precursor_guards.py` (ELM split, collapse triad, anti-latch CUSUM, Landau-Cusp, Frenet), Rust `CameraPdeDetector` + `camera_hybrid_guards.py` (single-Gram $\tau_{\text{mat}}$, WFR, 2D PGA, boundary quorum, $T^2$ origin), and SOL W-UFO quorum.
2. **Layers 1–2 (Online ID & Adaptation):** Online `CoilDelayMMAE` ($d \in \{1..5\}$) + $\hat{\gamma}_{\text{VDE}}$, `Oustaloup` $D_t^{1/2}$ fractional wall lag + `Kolafa ASPC`, `Inline-ECE`/`FADIS` island lock, `BurningPlasmaObserver`, `CausalBivectorSurgery`, `CoWFastLinear` (with Tikhonov full-rank rescue), and `MultiProtoImmuneGate` (`core/regime_gate_np.py`).
3. **Layers 3–4 (Conformal Safety Shield):** Coupled null-space projection $(I - M_1^\dagger M_1)$, `Regret-2` sector sharing, `HJ-CBVF-ACI` + `MondrianHTACI` barrier filter, Rust `numeric_guards.rs` (FTZ, McCormick, Hodge $H^1$, AIF, Freivalds, `i128` sum conservation), `Dual-Clock Ratchet`, and `10 x unsat` Z3 formal invariants.

## Honest Scope & Limitations

- **Mature-Machine GPU ML Edge (`~7–12%` AUC gap):** On tokamaks with 10,000+ archived shots and full 1D Thomson/MSE/bolometry tomography, datacenter GPU models retain a `~7–12%` AUC advantage; blind MAST `TPR@5%FPR` (`18.57%`) reflects 2 high-MHD non-disruptive shots (`n_non_dis = 34`).
- **Linearized 2D FreeGSNKE Plant:** Live CPU `FreeGSNKE 4.0` validation ran in `linear_only_2d_gs` mode (24/138 passive modes); full nonlinear free-boundary Grad–Shafranov closed-loop steps remain heavier than the CPU test budget.
- **Loopback Shadow Replay (No Physical RT Stand Yet):** `UDP HMH2` validation (`240` frames, `0` missed `1 ms` deadlines) ran on local loopback rather than a live `PREEMPT_RT` MARTe2 / FPGA hardware stand with physical coils and gyrotrons, and `HBT-EP` shots are short `~10 ms` discharges.
- **Real C-Mod W-UFO Valve Ceiling & IR Edge Cases:** On MIT PSFC's 122 real Alcator C-Mod UFO disruptions (`cmod_ufo.csv`), `0.0%` have `time_to_tq >= 10 ms` (median `6.123 ms`; vetted `3.181 ms`), so mechanical valves with `>= 6–10 ms` latency cannot stop the fastest real UFOs alone. `CameraPdeDetector` retains a `~4–6%` residual optical ambiguity under non-uniform steam/coating or multi-source phase-coherent glare.

## Design Inspirations & Mathematical Lineage

- **Online State & Growth-Rate Tracking (`UKF-Joseph` + `3x3 SSI-DMD`):** Combines Joseph-form 6D Unscented Kalman filtering with vector-free `3x3` subspace dynamic mode decomposition (`EP2`/`EP3` non-Hermitian invariants) and `CoilDelayMMAE` to track VDE growth rates and unknown coil latencies online without offline training data.
- **Sheaf-Based Multi-Sensor Fusion & Regime Gating:** Uses `SheafLaplacian` cross-channel consensus, `SPRT` with context-conditional mutual information (`binary_context_mi`), and `MultiProtoImmuneGate` to isolate faulty diagnostics and separate plasma regime shifts from isolated noise or ELM spikes.
- **Control Barrier Functions + Conformal Safety Margins:** Pairs 1D/phase-space Control Barrier Function projection (`HJ-CBVF-ACI`, Rust `helix_cbf_project_1d`) with Adaptive Conformal Inference (`MondrianHTACI`) and `Z3 QF_NRA` formal proofs (`10 x unsat` with anti-vacuity) to enforce hard actuator bounds under sensor dropouts.
- **Zero-NN 2D IR Camera Scoring (`PDE` + `DP-TBD`):** Replaces convolutional networks with a normalized heat-diffusion PDE, Wien 2-color pyrometry, specular reflection phase-lag rejection, and 12-direction dynamic-programming track-before-detect in Rust (`~73–82 µs` per `64x64` frame).

## Standards, References & Citation

- **Datasets & Simulators:** `UKAEA-IBM-STFC/tokamark-v1` (MAST, CC BY 4.0); Columbia `HBT-EP` NetCDF4 (`doi:10.6084/m9.figshare.30020116`); MIT PSFC `disruption-py` C-Mod catalogs; `FreeGSNKE` (LGPL-3.0); `TORAX` (Apache-2.0).
- **Physics & Wire Standards:** Bosch & Hale (1992); Sauter et al. (1999); Oustaloup et al. (2000); Kolafa (2004); IEEE 1588 PTP, RFC 6455, JSON-RPC 2.0 / MCP, MARTe2 C++ GAM.
- **License:** [MIT License](LICENSE). Machine-readable metadata: [CITATION.cff](CITATION.cff), [codemeta.json](codemeta.json).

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
