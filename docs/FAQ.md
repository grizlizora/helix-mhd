# Frequently Asked Questions (FAQ)

## 1. What does `HELIX-MHD` actually do?

`HELIX-MHD` is a deterministic, real-time tokamak plasma control and disruption-avoidance engine built in Python (`numpy>=1.26` only) with a zero-panic Rust C ABI hot-path (`rust_kernel/`). It filters noisy/dropped sensors, identifies unknown coil delays and Vertical Displacement Event (VDE) growth rates online, scores disruption precursors and 2D IR camera anomalies without neural networks, and projects coil/heating commands through conformal safety barriers (`HJ-CBVF-ACI`) in `~48.5–50.3 us` mean (`~58.3–62.8 us` P99) on a single CPU core.

## 2. How do I run a reproducible verification locally in under 30 seconds?

Run the self-contained diagnostic gate with `uv` (no GPU or external datasets required):

```bash
uv run helix-mhd doctor
```

For the full offline test, formal Z3 (`10 x unsat` with anti-vacuity), and static-check suite (`58 passed`, `0` mypy/ruff errors, `5` Rust tests):

```bash
pytest -q && mypy src && ruff check src tests benchmarks scripts && (cd rust_kernel && cargo test -q)
```

## 3. Does `HELIX-MHD` require a GPU or 10,000+ training shots?

No. Every control, precursor, and 2D IR camera module runs strictly on CPU with zero neural network weights and zero PyTorch/JAX/scikit-learn core dependencies. On 100% blind future experimental MAST shots (`UKAEA-IBM-STFC/tokamark-v1`, `104` shots `12388–12767`, unified strict ZOH causality `<= t_cut`, `zero_overlap=true`), the zero-shot physics prior reaches **`ROC-AUC = 0.8412`** (`0.0%` `FPR@0.72`) and the 10-parameter first-principles calibrated config reaches **`ROC-AUC = 0.8517`** (`PR-AUC = 0.9060`, `FPR@90%TPR = 23.53%`, `FPR@0.72 = 5.88%`) in `~19–21 us`/step.

## 4. How does `HELIX-MHD` compare honestly to PID, Linear MPC, and GPU ML predictors?

- **Vs. fair `PID` and `LinearMPC`:** On live 2D free-boundary `FreeGSNKE 4.0` (`MAST-U` `65×129` GS, `109.2 s^-1` VDE, unknown delays `{2,3,4}`, zero plant leakage), `HELIX-MHD` cuts worst-case vertical excursion by **`-24.6%`** (`0.04223 m` vs `PID 0.05600 m`). On blind MAST `TokaMark-v1`, it beats `PID/LinearMPC` by **`+0.2656` ROC-AUC** (`0.8517` vs `0.5861`), and on `stress_5loops` it uses **`18.1%` less mean power** than `PID` (`25.716` vs `31.392 MW`).
- **Vs. datacenter GPU Transformers/CNNs:** `HELIX-MHD` works on Day-1 of a new tokamak with zero training shots, runs `~50–80 us` on CPU, and provides formal safety bounds. However, on mature tokamaks with 10,000+ archived shots and full tomography, GPU ML models still hold a **`~7–12%` AUC edge** on subtle machine-specific precursors and a **`~4–6%` edge** on extreme non-uniform camera occlusion.

## 5. How fast is the 2D IR camera detector without a CNN or ViT?

`CameraPdeDetector` (`src/helix_mhd/layer0/camera_pde.py` backed by zero-panic Rust `helix_camera_pde_step` / `helix_camera_tbd_step`) runs in **`72.9–81.5 us`** per `64×64` frame on CPU (`< 1e-12` FP64 parity with pure-NumPy fallback). It handles window fogging (`tau_win in [0.2, 0.7]`), optional Wien 2-color pyrometry, 3D specular wall reflection rejection (`|dphi| < 0.22 rad`), and curved sub-SNR (`SNR = 1.8`) UFO dust tracks via 12-direction cone DP-TBD (`95–100%` hit rate) with `0%` false alarms on glare, ELMs, or dead pixels.

## 6. How can I integrate `HELIX-MHD` with MARTe2, C++ PCS, IMAS, or AI agents?

`HELIX-MHD` ships five built-in interfaces (see [docs/INTEGRATION.md](INTEGRATION.md)):
1. **C/C++ MARTe2 GAM:** Link `libhelix_mhd_kernel.{so,dylib,a}` directly using [rust_kernel/include/helix_mhd_kernel.h](../rust_kernel/include/helix_mhd_kernel.h) (C99/C++17 verified, packed `HMHD`/`HMH2` structs + 10 `extern "C"` kernels).
2. **MARTe2 UDP (`HMHD`/`HMH2`):** `helix-mhd serve --proto udp --port 9000` (IEEE 1588 PTP + CRC32; loopback shadow replay measured `128.51 us` mean / `307.59 us` P99 RTT, `0` missed 1 ms deadlines).
3. **MCP (`stdio` JSON-RPC 2.0):** `uvx --from . helix-mhd mcp`.
4. **WebSocket / Framed TCP:** `helix-mhd serve --proto ws|tcp-framed --port 9000`.
5. **Scientific Python:** Lossless `IMAS/IDS` dicts, `MDSplus`/Xarray, CSV/JSON/Parquet/HDF5, and `HelixGymEnv`.

## 7. What are the honest limitations right now?

1. **Physical Hardware Stand:** `UDP HMH2` shadow replay was validated over local loopback, not yet on a live `PREEMPT_RT` MARTe2 / FPGA stand with physical coils, gyrotrons, and SPI valves.
2. **Real C-Mod UFO Valve Physics:** Across 122 real Alcator C-Mod UFO disruptions (`cmod_ufo.csv`), `0.0%` have `time_to_tq >= 10 ms` (median `6.123 ms`), so mechanical SPI valves (`>= 6–10 ms` flight lag) cannot intercept the fastest real UFOs without fast optical/ECRH mitigation.
3. **Short HBT-EP Scope:** The 12 streamed Columbia `HBT-EP` shots are `~10 ms` tearing/sawtooth research pulses, not ITER-scale current quenches.
4. **Offline 3D Physics:** `HELIX-MHD` does not replace offline 3D MHD (`JOREK`/`M3D-C1`) or 5D gyrokinetic simulators.
