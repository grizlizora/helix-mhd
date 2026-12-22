# HELIX-MHD External Validation & Real-Data Replay Guide

`HELIX-MHD` keeps its core runtime strictly lightweight (`numpy>=1.26` only). All external datasets and full-physics engines live in isolated virtual environments (`.venv-ext`, `.venv-freegsnke`, `.venv-torax` — gitignored) and run reproducibly on CPU.

---

## 1. Real MIT PSFC Alcator C-Mod Event-Timing Feasibility (No Controller Execution)

Runs directly on real MIT PSFC `disruption-py` Alcator C-Mod event catalogs (`122` UFO shots + `99` VDE shots) with **zero fabricated trajectories**:

```bash
uv run helix-mhd bench --suite external --seed 42
```

---

## 2. Real Experimental MAST Zero-Shot Benchmark (`UKAEA-IBM-STFC/tokamark-v1`, CC BY 4.0)

Create an isolated environment and run our zero-shot evaluation (`zero_posthoc_offset: true`, zero test-set tuning, unified strict zero-order-hold causality `t_src <= t_dst[i] <= t_cut` across all slow + HF/1D diagnostics — `ne`, `ngw`, `prad`, saddle, `obr` Mirnov, `soft_x_rays`, and `thomson_scattering`, flattop-start `|Ip| >= 0.80 * Ip_max`, active `|Ip| >= 0.50 * Ip_max`, `t <= t_term - 10 ms`, built-in E2E `label_shuffle_canary_auc`):

```bash
uv venv --python 3.12 .venv-ext
uv pip install --python .venv-ext/bin/python "zarr<3" huggingface_hub pyarrow datasets -e ".[io]"
.venv-ext/bin/python scripts/run_tokamark_zero_shot.py
```

Raw output is saved verbatim to [docs/external_results/tokamark_v1_zero_shot.json](external_results/tokamark_v1_zero_shot.json).

---

## 3. Live 2D Free-Boundary `FreeGSNKE 4.0` Closed-Loop VDE Benchmark (CPU)

Runs `HelixMHDController(deterministic_fuel=True)` vs fair `PIDController` in closed loop against **live 2D `FreeGSNKE 4.0`** (`MAST-U`, 65×129 2D Grad–Shafranov equilibrium, 12 active coils + 24 coupled passive modes from 138 vessel structures, linearized unstable VDE growth rate `109.2 s^-1`, **zero leakage** of `L`, `R`, `gamma_vde`, or passive currents):

```bash
uv venv --python 3.12 .venv-freegsnke
uv pip install --python .venv-freegsnke/bin/python freegsnke -e "."
FREEGSNKE_DIR=/path/to/freegsnke .venv-freegsnke/bin/python scripts/run_freegsnke_live.py
```

Raw output is saved verbatim to [docs/external_results/freegsnke_live_cpu.json](external_results/freegsnke_live_cpu.json).

---

## 4. Live 1D JAX `TORAX 2.0` Radiation-Collapse Probe (CPU)

Runs Google DeepMind **`TORAX 2.0`** (`iterhybrid_radiation_collapse`, `mavrin_fit` W-collapse) on CPU and feeds live core `T_e(t), T_i(t), n_e(t), q(t), I_p(t), P_impurity_radiation_e(t)` into `HelixMHDController(deterministic_fuel=True)`:

```bash
uv venv --python 3.12 .venv-torax
uv pip install --python .venv-torax/bin/python torax -e "."
.venv-torax/bin/python scripts/run_torax_live.py
```

Raw output is saved verbatim to [docs/external_results/torax_live_cpu.json](external_results/torax_live_cpu.json).

---

## 5. Multi-Tokamak Open LOMO (`HBT-EP`, Columbia Univ., Figshare NetCDF4)

Streams `12` real `HBT-EP` experimental NetCDF4/HDF5 shots directly from Figshare (`10.6084/m9.figshare.30020116`, `< 10 s` CPU, `zero_posthoc_offset: true`, `zero_hbtep_training: true`) through `PrecursorManifold`:

```bash
.venv-ext/bin/python scripts/run_hbtep_lomo.py
```

Raw output is saved verbatim to [docs/external_results/hbtep_lomo_cpu.json](external_results/hbtep_lomo_cpu.json) (honest scope note: short `~10 ms` tearing-mode/sawtooth research discharges, evaluating cross-tokamak numerical stability, latency `~20 us`, and Mirnov/pEUV sensitivity).

---

## 6. `UDP HMH2` Shadow-Mode PCS Replay & Fault Injection (Loopback)

Runs a real loopback `serve_udp_marte2(..., shadow_mode=True)` server (`echo_ptp=True`, 20-step warmup, `gc.disable()`) with `240` `HMH2` binary packets plus 3 live fault injections (corrupted CRC32, `NaN` with valid CRC32, backward PTP jump):

```bash
.venv/bin/python scripts/run_shadow_pcs_replay.py
```

Raw output is saved verbatim to [docs/external_results/shadow_pcs_replay.json](external_results/shadow_pcs_replay.json).

> **Honest Disclosure:** Without optional external physics engines installed, the built-in `torax_adapter` and `freegsnke_adapter` explicitly report `"backend_mode": "proxy"` and run reduced 0D / SPARC 18-passive circuit models. Physical RT-MARTe2 / FPGA hardware-stand deployment remains an external hardware milestone.
