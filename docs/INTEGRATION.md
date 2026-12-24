# HELIX-MHD Integration Guides

## 1. Python SDK

Use `deterministic_fuel=True` for deterministic simulation/replays (or warm up 1 step before timing in real-time loops so cold-start JIT/allocator latency never triggers the 1 ms wall-clock fuel guard):

```python
from helix_mhd import DiagnosticFrame, PlasmaState
from helix_mhd.control.helix_controller import HelixMHDController

ctrl = HelixMHDController(deterministic_fuel=True)
frame = DiagnosticFrame(state=PlasmaState(time_s=0.002, z_vde_m=0.015, w_21_m=0.025))
cmd, telemetry = ctrl.step(frame, dt_s=0.002)
print(cmd.v_vde_v, cmd.p_ecrh_mw, telemetry.verdict.viable, telemetry.latency_us)
```

## 2. MCP Server (`stdio` JSON-RPC 2.0)

Start directly:

```bash
uvx --from /path/to/helix-mhd helix-mhd mcp
```

MCP client configuration snippet (stdio JSON-RPC 2.0):

```json
{
  "mcpServers": {
    "helix-mhd": {
      "command": "uvx",
      "args": ["--from", "/path/to/helix-mhd", "helix-mhd", "mcp"]
    }
  }
}
```

Exposed tools:

- `mhd_step` — stateful sub-ms control step accepting flat `PlasmaState` OR nested `IMAS/IDS` JSON plus optional raw sensor `frame` (`obs_mask`, `obs_vec`, `mirnov_br_t`, `inline_ece_kev`, `obs_q95`, `obs_f_gw`, etc.).
- `mhd_diagnose` — strictly **stateless** EP2/helicity/Chirikov/HJ viability inspection (supports IMAS + `frame`).
- `mhd_simulate` — deterministic coupled 5-loop rollout (`scenario`, `seed`).
- `mhd_bench` — runs `stress|disruption|torax|freegsnke|external|all` benchmarks (supports optional `data_path` and `cmod_dir`).
- `mhd_doctor` — reports `CPU/CUDA/MPS`, `rust_kernel_available`, latency, and `GS-5` status.

## 3. MARTe2 / FPGA Real-Time Binary UDP (`< 1 ms` P99)

```bash
uv run helix-mhd serve --proto udp --host 127.0.0.1 --port 9000
```

Supports both legacy `HMHD` (`80 B` state / `65 B` command) and extended **`HMH2`** (`136 B` 15-float full state incl. `coil_i_ka`, `p_rad_mw`, `omega_rot_krad`, `ip_ma`, `bt_t`, `ne_1e20`, `f_gw` and `81 B` 8-float command incl. `nbi_torque_frac`, `pellet_rate`) with IEEE 1588 PTP `uint64` ns + CRC32 + NaN/Inf validation + backward-PTP clock protection:

```python
import socket, time
from helix_mhd.protocols.udp_marte2 import Marte2StatePacket, pack_state_packet_v2, unpack_command_packet

pkt = Marte2StatePacket(time.time_ns(), 0.02, 0.1, 0.025, 0.4, 2.3, 3.2, 11.5, 2e-5, -0.4, 14.0, 22.0, 11.5, 5.3, 0.85, 0.74, 2)
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    s.sendto(pack_state_packet_v2(pkt), ("127.0.0.1", 9000))
    ptp_ns, cmd = unpack_command_packet(s.recv(4096))
```

### Direct C99 / C++17 MARTe2 GAM Linking (`staticlib` + Header)

For bare-metal C/C++ MARTe2 GAMs without Python in the real-time thread, include [rust_kernel/include/helix_mhd_kernel.h](../rust_kernel/include/helix_mhd_kernel.h) (`#pragma pack(push, 1)` `HMHD`/`HMH2` structs + all 10 `extern "C"` kernel prototypes) and link against `rust_kernel/target/release/libhelix_mhd_kernel.a`:

```c
#include "helix_mhd_kernel.h"
/* Wire structs verified at compile time: 80 B / 65 B (HMHD), 136 B / 81 B (HMH2) */
double v_safe = helix_cbf_project_1d(u_nom, z_eff, vz_pred, req_acc, 1200.0);
```

## 4. WebSocket, Persistent Framed TCP & `stdio` JSONL

```bash
uv run helix-mhd serve --proto ws --port 9000          # RFC 6455 multi-frame WS (FIN/continuation, ping/pong, 400 validation)
uv run helix-mhd serve --proto tcp-framed --port 9001  # Persistent 4-byte !I length-prefixed JSON-RPC
uv run helix-mhd serve --proto stdio --max-requests 50 # Newline-delimited JSON-RPC
```

> `--proto grpc` and `--proto zmq` are not bundled in the zero-dependency core build and exit with code `2` + a clean message directing callers to `--proto tcp-framed` (never faking gRPC/ZeroMQ over raw TCP).

## 5. IMAS/IDS, MDSplus/Xarray, CSV/Parquet/HDF5 & Gymnasium

```python
from pathlib import Path
import numpy as np
from helix_mhd import PlasmaState
from helix_mhd.benchmarks.torax_adapter import ToraxGymAdapter
from helix_mhd.protocols.schemas import (
    HelixGymEnv,
    imas_ids_to_plasma_state,
    load_mdsplus_xarray_mapping,
    plasma_state_to_imas_ids,
)
from helix_mhd.protocols.tabular_io import read_states_csv, write_states_csv

ids = plasma_state_to_imas_ids(PlasmaState(vz_vde_ms=-0.2, coil_i_ka=3.5))
state = imas_ids_to_plasma_state(ids)
mds_state = load_mdsplus_xarray_mapping({"time": np.asarray(0.1), "beta_n": np.array([2.1, 2.4])}, index=1)

write_states_csv(Path("shot_states.csv"), [state, mds_state])
reloaded = read_states_csv(Path("shot_states.csv"))

env = HelixGymEnv(scenario_name="high_beta_rwtm", seed=42)
obs, info = env.reset(seed=42, options={"scenario": "ntm_mode_lock"})
obs, reward, terminated, truncated, info = env.step(np.array([-200.0, 50.0, 8.0, 12.0]))

torax_env = ToraxGymAdapter(scenario="iter_rampdown", seed=42)
t_obs, t_info = torax_env.reset()
```
