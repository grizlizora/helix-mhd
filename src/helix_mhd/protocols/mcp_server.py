"""Stdio JSON-RPC 2.0 MCP server (`uvx helix-mhd mcp`) with IMAS & sensor frame support."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from helix_mhd.benchmarks.disruptionbench_adapter import run_disruptionbench
from helix_mhd.benchmarks.external_replay import run_external_validation
from helix_mhd.benchmarks.freegsnke_adapter import run_freegsnke_benchmark
from helix_mhd.benchmarks.stress_5loops import run_stress_5loops
from helix_mhd.benchmarks.torax_adapter import run_torax_benchmark
from helix_mhd.control.helix_controller import HelixMHDController
from helix_mhd.core.device import get_compute_profile
from helix_mhd.layer34.rt_envelope import rust_kernel_loaded
from helix_mhd.protocols.rpc_parse import parse_diagnostic_frame
from helix_mhd.sim.coupled_5loop import CoupledFiveLoopPlant
from helix_mhd.sim.scenarios import get_scenario_suite

MCP_TOOLS: list[dict[str, Any]] = [
    {"name": "mhd_step", "description": "Execute one sub-ms HELIX-MHD control step (flat or IMAS state + optional frame).", "inputSchema": {"type": "object", "properties": {"state": {"type": "object"}, "frame": {"type": "object"}, "dt_s": {"type": "number"}}}},
    {"name": "mhd_simulate", "description": "Run a deterministic 5-loop scenario rollout.", "inputSchema": {"type": "object", "properties": {"scenario": {"type": "string"}, "seed": {"type": "integer"}}}},
    {"name": "mhd_bench", "description": "Run benchmark suite (stress|disruption|torax|freegsnke|external|all).", "inputSchema": {"type": "object", "properties": {"suite": {"type": "string", "enum": ["stress", "disruption", "torax", "freegsnke", "external", "all"]}, "seed": {"type": "integer"}, "data_path": {"type": "string"}, "cmod_dir": {"type": "string"}}}},
    {"name": "mhd_diagnose", "description": "Statelessly inspect EP2, local helicity, Chirikov, and HJ viability.", "inputSchema": {"type": "object", "properties": {"state": {"type": "object"}, "frame": {"type": "object"}}}},
    {"name": "mhd_doctor", "description": "Check CPU/CUDA/MPS backend, Rust kernel, latency, and GS-5 health.", "inputSchema": {"type": "object", "properties": {}}},
]


def _run_tool(name: str, args: dict[str, Any], ctrl: HelixMHDController) -> dict[str, Any]:
    if name == "mhd_step":
        frame = parse_diagnostic_frame(args.get("state"), args.get("frame"))
        dt_s = float(args.get("dt_s", 0.002))
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and strictly positive")
        cmd, tel = ctrl.step(frame, dt_s=dt_s)
        return {"command": asdict(cmd), "telemetry": asdict(tel)}
    if name == "mhd_diagnose":
        frame = parse_diagnostic_frame(args.get("state"), args.get("frame"))
        _, tel = HelixMHDController().step(frame, dt_s=0.002)
        return {"telemetry": asdict(tel)}
    if name == "mhd_simulate":
        sc_name, seed = str(args.get("scenario", "high_beta_rwtm")), int(args.get("seed", 42))
        sc = get_scenario_suite()[sc_name]
        plant, sim_ctrl = CoupledFiveLoopPlant(sc, seed=seed), HelixMHDController()
        frame, steps_ok = plant.make_diagnostic_frame(), 0
        for _ in range(sc.steps):
            cmd, _ = sim_ctrl.step(frame, dt_s=sc.dt_s)
            out = plant.step(cmd)
            frame, steps_ok = out.frame, steps_ok + 1
            if out.disrupted or out.spi_triggered:
                break
        return {"scenario": sc_name, "seed": seed, "steps_run": steps_ok, "disrupted": plant.disrupted, "cause": plant.disruption_cause, "final_state": plant.state.to_dict()}
    if name == "mhd_bench":
        suite, seed = str(args.get("suite", "stress")), int(args.get("seed", 42))
        dp = Path(str(args["data_path"])) if args.get("data_path") else None
        cmod_d = Path(str(args["cmod_dir"])) if args.get("cmod_dir") else None
        dispatch: dict[str, Callable[[], dict[str, Any]]] = {
            "stress": lambda: run_stress_5loops(seed=seed),
            "disruption": lambda: run_disruptionbench(seed=seed, data_path=dp),
            "torax": lambda: run_torax_benchmark(seed=seed),
            "freegsnke": lambda: run_freegsnke_benchmark(seed=seed),
            "external": lambda: run_external_validation(seed=seed, data_path=dp, cmod_dir=cmod_d),
            "all": lambda: {"stress": run_stress_5loops(seed=seed), "disruption": run_disruptionbench(seed=seed, data_path=dp), "torax": run_torax_benchmark(seed=seed), "freegsnke": run_freegsnke_benchmark(seed=seed)},
        }
        if suite in dispatch:
            return dispatch[suite]()
        raise ValueError(f"Unknown benchmark suite: {suite!r}")
    if name == "mhd_doctor":
        prof = get_compute_profile(rust_available=rust_kernel_loaded())
        smoke = run_stress_5loops(seed=42, include_ablation=False)
        return {"compute_profile": asdict(prof), "gs5_smoke": smoke["comparisons"][0], "wall_time_s": smoke["wall_time_s"]}
    raise KeyError(f"Unknown MCP tool: {name!r}")


def handle_mcp_request(req: dict[str, Any], ctrl: HelixMHDController) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP message with standard error codes."""
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method = str(req.get("method", ""))
    req_id = req.get("id")
    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "helix-mhd", "version": "0.1.0"}}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        try:
            params = req.get("params")
            if not isinstance(params, dict):
                raise ValueError("params must be a JSON object")
            tool_args = {} if params.get("arguments") is None else params.get("arguments")
            if not isinstance(tool_args, dict):
                raise ValueError("arguments must be a JSON object")
            payload = _run_tool(str(params["name"]), tool_args, ctrl)
        except (ValueError, KeyError, TypeError) as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_mcp_stdio(inp: TextIO | None = None, out: TextIO | None = None) -> int:
    """Run stdio JSON-RPC 2.0 MCP server loop preserving req_id on all error paths."""
    reader = sys.stdin if inp is None else inp
    writer = sys.stdout if out is None else out
    ctrl = HelixMHDController()
    handled = 0
    for line in reader:
        text = line.strip()
        if not text:
            continue
        req_id: Any = None
        try:
            parsed = json.loads(text)
            req_id = parsed.get("id") if isinstance(parsed, dict) else None
            resp = handle_mcp_request(parsed, ctrl)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}}
        if resp is not None:
            writer.write(json.dumps(resp) + "\n")
            writer.flush()
            handled += 1
    return handled
