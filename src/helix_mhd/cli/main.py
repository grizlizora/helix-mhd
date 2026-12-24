"""CLI entrypoint for `uvx helix-mhd mcp | serve | bench | doctor`."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from helix_mhd.benchmarks.disruptionbench_adapter import run_disruptionbench
from helix_mhd.benchmarks.external_replay import run_external_validation
from helix_mhd.benchmarks.freegsnke_adapter import run_freegsnke_benchmark
from helix_mhd.benchmarks.stress_5loops import run_stress_5loops
from helix_mhd.benchmarks.torax_adapter import run_torax_benchmark
from helix_mhd.core.device import get_compute_profile
from helix_mhd.layer34.rt_envelope import rust_kernel_loaded
from helix_mhd.protocols.mcp_server import serve_mcp_stdio
from helix_mhd.protocols.servers import run_serve

VALID_SUITES = ("all", "stress", "disruption", "torax", "freegsnke", "external")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="helix-mhd", description="HELIX-MHD hybrid fusion plasma controller CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("mcp", help="Run stdio JSON-RPC 2.0 MCP server")
    p_srv = sub.add_parser("serve", help="Run headless PCS/digital-twin server")
    p_srv.add_argument("--proto", choices=["ws", "udp", "tcp-framed", "zmq", "grpc", "stdio"], default="stdio")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=9000)
    p_srv.add_argument("--max-requests", type=int, default=None)
    p_bench = sub.add_parser("bench", help="Run deterministic SOTA and ablation benchmarks")
    p_bench.add_argument("--suite", choices=list(VALID_SUITES), default="all")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--data-path", type=Path, default=None)
    p_bench.add_argument("--cmod-dir", type=Path, default=None)
    p_bench.add_argument("--out", type=Path, default=None)
    sub.add_parser("doctor", help="Inspect CPU/CUDA/MPS backend, latency, and GS-5 health")
    return parser


def run_bench_suite(
    suite: str, seed: int, data_path: Path | None = None, cmod_dir: Path | None = None
) -> dict[str, Any]:
    if suite not in VALID_SUITES:
        raise ValueError(f"Unsupported benchmark suite: {suite!r} (choose from {', '.join(VALID_SUITES)})")
    if suite == "stress":
        return run_stress_5loops(seed=seed, include_ablation=True)
    if suite == "disruption":
        return run_disruptionbench(seed=seed, data_path=data_path)
    if suite == "torax":
        return run_torax_benchmark(seed=seed)
    if suite == "freegsnke":
        return run_freegsnke_benchmark(seed=seed)
    if suite == "external":
        return run_external_validation(seed=seed, data_path=data_path, cmod_dir=cmod_dir)
    return {
        "stress": run_stress_5loops(seed=seed, include_ablation=True),
        "disruption": run_disruptionbench(seed=seed, data_path=data_path),
        "torax": run_torax_benchmark(seed=seed),
        "freegsnke": run_freegsnke_benchmark(seed=seed),
    }


def run_doctor() -> dict[str, Any]:
    from helix_mhd.control.helix_controller import HelixMHDController
    from helix_mhd.core.contracts import DiagnosticFrame, PlasmaState
    prof = get_compute_profile(rust_available=rust_kernel_loaded())
    # Pre-shot PCS readiness warmup (dyld symbol binding + PEP 659 bytecode specialization)
    w_ctrl = HelixMHDController(deterministic_fuel=True)
    w_fr = DiagnosticFrame(state=PlasmaState(), obs_mask=(True,) * 6, obs_vec=(0.0, 0.0, 0.015, 18.0, 12.0, 2.2), mirnov_br_t=(0.001,) * 8, inline_ece_kev=tuple(-1.0 + i * 0.065 for i in range(32)), sheaf_w21_channels=(0.015,) * 4, obs_p_rad_mw=12.0, obs_q95=3.4, obs_f_gw=0.72, obs_coil_i_ka=0.0)
    for k in range(80):
        w_ctrl.step(DiagnosticFrame(state=PlasmaState(time_s=k * 0.002), obs_mask=w_fr.obs_mask, obs_vec=w_fr.obs_vec, mirnov_br_t=w_fr.mirnov_br_t, inline_ece_kev=w_fr.inline_ece_kev, sheaf_w21_channels=w_fr.sheaf_w21_channels, obs_p_rad_mw=12.0, obs_q95=3.4, obs_f_gw=0.72, obs_coil_i_ka=0.0), dt_s=0.002)
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        smoke = run_stress_5loops(seed=42, include_ablation=False)
    finally:
        if gc_was_enabled:
            gc.enable()
    helix_row = smoke["comparisons"][0]
    gs5_ok = (
        (smoke["wall_time_s"] < 10.0)
        and (helix_row["mean_latency_us"] < 1000.0)
        and (helix_row["p99_latency_us"] < 1000.0)
    )
    return {
        "status": "HEALTHY" if gs5_ok else "DEGRADED",
        "compute_profile": asdict(prof),
        "gs5_wall_time_s": smoke["wall_time_s"],
        "helix_summary": helix_row,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "mcp":
            serve_mcp_stdio()
            return 0
        if args.command == "serve":
            run_serve(proto=args.proto, host=args.host, port=args.port, max_requests=args.max_requests)
            return 0
        if args.command == "bench":
            result = run_bench_suite(args.suite, args.seed, data_path=args.data_path, cmod_dir=args.cmod_dir)
            payload = json.dumps(result, indent=2)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(payload + "\n", encoding="utf-8")
            print(payload)
            return 0
        if args.command == "doctor":
            print(json.dumps(run_doctor(), indent=2))
            return 0
    except (RuntimeError, ValueError) as exc:
        print(f"helix-mhd error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
