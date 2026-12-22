"""Top-level benchmark runner entrypoint (`benchmarks/run_all.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from helix_mhd.cli.main import run_bench_suite


def main() -> int:
    suite = sys.argv[1] if len(sys.argv) > 1 else "all"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    data_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    print(json.dumps(run_bench_suite(suite, seed, data_path=data_path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
