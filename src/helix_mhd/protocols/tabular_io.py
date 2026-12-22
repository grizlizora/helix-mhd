"""CSV, JSON, Parquet (optional pyarrow), and HDF5 (optional h5py) shot/telemetry I/O."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from helix_mhd.core.contracts import PlasmaState, StepTelemetry

_STATE_FIELDS = tuple(PlasmaState.__dataclass_fields__.keys())
_TEL_FIELDS = tuple(StepTelemetry.__dataclass_fields__.keys())


def write_states_csv(path: Path, states: list[PlasmaState]) -> None:
    """Export PlasmaState sequence to a UTF-8 CSV table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_STATE_FIELDS))
        writer.writeheader()
        for st in states:
            writer.writerow(st.to_dict())


def read_states_csv(path: Path) -> list[PlasmaState]:
    """Read PlasmaState sequence from a CSV file, filling missing fields with defaults."""
    defaults = PlasmaState().to_dict()
    out: list[PlasmaState] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            parsed: dict[str, float] = {}
            for key, default in defaults.items():
                raw = row.get(key)
                s = "" if raw is None else str(raw).strip().lower()
                if s in ("", "null", "none"):
                    parsed[key] = default
                else:
                    val = float(s)
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite CSV value for {key}: {raw!r}")
                    parsed[key] = val
            st = PlasmaState(**parsed)
            st.validate()
            out.append(st)
    return out


def write_telemetry_csv(path: Path, telemetry: list[StepTelemetry]) -> None:
    """Export StepTelemetry trajectory to CSV for post-shot analysis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_TEL_FIELDS))
        writer.writeheader()
        for tel in telemetry:
            writer.writerow(asdict(tel))


def read_tabular_records(path: Path) -> list[dict[str, Any]]:
    """Read generic shot records from CSV, JSON, Parquet (`pyarrow`), or HDF5 (`h5py`)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            return list(parsed)
        if isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
            return list(parsed["records"])
        raise ValueError("JSON tabular file must be a list or {'records': [...]}")
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Parquet input requires optional dependency: `pip install 'helix-mhd[io]'`") from exc
        table = pq.read_table(path)
        return list(table.to_pylist())
    if suffix in (".h5", ".hdf5"):
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("HDF5 input requires optional dependency: `pip install 'helix-mhd[io]'`") from exc
        with h5py.File(path, "r") as hf:
            keys = [k for k in hf if hasattr(hf[k], "shape")]
            if not keys:
                return []
            n_rows = int(hf[keys[0]].shape[0])
            cols = {k: hf[k][:] for k in keys}
            return [{k: cols[k][i].item() for k in keys} for i in range(n_rows)]
    raise ValueError(f"Unsupported tabular format: {path.suffix!r}")
