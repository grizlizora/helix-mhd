"""Cross-OS and cross-architecture compute dispatch without hardcoded CUDA."""

from __future__ import annotations

import importlib
import importlib.util
import platform
import sys
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ComputeProfile:
    """Detected hardware and precision profile (K12)."""

    backend: str
    os_name: str
    arch: str
    python_version: str
    fp_critical: str
    torch_available: bool
    jax_available: bool
    rust_kernel_available: bool


def detect_backend() -> tuple[str, bool, bool]:
    """Select best available backend cleanly across CPU / CUDA / MPS."""
    torch_available = importlib.util.find_spec("torch") is not None
    jax_available = importlib.util.find_spec("jax") is not None
    if torch_available:
        torch = importlib.import_module("torch")

        if bool(getattr(torch.cuda, "is_available", lambda: False)()):
            return "cuda", True, jax_available
        mps_mod = getattr(torch.backends, "mps", None)
        if mps_mod is not None and bool(mps_mod.is_available()):
            return "mps", True, jax_available
    if jax_available:
        import jax  # type: ignore[import-not-found]

        devices = jax.devices()
        if devices:
            kind = str(devices[0].platform).lower()
            if kind in ("gpu", "cuda"):
                return "cuda", torch_available, True
            if kind == "metal":
                return "mps", torch_available, True
    return "cpu", torch_available, jax_available


def get_compute_profile(rust_available: bool = False) -> ComputeProfile:
    """Return full OS/arch/accelerator profile with FP64 critical math lock."""
    backend, torch_ok, jax_ok = detect_backend()
    return ComputeProfile(
        backend=backend,
        os_name=platform.system().lower(),
        arch=platform.machine().lower(),
        python_version=sys.version.split()[0],
        fp_critical="float64",
        torch_available=torch_ok,
        jax_available=jax_ok,
        rust_kernel_available=rust_available,
    )


def make_rng(seed: int) -> np.random.Generator:
    """Create deterministic PCG64 RNG from explicit seed (U7)."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")
    return np.random.default_rng(np.random.SeedSequence(seed))


def as_critical_f64(values: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Cast sensitive math (equilibrium, covariances, Jacobians) strictly to FP64."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite value encountered in FP64 critical array")
    return arr
