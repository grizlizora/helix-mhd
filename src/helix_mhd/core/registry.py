"""Orthogonal puzzle registry and toggle configuration (K6, GS-4)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

PUZZLE_CATEGORIES: tuple[str, ...] = (
    "state_representations",
    "diagnostics",
    "dynamics_models",
    "causal_adapters",
    "locators",
    "safety_shields",
    "control_policies",
)


@dataclass(frozen=True, slots=True)
class PuzzleConfig:
    """Independent toggles for every major hybrid puzzle to enable GS-4 ablation."""

    ep_invariants: bool = True
    local_helicity: bool = True
    sensor_fusion: bool = True
    fractional_wall: bool = True
    hj_cbvf_aci: bool = True
    nullspace_merge: bool = True
    inline_ece_fadis: bool = True
    burning_tae: bool = True
    ufo_shield: bool = True
    causal_adapter: bool = True

    def without(self, puzzle_name: str) -> PuzzleConfig:
        if not hasattr(self, puzzle_name):
            raise KeyError(f"Unknown puzzle toggle: {puzzle_name}")
        return replace(self, **{puzzle_name: False})

    def to_dict(self) -> dict[str, bool]:
        return {k: bool(v) for k, v in asdict(self).items()}


class PuzzleRegistry:
    """Typed orthogonal registry mapping puzzle categories to swappable callables."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Callable[..., Any]]] = {
            cat: {} for cat in PUZZLE_CATEGORIES
        }

    def register(self, category: str, name: str, fn: Callable[..., Any]) -> None:
        if category not in self._store:
            raise KeyError(f"Unknown puzzle category: {category!r}")
        if not name or not callable(fn):
            raise ValueError("Puzzle name must be non-empty and implementation callable")
        self._store[category][name] = fn

    def get(self, category: str, name: str) -> Callable[..., Any]:
        if category not in self._store or name not in self._store[category]:
            raise KeyError(f"Puzzle '{category}/{name}' is not registered")
        return self._store[category][name]

    def list_puzzles(self) -> dict[str, list[str]]:
        return {cat: sorted(items.keys()) for cat, items in self._store.items()}
