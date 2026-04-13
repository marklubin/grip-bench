"""
Signal chapter loader for GRIP benchmark.

Loads hand-crafted signal chapters from YAML files and validates
their ground truth against the DSL engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from grip.engine import compute_ground_truth


DATA_DIR = Path(__file__).parent.parent / "data"
SIGNALS_DIR = DATA_DIR / "signals"


@dataclass
class SignalStep:
    """A single DSL statement in a signal chapter."""
    dsl: str
    note: str = ""


@dataclass
class SignalChapter:
    """A loaded and validated signal chapter."""
    id: str
    family: str
    title: str
    prose: str
    steps: list[SignalStep]
    ask: str
    ground_truth: bool
    variables_used: set[str]

    def all_dsl_lines(self) -> list[str]:
        """All DSL statements including the ASK."""
        return [s.dsl for s in self.steps] + [self.ask]


def load_signal(signal_id: str) -> SignalChapter:
    """Load a signal chapter by ID, validate ground truth."""
    path = SIGNALS_DIR / f"{signal_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Signal chapter not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    steps = [
        SignalStep(dsl=s["dsl"], note=s.get("note", ""))
        for s in data["steps"]
    ]
    ask_dsl = data["ask"]["dsl"] if isinstance(data["ask"], dict) else data["ask"]

    chapter = SignalChapter(
        id=data["id"],
        family=data["family"],
        title=data["title"],
        prose=data.get("prose", ""),
        steps=steps,
        ask=ask_dsl,
        ground_truth=data["ground_truth"],
        variables_used=set(data["variables_used"]),
    )

    # Validate ground truth against engine
    all_lines = chapter.all_dsl_lines()
    engine_result = compute_ground_truth(all_lines)
    if engine_result != chapter.ground_truth:
        raise ValueError(
            f"Ground truth mismatch for {chapter.id}: "
            f"YAML says {chapter.ground_truth}, engine says {engine_result}"
        )

    return chapter


def list_signals() -> list[str]:
    """List all available signal chapter IDs."""
    return sorted(
        p.stem for p in SIGNALS_DIR.glob("*.yaml")
    )


def load_all_signals() -> list[SignalChapter]:
    """Load and validate all signal chapters."""
    return [load_signal(sid) for sid in list_signals()]
