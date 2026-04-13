"""
Noise template loader and instantiator for GRIP benchmark.

Loads YAML templates with placeholder pools, instantiates them
with concrete variable names via random draws.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from grip.engine import Engine
from grip.token_utils import count_tokens


DATA_DIR = Path(__file__).parent.parent / "data"
TEMPLATES_DIR = DATA_DIR / "noise_templates"


@dataclass
class NoiseChapter:
    """A concrete instantiation of a noise template."""
    template_id: str
    instance_num: int
    statements: list[str]       # resolved DSL lines
    resolved_ask: str | None    # resolved ASK line, if template has one
    resolved_answer: str | None # "true" or "false", computed by engine
    variables_used: set[str]
    token_count: int


@dataclass
class NoiseTemplate:
    """A loaded noise template with placeholder pools."""
    id: str
    structural_shape: str
    tokens_estimate: int
    placeholders: dict[str, list[str]]  # placeholder_name -> pool of values
    steps: list[str]                     # DSL lines with {PLACEHOLDER} markers
    optional_mutation: dict | None       # {probability, steps}
    resolved_ask: str | None             # ASK line with placeholders

    def instantiate(
        self,
        rng: random.Random,
        instance_num: int,
        forbidden_vars: set[str],
        namespace_prefix: str = "",
    ) -> NoiseChapter | None:
        """
        Create a concrete noise chapter by drawing from placeholder pools.

        Returns None if unable to find non-colliding variable names.
        """
        # Draw one value per placeholder
        bindings: dict[str, str] = {}
        for name, pool in self.placeholders.items():
            # Filter out forbidden names
            available = [v for v in pool if _prefixed(v, namespace_prefix) not in forbidden_vars]
            if not available:
                return None
            val = rng.choice(available)
            bindings[name] = _prefixed(val, namespace_prefix)

        # Resolve step templates
        statements = []
        for step_template in self.steps:
            statements.append(_resolve(step_template, bindings))

        # Optional mutation
        if self.optional_mutation:
            if rng.random() < self.optional_mutation["probability"]:
                for mut_template in self.optional_mutation["steps"]:
                    statements.append(_resolve(mut_template, bindings))

        # Resolved ASK (compute answer via engine)
        resolved_ask_line = None
        resolved_answer = None
        if self.resolved_ask:
            resolved_ask_line = _resolve(self.resolved_ask, bindings)
            # Run this chapter's statements through engine to get the answer
            engine = Engine()
            for stmt in statements:
                engine.execute(stmt)
            ask_result = engine.execute(resolved_ask_line)
            resolved_answer = "true" if ask_result else "false"

        # Collect variable names used (the resolved placeholder values)
        variables_used = set(bindings.values())

        # Token count
        all_lines = statements[:]
        if resolved_ask_line:
            all_lines.append(resolved_ask_line)
        token_count = count_tokens("\n".join(all_lines))

        return NoiseChapter(
            template_id=self.id,
            instance_num=instance_num,
            statements=statements,
            resolved_ask=resolved_ask_line,
            resolved_answer=resolved_answer,
            variables_used=variables_used,
            token_count=token_count,
        )


def _prefixed(name: str, prefix: str) -> str:
    """Apply namespace prefix to a variable name."""
    return f"{name}_{prefix}" if prefix else name


def _resolve(template: str, bindings: dict[str, str]) -> str:
    """Replace {PLACEHOLDER} markers with bound values."""
    result = template
    for name, value in bindings.items():
        result = result.replace(f"{{{name}}}", value)
    return result


def load_template(template_id: str) -> NoiseTemplate:
    """Load a noise template by ID."""
    path = TEMPLATES_DIR / f"{template_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Noise template not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    # Parse placeholders
    placeholders = {}
    for name, info in data["placeholders"].items():
        placeholders[name] = info["pool"]

    # Parse steps (extract dsl field if it's a dict)
    steps = []
    for s in data["steps"]:
        if isinstance(s, dict):
            steps.append(s["dsl"])
        else:
            steps.append(s)

    # Optional mutation
    opt_mut = None
    if "optional_mutation" in data and data["optional_mutation"]:
        om = data["optional_mutation"]
        mut_steps = []
        for s in om.get("steps", []):
            if isinstance(s, dict):
                mut_steps.append(s["dsl"])
            else:
                mut_steps.append(s)
        opt_mut = {"probability": om.get("probability", 0.0), "steps": mut_steps}

    # Resolved ASK
    resolved_ask = None
    if "resolved_ask" in data and data["resolved_ask"]:
        ra = data["resolved_ask"]
        resolved_ask = ra["dsl"] if isinstance(ra, dict) else ra

    return NoiseTemplate(
        id=data["id"],
        structural_shape=data.get("structural_shape", "unknown"),
        tokens_estimate=data.get("tokens_estimate", 40),
        placeholders=placeholders,
        steps=steps,
        optional_mutation=opt_mut,
        resolved_ask=resolved_ask,
    )


def list_templates() -> list[str]:
    """List all available noise template IDs."""
    return sorted(
        p.stem for p in TEMPLATES_DIR.glob("*.yaml")
    )


def load_all_templates() -> list[NoiseTemplate]:
    """Load all noise templates."""
    return [load_template(tid) for tid in list_templates()]
