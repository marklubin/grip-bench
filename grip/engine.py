"""
DSL execution engine for GRIP benchmark.

Parses and executes the state-tracking DSL:
  SET X = value
  UNSET X
  RULE IF condition THEN X = value
  ASK condition

Conditions are equality checks joined by AND:
  X = value
  X = value AND Y = value2
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Rule:
    """A persistent RULE IF ... THEN ... statement."""
    conditions: list[tuple[str, str]]  # [(var_name, expected_value), ...]
    target_var: str
    target_value: str


@dataclass
class EngineSnapshot:
    """Frozen state after processing a statement."""
    step: int
    statement: str
    explicit_state: dict[str, str]
    rules: list[Rule]


# ── Parser ──────────────────────────────────────────────────────────

def parse_condition(text: str) -> list[tuple[str, str]]:
    """Parse 'X = val AND Y = val2' into [('X', 'val'), ('Y', 'val2')]."""
    parts = re.split(r'\s+AND\s+', text)
    checks = []
    for part in parts:
        m = re.match(r'(\w+)\s*=\s*(\w+)', part.strip())
        if not m:
            raise ValueError(f"Invalid check: {part!r}")
        checks.append((m.group(1), m.group(2)))
    return checks


def parse_statement(line: str) -> tuple:
    """
    Parse a single DSL line.

    Returns:
        ("SET", var, value)
        ("UNSET", var)
        ("RULE", conditions, target_var, target_value)
        ("ASK", conditions)
    """
    line = line.strip()

    # SET X = value
    m = re.match(r'SET\s+(\w+)\s*=\s*(\w+)$', line)
    if m:
        return ("SET", m.group(1), m.group(2))

    # UNSET X
    m = re.match(r'UNSET\s+(\w+)$', line)
    if m:
        return ("UNSET", m.group(1))

    # RULE IF condition THEN X = value
    m = re.match(r'RULE\s+IF\s+(.+?)\s+THEN\s+(\w+)\s*=\s*(\w+)$', line)
    if m:
        conditions = parse_condition(m.group(1))
        return ("RULE", conditions, m.group(2), m.group(3))

    # ASK condition
    m = re.match(r'ASK\s+(.+)$', line)
    if m:
        conditions = parse_condition(m.group(1))
        return ("ASK", conditions)

    raise ValueError(f"Unparseable statement: {line!r}")


# ── Engine ──────────────────────────────────────────────────────────

class Engine:
    """Executes a DSL program and computes ground truth."""

    def __init__(self):
        self._explicit: dict[str, str] = {}
        self._rules: list[Rule] = []
        self._history: list[EngineSnapshot] = []
        self._step: int = 0

    def execute_set(self, var: str, value: str) -> None:
        self._explicit[var] = value

    def execute_unset(self, var: str) -> None:
        self._explicit.pop(var, None)

    def execute_rule(
        self,
        conditions: list[tuple[str, str]],
        target_var: str,
        target_value: str,
    ) -> None:
        self._rules.append(Rule(conditions, target_var, target_value))

    def _fixed_point(self) -> dict[str, str]:
        """
        Compute derived state by repeatedly firing all rules until stable.

        Starts from explicit state, applies rules, repeats until no changes.
        The spec guarantees no cycles or contradictions in v1.
        """
        derived = dict(self._explicit)
        max_iterations = 100  # safety valve

        for _ in range(max_iterations):
            changed = False
            for rule in self._rules:
                # Check if all conditions are satisfied
                all_met = all(
                    derived.get(var) == val
                    for var, val in rule.conditions
                )
                if all_met:
                    current = derived.get(rule.target_var)
                    if current != rule.target_value:
                        derived[rule.target_var] = rule.target_value
                        changed = True
            if not changed:
                break

        return derived

    def evaluate_ask(self, conditions: list[tuple[str, str]]) -> bool:
        """Evaluate an ASK condition after fixed-point rule application."""
        derived = self._fixed_point()
        return all(
            derived.get(var) == val
            for var, val in conditions
        )

    def execute(self, statement: str) -> bool | None:
        """
        Parse and execute a single statement.

        Returns:
            bool for ASK statements, None for others.
        """
        parsed = parse_statement(statement)
        kind = parsed[0]

        if kind == "SET":
            self.execute_set(parsed[1], parsed[2])
        elif kind == "UNSET":
            self.execute_unset(parsed[1])
        elif kind == "RULE":
            self.execute_rule(parsed[1], parsed[2], parsed[3])
        elif kind == "ASK":
            result = self.evaluate_ask(parsed[1])
            self._snapshot(statement)
            return result

        self._snapshot(statement)
        return None

    def _snapshot(self, statement: str) -> None:
        """Record current state for history."""
        self._history.append(EngineSnapshot(
            step=self._step,
            statement=statement,
            explicit_state=dict(self._explicit),
            rules=list(self._rules),
        ))
        self._step += 1

    def history(self) -> list[EngineSnapshot]:
        return list(self._history)

    def explicit_state(self) -> dict[str, str]:
        return dict(self._explicit)

    def derived_state(self) -> dict[str, str]:
        return self._fixed_point()


def compute_ground_truth(statements: list[str]) -> bool:
    """
    Execute all statements and return the ASK result.

    The last statement must be an ASK.
    """
    engine = Engine()
    result = None
    for stmt in statements:
        r = engine.execute(stmt)
        if r is not None:
            result = r
    if result is None:
        raise ValueError("No ASK statement found in program")
    return result
