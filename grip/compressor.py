"""
Compressor families for GRIP benchmark.

Three compressors over the oracle (task-sufficient) state representation:
1. Oracle — perfect final state, upper bound
2. Drop — oracle with entries removed at rate p_d (models omission)
3. Substitute — oracle with values replaced at rate p_s (models distortion)
"""

from __future__ import annotations

import random


VARS = list('abcdefghijklmnopqrstuvwxyz')
VALUES = ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'white', 'black',
          'silver', 'gold', 'bronze', 'coral', 'teal', 'navy', 'ivory', 'crimson']


def compute_oracle_state(lines: list[str]) -> dict[str, str]:
    """Compute the final value of each variable from a list of SET statements."""
    state = {}
    for line in lines:
        if line.startswith('SET '):
            parts = line.split()
            # SET var = value
            var, val = parts[1], parts[3]
            state[var] = val
    return state


def oracle_prompt(state: dict[str, str], query_var: str) -> list[str]:
    """Oracle compressor: emit exact final state."""
    lines = [f"SET {var} = {val}" for var, val in sorted(state.items())]
    lines.append(f"QUERY {query_var}")
    return lines


def drop_prompt(state: dict[str, str], query_var: str, p_d: float, rng: random.Random) -> list[str]:
    """Drop compressor: remove entries with probability p_d."""
    lines = []
    for var, val in sorted(state.items()):
        if rng.random() >= p_d:  # keep with probability 1 - p_d
            lines.append(f"SET {var} = {val}")
    lines.append(f"QUERY {query_var}")
    return lines


def substitute_prompt(state: dict[str, str], query_var: str, p_s: float, rng: random.Random) -> list[str]:
    """Substitute compressor: replace values with probability p_s."""
    lines = []
    for var, val in sorted(state.items()):
        if rng.random() < p_s:
            # Pick a wrong value
            wrong = [v for v in VALUES if v != val]
            val = rng.choice(wrong)
        lines.append(f"SET {var} = {val}")
    lines.append(f"QUERY {query_var}")
    return lines
