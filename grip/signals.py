"""
Signal generators for GRIP benchmark.

Each signal family (S1, S3, S4, S6) has a generator that produces
a list of DSL statements and a ground truth answer.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from grip.domains import Domain, SIGNAL_DOMAINS, get_signal_domain, signal_domain_names
from grip.engine import compute_ground_truth


@dataclass
class SignalStatement:
    """A single DSL statement in the signal program."""
    text: str
    position_hint: float | None = None  # for S6: target position [0, 1)


@dataclass
class Signal:
    """A complete signal program."""
    family: str
    domain: str
    statements: list[SignalStatement]
    ask: str
    ground_truth: bool
    params: dict
    used_variables: set[str]


def _pick_domain(rng: random.Random) -> Domain:
    """Pick a random signal domain."""
    name = rng.choice(signal_domain_names())
    return get_signal_domain(name)


def _pick_var_value(domain: Domain, var: str, rng: random.Random) -> str:
    """Pick a random value for a variable from a domain."""
    return rng.choice(domain.variables[var])


def _pick_n_vars(domain: Domain, n: int, rng: random.Random) -> list[str]:
    """Pick n distinct variables from a domain."""
    all_vars = list(domain.variables.keys())
    return rng.sample(all_vars, min(n, len(all_vars)))


def _verify_ground_truth(statements: list[str], expected: bool) -> None:
    """Assert the engine agrees with our expected answer."""
    actual = compute_ground_truth(statements)
    if actual != expected:
        raise AssertionError(
            f"Ground truth mismatch: expected {expected}, got {actual}\n"
            f"Statements: {statements}"
        )


# ── S1: Direct Lookup ──────────────────────────────────────────────

def generate_s1(
    rng: random.Random,
    domain: Domain | None = None,
) -> Signal:
    """
    S1: Direct lookup — test pure retrieval of current state.

    Generates SET statements and asks about one of them.
    ~50/50 true/false split.
    """
    if domain is None:
        domain = _pick_domain(rng)

    polarity = rng.choice([True, False])
    n_sets = rng.randint(1, 3)
    vars_picked = _pick_n_vars(domain, n_sets + 1, rng)  # +1 for potential false query

    stmts: list[str] = []
    used_vars: set[str] = set()

    # Generate SET statements
    set_vars = vars_picked[:n_sets]
    values: dict[str, str] = {}
    for var in set_vars:
        val = _pick_var_value(domain, var, rng)
        stmts.append(f"SET {var} = {val}")
        values[var] = val
        used_vars.add(var)

    # Generate ASK
    query_var = rng.choice(set_vars)
    if polarity:
        # True: ask for the value we set
        ask = f"ASK {query_var} = {values[query_var]}"
    else:
        # False: ask for a different value
        other_vals = [v for v in domain.variables[query_var] if v != values[query_var]]
        if other_vals:
            ask = f"ASK {query_var} = {rng.choice(other_vals)}"
        else:
            # Only one possible value — use UNSET to make it false
            stmts.append(f"UNSET {query_var}")
            ask = f"ASK {query_var} = {values[query_var]}"

    all_stmts = stmts + [ask]
    _verify_ground_truth(all_stmts, polarity)

    return Signal(
        family="S1",
        domain=domain.name,
        statements=[SignalStatement(s) for s in stmts],
        ask=ask,
        ground_truth=polarity,
        params={"n_sets": n_sets, "polarity": polarity},
        used_variables=used_vars,
    )


# ── S3: Multi-hop Chain ────────────────────────────────────────────

def generate_s3(
    rng: random.Random,
    domain: Domain | None = None,
    chain_length: int | None = None,
) -> Signal:
    """
    S3: Multi-hop chain — test long dependency tracing.

    Generates A → B → C → ... chain and asks about the final state.
    ~50/50 true/false split.
    """
    if domain is None:
        domain = _pick_domain(rng)
    if chain_length is None:
        chain_length = rng.randint(2, 4)

    polarity = rng.choice([True, False])
    # Need chain_length + 1 variables: root + chain_length derived
    n_vars_needed = chain_length + 1
    vars_picked = _pick_n_vars(domain, n_vars_needed, rng)

    stmts: list[str] = []
    used_vars: set[str] = set(vars_picked)

    # Pick values for each variable in the chain
    chain_values: list[str] = []
    for var in vars_picked:
        val = _pick_var_value(domain, var, rng)
        chain_values.append(val)

    if polarity:
        # True: complete chain fires
        # SET root = val0
        stmts.append(f"SET {vars_picked[0]} = {chain_values[0]}")
        # RULE IF var[i] = val[i] THEN var[i+1] = val[i+1]
        for i in range(chain_length):
            stmts.append(
                f"RULE IF {vars_picked[i]} = {chain_values[i]} "
                f"THEN {vars_picked[i+1]} = {chain_values[i+1]}"
            )
        ask = f"ASK {vars_picked[-1]} = {chain_values[-1]}"
    else:
        # False: don't set the root (so chain never fires)
        # Still define the rules so the structure exists
        for i in range(chain_length):
            stmts.append(
                f"RULE IF {vars_picked[i]} = {chain_values[i]} "
                f"THEN {vars_picked[i+1]} = {chain_values[i+1]}"
            )
        ask = f"ASK {vars_picked[-1]} = {chain_values[-1]}"

    all_stmts = stmts + [ask]
    _verify_ground_truth(all_stmts, polarity)

    return Signal(
        family="S3",
        domain=domain.name,
        statements=[SignalStatement(s) for s in stmts],
        ask=ask,
        ground_truth=polarity,
        params={"chain_length": chain_length, "polarity": polarity},
        used_variables=used_vars,
    )


# ── S4: Mutation Chain ─────────────────────────────────────────────

def generate_s4(
    rng: random.Random,
    domain: Domain | None = None,
) -> Signal:
    """
    S4: Mutation chain — test tracking of latest explicit state.

    Sets up a rule dependency, then mutates the supporting state.
    ~50/50 true/false split.
    """
    if domain is None:
        domain = _pick_domain(rng)

    polarity = rng.choice([True, False])
    vars_picked = _pick_n_vars(domain, 3, rng)
    root_var, derived_var, extra_var = vars_picked[0], vars_picked[1], vars_picked[2]

    root_val = _pick_var_value(domain, root_var, rng)
    derived_val = _pick_var_value(domain, derived_var, rng)
    extra_val = _pick_var_value(domain, extra_var, rng)

    used_vars: set[str] = set(vars_picked)
    mutation_type = rng.choice(["unset", "overwrite"])

    if polarity:
        # True: mutation happens but the queried conclusion still holds
        # because there's a second support path
        stmts = [
            f"SET {root_var} = {root_val}",
            f"SET {extra_var} = {extra_val}",
            f"RULE IF {root_var} = {root_val} THEN {derived_var} = {derived_val}",
            f"RULE IF {extra_var} = {extra_val} THEN {derived_var} = {derived_val}",
        ]
        if mutation_type == "unset":
            stmts.append(f"UNSET {root_var}")
        else:
            other_vals = [v for v in domain.variables[root_var] if v != root_val]
            new_val = rng.choice(other_vals) if other_vals else root_val
            if new_val == root_val:
                # Can't overwrite to a different value, use UNSET instead
                stmts.append(f"UNSET {root_var}")
            else:
                stmts.append(f"SET {root_var} = {new_val}")
        ask = f"ASK {derived_var} = {derived_val}"
    else:
        # False: mutation breaks the only support path
        stmts = [
            f"SET {root_var} = {root_val}",
            f"RULE IF {root_var} = {root_val} THEN {derived_var} = {derived_val}",
        ]
        if mutation_type == "unset":
            stmts.append(f"UNSET {root_var}")
        else:
            other_vals = [v for v in domain.variables[root_var] if v != root_val]
            new_val = rng.choice(other_vals) if other_vals else root_val
            if new_val == root_val:
                stmts.append(f"UNSET {root_var}")
            else:
                stmts.append(f"SET {root_var} = {new_val}")
        ask = f"ASK {derived_var} = {derived_val}"

    all_stmts = stmts + [ask]
    _verify_ground_truth(all_stmts, polarity)

    return Signal(
        family="S4",
        domain=domain.name,
        statements=[SignalStatement(s) for s in stmts],
        ask=ask,
        ground_truth=polarity,
        params={"mutation_type": mutation_type, "polarity": polarity},
        used_variables=used_vars,
    )


# ── S6: Distributed Signal ─────────────────────────────────────────

def generate_s6(
    rng: random.Random,
    domain: Domain | None = None,
    chain_length: int | None = None,
) -> Signal:
    """
    S6: Distributed signal — test context-position sensitivity.

    Same structure as S3 but each statement gets a position_hint
    indicating where in the total context it should be placed.
    ~50/50 true/false split. False: omit the root SET.
    """
    if domain is None:
        domain = _pick_domain(rng)
    if chain_length is None:
        chain_length = rng.randint(3, 4)

    polarity = rng.choice([True, False])
    n_vars_needed = chain_length + 1
    vars_picked = _pick_n_vars(domain, n_vars_needed, rng)
    used_vars: set[str] = set(vars_picked)

    chain_values: list[str] = []
    for var in vars_picked:
        chain_values.append(_pick_var_value(domain, var, rng))

    # Build chain statements
    if polarity:
        stmts: list[str] = [f"SET {vars_picked[0]} = {chain_values[0]}"]
    else:
        # False: no root SET, chain never fires
        stmts: list[str] = []

    for i in range(chain_length):
        stmts.append(
            f"RULE IF {vars_picked[i]} = {chain_values[i]} "
            f"THEN {vars_picked[i+1]} = {chain_values[i+1]}"
        )

    ask = f"ASK {vars_picked[-1]} = {chain_values[-1]}"

    # Assign position hints: evenly spaced
    n_stmts = len(stmts)
    positions = [i / max(1, n_stmts) for i in range(n_stmts)]

    signal_stmts = [
        SignalStatement(text=s, position_hint=p)
        for s, p in zip(stmts, positions)
    ]

    all_stmts = stmts + [ask]
    _verify_ground_truth(all_stmts, polarity)

    return Signal(
        family="S6",
        domain=domain.name,
        statements=signal_stmts,
        ask=ask,
        ground_truth=polarity,
        params={"chain_length": chain_length, "positions": positions, "polarity": polarity},
        used_variables=used_vars,
    )


# ── Dispatcher ──────────────────────────────────────────────────────

GENERATORS = {
    "S1": generate_s1,
    "S3": generate_s3,
    "S4": generate_s4,
    "S6": generate_s6,
}


def generate_signal(
    family: str,
    seed: int,
    **kwargs,
) -> Signal:
    """Generate a signal for the given family and seed."""
    rng = random.Random(seed)
    gen = GENERATORS[family]
    return gen(rng, **kwargs)
