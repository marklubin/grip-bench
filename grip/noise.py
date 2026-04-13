"""
Noise generators for GRIP benchmark.

Noise is pre-generated as reusable blocks, then composed to hit token targets.
No tokenization happens in hot loops.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from grip.domains import Domain, NOISE_DOMAINS, get_noise_domain, noise_domain_names
from grip.token_utils import count_tokens


# ── Data Types ──────────────────────────────────────────────────────

@dataclass
class NoiseChunk:
    """A small reusable block of noise statements with known token count."""
    statements: list[str]
    token_count: int
    used_variables: set[str]


@dataclass
class NoiseBlock:
    """Assembled noise for an instance."""
    family: str
    statements: list[str]
    used_variables: set[str]
    token_count: int


# ── Chunk Generators ────────────────────────────────────────────────

def _pick_noise_domain(rng: random.Random) -> Domain:
    return get_noise_domain(rng.choice(noise_domain_names()))


def _make_inert_chunk(domain: Domain, rng: random.Random, n_statements: int = 5) -> NoiseChunk:
    """N1-style: a handful of SET/UNSET statements."""
    stmts = []
    used = set()
    for _ in range(n_statements):
        var = rng.choice(list(domain.variables.keys()))
        val = rng.choice(domain.variables[var])
        stmts.append(f"SET {var} = {val}")
        used.add(var)
        if rng.random() < 0.15 and used:
            stmts.append(f"UNSET {rng.choice(list(used))}")
    text = "\n".join(stmts)
    return NoiseChunk(stmts, count_tokens(text), used)


def _make_chain_chunk(domain: Domain, rng: random.Random, chain_len: int = 3) -> NoiseChunk:
    """N2/N3-style: a narrative rule chain."""
    all_vars = list(domain.variables.keys())
    n_needed = min(chain_len + 1, len(all_vars))
    if n_needed < 2:
        return _make_inert_chunk(domain, rng, 3)

    vars_picked = rng.sample(all_vars, n_needed)
    stmts = []
    used = set(vars_picked)

    root = vars_picked[0]
    root_val = rng.choice(domain.variables[root])
    stmts.append(f"SET {root} = {root_val}")

    prev_var, prev_val = root, root_val
    for i in range(1, len(vars_picked)):
        var = vars_picked[i]
        val = rng.choice(domain.variables[var])
        stmts.append(f"RULE IF {prev_var} = {prev_val} THEN {var} = {val}")
        prev_var, prev_val = var, val

    # Occasionally mutate (~30%)
    if rng.random() < 0.3:
        if rng.random() < 0.5:
            stmts.append(f"UNSET {root}")
        else:
            stmts.append(f"SET {root} = {rng.choice(domain.variables[root])}")

    text = "\n".join(stmts)
    return NoiseChunk(stmts, count_tokens(text), used)


def _make_mutation_chunk(domain: Domain, rng: random.Random) -> NoiseChunk:
    """N4-style: mutation-heavy chunk."""
    all_vars = list(domain.variables.keys())
    n = min(4, len(all_vars))
    vars_picked = rng.sample(all_vars, n)
    stmts = []
    used = set(vars_picked)

    for var in vars_picked:
        val = rng.choice(domain.variables[var])
        stmts.append(f"SET {var} = {val}")
        if rng.random() < 0.4:
            new_val = rng.choice(domain.variables[var])
            stmts.append(f"SET {var} = {new_val}")
        if rng.random() < 0.3:
            stmts.append(f"UNSET {var}")

    text = "\n".join(stmts)
    return NoiseChunk(stmts, count_tokens(text), used)


# ── Pool Pre-generation ─────────────────────────────────────────────

def generate_chunk_pool(
    rng: random.Random,
    family: str,
    n_chunks: int = 200,
    signal_params: dict | None = None,
) -> list[NoiseChunk]:
    """
    Pre-generate a pool of reusable noise chunks.
    Each chunk is ~20-60 tokens. To hit 128K, compose ~3000-6000 chunks.
    """
    params = signal_params or {}
    chain_length = params.get("chain_length", 2)
    pool = []

    for _ in range(n_chunks):
        domain = _pick_noise_domain(rng)

        if family == "N1":
            chunk = _make_inert_chunk(domain, rng, rng.randint(3, 8))
        elif family == "N2":
            chunk = _make_chain_chunk(domain, rng, rng.randint(2, 4))
        elif family == "N3":
            # Structurally matched: mirror signal chain length
            chunk = _make_chain_chunk(domain, rng, chain_length)
        elif family == "N5":
            # Positionally adversarial: same as N3 structurally
            chunk = _make_chain_chunk(domain, rng, chain_length)
        else:
            chunk = _make_inert_chunk(domain, rng)

        pool.append(chunk)

    return pool


# ── Composition ─────────────────────────────────────────────────────

def compose_noise(
    pool: list[NoiseChunk],
    token_budget: int,
    rng: random.Random,
    family: str,
    forbidden_vars: set[str] | None = None,
) -> NoiseBlock:
    """
    Compose noise from pre-generated chunks to hit a token budget.
    No tokenization happens here — just integer addition.
    """
    forbidden = forbidden_vars or set()
    selected_stmts: list[str] = []
    total_tokens = 0
    used_vars: set[str] = set()

    # Shuffle pool order for variety
    indices = list(range(len(pool)))
    rng.shuffle(indices)

    # Keep cycling through pool until we hit the budget
    idx = 0
    while total_tokens < token_budget:
        chunk = pool[indices[idx % len(indices)]]
        idx += 1

        # Skip if any vars collide with signal
        if chunk.used_variables & forbidden:
            if idx > len(indices) * 3:
                break  # exhausted
            continue

        selected_stmts.extend(chunk.statements)
        total_tokens += chunk.token_count
        used_vars |= chunk.used_variables

    return NoiseBlock(
        family=family,
        statements=selected_stmts,
        used_variables=used_vars,
        token_count=total_tokens,
    )


# ── High-level API ──────────────────────────────────────────────────

def generate_noise(
    family: str,
    rng: random.Random,
    token_budget: int,
    signal_params: dict | None = None,
    n_signal_statements: int = 1,
    forbidden_vars: set[str] | None = None,
) -> NoiseBlock:
    """Generate noise for a single instance. Uses pool internally."""
    # Pool size scales with budget: ~30 tokens per chunk average
    n_chunks = max(50, token_budget // 20)
    pool = generate_chunk_pool(rng, family, n_chunks, signal_params)
    return compose_noise(pool, token_budget, rng, family, forbidden_vars)
