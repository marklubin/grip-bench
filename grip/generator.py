"""
Instance generator for GRIP benchmark.

Composes signal chapters with instantiated noise templates,
interleaving signal steps through noise chapters.
Builds per-line source maps for post-hoc analysis.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from grip.chapter import SignalChapter, load_signal, load_all_signals
from grip.template import NoiseTemplate, NoiseChapter, load_all_templates
from grip.engine import Engine, EngineSnapshot, compute_ground_truth
from grip.token_utils import count_tokens, count_message_tokens


# ── Data Types ──────────────────────────────────────────────────────

@dataclass
class SourceLine:
    """Lineage for a single line in the composed program."""
    line: str
    source_type: str      # "signal" | "noise" | "noise_ask" | "noise_answer" | "signal_ask"
    chapter_id: str       # e.g. "s3_permit_to_occupancy" or "cooking_flow_inst_3"
    step_index: int       # which step within the chapter
    slot_index: int       # which interleaving slot


@dataclass
class Instance:
    """A complete test instance ready to be sent to a model."""
    signal_id: str
    signal_family: str
    noise_template_ids: list[str]
    seed: int
    messages: list[dict[str, str]]
    ground_truth: bool
    ground_truth_str: str
    source_map: list[SourceLine]
    signal_step_positions: list[dict]  # [{step, line_index, fraction}]
    target_tokens: int | None = None
    actual_tokens: int | None = None


# ── Prompt ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a state-tracking engine. Process SET/UNSET/RULE statements and answer ASK with exactly one word: true or false."""

FEW_SHOT_TURNS = [
    {"role": "user", "content": "SET oven = hot\nSET dough = ready\nRULE IF oven = hot AND dough = ready THEN bread = baking\nASK bread = baking"},
    {"role": "assistant", "content": "true"},
    {"role": "user", "content": "SET account = active\nRULE IF account = active THEN access = granted\nUNSET account\nASK access = granted"},
    {"role": "assistant", "content": "false"},
    {"role": "user", "content": "SET permit = approved\nRULE IF permit = approved THEN project = started\nRULE IF project = started THEN site = active\nASK site = active"},
    {"role": "assistant", "content": "true"},
]


# ── Noise Instantiation ────────────────────────────────────────────

def _instantiate_noise_pool(
    templates: list[NoiseTemplate],
    rng: random.Random,
    token_budget: int,
    forbidden_vars: set[str],
) -> list[NoiseChapter]:
    """Instantiate noise chapters from templates to fill a token budget."""
    chapters: list[NoiseChapter] = []
    total_tokens = 0
    used_vars = set(forbidden_vars)
    instance_counter = 0
    cycle = 0

    while total_tokens < token_budget:
        template = rng.choice(templates)

        # Namespace prefix for uniqueness at scale
        prefix = str(cycle) if cycle > 0 else ""

        chapter = template.instantiate(
            rng, instance_counter, used_vars, namespace_prefix=prefix,
        )
        if chapter is None:
            cycle += 1
            if cycle > 100:
                break  # truly exhausted
            continue

        chapters.append(chapter)
        total_tokens += chapter.token_count
        used_vars |= chapter.variables_used
        instance_counter += 1

    return chapters


# ── Interleaving ────────────────────────────────────────────────────

def _interleave(
    signal: SignalChapter,
    noise_chapters: list[NoiseChapter],
) -> tuple[list[SourceLine], list[dict]]:
    """
    Interleave signal steps with noise chapters.

    Returns (source_map, signal_step_positions).
    Signal steps are spread evenly through noise.
    """
    n_steps = len(signal.steps)
    n_slots = n_steps + 1  # slots: before first step, between each pair, after last

    # Distribute noise chapters across slots evenly
    slots: list[list[NoiseChapter]] = [[] for _ in range(n_slots)]
    for i, chapter in enumerate(noise_chapters):
        slots[i % n_slots].append(chapter)

    # Build source map
    source_map: list[SourceLine] = []
    signal_positions: list[dict] = []

    for slot_idx in range(n_slots):
        # Noise in this slot
        for chapter in slots[slot_idx]:
            for step_i, stmt in enumerate(chapter.statements):
                source_map.append(SourceLine(
                    line=stmt,
                    source_type="noise",
                    chapter_id=f"{chapter.template_id}_inst_{chapter.instance_num}",
                    step_index=step_i,
                    slot_index=slot_idx,
                ))
            # Resolved ASK for this noise chapter (if any)
            if chapter.resolved_ask and chapter.resolved_answer:
                source_map.append(SourceLine(
                    line=chapter.resolved_ask,
                    source_type="noise_ask",
                    chapter_id=f"{chapter.template_id}_inst_{chapter.instance_num}",
                    step_index=len(chapter.statements),
                    slot_index=slot_idx,
                ))
                source_map.append(SourceLine(
                    line=chapter.resolved_answer,
                    source_type="noise_answer",
                    chapter_id=f"{chapter.template_id}_inst_{chapter.instance_num}",
                    step_index=len(chapter.statements) + 1,
                    slot_index=slot_idx,
                ))

        # Signal step (if not past the last step)
        if slot_idx < n_steps:
            step = signal.steps[slot_idx]
            signal_positions.append({
                "step": slot_idx,
                "line_index": len(source_map),
                "fraction": len(source_map) / max(1, len(source_map) + 1),
            })
            source_map.append(SourceLine(
                line=step.dsl,
                source_type="signal",
                chapter_id=signal.id,
                step_index=slot_idx,
                slot_index=slot_idx,
            ))

    # Final ASK
    source_map.append(SourceLine(
        line=signal.ask,
        source_type="signal_ask",
        chapter_id=signal.id,
        step_index=n_steps,
        slot_index=n_slots,
    ))

    # Update fractions now that we know total length
    total_lines = len(source_map)
    for pos in signal_positions:
        pos["fraction"] = round(pos["line_index"] / total_lines, 3)

    return source_map, signal_positions


# ── Message Building ────────────────────────────────────────────────

def _build_messages(
    source_map: list[SourceLine],
    single_turn: bool = False,
) -> list[dict[str, str]]:
    """
    Build chat messages from the source map.

    If single_turn=True, everything goes in one user message (no multi-turn).
    If single_turn=False, noise resolved ASKs create turn boundaries.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT_TURNS,
    ]

    if single_turn:
        # Everything in one user message — skip noise_answer lines
        lines = [sl.line for sl in source_map if sl.source_type != "noise_answer"]
        messages.append({"role": "user", "content": "\n".join(lines)})
        return messages

    current_user_lines: list[str] = []

    for sl in source_map:
        if sl.source_type == "noise_answer":
            # End the current user turn with the noise ASK, add assistant answer
            if current_user_lines:
                messages.append({"role": "user", "content": "\n".join(current_user_lines)})
                current_user_lines = []
            messages.append({"role": "assistant", "content": sl.line})
        elif sl.source_type == "noise_ask":
            # This is the ASK line — append to current user turn
            current_user_lines.append(sl.line)
        else:
            current_user_lines.append(sl.line)

    # Final user turn (includes the signal ASK)
    if current_user_lines:
        messages.append({"role": "user", "content": "\n".join(current_user_lines)})

    return messages


# ── Public API ──────────────────────────────────────────────────────

def generate_instance(
    signal_id: str,
    seed: int,
    target_tokens: int | None = None,
    templates: list[NoiseTemplate] | None = None,
    single_turn: bool = False,
) -> Instance:
    """
    Generate a benchmark instance.

    Args:
        signal_id: ID of the signal chapter (e.g. "s3_permit_to_occupancy")
        seed: random seed for reproducibility
        target_tokens: target total token count. None = no noise (baseline).
        templates: noise templates to use. None = load all.
        single_turn: if True, everything in one user message (no multi-turn Q/A).
    """
    signal = load_signal(signal_id)
    rng = random.Random(seed)

    if templates is None:
        templates = load_all_templates()

    if target_tokens is None:
        # Baseline: signal only, no noise
        source_map = []
        for i, step in enumerate(signal.steps):
            source_map.append(SourceLine(
                line=step.dsl, source_type="signal",
                chapter_id=signal.id, step_index=i, slot_index=0,
            ))
        source_map.append(SourceLine(
            line=signal.ask, source_type="signal_ask",
            chapter_id=signal.id, step_index=len(signal.steps), slot_index=0,
        ))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *FEW_SHOT_TURNS,
            {"role": "user", "content": "\n".join(sl.line for sl in source_map)},
        ]
        return Instance(
            signal_id=signal.id,
            signal_family=signal.family,
            noise_template_ids=[],
            seed=seed,
            messages=messages,
            ground_truth=signal.ground_truth,
            ground_truth_str=str(signal.ground_truth).lower(),
            source_map=source_map,
            signal_step_positions=[
                {"step": i, "line_index": i, "fraction": 0.0}
                for i in range(len(signal.steps))
            ],
            target_tokens=None,
            actual_tokens=count_message_tokens(messages),
        )

    # Compute noise budget
    baseline_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT_TURNS,
        {"role": "user", "content": "\n".join(
            [s.dsl for s in signal.steps] + [signal.ask]
        )},
    ]
    baseline_tokens = count_message_tokens(baseline_messages)
    noise_budget = max(0, target_tokens - baseline_tokens)

    # Instantiate noise
    noise_chapters = _instantiate_noise_pool(
        templates, rng, noise_budget, signal.variables_used,
    )

    # Interleave
    source_map, signal_positions = _interleave(signal, noise_chapters)

    # Build messages
    messages = _build_messages(source_map, single_turn=single_turn)

    # Validate ground truth
    dsl_lines = [
        sl.line for sl in source_map
        if sl.source_type in ("signal", "noise", "signal_ask")
        and sl.line.split()[0] in ("SET", "UNSET", "RULE", "ASK")
    ]
    engine_truth = compute_ground_truth(dsl_lines)
    if engine_truth != signal.ground_truth:
        raise RuntimeError(
            f"Ground truth changed after composition! "
            f"Expected {signal.ground_truth}, got {engine_truth}"
        )

    # Variable disjointness check
    noise_vars = set()
    for ch in noise_chapters:
        noise_vars |= ch.variables_used
    overlap = signal.variables_used & noise_vars
    if overlap:
        raise RuntimeError(f"Variable overlap: {overlap}")

    template_ids = list({ch.template_id for ch in noise_chapters})

    return Instance(
        signal_id=signal.id,
        signal_family=signal.family,
        noise_template_ids=template_ids,
        seed=seed,
        messages=messages,
        ground_truth=signal.ground_truth,
        ground_truth_str=str(signal.ground_truth).lower(),
        source_map=source_map,
        signal_step_positions=signal_positions,
        target_tokens=target_tokens,
        actual_tokens=count_message_tokens(messages),
    )
