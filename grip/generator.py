"""
Test instance generator for GRIP benchmark.

Takes a complexity level, context utilization %, and seed.
Produces a full chat transcript (messages), oracle transcript,
ground truth, and version history.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from grip.program import Program, Snapshot
from grip.operations import (
    Operation,
    trivial_sequence,
    simple_sequence,
    moderate_sequence,
    hard_sequence,
)


@dataclass
class EvalCheckpoint:
    """An intermediate evaluation query and its expected result."""
    expr: str           # e.g. "f(5)"
    print_expr: str     # e.g. "print(f(5))"
    expected: str       # ground truth output
    after_step: int     # which operation step this follows


@dataclass
class Instance:
    """A complete test instance ready to be sent to a model."""
    complexity: str
    seed: int
    messages: list[dict[str, str]]          # full context (with filler)
    oracle_messages: list[dict[str, str]]    # just operations + evals
    ground_truth: str                        # final eval expected output
    eval_checkpoints: list[EvalCheckpoint]   # all evals including final
    version_history: list[Snapshot]
    final_query_expr: str                    # the expression being evaluated
    operations_applied: list[str]            # operation names for metadata

    # Filled after model run
    context_utilization_pct: float | None = None


# ── System prompt ────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a Python REPL. You maintain program state across the conversation.

Rules:
1. When the user defines or modifies a function: respond with only "Done."
2. When the user evaluates an expression (lines starting with >>>): respond with ONLY the printed output. No explanation, no reasoning, no code. Just the value.

Example:
User: Define f(x) that returns x + 1.
Assistant: Done.
User: >>> f(3)
Assistant: 4
User: Change f to return x * 10.
Assistant: Done.
User: >>> f(3)
Assistant: 30"""


# ── Query templates per complexity ───────────────────────────────

QUERIES = {
    "trivial": {"expr": "f(5)", "print_expr": "print(f(5))"},
    "simple": {"expr": "f(-3)", "print_expr": "print(f(-3))"},
    "moderate": {"expr": "f(4)", "print_expr": "print(f(4))"},
    "hard": {
        "expr": "g(1)",
        "print_expr": "f(2); f(2); f(2); f(2)\nprint(g(1))",
        # Sent as separate turns before final eval — model must track side effects
        "preamble_calls": ["f(2)", "f(2)", "f(2)", "f(2)"],
    },
}


def _get_sequence(complexity: str) -> list[Operation]:
    return {
        "trivial": trivial_sequence,
        "simple": simple_sequence,
        "moderate": moderate_sequence,
        "hard": hard_sequence,
    }[complexity]()


def _build_eval_turn(expr: str) -> dict[str, str]:
    """Build a user eval turn in REPL style."""
    return {"role": "user", "content": f">>> {expr}"}


def _pick_intermediate_eval_points(
    n_ops: int, rng: random.Random
) -> list[int]:
    """
    Pick 1-2 intermediate points to insert eval queries.
    Returns sorted list of step indices (0-based) after which to eval.
    """
    if n_ops <= 2:
        return []
    candidates = list(range(1, n_ops - 1))  # not after first or last
    n_evals = min(2, len(candidates))
    return sorted(rng.sample(candidates, n_evals))


def generate_instance(
    complexity: str,
    seed: int,
    filler_fn=None,
) -> Instance:
    """
    Generate a single test instance.

    Args:
        complexity: "trivial", "simple", "moderate", "hard"
        seed: random seed for reproducibility
        filler_fn: optional callable(rng, n_tokens) -> list[dict]
                   that returns filler message pairs. If None, no filler.
    """
    rng = random.Random(seed)
    ops = _get_sequence(complexity)
    query_info = QUERIES[complexity]

    program = Program()
    oracle_messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    all_messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    eval_checkpoints: list[EvalCheckpoint] = []
    intermediate_eval_points = _pick_intermediate_eval_points(len(ops), rng)

    # Build up the program operation by operation
    for i, op in enumerate(ops):
        # Apply operation
        op.apply(program)
        snap = program.snapshot(op.tier, op.name)

        # Edit turn
        user_msg = {"role": "user", "content": op.user_message()}
        asst_msg = {"role": "assistant", "content": op.assistant_ack()}

        oracle_messages.extend([user_msg, asst_msg])
        all_messages.extend([user_msg, asst_msg])

        # Intermediate eval?
        if i in intermediate_eval_points:
            # Use a simple eval expression appropriate to current state
            eval_expr = _intermediate_eval_expr(complexity, program, i)
            if eval_expr:
                expected = program.evaluate(f"print({eval_expr})")
                eval_turn = _build_eval_turn(eval_expr)
                eval_response = {"role": "assistant", "content": expected}

                oracle_messages.extend([eval_turn, eval_response])
                all_messages.extend([eval_turn, eval_response])

                eval_checkpoints.append(EvalCheckpoint(
                    expr=eval_expr,
                    print_expr=f"print({eval_expr})",
                    expected=expected,
                    after_step=i + 1,
                ))

        # Insert filler after this operation (if filler_fn provided)
        if filler_fn is not None:
            filler_messages = filler_fn(rng)
            all_messages.extend(filler_messages)

    # Preamble calls (for hard: f(2) x4 as separate turns before final eval)
    # These are executed sequentially so side effects accumulate
    if "preamble_calls" in query_info:
        for call in query_info["preamble_calls"]:
            result = program.evaluate(f"print({call})")
            preamble_user = {"role": "user", "content": f">>> {call}"}
            preamble_asst = {"role": "assistant", "content": result}
            oracle_messages.extend([preamble_user, preamble_asst])
            all_messages.extend([preamble_user, preamble_asst])

    # Final eval
    final_user_content = f">>> {query_info['expr']}"
    final_eval_turn = {"role": "user", "content": final_user_content}
    oracle_messages.append(final_eval_turn)
    all_messages.append(final_eval_turn)

    ground_truth = program.evaluate(query_info["print_expr"])

    # Fill version history outputs
    program.fill_history_outputs(query_info["print_expr"])

    eval_checkpoints.append(EvalCheckpoint(
        expr=query_info["expr"],
        print_expr=query_info["print_expr"],
        expected=ground_truth,
        after_step=len(ops),
    ))

    return Instance(
        complexity=complexity,
        seed=seed,
        messages=all_messages,
        oracle_messages=oracle_messages,
        ground_truth=ground_truth,
        eval_checkpoints=eval_checkpoints,
        version_history=program.history(),
        final_query_expr=query_info["expr"],
        operations_applied=[op.name for op in ops],
    )


def generate_instance_tokenaware(
    complexity: str,
    seed: int,
    target_tokens: int,
    placement: str = "spread",
) -> Instance:
    """
    Generate an instance that fills to a specific token count.

    Args:
        complexity: "trivial", "simple", "moderate", "hard"
        seed: random seed
        target_tokens: target total token count for full messages
        placement: where to place operations within the context
            "spread" - evenly distributed (default)
            "early"  - operations at start, filler after
            "late"   - filler first, operations at end

    Returns:
        Instance with messages padded to approximately target_tokens
    """
    from grip.filler import TEMPLATES, _fill_template
    from grip.token_utils import count_message_tokens

    rng = random.Random(seed)
    ops = _get_sequence(complexity)
    query_info = QUERIES[complexity]

    program = Program()
    oracle_messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    # First pass: build oracle (operations + evals only)
    op_groups: list[list[dict[str, str]]] = []  # groups of messages per operation
    eval_checkpoints: list[EvalCheckpoint] = []
    intermediate_eval_points = _pick_intermediate_eval_points(len(ops), rng)

    for i, op in enumerate(ops):
        op.apply(program)
        program.snapshot(op.tier, op.name)

        group: list[dict[str, str]] = []
        user_msg = {"role": "user", "content": op.user_message()}
        asst_msg = {"role": "assistant", "content": op.assistant_ack()}
        group.extend([user_msg, asst_msg])
        oracle_messages.extend([user_msg, asst_msg])

        if i in intermediate_eval_points:
            eval_expr = _intermediate_eval_expr(complexity, program, i)
            if eval_expr:
                expected = program.evaluate(f"print({eval_expr})")
                eval_turn = _build_eval_turn(eval_expr)
                eval_response = {"role": "assistant", "content": expected}
                group.extend([eval_turn, eval_response])
                oracle_messages.extend([eval_turn, eval_response])
                eval_checkpoints.append(EvalCheckpoint(
                    expr=eval_expr,
                    print_expr=f"print({eval_expr})",
                    expected=expected,
                    after_step=i + 1,
                ))

        op_groups.append(group)

    # Preamble + final query (same for oracle and full)
    tail_messages: list[dict[str, str]] = []
    if "preamble_calls" in query_info:
        for call in query_info["preamble_calls"]:
            result = program.evaluate(f"print({call})")
            tail_messages.extend([
                {"role": "user", "content": f">>> {call}"},
                {"role": "assistant", "content": result},
            ])
    tail_messages.append({"role": "user", "content": f">>> {query_info['expr']}"})
    oracle_messages.extend(tail_messages)

    # Measure oracle tokens
    system_msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    oracle_tokens = count_message_tokens(oracle_messages)

    # Second pass: generate filler to reach target_tokens
    # Calculate how many filler tokens we need
    filler_budget = max(0, target_tokens - oracle_tokens)
    n_slots = len(op_groups)  # one filler slot after each operation group

    # Generate filler pool
    filler_blocks: list[list[dict[str, str]]] = []
    total_filler_tokens = 0

    while total_filler_tokens < filler_budget:
        template = rng.choice(TEMPLATES)
        block = _fill_template(template, rng)
        block_tokens = count_message_tokens(block)
        if total_filler_tokens + block_tokens > filler_budget * 1.1:
            break  # close enough, don't overshoot by more than 10%
        filler_blocks.append(block)
        total_filler_tokens += block_tokens

    # Assign filler blocks to slots based on placement strategy
    slot_filler: list[list[list[dict[str, str]]]] = [[] for _ in range(n_slots)]

    if placement == "spread":
        # Distribute filler evenly across slots
        for i, block in enumerate(filler_blocks):
            slot_filler[i % n_slots].append(block)
    elif placement == "early":
        # All filler goes after first operation (ops are early, filler after)
        # Actually: filler before operations = ops are at the end
        # "early" means ops are early → filler goes in later slots
        late_slots = list(range(n_slots // 2, n_slots))
        for i, block in enumerate(filler_blocks):
            slot_filler[late_slots[i % len(late_slots)]].append(block)
    elif placement == "late":
        # Filler first, operations at end → filler in early slots
        early_slots = list(range(0, max(1, n_slots // 2)))
        for i, block in enumerate(filler_blocks):
            slot_filler[early_slots[i % len(early_slots)]].append(block)

    # Assemble full messages
    all_messages: list[dict[str, str]] = list(system_msgs)
    for i, group in enumerate(op_groups):
        all_messages.extend(group)
        for filler_block in slot_filler[i]:
            all_messages.extend(filler_block)
    all_messages.extend(tail_messages)

    ground_truth = program.evaluate(query_info["print_expr"])
    program.fill_history_outputs(query_info["print_expr"])

    eval_checkpoints.append(EvalCheckpoint(
        expr=query_info["expr"],
        print_expr=query_info["print_expr"],
        expected=ground_truth,
        after_step=len(ops),
    ))

    actual_tokens = count_message_tokens(all_messages)

    inst = Instance(
        complexity=complexity,
        seed=seed,
        messages=all_messages,
        oracle_messages=oracle_messages,
        ground_truth=ground_truth,
        eval_checkpoints=eval_checkpoints,
        version_history=program.history(),
        final_query_expr=query_info["expr"],
        operations_applied=[op.name for op in ops],
        context_utilization_pct=round(actual_tokens / target_tokens * 100, 1)
            if target_tokens > 0 else None,
    )
    return inst


def generate_instance_family(
    complexity: str,
    seed: int,
    token_targets: list[int],
) -> list[Instance]:
    """
    Generate a family of instances that share a common prefix.

    Filler is placed in one block AFTER all operations and BEFORE the
    final query. Each instance in the returned list has progressively
    more filler. The messages of instance[i] are a prefix of instance[i+1]
    (minus the final query turn).

    This layout is cache-friendly: running instances in ascending token
    order means Ollama can reuse the KV cache for the shared prefix.

    Args:
        complexity: "trivial", "simple", "moderate", "hard"
        seed: random seed
        token_targets: list of target token counts, ascending

    Returns:
        list of Instance objects, one per token target, plus the oracle
        as the first element (token_target=0).
    """
    from grip.filler import TEMPLATES, _fill_template
    from grip.token_utils import count_message_tokens

    rng_ops = random.Random(seed)  # deterministic ops
    ops = _get_sequence(complexity)
    query_info = QUERIES[complexity]

    program = Program()
    system_msgs = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Build oracle: system + operations + evals + preamble + query
    oracle_body: list[dict[str, str]] = []  # everything between system and query
    eval_checkpoints: list[EvalCheckpoint] = []
    intermediate_eval_points = _pick_intermediate_eval_points(len(ops), rng_ops)

    for i, op in enumerate(ops):
        op.apply(program)
        program.snapshot(op.tier, op.name)

        oracle_body.extend([
            {"role": "user", "content": op.user_message()},
            {"role": "assistant", "content": op.assistant_ack()},
        ])

        if i in intermediate_eval_points:
            eval_expr = _intermediate_eval_expr(complexity, program, i)
            if eval_expr:
                expected = program.evaluate(f"print({eval_expr})")
                oracle_body.extend([
                    _build_eval_turn(eval_expr),
                    {"role": "assistant", "content": expected},
                ])
                eval_checkpoints.append(EvalCheckpoint(
                    expr=eval_expr,
                    print_expr=f"print({eval_expr})",
                    expected=expected,
                    after_step=i + 1,
                ))

    # Preamble calls (hard mode)
    preamble_msgs: list[dict[str, str]] = []
    if "preamble_calls" in query_info:
        for call in query_info["preamble_calls"]:
            result = program.evaluate(f"print({call})")
            preamble_msgs.extend([
                {"role": "user", "content": f">>> {call}"},
                {"role": "assistant", "content": result},
            ])

    # Final query turn
    query_turn = {"role": "user", "content": f">>> {query_info['expr']}"}

    # Ground truth and version history
    ground_truth = program.evaluate(query_info["print_expr"])
    program.fill_history_outputs(query_info["print_expr"])
    version_history = program.history()
    op_names = [op.name for op in ops]

    final_checkpoint = EvalCheckpoint(
        expr=query_info["expr"],
        print_expr=query_info["print_expr"],
        expected=ground_truth,
        after_step=len(ops),
    )

    # Oracle instance (no filler)
    oracle_messages = system_msgs + oracle_body + preamble_msgs + [query_turn]
    oracle_inst = Instance(
        complexity=complexity,
        seed=seed,
        messages=oracle_messages,
        oracle_messages=oracle_messages,
        ground_truth=ground_truth,
        eval_checkpoints=eval_checkpoints + [final_checkpoint],
        version_history=version_history,
        final_query_expr=query_info["expr"],
        operations_applied=op_names,
        context_utilization_pct=0.0,
    )

    # The shared prefix: system + operations + evals (no filler, no query)
    prefix = system_msgs + oracle_body
    prefix_tokens = count_message_tokens(prefix)

    # Generate a large filler pool (enough for the biggest target)
    rng_filler = random.Random(seed + 1000)  # separate rng so ops are stable
    max_target = max(token_targets) if token_targets else 0
    filler_budget = max(0, max_target - prefix_tokens - 20)  # leave room for query

    filler_pool: list[dict[str, str]] = []  # flat list of filler messages
    filler_token_counts: list[int] = []     # cumulative token count
    cumulative = 0

    while cumulative < filler_budget:
        template = rng_filler.choice(TEMPLATES)
        block = _fill_template(template, rng_filler)
        block_tokens = count_message_tokens(block)
        filler_pool.extend(block)
        cumulative += block_tokens
        filler_token_counts.append(cumulative)

    # Build one instance per token target
    instances = [oracle_inst]

    for target in sorted(token_targets):
        # How much filler do we need?
        needed_filler_tokens = max(0, target - prefix_tokens - 20)

        # Find how many filler messages to include
        filler_end = 0
        running = 0
        for msg in filler_pool:
            msg_tokens = count_message_tokens([msg])
            if running + msg_tokens > needed_filler_tokens:
                break
            running += msg_tokens
            filler_end += 1

        filler_slice = filler_pool[:filler_end]

        # Assemble: prefix + filler + preamble + query
        messages = prefix + filler_slice + preamble_msgs + [query_turn]
        actual_tokens = count_message_tokens(messages)

        inst = Instance(
            complexity=complexity,
            seed=seed,
            messages=messages,
            oracle_messages=oracle_messages,
            ground_truth=ground_truth,
            eval_checkpoints=eval_checkpoints + [final_checkpoint],
            version_history=version_history,
            final_query_expr=query_info["expr"],
            operations_applied=op_names,
            context_utilization_pct=round(actual_tokens / target * 100, 1)
                if target > 0 else None,
        )
        instances.append(inst)

    return instances


def _intermediate_eval_expr(
    complexity: str, program: Program, step: int
) -> str | None:
    """Pick a sensible eval expression for intermediate checkpoints."""
    if "f" in program.functions:
        # Pick a simple input that's likely to hit the main path
        return "f(3)"
    return None
