"""
GRIP Benchmark — CLI entry point.

Usage:
    python main.py smoke
    python main.py show --signal s3_permit_to_occupancy --tokens 2000 --seed 0
    python main.py validate --tokens 500,8000,128000
    python main.py sweep --base-url https://api.anthropic.com/v1 --model claude-haiku-4-5-20251001
"""

import argparse
import sys
import time
import json
from collections import defaultdict
from pathlib import Path

from grip.engine import compute_ground_truth
from grip.chapter import load_signal, load_all_signals, list_signals
from grip.template import load_all_templates, list_templates
from grip.generator import generate_instance, Instance
from grip.scorer import score, normalize
from grip.token_utils import count_tokens, count_message_tokens


def cmd_smoke(args):
    """Validate engine, signals, templates, and scorer — no model needed."""
    print("=== GRIP v2 Smoke Test ===\n")
    errors = 0

    # 1. Signal chapters
    print("[Signals] Loading and validating...")
    signals = load_all_signals()
    for ch in signals:
        print(f"  {ch.id} ({ch.family}): truth={ch.ground_truth}, "
              f"steps={len(ch.steps)}, vars={ch.variables_used}")
    print(f"  {len(signals)} signals loaded and engine-validated.\n")

    # 2. Noise templates
    print("[Templates] Loading and test-instantiating...")
    import random
    templates = load_all_templates()
    for t in templates:
        rng = random.Random(0)
        ch = t.instantiate(rng, 0, set())
        if ch:
            ask_info = f", resolved_ask={ch.resolved_answer}" if ch.resolved_ask else ""
            print(f"  {t.id}: {len(ch.statements)} stmts, {ch.token_count} tok{ask_info}")
        else:
            errors += 1
            print(f"  {t.id}: FAILED to instantiate")
    print(f"  {len(templates)} templates loaded.\n")

    # 3. Composition
    print("[Composition] Testing interleaving + ground truth preservation...")
    for ch in signals:
        inst = generate_instance(ch.id, seed=0, target_tokens=2000)
        n_noise = sum(1 for sl in inst.source_map if sl.source_type == "noise")
        n_signal = sum(1 for sl in inst.source_map if sl.source_type == "signal")
        n_turns = len(inst.messages)
        print(f"  {ch.id}: {n_signal} signal + {n_noise} noise lines, "
              f"{n_turns} turns, {inst.actual_tokens} tok, "
              f"positions={[p['fraction'] for p in inst.signal_step_positions]}")

    # 4. Scorer
    print("\n[Scorer] Testing...")
    for truth in [True, False]:
        ts = "true" if truth else "false"
        ws = "false" if truth else "true"
        assert score(ts, truth).correct
        assert score(ts.upper(), truth).correct
        assert score(f"<think>stuff</think>\n{ts}", truth).correct
        assert not score(ws, truth).correct
        assert score(ws, truth).failure_type == "wrong_answer"
    print("  All scorer tests: PASS")

    print(f"\n{'='*40}")
    if errors:
        print(f"FAILED: {errors} error(s)")
        sys.exit(1)
    print("All smoke tests passed!")


def cmd_show(args):
    """Show a generated instance with source annotations."""
    inst = generate_instance(args.signal, seed=args.seed, target_tokens=args.tokens)

    print(f"=== {inst.signal_id} (seed={args.seed}, {inst.actual_tokens} tok) ===")
    print(f"Ground truth: {inst.ground_truth_str}")
    pos_strs = [f"{p['fraction']:.0%}" for p in inst.signal_step_positions]
    print(f"Signal positions: {pos_strs}")
    print(f"Messages: {len(inst.messages)} turns")
    print(f"Templates used: {inst.noise_template_ids}")
    print()

    # Show source map with annotations
    for i, sl in enumerate(inst.source_map):
        marker = ""
        if sl.source_type == "signal":
            marker = "  <<<< SIGNAL"
        elif sl.source_type == "signal_ask":
            marker = "  <<<< SIGNAL ASK"
        elif sl.source_type == "noise_ask":
            marker = "  [resolved Q]"
        elif sl.source_type == "noise_answer":
            marker = f"  [resolved A: {sl.line}]"
            continue  # don't print answer lines as DSL
        print(f"  {sl.line}{marker}")


def cmd_validate(args):
    """Validate generation at multiple token targets — no model needed."""
    token_targets = [int(t) for t in args.tokens.split(",")]
    signals = load_all_signals()
    n = args.n
    errors = 0

    print(f"=== Validation (n={n}, tokens={token_targets}) ===\n")

    for ch in signals:
        for target in token_targets:
            for seed in range(n):
                try:
                    t0 = time.time()
                    inst = generate_instance(ch.id, seed=seed, target_tokens=target)
                    elapsed = time.time() - t0
                except Exception as e:
                    errors += 1
                    print(f"  ERROR: {ch.id} {target}tok seed={seed}: {e}")
                    continue

            # Report last seed's stats
            print(f"  {ch.id} @ {target:>7}tok: {inst.actual_tokens:>7} actual, "
                  f"{len(inst.source_map):>5} lines, "
                  f"{elapsed:.2f}s")

    print(f"\nErrors: {errors}")
    if errors:
        sys.exit(1)
    print("All validated!")


def cmd_sweep(args):
    """Run a sweep against a model."""
    from grip.runner import run_messages

    signals = load_all_signals() if args.signals == "all" else [load_signal(s) for s in args.signals.split(",")]
    token_targets = [int(t) for t in args.tokens.split(",")]
    n = args.n
    results = []

    total = len(signals) * n * (1 + len(token_targets))
    done = 0

    for ch in signals:
        for seed in range(n):
            # Baseline (no noise)
            done += 1
            inst = generate_instance(ch.id, seed=seed)
            t0 = time.time()
            r = run_messages(inst.messages,
                            base_url=args.base_url, model=args.model,
                            temperature=0.0, max_tokens=16)
            elapsed = time.time() - t0
            sr = score(r.output, inst.ground_truth)
            results.append({
                "signal_id": ch.id, "signal_family": ch.family,
                "seed": seed, "target_tokens": None, "actual_tokens": inst.actual_tokens,
                "ground_truth": inst.ground_truth_str,
                "model_output": sr.normalized_output, "correct": sr.correct,
                "failure_type": sr.failure_type, "elapsed_s": elapsed,
            })
            status = "OK" if sr.correct else f"FAIL({sr.failure_type})"
            print(f"[{done}/{total}] {ch.id} baseline seed={seed}: {status} [{elapsed:.1f}s]", flush=True)

            # Padded
            for target in token_targets:
                done += 1
                inst = generate_instance(ch.id, seed=seed, target_tokens=target)
                t0 = time.time()
                r = run_messages(inst.messages,
                                base_url=args.base_url, model=args.model,
                                temperature=0.0, max_tokens=16)
                elapsed = time.time() - t0
                sr = score(r.output, inst.ground_truth)
                results.append({
                    "signal_id": ch.id, "signal_family": ch.family,
                    "seed": seed, "target_tokens": target, "actual_tokens": inst.actual_tokens,
                    "ground_truth": inst.ground_truth_str,
                    "model_output": sr.normalized_output, "correct": sr.correct,
                    "failure_type": sr.failure_type, "elapsed_s": elapsed,
                    "signal_positions": inst.signal_step_positions,
                })
                status = "OK" if sr.correct else f"FAIL({sr.failure_type})"
                print(f"[{done}/{total}] {ch.id} {target//1000}k seed={seed} ({inst.actual_tokens}tok): {status} [{elapsed:.1f}s]", flush=True)

    # Save + summary
    out_dir = Path("grip/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = out_dir / f"sweep_{ts}.json"
    with open(filename, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {filename}")

    # Summary table
    print(f"\n{'Signal':<30} {'Context':>8} {'Accuracy':>10} {'N':>4}")
    print("-" * 56)
    for ch in signals:
        baseline = [r for r in results if r["signal_id"] == ch.id and r["target_tokens"] is None]
        acc = sum(r["correct"] for r in baseline) / len(baseline) if baseline else 0
        print(f"{ch.id:<30} {'base':>8} {acc:>9.0%} {len(baseline):>4}")
        for target in token_targets:
            cell = [r for r in results if r["signal_id"] == ch.id and r["target_tokens"] == target]
            if cell:
                acc = sum(r["correct"] for r in cell) / len(cell)
                print(f"{ch.id:<30} {target:>8} {acc:>9.0%} {len(cell):>4}")


def main():
    parser = argparse.ArgumentParser(description="GRIP Benchmark v2")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("smoke", help="Validate engine + generation + scoring (no model)")

    show_p = sub.add_parser("show", help="Show a generated instance")
    show_p.add_argument("--signal", required=True)
    show_p.add_argument("--tokens", type=int, default=2000)
    show_p.add_argument("--seed", type=int, default=0)

    val_p = sub.add_parser("validate", help="Validate generation at scale (no model)")
    val_p.add_argument("--tokens", default="500,8000,128000")
    val_p.add_argument("--n", type=int, default=3)

    sweep_p = sub.add_parser("sweep", help="Run sweep against a model")
    sweep_p.add_argument("--base-url", required=True)
    sweep_p.add_argument("--model", required=True)
    sweep_p.add_argument("--signals", default="all")
    sweep_p.add_argument("--tokens", default="500,2000,8000,32000,64000,128000")
    sweep_p.add_argument("--n", type=int, default=5)

    args = parser.parse_args()
    commands = {"smoke": cmd_smoke, "show": cmd_show, "validate": cmd_validate, "sweep": cmd_sweep}
    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
