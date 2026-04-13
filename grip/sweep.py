"""
Sweep orchestrator for GRIP benchmark.

Runs instances across signal/noise families and context sizes,
collects results, and outputs JSON for analysis.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from grip.generator import generate_instance, Instance
from grip.runner import run_messages, RunResult
from grip.scorer import score, ScoreResult
from grip.token_utils import count_message_tokens


@dataclass
class TrialResult:
    """Result of a single trial."""
    signal_family: str
    noise_family: str | None
    seed: int
    target_tokens: int | None
    actual_tokens: int
    ground_truth: bool
    ground_truth_str: str
    model_output: str
    score: ScoreResult
    signal_params: dict
    model: str
    usage: dict | None
    elapsed_s: float
    prompt_eval_count: int | None


def run_trial(
    instance: Instance,
    *,
    base_url: str,
    model: str,
    max_tokens: int = 1024,
) -> TrialResult:
    """Run a single trial: send messages to model, score the result."""
    messages = instance.messages

    t0 = time.time()
    result = run_messages(
        messages,
        base_url=base_url,
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
    )
    elapsed = time.time() - t0

    score_result = score(
        result.output,
        instance.ground_truth,
        instance.engine_history,
    )

    return TrialResult(
        signal_family=instance.signal_family,
        noise_family=instance.noise_family,
        seed=instance.seed,
        target_tokens=instance.target_tokens,
        actual_tokens=count_message_tokens(messages),
        ground_truth=instance.ground_truth,
        ground_truth_str=instance.ground_truth_str,
        model_output=result.output,
        score=score_result,
        signal_params=instance.signal_params,
        model=result.model,
        usage=result.usage,
        elapsed_s=elapsed,
        prompt_eval_count=result.prompt_eval_count,
    )


def run_sweep(
    *,
    base_url: str,
    model: str,
    signal_families: list[str] = ["S1", "S3", "S4", "S6"],
    noise_families: list[str] = ["N1", "N2", "N3", "N5"],
    token_targets: list[int] = [500, 2000, 8000],
    n_instances: int = 10,
    run_oracle: bool = True,
    output_dir: str = "grip/results",
) -> list[TrialResult]:
    """
    Run a sweep across signal/noise families and token targets.

    Cache-friendly: for each (signal, noise, seed), runs ascending tokens.
    """
    results: list[TrialResult] = []
    oracle_cache: dict[tuple[str, int], TrialResult] = {}

    # Count total calls
    total = 0
    for sf in signal_families:
        for nf in noise_families:
            total += n_instances * len(token_targets)
        if run_oracle:
            total += n_instances  # one oracle per signal+seed
    done = 0

    for sf in signal_families:
        # Oracle runs (one per seed, shared across noise families)
        if run_oracle:
            for seed in range(n_instances):
                done += 1
                inst = generate_instance(sf, None, seed)
                label = f"{sf} oracle seed={seed}"
                print(f"[{done}/{total}] {label} ...", end=" ", flush=True)

                trial = run_trial(inst, base_url=base_url, model=model)
                results.append(trial)
                oracle_cache[(sf, seed)] = trial

                status = "OK" if trial.score.correct else f"FAIL({trial.score.failure_type})"
                print(f"{status} [{trial.elapsed_s:.1f}s]")

        # Padded runs
        for nf in noise_families:
            for seed in range(n_instances):
                for target in sorted(token_targets):
                    done += 1
                    inst = generate_instance(sf, nf, seed, target)
                    label = f"{sf}x{nf} seed={seed} {target}tok"
                    print(f"[{done}/{total}] {label} ({inst.actual_tokens}tok) ...",
                          end=" ", flush=True)

                    trial = run_trial(inst, base_url=base_url, model=model)
                    results.append(trial)

                    status = "OK" if trial.score.correct else f"FAIL({trial.score.failure_type})"
                    print(f"{status} [{trial.elapsed_s:.1f}s]")

    # Save results
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = out_path / f"sweep_{model.replace('/', '_').replace(':', '_')}_{timestamp}.json"

    serializable = []
    for r in results:
        serializable.append({
            "signal_family": r.signal_family,
            "noise_family": r.noise_family,
            "seed": r.seed,
            "target_tokens": r.target_tokens,
            "actual_tokens": r.actual_tokens,
            "ground_truth": r.ground_truth,
            "ground_truth_str": r.ground_truth_str,
            "model_output": r.model_output,
            "correct": r.score.correct,
            "failure_type": r.score.failure_type,
            "signal_params": r.signal_params,
            "model": r.model,
            "usage": r.usage,
            "elapsed_s": r.elapsed_s,
            "prompt_eval_count": r.prompt_eval_count,
        })

    with open(filename, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {filename}")

    _print_summary(results)
    return results


def _print_summary(results: list[TrialResult]) -> None:
    """Print summary tables."""
    # By signal family
    by_signal = defaultdict(lambda: {"correct": 0, "total": 0})
    # By noise family
    by_noise = defaultdict(lambda: {"correct": 0, "total": 0})
    # By token target
    by_tokens = defaultdict(lambda: {"correct": 0, "total": 0})
    # By (signal, noise, tokens)
    by_cell = defaultdict(lambda: {"correct": 0, "total": 0})

    for r in results:
        nf = r.noise_family or "oracle"
        by_signal[r.signal_family]["total"] += 1
        by_noise[nf]["total"] += 1
        if r.score.correct:
            by_signal[r.signal_family]["correct"] += 1
            by_noise[nf]["correct"] += 1

        tok_key = r.target_tokens or "oracle"
        by_tokens[tok_key]["total"] += 1
        if r.score.correct:
            by_tokens[tok_key]["correct"] += 1

        cell_key = (r.signal_family, nf, tok_key)
        by_cell[cell_key]["total"] += 1
        if r.score.correct:
            by_cell[cell_key]["correct"] += 1

    print(f"\n{'='*50}")
    print("BY SIGNAL FAMILY")
    print(f"{'Family':<8} {'Accuracy':>10} {'N':>4}")
    print("-" * 24)
    for sf in sorted(by_signal):
        d = by_signal[sf]
        acc = d["correct"] / d["total"] if d["total"] else 0
        print(f"{sf:<8} {acc:>9.0%} {d['total']:>4}")

    print(f"\nBY NOISE FAMILY")
    print(f"{'Family':<8} {'Accuracy':>10} {'N':>4}")
    print("-" * 24)
    for nf in sorted(by_noise):
        d = by_noise[nf]
        acc = d["correct"] / d["total"] if d["total"] else 0
        print(f"{nf:<8} {acc:>9.0%} {d['total']:>4}")

    print(f"\nBY CONTEXT SIZE")
    print(f"{'Tokens':<8} {'Accuracy':>10} {'N':>4}")
    print("-" * 24)
    for tok in sorted(by_tokens, key=lambda x: (isinstance(x, str), x)):
        d = by_tokens[tok]
        acc = d["correct"] / d["total"] if d["total"] else 0
        label = str(tok) if isinstance(tok, int) else tok
        print(f"{label:<8} {acc:>9.0%} {d['total']:>4}")

    # Failure breakdown
    failures = defaultdict(int)
    for r in results:
        if not r.score.correct:
            failures[r.score.failure_type] += 1
    if failures:
        print(f"\nFAILURES: {dict(failures)}")
