"""
Sweep orchestrator for GRIP benchmark.

Runs instances across complexity levels and context configurations,
collects results, and outputs JSON for analysis.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from grip.generator import generate_instance, Instance
from grip.filler import make_filler_fn
from grip.runner import run_messages, RunResult
from grip.scorer import score, ScoreResult


@dataclass
class TrialResult:
    """Result of a single trial (one instance, one context type)."""
    complexity: str
    seed: int
    context_type: str       # "oracle" or "full"
    ground_truth: str
    model_output: str
    score: ScoreResult
    model: str
    usage: dict | None
    elapsed_s: float
    n_messages: int


def run_trial(
    instance: Instance,
    *,
    context_type: str,
    base_url: str,
    model: str,
    max_tokens: int = 512,
) -> TrialResult:
    """Run a single trial: send messages to model, score the result."""
    messages = (
        instance.oracle_messages if context_type == "oracle"
        else instance.messages
    )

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
        instance.version_history,
    )

    return TrialResult(
        complexity=instance.complexity,
        seed=instance.seed,
        context_type=context_type,
        ground_truth=instance.ground_truth,
        model_output=result.output,
        score=score_result,
        model=result.model,
        usage=result.usage,
        elapsed_s=elapsed,
        n_messages=len(messages),
    )


def run_sweep(
    *,
    base_url: str,
    model: str,
    complexities: list[str] = ["trivial", "simple", "moderate"],
    n_instances: int = 5,
    filler_pairs: int = 2,
    run_oracle: bool = True,
    output_dir: str = "grip/results",
) -> list[TrialResult]:
    """
    Run a sweep across complexities with both oracle and full contexts.

    Args:
        base_url: model server URL
        model: model name
        complexities: which complexity levels to test
        n_instances: instances per complexity level
        filler_pairs: filler conversations per insertion point
        run_oracle: whether to also run oracle (no-filler) contexts
        output_dir: where to save results JSON
    """
    filler_fn = make_filler_fn(target_pairs=filler_pairs)
    results: list[TrialResult] = []
    total = len(complexities) * n_instances * (2 if run_oracle else 1)
    done = 0

    for complexity in complexities:
        for seed in range(n_instances):
            # Generate instance with filler
            instance = generate_instance(
                complexity, seed=seed, filler_fn=filler_fn
            )

            # Run full context
            done += 1
            print(f"[{done}/{total}] {complexity} seed={seed} full ...", end=" ", flush=True)
            trial = run_trial(
                instance,
                context_type="full",
                base_url=base_url,
                model=model,
            )
            results.append(trial)
            status = "OK" if trial.score.correct else f"FAIL ({trial.score.failure_type})"
            print(f"{status} [{trial.elapsed_s:.1f}s]")

            # Run oracle context
            if run_oracle:
                done += 1
                print(f"[{done}/{total}] {complexity} seed={seed} oracle ...", end=" ", flush=True)
                trial = run_trial(
                    instance,
                    context_type="oracle",
                    base_url=base_url,
                    model=model,
                )
                results.append(trial)
                status = "OK" if trial.score.correct else f"FAIL ({trial.score.failure_type})"
                print(f"{status} [{trial.elapsed_s:.1f}s]")

    # Save results
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = out_path / f"sweep_{model.replace('/', '_')}_{timestamp}.json"

    serializable = []
    for r in results:
        d = {
            "complexity": r.complexity,
            "seed": r.seed,
            "context_type": r.context_type,
            "ground_truth": r.ground_truth,
            "model_output": r.model_output,
            "correct": r.score.correct,
            "failure_type": r.score.failure_type,
            "regression_distance": r.score.regression_distance,
            "regression_tier": r.score.regression_tier,
            "model": r.model,
            "usage": r.usage,
            "elapsed_s": r.elapsed_s,
            "n_messages": r.n_messages,
        }
        serializable.append(d)

    with open(filename, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {filename}")

    # Print summary
    _print_summary(results)

    return results


def _print_summary(results: list[TrialResult]) -> None:
    """Print a quick summary table."""
    from collections import defaultdict

    cells = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        key = (r.complexity, r.context_type)
        cells[key]["total"] += 1
        if r.score.correct:
            cells[key]["correct"] += 1

    print("\n=== SUMMARY ===")
    print(f"{'Complexity':<12} {'Context':<8} {'Accuracy':<10} {'N'}")
    print("-" * 42)

    for (complexity, context_type), counts in sorted(cells.items()):
        n = counts["total"]
        acc = counts["correct"] / n if n else 0
        print(f"{complexity:<12} {context_type:<8} {acc:>6.0%}      {n}")

    # Failure type breakdown
    failures = defaultdict(int)
    for r in results:
        if not r.score.correct:
            key = f"{r.context_type}:{r.score.failure_type}"
            failures[key] += 1

    if failures:
        print("\n=== FAILURES ===")
        for key, count in sorted(failures.items(), key=lambda x: -x[1]):
            print(f"  {key}: {count}")
