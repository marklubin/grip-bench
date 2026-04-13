"""
Cache-optimized context sweep for GRIP benchmark.

Runs instances in ascending token order per seed to maximize
Ollama's KV prefix cache reuse.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from grip.generator import generate_instance_family
from grip.runner import run_messages
from grip.scorer import score
from grip.token_utils import count_message_tokens


def run_context_sweep(
    *,
    base_url: str,
    model: str,
    signal_family: str = "S3",
    noise_family: str = "N1",
    token_targets: list[int] = [500, 2000, 8000, 16000],
    n_instances: int = 20,
    max_tokens: int = 1024,
    output_dir: str = "grip/results",
) -> dict:
    """
    Cache-optimized sweep across context sizes.

    For each seed, generates a family of instances sharing a signal,
    then runs them in ascending order for cache reuse.
    """
    results = []
    n_cells = len(token_targets) + 1  # +1 for oracle
    total_calls = n_instances * n_cells
    done = 0

    for seed in range(n_instances):
        family = generate_instance_family(
            signal_family, noise_family, seed=seed,
            token_targets=token_targets,
        )

        # Run in order: oracle first, then ascending token targets
        for i, inst in enumerate(family):
            is_oracle = (i == 0)
            target = None if is_oracle else token_targets[i - 1]
            actual_tokens = count_message_tokens(inst.messages)
            label = "oracle" if is_oracle else f"{target}tok"

            done += 1
            print(f"[{done}/{total_calls}] seed={seed} {label} ({actual_tokens}tok) ...",
                  end=" ", flush=True)

            t0 = time.time()
            r = run_messages(
                inst.messages,
                base_url=base_url, model=model,
                temperature=0.0, max_tokens=max_tokens,
            )
            elapsed = time.time() - t0

            sr = score(r.output, inst.ground_truth, inst.engine_history)
            status = "OK" if sr.correct else f"FAIL({sr.failure_type})"

            prefill = r.prompt_eval_count or 0
            cache_info = f"prefill={prefill}" if prefill else ""
            print(f"{status} [{elapsed:.1f}s] {cache_info}")

            results.append({
                "signal_family": signal_family,
                "noise_family": None if is_oracle else noise_family,
                "seed": seed,
                "context_type": "oracle" if is_oracle else "full",
                "target_tokens": target,
                "actual_tokens": actual_tokens,
                "ground_truth": inst.ground_truth,
                "ground_truth_str": inst.ground_truth_str,
                "model_output": r.output,
                "correct": sr.correct,
                "failure_type": sr.failure_type,
                "signal_params": inst.signal_params,
                "model": r.model,
                "elapsed_s": elapsed,
                "prompt_eval_count": prefill,
                "eval_count": r.usage.get("completion_tokens", 0) if r.usage else 0,
            })

    # Save
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = out_path / f"context_sweep_{signal_family}x{noise_family}_{model.replace('/', '_').replace(':','_')}_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {filename}")

    _print_summary(results)
    return {"results": results, "filename": str(filename)}


def _print_summary(results: list[dict]) -> None:
    oracle = {"correct": 0, "total": 0}
    cells = defaultdict(lambda: {"correct": 0, "total": 0, "elapsed": []})

    for r in results:
        if r["context_type"] == "oracle":
            oracle["total"] += 1
            if r["correct"]:
                oracle["correct"] += 1
        else:
            key = r["target_tokens"]
            cells[key]["total"] += 1
            if r["correct"]:
                cells[key]["correct"] += 1
            cells[key]["elapsed"].append(r["elapsed_s"])

    oracle_acc = oracle["correct"] / oracle["total"] if oracle["total"] else 1.0

    print(f"\n{'='*60}")
    print(f"{'Tokens':>8} {'Accuracy':>10} {'N':>4}  {'Avg Time':>10}  {'vs Oracle'}")
    print(f"{'-'*60}")
    print(f"{'oracle':>8} {oracle_acc:>9.0%} {oracle['total']:>4}  {'—':>10}  {'ceiling'}")

    for target in sorted(cells.keys()):
        data = cells[target]
        n = data["total"]
        acc = data["correct"] / n if n else 0
        avg_time = sum(data["elapsed"]) / len(data["elapsed"]) if data["elapsed"] else 0
        delta = acc - oracle_acc
        delta_str = f"{delta:+.0%}" if delta != 0 else "same"
        print(f"{target:>8} {acc:>9.0%} {n:>4}  {avg_time:>9.1f}s  {delta_str}")

    failures = defaultdict(int)
    for r in results:
        if not r["correct"] and r["context_type"] == "full":
            failures[r["failure_type"]] += 1
    if failures:
        print(f"\nFailure types: {dict(failures)}")
