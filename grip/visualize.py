"""
Visualization for GRIP benchmark results.

Generates falloff graphs: accuracy vs context size.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def plot_falloff(results_file: str, output_file: str = "grip_falloff.png"):
    """
    Plot accuracy vs context size from a context sweep results file.

    Produces a line chart with oracle as flat ceiling.
    Groups by signal_family and/or noise_family if present.
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    with open(results_file) as f:
        results = json.load(f)

    oracle_data = {"correct": 0, "total": 0}
    cells = defaultdict(lambda: {"correct": 0, "total": 0})

    for r in results:
        if r.get("context_type") == "oracle" or r.get("noise_family") is None:
            oracle_data["total"] += 1
            if r["correct"]:
                oracle_data["correct"] += 1
        else:
            key = r["target_tokens"]
            cells[key]["total"] += 1
            if r["correct"]:
                cells[key]["correct"] += 1

    oracle_acc = oracle_data["correct"] / oracle_data["total"] if oracle_data["total"] else 1.0

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    all_targets = sorted(cells.keys())
    ax.axhline(y=oracle_acc * 100, color="green", linestyle="--", linewidth=2,
               label=f"Oracle ({oracle_acc:.0%})")

    targets = []
    accuracies = []
    for target in all_targets:
        data = cells[target]
        acc = data["correct"] / data["total"] * 100 if data["total"] else 0
        targets.append(target)
        accuracies.append(acc)

    ax.plot(targets, accuracies, color="#2196F3", marker="o",
            linewidth=2, markersize=8, label="Full context")

    ax.set_xlabel("Context Size (tokens)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)

    signal = results[0].get("signal_family", "?") if results else "?"
    noise = results[0].get("noise_family", "?") if results else "?"
    model = results[0].get("model", "?") if results else "?"
    ax.set_title(f"GRIP Falloff: {model}\n{signal} x {noise}", fontsize=13)

    ax.set_ylim(-5, 105)
    if all_targets:
        ax.set_xscale("log", base=2)
        ax.set_xticks(all_targets)
        ax.set_xticklabels([f"{t//1000}K" if t >= 1000 else str(t)
                            for t in all_targets])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc="lower left")

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    print(f"Saved falloff graph to {output_file}")


def plot_falloff_text(results_file: str):
    """Print an ASCII falloff chart for terminal use."""
    with open(results_file) as f:
        results = json.load(f)

    oracle_data = {"correct": 0, "total": 0}
    cells = defaultdict(lambda: {"correct": 0, "total": 0})

    for r in results:
        if r.get("context_type") == "oracle" or r.get("noise_family") is None:
            oracle_data["total"] += 1
            if r["correct"]:
                oracle_data["correct"] += 1
        else:
            key = r["target_tokens"]
            cells[key]["total"] += 1
            if r["correct"]:
                cells[key]["correct"] += 1

    oracle_acc = oracle_data["correct"] / oracle_data["total"] if oracle_data["total"] else 1.0

    print(f"\n{'Tokens':>8}  {'Accuracy':>8}  {'Bar'}")
    print(f"{'oracle':>8}  {oracle_acc:>7.0%}  {'█' * int(oracle_acc * 40)}  ← ceiling")

    for target in sorted(cells.keys()):
        data = cells[target]
        acc = data["correct"] / data["total"] if data["total"] else 0
        bar = "█" * int(acc * 40)
        gap = f" ({acc - oracle_acc:+.0%})" if acc < oracle_acc else ""
        print(f"{target:>8}  {acc:>7.0%}  {bar}{gap}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m grip.visualize <results.json> [output.png]")
        sys.exit(1)

    results_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "grip_falloff.png"

    plot_falloff_text(results_file)
    try:
        plot_falloff(results_file, output_file)
    except ImportError:
        print("matplotlib not installed — skipping PNG generation")
