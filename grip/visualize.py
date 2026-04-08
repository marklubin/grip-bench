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

    Produces:
    - Line chart with oracle as flat ceiling
    - Each placement strategy as a separate line
    - Error bars or point markers for individual runs
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    with open(results_file) as f:
        results = json.load(f)

    # Aggregate by (target_tokens, placement)
    oracle_data = {"correct": 0, "total": 0, "tokens": []}
    cells = defaultdict(lambda: {"correct": 0, "total": 0, "tokens": []})

    for r in results:
        if r["context_type"] == "oracle":
            oracle_data["total"] += 1
            if r["correct"]:
                oracle_data["correct"] += 1
            oracle_data["tokens"].append(r["actual_tokens"])
        else:
            key = (r["target_tokens"], r["placement"])
            cells[key]["total"] += 1
            if r["correct"]:
                cells[key]["correct"] += 1
            cells[key]["tokens"].append(r["actual_tokens"])

    oracle_acc = oracle_data["correct"] / oracle_data["total"] if oracle_data["total"] else 1.0
    oracle_avg_tokens = sum(oracle_data["tokens"]) / len(oracle_data["tokens"]) if oracle_data["tokens"] else 0

    # Group by placement
    placements = sorted(set(p for (_, p) in cells.keys()))

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Oracle ceiling line
    all_token_targets = sorted(set(t for (t, _) in cells.keys()))
    ax.axhline(y=oracle_acc * 100, color="green", linestyle="--", linewidth=2,
               label=f"Oracle ({oracle_acc:.0%}, ~{oracle_avg_tokens:.0f} tokens)")

    # Plot each placement
    colors = {"spread": "#2196F3", "early": "#FF9800", "late": "#E91E63"}
    markers = {"spread": "o", "early": "s", "late": "D"}

    for placement in placements:
        token_targets = []
        accuracies = []
        ns = []

        for target in all_token_targets:
            key = (target, placement)
            if key in cells:
                data = cells[key]
                acc = data["correct"] / data["total"] * 100 if data["total"] else 0
                token_targets.append(target)
                accuracies.append(acc)
                ns.append(data["total"])

        color = colors.get(placement, "#666666")
        marker = markers.get(placement, "o")
        ax.plot(token_targets, accuracies,
                color=color, marker=marker, linewidth=2, markersize=8,
                label=f"{placement} (n={ns[0] if ns else '?'}/cell)")

    # Formatting
    ax.set_xlabel("Context Size (tokens)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)

    complexity = results[0]["complexity"] if results else "?"
    model = results[0].get("model", "?") if results else "?"
    ax.set_title(f"GRIP Falloff: {model}\n{complexity} complexity — accuracy vs context size",
                 fontsize=13)

    ax.set_ylim(-5, 105)
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_token_targets)
    ax.set_xticklabels([f"{t//1000}K" if t >= 1000 else str(t)
                        for t in all_token_targets])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc="lower left")

    # Annotate the GRIP threshold (where full-context drops below oracle)
    for placement in placements:
        for target in all_token_targets:
            key = (target, placement)
            if key in cells:
                data = cells[key]
                acc = data["correct"] / data["total"] if data["total"] else 0
                if acc < oracle_acc:
                    ax.axvline(x=target, color=colors.get(placement, "#666"),
                               linestyle=":", alpha=0.4)
                    break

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
        if r["context_type"] == "oracle":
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
