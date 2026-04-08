"""
GRIP Benchmark — CLI entry point.

Usage:
    # Smoke test (no model needed — just validates generation + scoring)
    python main.py smoke

    # Run a sweep against a local model
    python main.py sweep --base-url http://localhost:11434/v1 --model qwen3.5:9b

    # Run a single instance and print the conversation
    python main.py show --complexity moderate --seed 42
"""

import argparse
import json
import sys

from grip.generator import generate_instance
from grip.filler import make_filler_fn
from grip.scorer import score


def cmd_smoke(args):
    """Validate generation + scoring pipeline without a model."""
    print("=== GRIP Smoke Test ===\n")

    for complexity in ["trivial", "simple", "moderate", "hard"]:
        filler_fn = make_filler_fn(target_pairs=1)
        inst = generate_instance(complexity, seed=42, filler_fn=filler_fn)

        print(f"[{complexity.upper()}]")
        print(f"  Operations: {inst.operations_applied}")
        print(f"  Oracle messages: {len(inst.oracle_messages)}")
        print(f"  Full messages: {len(inst.messages)}")
        print(f"  Ground truth: {inst.ground_truth}")
        print(f"  Eval checkpoints: {len(inst.eval_checkpoints)}")

        # Test scorer with correct answer
        r = score(inst.ground_truth, inst.ground_truth, inst.version_history)
        assert r.correct, f"Scorer failed on correct answer for {complexity}"

        # Test scorer with garbage
        r = score("GARBAGE", inst.ground_truth, inst.version_history)
        assert not r.correct, f"Scorer accepted garbage for {complexity}"
        assert r.failure_type == "hallucination"

        print(f"  Scorer: PASS")
        print()

    print("All smoke tests passed!")


def cmd_show(args):
    """Show a generated instance's conversation."""
    filler_fn = make_filler_fn(target_pairs=args.filler_pairs) if args.filler else None
    inst = generate_instance(args.complexity, seed=args.seed, filler_fn=filler_fn)

    context = "full" if args.filler else "oracle"
    messages = inst.messages if args.filler else inst.oracle_messages

    print(f"=== {args.complexity.upper()} (seed={args.seed}, {context}) ===")
    print(f"Ground truth: {inst.ground_truth}\n")

    for msg in messages:
        role = msg["role"].upper()
        content = msg["content"]
        if role == "SYSTEM":
            print(f"[SYSTEM] {content[:80]}...")
        else:
            # Truncate long filler
            if len(content) > 200:
                content = content[:200] + "..."
            print(f"[{role}] {content}")
    print()

    print(f"Expected answer: {inst.ground_truth}")
    print(f"Version history:")
    for snap in inst.version_history:
        print(f"  step {snap.step} (T{snap.tier} {snap.operation_name}): "
              f"output={snap.output_for_query}")


def cmd_context_sweep(args):
    """Run a context utilization sweep."""
    from grip.context_sweep import run_context_sweep

    token_targets = [int(t) for t in args.tokens.split(",")]
    result = run_context_sweep(
        base_url=args.base_url,
        model=args.model,
        complexity=args.complexity,
        token_targets=token_targets,
        n_instances=args.n,
    )

    # Generate visualization if matplotlib available
    try:
        from grip.visualize import plot_falloff, plot_falloff_text
        plot_falloff_text(result["filename"])
        plot_falloff(result["filename"], "grip_falloff.png")
    except ImportError:
        print("Install matplotlib for PNG output: pip install matplotlib")


def cmd_sweep(args):
    """Run a sweep against a model."""
    from grip.sweep import run_sweep

    complexities = args.complexities.split(",")
    run_sweep(
        base_url=args.base_url,
        model=args.model,
        complexities=complexities,
        n_instances=args.n,
        filler_pairs=args.filler_pairs,
        run_oracle=not args.no_oracle,
    )


def main():
    parser = argparse.ArgumentParser(description="GRIP Benchmark")
    sub = parser.add_subparsers(dest="command")

    # smoke
    sub.add_parser("smoke", help="Run smoke tests (no model needed)")

    # show
    show_p = sub.add_parser("show", help="Show a generated instance")
    show_p.add_argument("--complexity", default="moderate",
                        choices=["trivial", "simple", "moderate", "hard"])
    show_p.add_argument("--seed", type=int, default=42)
    show_p.add_argument("--filler", action="store_true",
                        help="Include filler in output")
    show_p.add_argument("--filler-pairs", type=int, default=2)

    # sweep
    sweep_p = sub.add_parser("sweep", help="Run a sweep against a model")
    sweep_p.add_argument("--base-url", required=True,
                         help="Model server URL (e.g. http://localhost:11434/v1)")
    sweep_p.add_argument("--model", required=True,
                         help="Model name (e.g. qwen3.5:9b)")
    sweep_p.add_argument("--complexities", default="trivial,simple,moderate",
                         help="Comma-separated complexity levels")
    sweep_p.add_argument("--n", type=int, default=5,
                         help="Instances per complexity level")
    sweep_p.add_argument("--filler-pairs", type=int, default=2,
                         help="Filler conversation pairs per insertion point")
    sweep_p.add_argument("--no-oracle", action="store_true",
                         help="Skip oracle context runs")

    # context-sweep
    ctx_p = sub.add_parser("context-sweep",
                           help="Sweep across context sizes for falloff graph")
    ctx_p.add_argument("--base-url", required=True)
    ctx_p.add_argument("--model", required=True)
    ctx_p.add_argument("--complexity", default="moderate",
                       choices=["trivial", "simple", "moderate", "hard"])
    ctx_p.add_argument("--tokens", default="500,1000,2000,4000,8000,16000",
                       help="Comma-separated token targets")
    ctx_p.add_argument("--n", type=int, default=20)

    args = parser.parse_args()

    if args.command == "smoke":
        cmd_smoke(args)
    elif args.command == "show":
        cmd_show(args)
    elif args.command == "sweep":
        cmd_sweep(args)
    elif args.command == "context-sweep":
        cmd_context_sweep(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
