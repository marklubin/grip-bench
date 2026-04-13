# GRIP

**Grounded Interpreter Persistence** — a benchmark for LLM working memory under context pressure.

Most long-context benchmarks measure *retrieval*: can the model find a fact buried in a long prompt? GRIP instead measures *executable state tracking*: can the model maintain a coherent picture of a mutable program state as statements accumulate? This is a harder regime because every intermediate step can invalidate earlier conclusions, and the compressed representation of the task is itself nontrivial.

## The task

A tiny DSL over 26 variables and 16 possible values, interpreted by a deterministic engine with fixed-point rule evaluation:

```
SET a = red                          # assign
SET a = blue                         # overwrite
RULE IF a = blue THEN b = gold       # persistent derivation rule
UNSET a                              # invalidate (also invalidates derived b)
QUERY b
```

Given a program of `C` statements, the model must report the current value of a randomly chosen query variable, or `NONE` if it has no value. Ground truth is computed by `grip/engine.py`.

Three burdens stack on the model:

1. **Overwrite tracking** — SET can clobber prior SETs.
2. **Rule evaluation** — derived state must be recomputed to a fixed point.
3. **Temporal invalidation** — UNSET can break the premise of a derivation made earlier.

## Headline result (Claude Haiku 4.5, n=100 per cell)

| Context | Accuracy | Tokens |
|---|---|---|
| ≤50 stmts | 100% | ~270 |
| 200 stmts | 91% | ~1.1K |
| 500 stmts | 79% | ~2.7K |
| 1000 stmts | 48% | ~5.4K |
| 2000 stmts | 26% | ~10.9K |
| 5000 stmts | 5% | ~27K |

Clean, monotonic degradation well inside the model's nominal context window. See `grip/results/mixed_grammar_curve.png` and `grip/results/mixed_grammar_sweep.jsonl` (1,600 trials).

The degradation is not a length effect alone: a SET-only variant on the same token budget degrades noticeably slower (`grip/results/full_sweep.jsonl`).

## Repo layout

```
grip/
  engine.py          deterministic DSL interpreter with fixed-point rule evaluation
  generator.py       random program generator
  compressor.py      oracle / drop / substitute compressor baselines
  runner.py          Anthropic / OpenAI-compatible API driver
  scorer.py          trial scoring
  sweep.py           generic sweep harness
  visualize.py       plotting helpers
  results/           sweep outputs (JSONL) and plots (PNG)

mixed_grammar_sweep.py    main degradation sweep (SET + RULE + UNSET)
sweep_runner.py           SET-only T×P×C sweep
compression_sweep.py      stochastic compressor baseline

plan.md                next experiments and research plan
rule_dsl_spec.md       DSL grammar and engine semantics
```

## Running a sweep

```bash
uv sync
export ANTHROPIC_API_KEY=sk-ant-...
uv run python mixed_grammar_sweep.py --model claude-haiku-4-5-20251001 --trials 30
```

Results append to `grip/results/mixed_grammar_sweep.jsonl`. Re-running skips any `(C, seed)` pairs already present, so sweeps resume cleanly after interruption.

## Why this matters

GRIP is designed for studying the **stuffing vs. compression** tradeoff. If single-shot stuffing degrades at `N` statements, can rolling compression with a window `W < N` do better by paying many small accuracy costs instead of one large one? The degradation curve gives a per-window accuracy function `a(W)` that makes this tradeoff quantitative. See `plan.md` for the compaction-window protocol and the multi-model comparison plan.

## Related work

- FLenQA — https://arxiv.org/abs/2402.14848
- RULER — https://arxiv.org/abs/2404.06654
- BABILong — https://arxiv.org/abs/2406.10149
- Context Length Alone — https://arxiv.org/abs/2510.05381
- Lost in the Middle — https://arxiv.org/abs/2307.03172
- Chroma Context Rot — https://trychroma.com/research/context-rot
