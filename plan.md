# GRIP: Executable State Tracking Under Context Pressure

## Core Result

We have a clean, monotonic degradation curve for executable state tracking on Claude Haiku 4.5. The task mixes SET (85%), RULE IF (10%), and UNSET (5%) over 26 shared variables with 16 possible values. Ground truth is computed by a deterministic interpreter with fixed-point rule evaluation.

| Context | Accuracy (n=100) |
|---|---|
| ≤50 stmts (~270 tok) | 100% |
| 200 stmts (~1.1K tok) | 91% |
| 500 stmts (~2.7K tok) | 79% |
| 1000 stmts (~5.4K tok) | 48% |
| 2000 stmts (~10.9K tok) | 26% |
| 5000 stmts (~27K tok) | 5% |

The degradation is not just about prompt length. Three burdens stack: explicit overwrite tracking, rule evaluation over derived state, and temporal invalidation via UNSET. The model must maintain coherent executable state, not just recover a literal fact.

## Why This Matters

The compressed representation for this task is nontrivial. Unlike SET-only (where compression = 26 latest values), the mixed grammar requires the compressor to:
- Track which rules are active
- Evaluate which rules fire given current explicit state
- Propagate derived values through chains
- Recognize when UNSETs invalidate derived state

This makes compression itself a reasoning problem, which is exactly what we need to study the stuffing-vs-compression tradeoff in a meaningful regime.

## Immediate Next Steps

### 1. Compaction Window Experiment

Use the degradation curve as a per-window accuracy function a(W). Model rolling compression:

- Process W statements → model evaluates state (with accuracy a(W))
- Carry the compressed state forward as the "memory" prefix
- Process next W statements with the compressed prefix
- Repeat k = N/W times

The question: for a given total trajectory length N, what window size W minimizes total error?

**Protocol:**
- Pick a total trajectory of N=2000 statements
- For each window W in [50, 100, 200, 500, 1000, 2000]:
  - k = N/W compression rounds
  - After each round: present the model with the current trajectory slice, ask it to output the final state of all 26 variables
  - Use that output as the prefix for the next slice
  - After all rounds: query a random variable, compare to engine ground truth
- Compare against single-shot stuffing (W=N=2000, accuracy=26%)
- A window of W=100 has 94% per-round accuracy. Over k=20 rounds, compounded accuracy is... what? Better or worse than 26%?

**What this tests:** Whether imperfect incremental compression (many small accurate windows) beats single-shot stuffing (one large inaccurate window). The answer depends on whether errors compound multiplicatively or whether later correct observations can correct earlier errors.

### 2. Factor Ablation

The degradation curve combines three burdens. To understand which dominates:
- **SET-only** (no rules, no unsets): already measured, degrades slower
- **SET + RULE only** (no unsets): isolates rule evaluation burden
- **SET + UNSET only** (no rules): isolates invalidation burden
- **Full mix**: the current curve

Run each variant at n=30 across the same C values. Compare the curves.

### 3. Multi-Model Comparison

Run the full-grammar sweep on 2-3 additional models to see how the curve shape varies with capability:
- **GPT-4.1-nano** (~$3): cheap, tests whether OpenAI models show the same shape
- **DeepSeek V3** (~$9): strong open-weight competitor
- **One frontier model** (GPT-5-mini or Gemini 2.5 Pro): tests whether the curve shifts right with capability or changes shape entirely

The hypothesis: stronger models shift the curve right (higher N before degradation) but the shape is universal. If true, a single model's curve predicts N* for that model across all compression strategies.

### 4. Formal Compression Crossover (Full Grammar)

Once we have compaction window data:
- Plot single-shot stuffing accuracy vs rolling compression accuracy across N
- Find the crossover N* for each window size W
- This is the "real" compression crossover — not a contrived stochastic simulation, but an empirically measured comparison of two prompting strategies on the same task

## What We Are NOT Doing Yet

- Natural language compression (LLM summarizer). Requires designing the summarization prompt and evaluating summary quality — a separate research track.
- Hybrid memory (compressed old + raw recent). Requires the compaction window experiment to work first.
- Multi-variable queries (ask about multiple variables simultaneously). Would increase state-tracking demand but adds evaluation complexity.
- Scaling the variable/value space (100+ variables, structured values). Future extension once the 26-variable regime is fully characterized.

## Files

- `grip/results/mixed_grammar_sweep.jsonl` — 1,600 trial degradation data
- `grip/results/full_sweep.jsonl` — 1,625 trial SET-only T×P×C data
- `grip/results/compression_sweep.jsonl` — 85 trial stochastic compressor data
- `mixed_grammar_sweep.py` — degradation sweep runner
- `sweep_runner.py` — SET-only T×P×C sweep runner
- `compression_sweep.py` — compressor experiment runner
- `grip/engine.py` — deterministic DSL interpreter
- `grip/compressor.py` — oracle/drop/substitute compressor implementations

## References
- FLenQA: arxiv.org/abs/2402.14848
- RULER: arxiv.org/abs/2404.06654
- BABILong: arxiv.org/abs/2406.10149
- Context Length Alone: arxiv.org/abs/2510.05381
- Lost in the Middle: arxiv.org/abs/2307.03172
- Chroma Context Rot: trychroma.com/research/context-rot
