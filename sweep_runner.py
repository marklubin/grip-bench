"""
GRIP sweep runner with incremental saves.

Writes results after each C level completes. Safe to interrupt —
resumes from last completed C on restart.
"""

import random, json, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from grip.runner import run_messages
from grip.token_utils import count_tokens

VARS = list('abcdefghijklmnopqrstuvwxyz')
VALUES = ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'white', 'black',
          'silver', 'gold', 'bronze', 'coral', 'teal', 'navy', 'ivory', 'crimson']
TARGET = 'q'

SYSTEM = '''You are a state-tracking engine. You will receive a sequence of SET statements that assign values to single-letter variables (a-z). Variables can be reassigned multiple times. Only the last assignment counts.

When you see QUERY, respond with the current value of the requested variable. Output ONLY the value, nothing else.'''

FEW_SHOT = [
    {'role': 'user', 'content': 'SET a = red\nSET b = blue\nSET a = green\nQUERY a'},
    {'role': 'assistant', 'content': 'green'},
    {'role': 'user', 'content': 'SET x = gold\nSET y = gold\nSET x = silver\nSET z = gold\nQUERY x'},
    {'role': 'assistant', 'content': 'silver'},
]

OUT = Path('grip/results/full_sweep.jsonl')

C_vals = [100, 150, 200, 250, 300, 350, 400, 450, 500, 1000, 5000, 10000, 30000]
T_rates = [0.004, 0.01, 0.04, 0.1, 0.2]
P_vals = [0.95, 0.75, 0.50, 0.25, 0.05]
N_TRIALS = 5
MAX_TOKENS = 195000


def build(c, t_rate, p, seed):
    rng = random.Random(seed)
    cutoff = int(c * p)
    lines = []
    last_q = None
    q_count = 0
    last_q_pos = None
    for i in range(c):
        if rng.random() < t_rate and i <= cutoff:
            val = rng.choice(VALUES)
            lines.append(f'SET {TARGET} = {val}')
            last_q = val
            last_q_pos = i
            q_count += 1
        else:
            var = rng.choice([v for v in VARS if v != TARGET])
            lines.append(f'SET {var} = {rng.choice(VALUES)}')
    if last_q is None:
        pos = rng.randint(0, max(0, cutoff - 1))
        val = rng.choice(VALUES)
        lines[pos] = f'SET {TARGET} = {val}'
        last_q = val
        last_q_pos = pos
        q_count = 1
    lines.append(f'QUERY {TARGET}')
    return lines, last_q, q_count, last_q_pos


def run_one(c, t, p, seed):
    lines, expected, q_count, q_pos = build(c, t, p, seed)
    program = '\n'.join(lines)
    tok = count_tokens(program)
    if tok > MAX_TOKENS:
        return {
            'C': c, 'T': t, 'P': p, 'seed': seed, 'tokens': tok,
            'correct': None, 'answer': 'SKIP', 'expected': expected,
            'q_count': q_count, 'q_last_frac': round(q_pos / c, 3) if q_pos else None,
        }
    messages = [{'role': 'system', 'content': SYSTEM}, *FEW_SHOT,
                {'role': 'user', 'content': program}]
    for attempt in range(5):
        try:
            r = run_messages(messages, base_url='https://api.anthropic.com/v1',
                            model='claude-haiku-4-5-20251001',
                            temperature=0.0, max_tokens=16)
            answer = r.output.strip().lower()
            return {
                'C': c, 'T': t, 'P': p, 'seed': seed, 'tokens': tok,
                'correct': answer == expected, 'answer': answer, 'expected': expected,
                'q_count': q_count, 'q_last_frac': round(q_pos / c, 3) if q_pos else None,
            }
        except Exception as e:
            if '429' in str(e) or 'rate' in str(e).lower():
                time.sleep(5 * (attempt + 1))
            else:
                raise
    return {
        'C': c, 'T': t, 'P': p, 'seed': seed, 'tokens': tok,
        'correct': None, 'answer': 'ERROR', 'expected': expected,
        'q_count': q_count, 'q_last_frac': None,
    }


def load_completed():
    """Load already-completed C values from the JSONL file."""
    if not OUT.exists():
        return set(), []
    results = []
    completed_c = set()
    with open(OUT) as f:
        for line in f:
            r = json.loads(line)
            results.append(r)
            completed_c.add(r['C'])
    return completed_c, results


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    completed_c, existing = load_completed()

    if completed_c:
        print(f'Resuming — already have C={sorted(completed_c)}')

    total_new = sum(
        len(T_rates) * len(P_vals) * N_TRIALS
        for c in C_vals if c not in completed_c
    )
    print(f'Remaining calls: {total_new}')
    t0 = time.time()
    done = 0

    for c in C_vals:
        if c in completed_c:
            continue

        tasks = [(c, t, p, s) for t in T_rates for p in P_vals for s in range(N_TRIALS)]
        workers = 10 if c <= 1000 else 5 if c <= 10000 else 2
        c_results = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_one, *t): t for t in tasks}
            for future in as_completed(futures):
                result = future.result()
                c_results.append(result)
                done += 1

        # Flush this C level to disk immediately
        with open(OUT, 'a') as f:
            for r in c_results:
                f.write(json.dumps(r) + '\n')

        valid = [r for r in c_results if r['correct'] is not None]
        n_correct = sum(1 for r in valid if r['correct'])
        elapsed = time.time() - t0
        print(f'  C={c:>6}: {n_correct}/{len(valid)} correct '
              f'({done}/{total_new} done, {elapsed:.0f}s) [SAVED]', flush=True)

    # Print summary
    all_results = existing + [r for c in C_vals if c not in completed_c
                               for r in [] ]  # already flushed
    # Re-read everything
    _, all_results = load_completed()

    from collections import defaultdict
    cells = defaultdict(list)
    for r in all_results:
        if r['correct'] is not None:
            cells[(r['C'], r['T'], r['P'])].append(r['correct'])

    for c in C_vals:
        print(f'\n=== C={c} ===')
        t_labels = [f'T={t}' for t in T_rates]
        print(f'        {" ".join(f"{l:>7}" for l in t_labels)}')
        for p in P_vals:
            row = f'P={p:<4.0%}  '
            for t in T_rates:
                data = cells.get((c, t, p), [])
                if data:
                    hits = sum(data)
                    row += f' {hits}/{len(data)}   '
                else:
                    row += f'  -     '
            print(row)

    print(f'\nAll results in {OUT}')


if __name__ == '__main__':
    main()
