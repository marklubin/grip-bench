"""
GRIP compression sweep.

Runs oracle, drop, and substitute compressors against a model.
Saves results incrementally as JSONL.
"""

import random, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from grip.compressor import compute_oracle_state, oracle_prompt, drop_prompt, substitute_prompt, VARS, VALUES
from grip.runner import run_messages
from grip.token_utils import count_tokens

TARGET = 'q'

SYSTEM = '''You are a state-tracking engine. You will receive a sequence of SET statements that assign values to single-letter variables (a-z). Variables can be reassigned multiple times. Only the last assignment counts.

When you see QUERY, respond with the current value of the requested variable. Output ONLY the value, nothing else.'''

FEW_SHOT = [
    {'role': 'user', 'content': 'SET a = red\nSET b = blue\nSET a = green\nQUERY a'},
    {'role': 'assistant', 'content': 'green'},
    {'role': 'user', 'content': 'SET x = gold\nSET y = gold\nSET x = silver\nSET z = gold\nQUERY x'},
    {'role': 'assistant', 'content': 'silver'},
]

OUT = Path('grip/results/compression_sweep.jsonl')


def build_stuffing_instance(n_stmts, t_rate, p, seed):
    """Build a raw stuffing instance and return (lines, oracle_state, expected_val)."""
    rng = random.Random(seed)
    cutoff = int(n_stmts * p)
    lines = []
    last_q = None
    for i in range(n_stmts):
        if rng.random() < t_rate and i <= cutoff:
            val = rng.choice(VALUES)
            lines.append(f'SET {TARGET} = {val}')
            last_q = val
        else:
            var = rng.choice([v for v in VARS if v != TARGET])
            lines.append(f'SET {var} = {rng.choice(VALUES)}')
    if last_q is None:
        pos = rng.randint(0, max(0, cutoff - 1))
        val = rng.choice(VALUES)
        lines[pos] = f'SET {TARGET} = {val}'
        last_q = val
    state = compute_oracle_state(lines)
    return lines, state, last_q


def run_prompt(prompt_lines, expected, base_url, model):
    """Run a prompt and check correctness."""
    program = '\n'.join(prompt_lines)
    messages = [{'role': 'system', 'content': SYSTEM}, *FEW_SHOT,
                {'role': 'user', 'content': program}]
    tok = count_tokens(program)

    for attempt in range(5):
        try:
            r = run_messages(messages, base_url=base_url, model=model,
                            temperature=0.0, max_tokens=64)
            answer = r.output.strip().lower()
            return tok, answer == expected, answer
        except Exception as e:
            if '429' in str(e) or 'rate' in str(e).lower():
                time.sleep(5 * (attempt + 1))
            else:
                raise
    return tok, False, 'ERROR'


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='https://api.anthropic.com/v1')
    parser.add_argument('--model', default='claude-haiku-4-5-20251001')
    parser.add_argument('--trials', type=int, default=5)
    args = parser.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results to avoid re-running
    existing = set()
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                r = json.loads(line)
                existing.add((r['compressor'], r.get('rate', 0), r['seed'], r['model']))

    N_TRIALS = args.trials
    rates = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]

    # Use a fixed stuffing instance for computing oracle state
    # C=1000, T=0.04, P=0.5 — a mid-difficulty config
    C, T, P = 1000, 0.04, 0.5

    tasks = []

    # Oracle: just one rate (0.0)
    for seed in range(N_TRIALS):
        key = ('oracle', 0.0, seed, args.model)
        if key not in existing:
            tasks.append(('oracle', 0.0, seed))

    # Drop compressor
    for p_d in rates:
        for seed in range(N_TRIALS):
            key = ('drop', p_d, seed, args.model)
            if key not in existing:
                tasks.append(('drop', p_d, seed))

    # Substitute compressor
    for p_s in rates:
        for seed in range(N_TRIALS):
            key = ('substitute', p_s, seed, args.model)
            if key not in existing:
                tasks.append(('substitute', p_s, seed))

    print(f'Compression sweep: {len(tasks)} calls on {args.model}')
    t0 = time.time()

    def run_one(compressor, rate, seed):
        lines, state, expected = build_stuffing_instance(C, T, P, seed)
        comp_rng = random.Random(seed * 1000 + int(rate * 100))

        if compressor == 'oracle':
            prompt = oracle_prompt(state, TARGET)
        elif compressor == 'drop':
            prompt = drop_prompt(state, TARGET, rate, comp_rng)
        elif compressor == 'substitute':
            prompt = substitute_prompt(state, TARGET, rate, comp_rng)

        tok, correct, answer = run_prompt(prompt, expected, args.base_url, args.model)
        return {
            'compressor': compressor, 'rate': rate, 'seed': seed,
            'tokens': tok, 'correct': correct, 'answer': answer,
            'expected': expected, 'model': args.model,
            'n_lines': len(prompt) - 1,  # exclude QUERY line
        }

    results = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(run_one, *t): t for t in tasks}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            # Flush immediately
            with open(OUT, 'a') as f:
                f.write(json.dumps(result) + '\n')

    elapsed = time.time() - t0
    print(f'Completed {len(results)} calls in {elapsed:.0f}s')

    # Print summary
    from collections import defaultdict
    all_results = []
    with open(OUT) as f:
        for line in f:
            r = json.loads(line)
            if r['model'] == args.model:
                all_results.append(r)

    cells = defaultdict(list)
    for r in all_results:
        cells[(r['compressor'], r['rate'])].append(r['correct'])

    print(f'\n{"Compressor":>12} {"Rate":>6} {"Acc":>6} {"N":>4}')
    print('-' * 35)
    for comp in ['oracle', 'drop', 'substitute']:
        for rate in [0.0] + rates:
            key = (comp, rate)
            if key in cells:
                data = cells[key]
                acc = sum(data) / len(data)
                print(f'{comp:>12} {rate:>5.0%} {acc:>5.0%} {len(data):>4}')
        print()


if __name__ == '__main__':
    main()
