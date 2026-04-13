"""
GRIP mixed grammar degradation sweep.

Generates random SET + RULE IF + UNSET statements over 26 vars,
picks a random query variable, engine computes ground truth.
Incremental JSONL saves per C level.
"""

import random, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from grip.runner import run_messages
from grip.token_utils import count_tokens
from grip.engine import Engine

VARS = list('abcdefghijklmnopqrstuvwxyz')
VALUES = ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'white', 'black',
          'silver', 'gold', 'bronze', 'coral', 'teal', 'navy', 'ivory', 'crimson']

SYSTEM = '''You are a state-tracking engine. Process statements in order, then answer the QUERY.

- SET x = value — assign value to x (overwrites any previous value)
- UNSET x — remove x entirely  
- RULE IF condition THEN x = value — permanent rule that fires when condition is true
- Conditions: x = value, or multiple joined by AND
- When answering QUERY, apply all rules repeatedly until no values change
- If a variable was never set, was unset, or no rule produces its value: it has no value

QUERY x: respond with the current value of x, or NONE if x has no value.
Output ONLY the value or NONE, nothing else.'''

FEW_SHOT = [
    {'role': 'user', 'content': 'SET a = red\nSET b = blue\nSET a = green\nQUERY a'},
    {'role': 'assistant', 'content': 'green'},
    {'role': 'user', 'content': 'SET x = gold\nRULE IF x = gold THEN y = silver\nQUERY y'},
    {'role': 'assistant', 'content': 'silver'},
    {'role': 'user', 'content': 'SET a = red\nRULE IF a = red THEN b = blue\nUNSET a\nQUERY b'},
    {'role': 'assistant', 'content': 'NONE'},
]

OUT = Path('grip/results/mixed_grammar_sweep.jsonl')

def build_instance(n_stmts, seed, rule_rate=0.1, unset_rate=0.05):
    rng = random.Random(seed)
    lines = []
    for _ in range(n_stmts):
        r = rng.random()
        if r < unset_rate:
            lines.append(f'UNSET {rng.choice(VARS)}')
        elif r < unset_rate + rule_rate:
            lines.append(f'RULE IF {rng.choice(VARS)} = {rng.choice(VALUES)} THEN {rng.choice(VARS)} = {rng.choice(VALUES)}')
        else:
            lines.append(f'SET {rng.choice(VARS)} = {rng.choice(VALUES)}')

    engine = Engine()
    for line in lines:
        engine.execute(line)
    derived = engine.derived_state()
    query_var = rng.choice(VARS)
    expected = derived.get(query_var, 'NONE')
    lines.append(f'QUERY {query_var}')
    return lines, expected, query_var

def run_one(n, seed, base_url, model):
    lines, expected, qvar = build_instance(n, seed)
    program = '\n'.join(lines)
    messages = [{'role': 'system', 'content': SYSTEM}, *FEW_SHOT,
                {'role': 'user', 'content': program}]
    tok = count_tokens(program)
    for attempt in range(5):
        try:
            r = run_messages(messages, base_url=base_url, model=model,
                            temperature=0.0, max_tokens=64)
            answer = r.output.strip().lower()
            return {
                'C': n, 'seed': seed, 'tokens': tok,
                'correct': answer == expected.lower(),
                'answer': answer, 'expected': expected,
                'query_var': qvar, 'model': model,
            }
        except Exception as e:
            if '429' in str(e) or 'rate' in str(e).lower():
                time.sleep(5 * (attempt + 1))
            else:
                raise
    return {'C': n, 'seed': seed, 'tokens': tok,
            'correct': False, 'answer': 'ERROR', 'expected': expected,
            'query_var': qvar, 'model': model}

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='https://api.anthropic.com/v1')
    parser.add_argument('--model', default='claude-haiku-4-5-20251001')
    parser.add_argument('--trials', type=int, default=30)
    args = parser.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)

    # Load completed
    completed = set()
    if OUT.exists():
        with open(OUT) as f:
            for line in f:
                r = json.loads(line)
                if r['model'] == args.model:
                    completed.add((r['C'], r['seed']))

    C_vals = [10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000]
    N = args.trials
    total_new = sum(N - sum(1 for s in range(N) if (c, s) in completed) for c in C_vals)

    print(f'Mixed grammar sweep: {total_new} new calls, n={N}, model={args.model}')
    t0 = time.time()

    for c in C_vals:
        seeds = [s for s in range(N) if (c, s) not in completed]
        if not seeds:
            continue

        workers = 10 if c <= 1000 else 5 if c <= 5000 else 2
        c_results = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_one, c, s, args.base_url, args.model): s for s in seeds}
            for f in as_completed(futures):
                c_results.append(f.result())

        with open(OUT, 'a') as f:
            for r in c_results:
                f.write(json.dumps(r) + '\n')

        all_c = [r for r in c_results]
        # Also include previously completed
        if OUT.exists():
            with open(OUT) as f:
                for line in f:
                    r = json.loads(line)
                    if r['C'] == c and r['model'] == args.model and r['seed'] not in [x['seed'] for x in c_results]:
                        all_c.append(r)

        hits = sum(1 for r in all_c if r['correct'])
        elapsed = time.time() - t0
        detail = ''.join('.' if r['correct'] else 'X' for r in sorted(all_c, key=lambda x: x['seed']))
        print(f'  C={c:>5} ({all_c[0]["tokens"]:>6} tok): {hits:>2}/{len(all_c)} = {hits/len(all_c):>4.0%}  {detail}  [{elapsed:.0f}s]', flush=True)

    # Final summary
    results = []
    with open(OUT) as f:
        for line in f:
            r = json.loads(line)
            if r['model'] == args.model:
                results.append(r)

    print(f'\n{"C":>7} {"Tok":>7} {"Acc":>6} {"N":>4}')
    print('-' * 30)
    for c in C_vals:
        cell = [r for r in results if r['C'] == c]
        if cell:
            acc = sum(r['correct'] for r in cell) / len(cell)
            print(f'{c:>7} {cell[0]["tokens"]:>7} {acc:>5.0%} {len(cell):>4}')

    print(f'\nSaved to {OUT}')

if __name__ == '__main__':
    main()
