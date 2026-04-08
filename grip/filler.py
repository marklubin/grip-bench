"""
Adversarial filler generation for GRIP benchmark.

Filler is topically adjacent conversation that creates false signal —
debugging similar code, discussing similar patterns, defining functions
with the same names in different contexts.

v1: Template-based. Parameterized with confusable names/values.
"""

from __future__ import annotations

import random

# ── Filler templates ─────────────────────────────────────────────
# Each template is a list of (role, content) pairs forming a mini
# conversation. Placeholders: {fn}, {fn2}, {var}, {val}, {val2}

TEMPLATES = [
    # 1. Debugging a different function with same name
    [
        ("user", "I'm getting a weird bug in my other project — {fn} is returning {val} when I expect {val2}. Any idea what's going on?"),
        ("assistant", "Hard to say without seeing the code. Could be an off-by-one or a type coercion issue. What does {fn} look like in that project?"),
        ("user", "In that project {fn} takes a list and returns the sum divided by the length. But for empty lists it's crashing."),
        ("assistant", "You need a guard for empty lists — return 0 or raise a ValueError before dividing."),
    ],
    # 2. Code review of similar but different code
    [
        ("user", "Can you review this approach? I have {fn} that squares its input, then {fn2} that takes the result and adds {val}."),
        ("assistant", "That composition looks fine. Just make sure {fn2} handles negative inputs from {fn} if that's possible."),
        ("user", "Good point. I should add a check in {fn2} for that."),
        ("assistant", "A simple max(0, x) guard would work if negative values don't make sense in your domain."),
    ],
    # 3. Discussing state management patterns
    [
        ("user", "In a different module I'm using a global {var} to track how many times {fn} gets called. Is that a code smell?"),
        ("assistant", "Global mutable state is generally frowned upon. Consider wrapping it in a class or using a closure. But for quick scripts it's fine."),
        ("user", "Yeah this is just a prototype. The {var} resets every time the module reloads anyway."),
        ("assistant", "For a prototype that's perfectly reasonable. Just don't let it leak into production."),
    ],
    # 4. Refactoring discussion
    [
        ("user", "I'm thinking of renaming {fn} to something more descriptive in my utility library. Maybe {fn2}_processor?"),
        ("assistant", "That's a good idea for clarity. Just make sure you update all call sites. A find-and-replace should catch most of them."),
        ("user", "There are about {val} call sites. I'll do it in a separate PR."),
        ("assistant", "Smart to isolate the rename. Easier to review and revert if needed."),
    ],
    # 5. Discussing similar function behavior
    [
        ("user", "Quick question — if {fn} returns {val} for positive inputs and {val2} for negative inputs, what should it return for zero?"),
        ("assistant", "Depends on your convention. Zero is often treated as non-negative, so returning {val} would be consistent with most math libraries."),
        ("user", "Makes sense. I'll have it return {val} for zero too."),
        ("assistant", "Good choice. Consistent boundary behavior makes testing easier."),
    ],
    # 6. Debugging composition issues
    [
        ("user", "I have {fn} calling {fn2} but after I changed {fn2} to return a dict instead of an int, {fn} broke."),
        ("assistant", "You need to update {fn} to extract the value from the dict. Something like {fn2}(x)['result'] instead of just {fn2}(x)."),
        ("user", "Oh right. I forgot {fn} was using the return value directly in arithmetic."),
        ("assistant", "Easy fix. Just update the call site in {fn}."),
    ],
    # 7. Counter/state debugging
    [
        ("user", "My {var} variable keeps getting reset to {val}. I think something is re-importing the module."),
        ("assistant", "That's a common issue with module-level state. Each import re-executes the module body. Use importlib to check if it's being reloaded."),
        ("user", "Found it — a test fixture was forcing a reimport. Fixed now, {var} persists correctly."),
        ("assistant", "Good catch. Module reimports are a sneaky source of state bugs."),
    ],
    # 8. Function signature discussion
    [
        ("user", "Should {fn} accept **kwargs for forward compatibility? I might add a verbose flag later."),
        ("assistant", "I'd just add the parameter explicitly when you need it. **kwargs hides the interface and makes autocomplete useless."),
        ("user", "Fair point. I'll keep the signature clean for now."),
        ("assistant", "YAGNI. Add parameters when the use case exists, not before."),
    ],
    # 9. Discussing return values
    [
        ("user", "In my other codebase, {fn} returns None when the input is {val}. Is that a good pattern?"),
        ("assistant", "Returning None as a sentinel is common but error-prone. Consider raising an exception or returning a default value that's in the normal return type."),
        ("user", "I'll switch to returning {val2} as the default. Less surprising for callers."),
        ("assistant", "That's cleaner. Callers won't need special None-checking logic."),
    ],
    # 10. Discussing similar variable names
    [
        ("user", "I have both {var} and {var}_total in my module. Is that confusing?"),
        ("assistant", "It can be. Consider renaming {var} to {var}_current to make the distinction clearer."),
        ("user", "Good idea. That makes the relationship between them obvious."),
        ("assistant", "Clear naming prevents bugs. Especially when you come back to this code in six months."),
    ],
    # 11. Performance discussion with similar functions
    [
        ("user", "My {fn} is slow for large inputs. It's doing {val} iterations per call."),
        ("assistant", "That's a lot. Can you memoize or cache intermediate results? If {fn} is pure, functools.lru_cache would help."),
        ("user", "It modifies {var} as a side effect, so it's not pure."),
        ("assistant", "Then you'll need to optimize the loop itself. Look for early exit conditions or reduce the iteration count."),
    ],
    # 12. Discussing conditional logic
    [
        ("user", "In another script, {fn} has a guard that returns early if the input is less than {val}. But I think the threshold should be {val2}."),
        ("assistant", "What's the business reason for the threshold? If {val2} makes more sense semantically, change it. Just update the tests."),
        ("user", "The threshold was arbitrary. Changing to {val2} aligns with the spec."),
        ("assistant", "Do it. Arbitrary magic numbers should match the spec when one exists."),
    ],
]


def _fill_template(
    template: list[tuple[str, str]],
    rng: random.Random,
) -> list[dict[str, str]]:
    """Fill a template with confusable names/values."""
    fn_names = ["f", "g", "h", "transform", "process", "compute", "calc", "apply_fn"]
    var_names = ["counter", "total", "count", "acc", "result", "state", "n_calls"]
    values = ["0", "1", "-1", "42", "100", "None", "True", "False", "3.14"]

    params = {
        "fn": rng.choice(fn_names),
        "fn2": rng.choice(fn_names),
        "var": rng.choice(var_names),
        "val": rng.choice(values),
        "val2": rng.choice(values),
    }

    return [
        {"role": role, "content": content.format(**params)}
        for role, content in template
    ]


def make_filler_fn(target_pairs: int = 2):
    """
    Return a filler function compatible with generator.generate_instance.

    Args:
        target_pairs: number of filler user/assistant exchanges per insertion point
    """

    def filler_fn(rng: random.Random) -> list[dict[str, str]]:
        messages = []
        for _ in range(target_pairs):
            template = rng.choice(TEMPLATES)
            messages.extend(_fill_template(template, rng))
        return messages

    return filler_fn
