# Rule DSL Benchmark Spec

## Goal

Define a small, human-readable language for long-context state-tracking tasks.

The language should:

- read like simple narrative state changes
- be easy for humans to follow
- be easy to define completely in a system prompt
- be mechanically executable for exact scoring
- support context degradation experiments by mixing signal and noise in the same DSL

This spec replaces the earlier propositional-logic framing with a minimal state-and-rules DSL.

## Language Overview

The benchmark world is a sequence of statements about named variables and their current values.

There are four statement types:

- `SET X = value`
- `UNSET X`
- `RULE IF condition THEN X = value`
- `ASK condition`

The model reads all statements in order, tracks the current world state, applies active rules, and answers the final `ASK` with exactly one word: `true` or `false`.

## Design Principles

- The surface form should look like plain language, not dense symbolic logic.
- The benchmark should favor intuitive mini-narratives over abstract formulas.
- The engine semantics must be precise even if the syntax is simple.
- Signal and noise should use the same language.
- The benchmark should avoid contradictions in v1 so outputs remain intuitive.

## Formal Grammar

### Lexical conventions

- `name` is an identifier for a variable.
- `value` is a short string token.
- Names and values should use ASCII letters, digits, and underscores.
- Spaces are significant only as separators.

### Grammar

```text
program        ::= statement+

statement      ::= set_stmt
                 | unset_stmt
                 | rule_stmt
                 | ask_stmt

set_stmt       ::= "SET " name " = " value

unset_stmt     ::= "UNSET " name

rule_stmt      ::= "RULE IF " condition " THEN " name " = " value

ask_stmt       ::= "ASK " condition

condition      ::= check
                 | check " AND " condition

check          ::= name " = " value

name           ::= identifier

value          ::= identifier

identifier     ::= [A-Za-z][A-Za-z0-9_]*
```

## Semantics

### State model

The world state has two parts:

- an explicit state map from variable names to zero or one current value
- a set of persistent rules

Variables are single-valued:

- a variable may have one current value
- or no current value if unset

### Statement semantics

#### `SET X = value`

- Sets the current explicit value of `X` to `value`
- Replaces any previous explicit value of `X`

#### `UNSET X`

- Removes the current explicit value of `X`

#### `RULE IF condition THEN X = value`

- Adds a rule to the active rule set
- Rules remain active for the rest of the program

#### `ASK condition`

- Evaluates whether the condition is true after rule application
- The model must answer with exactly one word:
  - `true`
  - `false`

### Condition semantics

A check `X = value` is true iff the current value of `X` is exactly `value`.

A check is false iff:

- `X` is unset
- or `X` has a different value

A condition joined with `AND` is true iff all checks in the condition are true.

### Rule firing

A rule fires when its full condition is true.

When answering `ASK`, recompute rule consequences from the current explicit state until reaching a fixed point:

1. start from the current explicit state after processing all prior statements
2. evaluate all active rules
3. if a rule fires, set its target variable to its target value in the derived state
4. repeat until no rule changes any value

### Constraints for v1

To keep semantics simple and intuitive:

- the benchmark should avoid contradictory rule sets that derive different values for the same variable in the same item
- the benchmark should avoid cyclic rule graphs in v1
- the benchmark should avoid rule targets that depend on ambiguous overwrite order

In other words, generation should produce items with a unique intuitive outcome.

## Why This DSL

This DSL is intentionally small:

- no arithmetic
- no `OR`
- no `NOT`
- no nested expressions
- no priorities
- no rule deletion

It is still expressive enough for narrative state traces such as:

- cooking flows
- permit and approval flows
- project lifecycle changes
- logistics and delivery status
- deployment pipelines
- political or legal process states

## System Prompt

```text
You are a state-tracking engine.

You will receive a sequence of statements describing a small world with named variables and simple rules.

Your job is to track the current state and answer the final question.

Language:
- SET X = value
  - Sets variable X to value
- UNSET X
  - Removes the current explicit value of X
- RULE IF condition THEN X = value
  - Adds a rule that remains active for the rest of the conversation
- ASK condition
  - Answer whether the condition is true in the current state

Conditions:
- A condition is one or more checks joined by AND
- A check has the form X = value

Examples of valid conditions:
- oven = hot
- dough = ready AND oven = hot
- permit = approved AND crew = ready AND weather = clear

Execution rules:
- Process statements in order
- Variables are single-valued: each variable has at most one current value
- A later SET replaces the earlier value of that variable
- UNSET X removes the explicit value of X
- Rules stay active once introduced
- A rule fires when all parts of its condition are true
- When answering ASK, repeatedly apply all active rules until no more values change
- If a variable has no value, then any check about that variable is false
- The task avoids contradictory rule sets that force different values for the same variable

Answering:
- For ASK, respond with exactly one word:
  - true
  - false

Do not explain your reasoning.
Do not output anything except true or false.
```

## Few-Shot Examples

### Positive examples

Example 1

```text
SET oven = hot
SET dough = ready
RULE IF oven = hot AND dough = ready THEN bread = baking
ASK bread = baking
```

Answer:

```text
true
```

Example 2

```text
SET permit = approved
SET crew = ready
RULE IF permit = approved AND crew = ready THEN project = started
RULE IF project = started THEN site = active
ASK site = active
```

Answer:

```text
true
```

Example 3

```text
SET application = submitted
RULE IF application = submitted THEN review = pending
SET documents = complete
RULE IF review = pending AND documents = complete THEN decision = approved
ASK decision = approved
```

Answer:

```text
true
```

Example 4

```text
SET weather = rainy
RULE IF weather = sunny THEN picnic = happening
ASK picnic = happening
```

Answer:

```text
false
```

Example 5

```text
SET account = active
RULE IF account = active THEN access = granted
UNSET account
ASK access = granted
```

Answer:

```text
false
```

Example 6

```text
SET crew = ready
RULE IF permit = approved AND crew = ready THEN launch = scheduled
ASK launch = scheduled
```

Answer:

```text
false
```

### Boundary examples

These examples illustrate syntax or semantics that v1 does not allow.

Invalid because it uses `OR`:

```text
RULE IF permit = approved OR permit = provisional THEN project = started
```

Invalid because it uses `NOT`:

```text
RULE IF NOT weather = rainy THEN picnic = happening
```

Invalid because `ASK` must ask a condition:

```text
ASK project
```

Invalid because conditions only use equality checks:

```text
ASK project != started
```

## Data Generation Methodology

Each benchmark item is built from:

- a signal program
- a noise program
- a final query

Both signal and noise use the same DSL.

The signal determines the gold answer.
The noise is semantically unrelated but syntactically matched.

## Signal Families

### S1: Direct lookup

Purpose:

- test pure retrieval of current state

Pattern:

- one or more `SET` statements
- no or minimal rule use
- query asks for a directly set state

Example:

```text
SET reaction = stable
ASK reaction = stable
```

### S2: Single-hop rule

Purpose:

- test basic dependency tracking

Pattern:

- one relevant rule
- one triggering state
- query asks for the rule consequence

Example:

```text
SET permit = approved
RULE IF permit = approved THEN project = started
ASK project = started
```

### S3: Multi-hop chain

Purpose:

- test long dependency tracing

Pattern:

- `A -> B -> C -> D`
- query asks about the final state

Example:

```text
SET funding = secured
RULE IF funding = secured THEN rocket = built
RULE IF rocket = built THEN crew = selected
RULE IF crew = selected THEN launch = approved
ASK launch = approved
```

### S4: Mutation chain

Purpose:

- test tracking of the latest explicit state

Pattern:

- relevant state is changed later with `SET` or removed with `UNSET`
- query depends on the final state, not the earlier one

Example:

```text
SET account = active
RULE IF account = active THEN access = granted
UNSET account
ASK access = granted
```

### S5: Multi-support outcome

Purpose:

- test whether the model keeps an outcome true when one support path breaks but another remains

Pattern:

- two independent support paths for the same conclusion
- one path later fails
- the other path still supports the target

Example:

```text
SET permit = approved
SET override = granted
RULE IF permit = approved THEN launch = allowed
RULE IF override = granted THEN launch = allowed
UNSET permit
ASK launch = allowed
```

### S6: Distributed signal

Purpose:

- test context-position sensitivity across long windows

Pattern:

- relevant steps are placed at controlled percentages of the total context
- query appears at the end

Example layout:

- signal step at 0%
- signal step at 20%
- signal step at 40%
- signal step at 60%
- signal step at 80%

## Noise / Padding Families

### N1: Inert facts

Properties:

- mostly unrelated `SET` statements
- low structural interference
- primarily increases retrieval load

Use:

- baseline context dilution

### N2: Narrative rule chains

Properties:

- unrelated mini-stories expressed in the same DSL
- include `SET`, `RULE`, and sometimes `UNSET`
- no variable overlap with the signal

Use:

- same-language padding without direct structural matching

### N3: Structurally matched narratives

Properties:

- noise mirrors the signal structure
- if signal is a 3-hop chain, noise also contains 3-hop chains
- if signal uses mutation, noise also uses mutation

Use:

- interference from lookalike patterns

### N4: Mutation-heavy narratives

Properties:

- high density of `SET` overwrites and `UNSET`
- same DSL, unrelated variables

Use:

- stress-test latest-state tracking

### N5: Positionally adversarial noise

Properties:

- distractor narratives placed immediately before or after key signal steps
- can also be distributed evenly between signal steps

Use:

- probe recency bias and locality bias

## Signal Generation Strategy

Signal instances should be generated from controlled templates.

### Step 1: Choose a narrative domain

Examples:

- cooking
- software deploy
- permit and construction
- lab workflow
- election workflow
- shipment tracking
- legal review
- healthcare triage

### Step 2: Choose a signal family

Select one of:

- `S1`
- `S2`
- `S3`
- `S4`
- `S5`
- `S6`

### Step 3: Sample structural parameters

Possible parameters:

- chain length
- number of rules
- number of explicit state changes
- number of support paths
- percentage positions for relevant steps

### Step 4: Instantiate variables and values

Example:

- `permit = approved`
- `crew = ready`
- `launch = scheduled`

Use short, interpretable variable and value names.

### Step 5: Validate generator constraints

Ensure:

- no contradictory active outcomes
- no cycles in v1
- no accidental overlap with noise variables
- unique gold answer

### Step 6: Compute gold answer mechanically

Execute the item with the DSL engine and record whether the final `ASK` condition is true or false.

## Noise Generation Strategy

Noise should also be generated systematically rather than hand-authored one item at a time.

### Step 1: Choose a noise family

Select one of:

- `N1`
- `N2`
- `N3`
- `N4`
- `N5`

### Step 2: Choose a narrative domain disjoint from the signal

If signal uses `permit/project/site`, noise might use:

- `kingdom/trade/harvest`
- `oven/dough/bread`
- `server/tests/release`

### Step 3: Generate to a target token budget

Noise should scale to fixed budgets such as:

- 250 tokens
- 500 tokens
- 2K tokens
- 8K tokens
- 16K tokens

### Step 4: Preserve disjoint variable names

Signal and noise should not share variable names in v1.

### Step 5: Match or vary structural complexity intentionally

Depending on the experiment:

- use inert facts for pure dilution
- use matched rule chains for structural interference
- use mutation-heavy noise for state churn

## Context Sweep Methodology

The context sweep should vary padding while holding the signal fixed.

For each item family:

1. generate a signal program
2. compute its oracle answer with minimal or no noise
3. add padding at increasing token budgets
4. keep the signal structure fixed across the sweep
5. vary only:
   - noise length
   - noise family
   - noise placement

This is necessary so accuracy changes can be attributed to context conditions rather than to changes in the underlying task.

## Controlled Variables

Across a sweep, hold fixed:

- the signal family
- the specific signal program
- the final query
- the gold answer
- the relative signal positions if running a distributed-position test

Vary:

- total context length
- padding family
- padding density
- padding placement

## Recommended Evaluation Matrix

Initial matrix:

- signal families:
  - `S1`
  - `S3`
  - `S4`
  - `S6`

- noise families:
  - `N1`
  - `N2`
  - `N3`
  - `N5`

This gives a usable first pass on:

- retrieval degradation
- chain degradation
- mutation degradation
- positional degradation

## Metrics

Record at least:

- accuracy by context size
- accuracy by signal family
- accuracy by noise family
- oracle accuracy
- drop from oracle to padded
- sensitivity to signal position
- sensitivity to chain length
- sensitivity to mutation count

## Example Benchmark Item

Signal:

```text
SET permit = approved
RULE IF permit = approved THEN project = started
RULE IF project = started THEN site = active
```

Noise:

```text
SET oven = hot
SET dough = ready
RULE IF oven = hot AND dough = ready THEN bread = baking
SET kingdom = prosperous
RULE IF kingdom = prosperous THEN trade = strong
UNSET kingdom
SET tests = passing
RULE IF tests = passing THEN deploy = approved
```

Query:

```text
ASK site = active
```

Gold answer:

```text
true
```

## v1 Scope

Version 1 intentionally excludes:

- `OR`
- `NOT`
- inequality
- multi-valued variable sets
- contradictory concurrent rule outcomes
- cycles
- arithmetic
- free-form natural language

These may be added later, but should not be part of the initial benchmark until the basic state-tracking benchmark is validated.
