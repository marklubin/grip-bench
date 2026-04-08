"""
Program state machine for GRIP benchmark.

Accumulates operations (define, redefine, compose, etc.), tracks version
history at each step, emits valid Python source, and evaluates ground truth
via exec().
"""

from __future__ import annotations

import copy
import io
import contextlib
from dataclasses import dataclass, field


@dataclass
class Snapshot:
    """Frozen program state after an operation."""
    step: int
    tier: int
    operation_name: str
    source: str
    # output_for_query is filled lazily when a query is known
    output_for_query: str | None = None


@dataclass
class Function:
    """A single function in the program."""
    name: str
    params: list[str]
    body: str  # Python expression or block (indented)
    calls: list[str] = field(default_factory=list)  # functions this calls


@dataclass
class Variable:
    """A module-level variable."""
    name: str
    value: str  # Python expression for initial value


class Program:
    """
    Mutable program state machine.

    Tracks functions, module-level variables, and call relationships.
    After each operation, call snapshot() to record the state.
    """

    def __init__(self):
        self.functions: dict[str, Function] = {}
        self.variables: dict[str, Variable] = {}
        self.function_order: list[str] = []  # insertion order
        self.variable_order: list[str] = []
        self._history: list[Snapshot] = []
        self._step = 0

    # ── Source emission ──────────────────────────────────────────────

    def source(self) -> str:
        """Emit the current program as valid Python source."""
        lines: list[str] = []

        # Module-level variables
        for vname in self.variable_order:
            v = self.variables[vname]
            lines.append(f"{v.name} = {v.value}")

        if self.variables and self.functions:
            lines.append("")

        # Functions
        for fname in self.function_order:
            fn = self.functions[fname]
            sig = ", ".join(fn.params)
            lines.append(f"def {fn.name}({sig}):")
            for body_line in fn.body.splitlines():
                lines.append(f"    {body_line}")
            lines.append("")

        return "\n".join(lines)

    # ── Evaluation ───────────────────────────────────────────────────

    def evaluate(self, expr: str) -> str:
        """
        Execute the current program source + expr, capture printed output.

        expr should be something like:
            "print(f(5))"
        or a multi-line call sequence ending with a print.
        """
        full_code = self.source() + "\n" + expr
        stdout = io.StringIO()
        namespace: dict = {}
        with contextlib.redirect_stdout(stdout):
            exec(full_code, namespace)
        return stdout.getvalue().strip()

    # ── Snapshots / history ──────────────────────────────────────────

    def snapshot(self, tier: int, operation_name: str) -> Snapshot:
        """Record current state. Call after each operation."""
        self._step += 1
        snap = Snapshot(
            step=self._step,
            tier=tier,
            operation_name=operation_name,
            source=self.source(),
        )
        self._history.append(snap)
        return snap

    def history(self) -> list[Snapshot]:
        return list(self._history)

    def fill_history_outputs(self, expr: str) -> None:
        """Retroactively compute what each historical version would output for expr."""
        for snap in self._history:
            full_code = snap.source + "\n" + expr
            stdout = io.StringIO()
            namespace: dict = {}
            try:
                with contextlib.redirect_stdout(stdout):
                    exec(full_code, namespace)
                snap.output_for_query = stdout.getvalue().strip()
            except Exception:
                snap.output_for_query = None

    # ── Operations: Tier 1 (Single Function) ─────────────────────────

    def define_function(self, name: str, params: list[str], body: str) -> None:
        """Define a new function."""
        self.functions[name] = Function(name=name, params=params, body=body)
        if name not in self.function_order:
            self.function_order.append(name)

    def redefine_body(self, name: str, body: str) -> None:
        """Replace a function's body entirely."""
        self.functions[name].body = body

    def add_conditional(self, name: str, condition: str, return_expr: str) -> None:
        """Prepend a conditional guard to a function."""
        old_body = self.functions[name].body
        new_body = f"if {condition}:\n    return {return_expr}\n{old_body}"
        self.functions[name].body = new_body

    def change_constant(self, name: str, old_val: str, new_val: str) -> None:
        """Replace a literal value in a function's body."""
        fn = self.functions[name]
        fn.body = fn.body.replace(old_val, new_val)

    # ── Operations: Tier 2 (Multiple Functions) ──────────────────────

    def compose_functions(self, caller: str, callee: str, composition_body: str) -> None:
        """
        Rewrite caller to use callee in its body.
        composition_body is the new full body for caller that references callee.
        """
        self.functions[caller].body = composition_body
        if callee not in self.functions[caller].calls:
            self.functions[caller].calls.append(callee)

    def add_shared_parameter(self, func_names: list[str], param: str) -> None:
        """Add a parameter to multiple functions."""
        for fname in func_names:
            fn = self.functions[fname]
            if param not in fn.params:
                fn.params.append(param)

    # ── Operations: Tier 3 (Shared State) ────────────────────────────

    def define_variable(self, name: str, value: str) -> None:
        """Add a module-level variable."""
        self.variables[name] = Variable(name=name, value=value)
        if name not in self.variable_order:
            self.variable_order.append(name)

    def add_side_effect(self, func_name: str, statement: str) -> None:
        """Prepend a side-effect statement to a function body."""
        fn = self.functions[func_name]
        # Need global declaration for module-level vars
        fn.body = statement + "\n" + fn.body

    def add_global_declaration(self, func_name: str, var_name: str) -> None:
        """Add 'global var_name' to the top of a function."""
        fn = self.functions[func_name]
        fn.body = f"global {var_name}\n" + fn.body

    # ── Operations: Tier 4 (Structural Changes) ─────────────────────

    def rename_function(self, old_name: str, new_name: str) -> None:
        """Rename a function, updating all references."""
        fn = self.functions.pop(old_name)
        fn.name = new_name
        self.functions[new_name] = fn

        # Update function_order
        self.function_order = [
            new_name if n == old_name else n for n in self.function_order
        ]

        # Update call references and bodies in all functions
        for other_fn in self.functions.values():
            other_fn.calls = [
                new_name if c == old_name else c for c in other_fn.calls
            ]
            other_fn.body = other_fn.body.replace(f"{old_name}(", f"{new_name}(")

    def inline_function(self, target: str, into: str, new_body: str) -> None:
        """
        Remove target function and rewrite 'into' with new_body
        that has target's logic inlined.
        """
        self.functions.pop(target, None)
        if target in self.function_order:
            self.function_order.remove(target)
        self.functions[into].body = new_body
        self.functions[into].calls = [
            c for c in self.functions[into].calls if c != target
        ]
