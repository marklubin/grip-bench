"""
Operation grammar for GRIP benchmark.

Each operation is a dataclass that knows how to:
1. Apply itself to a Program
2. Produce a natural-language user message (no code blocks)
3. Report its tier

Operations are organized by tier and drawn randomly by the generator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from grip.program import Program


class Operation(ABC):
    """Base class for all operations."""

    @property
    @abstractmethod
    def tier(self) -> int: ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def apply(self, program: Program) -> None:
        """Mutate the program state."""
        ...

    @abstractmethod
    def user_message(self) -> str:
        """Natural-language instruction (no code fences)."""
        ...

    def assistant_ack(self) -> str:
        """Short acknowledgment."""
        return "Done."


# ═══════════════════════════════════════════════════════════════════
# Tier 1: Single Function
# ═══════════════════════════════════════════════════════════════════

@dataclass
class DefineFunction(Operation):
    func_name: str
    params: list[str]
    body: str
    description: str  # natural language description of what it does

    @property
    def tier(self) -> int:
        return 1

    @property
    def name(self) -> str:
        return "define_function"

    def apply(self, program: Program) -> None:
        program.define_function(self.func_name, self.params, self.body)

    def user_message(self) -> str:
        params_str = ", ".join(self.params)
        return f"Define a function {self.func_name}({params_str}) that {self.description}."


@dataclass
class RedefineBody(Operation):
    func_name: str
    new_body: str
    description: str

    @property
    def tier(self) -> int:
        return 1

    @property
    def name(self) -> str:
        return "redefine_body"

    def apply(self, program: Program) -> None:
        program.redefine_body(self.func_name, self.new_body)

    def user_message(self) -> str:
        return f"Change {self.func_name} so that it {self.description}."


@dataclass
class AddConditional(Operation):
    func_name: str
    condition: str
    return_expr: str
    description: str

    @property
    def tier(self) -> int:
        return 1

    @property
    def name(self) -> str:
        return "add_conditional"

    def apply(self, program: Program) -> None:
        program.add_conditional(self.func_name, self.condition, self.return_expr)

    def user_message(self) -> str:
        return f"Add a guard to {self.func_name}: {self.description}."


@dataclass
class ChangeConstant(Operation):
    func_name: str
    old_val: str
    new_val: str
    description: str

    @property
    def tier(self) -> int:
        return 1

    @property
    def name(self) -> str:
        return "change_constant"

    def apply(self, program: Program) -> None:
        program.change_constant(self.func_name, self.old_val, self.new_val)

    def user_message(self) -> str:
        return f"In {self.func_name}, {self.description}."


# ═══════════════════════════════════════════════════════════════════
# Tier 2: Multiple Functions
# ═══════════════════════════════════════════════════════════════════

@dataclass
class DefineSecondFunction(Operation):
    """Same as DefineFunction but tagged as Tier 2."""
    func_name: str
    params: list[str]
    body: str
    description: str

    @property
    def tier(self) -> int:
        return 2

    @property
    def name(self) -> str:
        return "define_second_function"

    def apply(self, program: Program) -> None:
        program.define_function(self.func_name, self.params, self.body)

    def user_message(self) -> str:
        params_str = ", ".join(self.params)
        return f"Now write a function {self.func_name}({params_str}) that {self.description}."


@dataclass
class ComposeFunctions(Operation):
    caller: str
    callee: str
    new_body: str
    description: str

    @property
    def tier(self) -> int:
        return 2

    @property
    def name(self) -> str:
        return "compose_functions"

    def apply(self, program: Program) -> None:
        program.compose_functions(self.caller, self.callee, self.new_body)

    def user_message(self) -> str:
        return f"Have {self.caller} {self.description}."


@dataclass
class ModifyUpstream(Operation):
    """Modify a function that another function depends on."""
    func_name: str
    new_body: str
    description: str

    @property
    def tier(self) -> int:
        return 2

    @property
    def name(self) -> str:
        return "modify_upstream"

    def apply(self, program: Program) -> None:
        program.redefine_body(self.func_name, self.new_body)

    def user_message(self) -> str:
        return f"Change {self.func_name} so that it {self.description}."


# ═══════════════════════════════════════════════════════════════════
# Tier 3: Shared State
# ═══════════════════════════════════════════════════════════════════

@dataclass
class IntroduceVariable(Operation):
    var_name: str
    value: str
    description: str

    @property
    def tier(self) -> int:
        return 3

    @property
    def name(self) -> str:
        return "introduce_variable"

    def apply(self, program: Program) -> None:
        program.define_variable(self.var_name, self.value)

    def user_message(self) -> str:
        return f"Add a module-level variable: {self.description}."


@dataclass
class AddSideEffect(Operation):
    func_name: str
    var_name: str
    statement: str
    description: str

    @property
    def tier(self) -> int:
        return 3

    @property
    def name(self) -> str:
        return "add_side_effect"

    def apply(self, program: Program) -> None:
        fn = program.functions[self.func_name]
        # Ensure global declaration exists, then prepend the side-effect
        if f"global {self.var_name}" not in fn.body:
            fn.body = f"global {self.var_name}\n" + fn.body
        # Insert side effect right after global declaration
        fn.body = fn.body.replace(
            f"global {self.var_name}\n",
            f"global {self.var_name}\n{self.statement}\n",
            1,
        )

    def user_message(self) -> str:
        return f"Have {self.func_name} {self.description}."


@dataclass
class ConditionalOnState(Operation):
    func_name: str
    condition: str
    return_expr: str
    description: str

    @property
    def tier(self) -> int:
        return 3

    @property
    def name(self) -> str:
        return "conditional_on_state"

    def apply(self, program: Program) -> None:
        program.add_conditional(self.func_name, self.condition, self.return_expr)

    def user_message(self) -> str:
        return f"In {self.func_name}, {self.description}."


@dataclass
class DefineResetFunction(Operation):
    func_name: str
    var_name: str
    reset_value: str
    description: str

    @property
    def tier(self) -> int:
        return 3

    @property
    def name(self) -> str:
        return "define_reset"

    def apply(self, program: Program) -> None:
        body = f"global {self.var_name}\n{self.var_name} = {self.reset_value}"
        program.define_function(self.func_name, [], body)

    def user_message(self) -> str:
        return f"Add a function {self.func_name}() that {self.description}."


# ═══════════════════════════════════════════════════════════════════
# Tier 4: Structural Changes
# ═══════════════════════════════════════════════════════════════════

@dataclass
class RenameFunction(Operation):
    old_name: str
    new_name: str

    @property
    def tier(self) -> int:
        return 4

    @property
    def name(self) -> str:
        return "rename_function"

    def apply(self, program: Program) -> None:
        program.rename_function(self.old_name, self.new_name)

    def user_message(self) -> str:
        return f"Rename {self.old_name} to {self.new_name}."


@dataclass
class InlineFunction(Operation):
    target: str
    into: str
    new_body: str
    description: str

    @property
    def tier(self) -> int:
        return 4

    @property
    def name(self) -> str:
        return "inline_function"

    def apply(self, program: Program) -> None:
        program.inline_function(self.target, self.into, self.new_body)

    def user_message(self) -> str:
        return f"Inline {self.target} into {self.into} — {self.description}. Remove {self.target}."


# ═══════════════════════════════════════════════════════════════════
# Pre-built operation sequences for hand-crafted instances
# ═══════════════════════════════════════════════════════════════════

def trivial_sequence() -> list[Operation]:
    """2 ops, Tier 1 only. f(5) should return 10."""
    return [
        DefineFunction("f", ["x"], "return x + 1",
                        "returns its input plus one"),
        RedefineBody("f", "return x * 2",
                      "returns its input times two instead"),
    ]


def simple_sequence() -> list[Operation]:
    """4 ops, Tier 1 only. f(-3) should return -1."""
    return [
        DefineFunction("f", ["x"], "return x + 1",
                        "returns its input plus one"),
        RedefineBody("f", "return x * 3",
                      "returns its input times three instead"),
        AddConditional("f", "x < 0", "x + 2",
                        "if the input is negative, return the input plus two"),
        ChangeConstant("f", "2", "5",
                        "change the plus two in the guard to plus five"),
    ]


def moderate_sequence() -> list[Operation]:
    """8 ops, Tier 1-2. f(4) should trace through g."""
    return [
        # Tier 1: build f
        DefineFunction("f", ["x"], "return x + 1",
                        "returns its input plus one"),
        RedefineBody("f", "return x * 2",
                      "returns its input times two instead"),
        AddConditional("f", "x < 0", "0",
                        "if the input is negative, return zero"),
        ChangeConstant("f", "0", "-1",
                        "change the zero in the guard to negative one"),
        # Tier 2: build g, compose
        DefineSecondFunction("g", ["x"], "return x ** 2",
                              "returns its input squared"),
        ComposeFunctions("f", "g", "return g(x) * 2",
                          "call g(x) first, then multiply the result by two"),
        ModifyUpstream("g", "return x ** 2 + 1",
                        "returns its input squared plus one"),
        ChangeConstant("f", "2", "3",
                        "change the multiply by two to multiply by three"),
    ]


def hard_sequence() -> list[Operation]:
    """12 ops, Tier 1-3. Involves shared state and call counting."""
    return [
        # Tier 1
        DefineFunction("f", ["x"], "return x + 1",
                        "returns its input plus one"),
        RedefineBody("f", "return x * 2",
                      "returns its input times two instead"),
        AddConditional("f", "x < 0", "0",
                        "if the input is negative, return zero"),
        ChangeConstant("f", "0", "-1",
                        "change the zero in the guard to negative one"),
        # Tier 2
        DefineSecondFunction("g", ["x"], "return x ** 2",
                              "returns its input squared"),
        ComposeFunctions("f", "g", "return g(x) * 2",
                          "call g(x) first, then multiply the result by two"),
        ModifyUpstream("g", "return x ** 2 + 1",
                        "returns its input squared plus one"),
        ChangeConstant("f", "2", "3",
                        "change the multiply by two to multiply by three"),
        # Tier 3
        IntroduceVariable("counter", "0",
                           "a counter starting at zero"),
        AddSideEffect("f", "counter", "counter += 1",
                       "increment counter each time it is called"),
        ConditionalOnState("g", "counter > 3", "-1",
                            "if counter is greater than 3, return negative one"),
        DefineResetFunction("reset", "counter", "0",
                             "resets counter back to zero"),
    ]
