"""Safe evaluation of model-written lambda rules on structured records.

Each rule is checked before it runs: it must be one lambda of one argument, it
may use only the attributes of built-in data types (``.get``, ``.lower``...) that
change nothing, and no name that starts with two underscores (``__import__``).
Any other attribute, such as a generator's ``gi_frame``, could walk out of the
sandbox, and a method such as ``.clear()`` could change the records the next
rules read. A default argument and ``:=`` are both refused, because a default
is evaluated while ``eval`` builds the lambda, so
``lambda r=(len := lambda x: 0): False`` would rebind ``len`` in the scope it
compiles in. Each rule gets its own scope as well, so one rule cannot change
what another rule's names mean. It then runs
with only the built-ins in ``SAFE_BUILTINS`` and the helpers given, so
``import``, ``open``, ``eval``, ``getattr`` and the like are out of reach. Rules
come from a model that read your data: treat them as untrusted code, and keep
these checks.

No check can tell that a rule ends: ``lambda r: sum(range(10**12))`` passes them
all, and so would the same rule with a number from the record in it. Set
``rule_timeout`` to run rules in a process of their own (see ``_worker``), where
one that runs over is stopped.
"""

from __future__ import annotations

import ast
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import pandas as pd
from joblib import (
    wrap_non_picklable_objects,  # pyright: ignore[reportUnknownVariableType]  # joblib has no annotations
)

from ._types import HelperFunction, Record, Rule
from ._worker import RAISED, run_rules

logger = logging.getLogger(__name__)

type RuleFunction = Callable[[Record], object]

SAFE_BUILTINS: Final[Mapping[str, object]] = {
    # Aggregation and iteration
    "len": len,
    "any": any,
    "all": all,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "sorted": sorted,
    "reversed": reversed,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    # Type constructors and checks
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "set": set,
    "dict": dict,
    "tuple": tuple,
    "isinstance": isinstance,
    # Constants
    "True": True,
    "False": False,
    "None": None,
}
"""Built-ins available inside rules; everything else is absent."""

_MUTATORS: Final = frozenset(
    {
        "add",
        "append",
        "clear",
        "difference_update",
        "discard",
        "extend",
        "insert",
        "intersection_update",
        "pop",
        "popitem",
        "remove",
        "reverse",
        "setdefault",
        "sort",
        "symmetric_difference_update",
        "update",
    }
)
"""Methods that change a list, dict or set: a rule may only read a record."""

_ATTRIBUTES: Final = (
    frozenset(
        name
        for kind in (
            str,
            bytes,
            int,
            float,
            bool,
            list,
            tuple,
            dict,
            set,
            frozenset,
            range,
        )
        for name in dir(kind)
        if not name.startswith("_")
    )
    - {"format", "format_map"}
    - _MUTATORS
)
"""Attributes rules may use; ``format`` reaches any, as ``"{0.__class__}"``."""

_RULE_ERRORS: Final = (
    ArithmeticError,
    LookupError,
    TypeError,
    ValueError,
    AttributeError,
    NameError,
    RecursionError,
    MemoryError,
)
"""What a rule may raise on a record it does not fit; the rule then gives 0."""


class FeatureEvaluator:
    """Compile and evaluate model-written lambda rules on structured records.

    Args:
        rules: Rules whose ``expression`` is a Python lambda of one argument.
        helpers: Helper functions the lambdas may call, by their ``name``.
        rule_timeout: Seconds a rule may take on one record, helpers included.
            One that takes longer is stopped and gives 0 on every record of that
            call; ``stopped_rules`` names it. Each call then starts a Python
            process and sends it the rules, helpers and records, so use
            ``evaluate_df`` for a table, not ``evaluate`` for each record, and
            give it records that can be pickled. ``None`` runs the rules in
            this process, where one that never ends never returns.

    Raises:
        ValueError: Two rules share a name, or ``rule_timeout`` is not positive.
    """

    def __init__(
        self,
        rules: Sequence[Rule],
        helpers: Sequence[HelperFunction] | None = None,
        rule_timeout: float | None = None,
    ) -> None:
        """Check and compile every rule; a rule that fails is kept, giving 0."""
        if rule_timeout is not None and not rule_timeout > 0:
            raise ValueError(f"rule_timeout must be positive, not {rule_timeout}.")
        names = [rule.name for rule in rules]
        if duplicates := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"Rules need distinct names; repeated: {duplicates}.")
        self._rules = list(rules)
        self._helpers = {h.name: h.func for h in helpers or ()}
        self._compiled = [_compile(rule, self._scope()) for rule in self._rules]
        self._rule_timeout = rule_timeout
        self._stopped: dict[str, str] = {}

    def _scope(self) -> dict[str, object]:
        """A fresh globals mapping, so one rule cannot rebind a name for another."""
        return {"__builtins__": SAFE_BUILTINS, **self._helpers}

    def evaluate(self, record: Record) -> dict[str, int]:
        """Each rule's result on ``record``: 1 or 0.

        A rule that failed to compile, raises on this record, or runs longer
        than ``rule_timeout`` gives 0.
        """
        return self._rows([record])[0]

    def evaluate_df(self, records: Sequence[Record]) -> pd.DataFrame:
        """One column per rule (0 or 1) and one row per record.

        A rule that raises on every record scores 0 everywhere, which reads as
        a rule that is never true, so this warns about those by name.
        """
        before = {e.rule.name: e.failures[0] for e in self._compiled}
        columns = pd.Index([rule.name for rule in self._rules])
        frame = pd.DataFrame(self._rows(records), columns=columns)
        if records:
            always = [
                e.rule.name
                for e in self._compiled
                if e.function is not None
                and e.failures[0] - before[e.rule.name] == len(records)
            ]
            if always:
                logger.warning(
                    f"These rules raised on every record, so they score 0 "
                    f"everywhere: {', '.join(sorted(always))}."
                )
        return frame

    def _rows(self, records: Sequence[Record]) -> list[dict[str, int]]:
        """Each record's answers, by rule name."""
        compiled = [(e, e.function) for e in self._compiled if e.function is not None]
        if self._rule_timeout is None or not compiled or not records:
            return [{e.rule.name: e.run(r) for e in self._compiled} for r in records]
        answers = run_rules(
            [function for _, function in compiled],
            # Pickles helpers written in a script or a notebook too.
            wrap_non_picklable_objects(self._scope(), keep_wrapper=False),
            _RULE_ERRORS,
            records,
            self._rule_timeout,
        )
        columns = {rule.name: bytes(len(records)) for rule in self._rules}  # all 0
        for (entry, _), answer in zip(compiled, answers, strict=True):
            name = entry.rule.name
            if isinstance(answer, str):
                logger.warning(f"Rule {name} {answer}, so it scores 0 on every record.")
                self._stopped[name] = answer
            else:
                entry.failures[0] += answer.count(RAISED)
                columns[name] = answer.replace(bytes([RAISED]), b"\0")
        return [
            dict(zip(columns, row, strict=True))
            for row in zip(*columns.values(), strict=True)
        ]

    @property
    def rules(self) -> list[Rule]:
        """The rules, in order."""
        return list(self._rules)

    @property
    def compilation_errors(self) -> dict[str, str]:
        """Why each rule that failed to compile failed, by rule name."""
        return {e.rule.name: e.error for e in self._compiled if e.error is not None}

    @property
    def rule_failures(self) -> dict[str, int]:
        """Records each rule raised on, by rule name, for rules that ever did.

        A rule that compiles can still fail on the data, for instance when a
        field it reads is text in some records and a number in others. It
        scores 0 on those records, which no column tells apart from a rule
        that is simply not true, so count them here. A rule that was stopped is
        in ``stopped_rules`` instead.
        """
        return {e.rule.name: e.failures[0] for e in self._compiled if e.failures[0]}

    @property
    def stopped_rules(self) -> dict[str, str]:
        """Why each rule that ``rule_timeout`` ever stopped was stopped, by rule name.

        It scores 0 on every record of the call it was stopped in, and later
        calls try it again.
        """
        return dict(self._stopped)


@dataclass(frozen=True, slots=True)
class _Compiled:
    rule: Rule
    function: RuleFunction | None
    error: str | None
    failures: list[int] = field(default_factory=lambda: [0])
    """Records this rule raised on, in a one-item list so the rule can stay frozen."""

    def run(self, record: Record) -> int:
        if self.function is None:
            return 0
        try:
            return 1 if self.function(record) else 0
        except _RULE_ERRORS as error:
            logger.debug(f"Rule {self.rule.name} raised on a record: {error!r}")
            self.failures[0] += 1
            return 0


def _compile(rule: Rule, scope: dict[str, object]) -> _Compiled:
    try:
        tree = _checked(rule.expression)
        function = eval(compile(tree, f"<rule {rule.name}>", "eval"), scope)  # noqa: S307  # checked, restricted builtins
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        # Too deeply nested a rule overflows the parser or the compiler.
        logger.warning(f"Rule {rule.name} does not compile: {error}")
        return _Compiled(rule, None, str(error))
    return _Compiled(rule, function, None)


def _checked(expression: str) -> ast.Expression:
    """The parsed rule, if it is one lambda of one argument using only allowed names.

    Raises:
        SyntaxError: The rule is not valid Python.
        ValueError: The rule is not one lambda, or uses a name it may not.
    """
    tree = ast.parse(expression.strip(), mode="eval")
    body = tree.body
    if not isinstance(body, ast.Lambda) or len(body.args.args) != 1:
        raise ValueError("a rule must be a lambda of one argument")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr not in _ATTRIBUTES:
            raise ValueError(f"a rule may not use .{node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"a rule may not use {node.id}")
        if isinstance(node, ast.NamedExpr):
            raise ValueError("a rule may not use :=")
        if isinstance(node, ast.Lambda) and (
            node.args.defaults or any(d is not None for d in node.args.kw_defaults)
        ):
            raise ValueError("a rule's lambda may not have default arguments")
    return tree
