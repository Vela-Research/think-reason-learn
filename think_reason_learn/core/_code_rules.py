"""Code rules inside a model: Python rules that run on a table's columns.

A model that takes ``code_rules`` reads a table twice: each row as text, for the
questions a language model answers, and each row as a record, for rules that
run as code (``think_reason_learn.features``) and cost no call. This is what
those models share: the rows the rules read, the prompts that write rules during
``fit``, and the one place rule code runs.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from think_reason_learn.core._classifier import Labels, TRLClassifier, run_table
from think_reason_learn.core._data import Classes, take, to_records
from think_reason_learn.core._prompts import most_written
from think_reason_learn.exceptions import DataError, NoOutputError
from think_reason_learn.features import FeatureEvaluator, Rule
from think_reason_learn.features._generator import write_rules
from think_reason_learn.features._prompts import (
    build_system_prompt,
    build_user_prompt,
    format_samples,
    records_schema,
)
from think_reason_learn.llm import (
    LLMSession,
    UsageRecord,
    estimate_generations,
    mean_tokens,
    text_tokens,
)

logger = logging.getLogger(__name__)

RULES_PER_PROMPT: Final = 30
"""Most code rules asked for in one prompt, as ``FeatureGenerator`` asks by default."""


class CodeRuleClassifier(TRLClassifier):
    """Base of the models that run code rules beside the questions a model answers.

    Each has the settings ``code_rules``, ``n_code_rules`` and ``rule_timeout``
    and, once fitted with them, ``code_rules_`` (the rules in use) and
    ``stopped_rules_`` (why each rule that ``rule_timeout`` stopped during
    ``fit`` was stopped, by name).
    """

    code_rules: tuple[Rule, ...]
    n_code_rules: int
    rule_timeout: float | None
    n_examples: int
    random_state: int | None
    code_rules_: tuple[Rule, ...]
    stopped_rules_: dict[str, str]

    def _check_classes(self, classes: Classes) -> None:
        super()._check_classes(classes)
        if self.rule_timeout is not None and not self.rule_timeout > 0:
            raise ValueError(
                f"rule_timeout must be positive or None, got {self.rule_timeout!r}."
            )

    def _codes(self) -> bool:
        """Whether ``fit`` runs code rules: yours, or the generator's."""
        return bool(self.code_rules or self.n_code_rules)

    def _coded(self) -> tuple[Rule, ...]:
        """The code rules in use; none in a model fitted without, or saved before."""
        return getattr(self, "code_rules_", ())

    def _records(self) -> list[dict[str, object]]:
        """The rows of the run's table, for code rules to read.

        Raises:
            DataError: The run was given plain text, which has no columns.
        """
        if (table := run_table()) is None:
            raise DataError(
                "Code rules read a sample's columns, and X is plain text: give "
                "X as a DataFrame."
            )
        return to_records(table)

    def _rules_plan(self) -> list[UsageRecord]:
        """The calls that write code rules; checks the table is there for them."""
        if not self._codes():
            return []
        records = self._records()
        if not self.n_code_rules:
            return []
        sizes = prompt_sizes(self.n_code_rules)
        shown = [json.dumps(r, default=str, ensure_ascii=False) for r in records]
        schema = records_schema(records, self._rules_description())
        prompt = (
            text_tokens(build_system_prompt(schema, (), sizes[0]))
            + text_tokens(build_user_prompt("", sizes[0]))
            + min(self.n_examples, len(shown)) * mean_tokens(shown)
        )
        writer = self._models("generator", "generate")
        return [estimate_generations(writer, prompt, calls=len(sizes))]

    def _rules_description(self) -> str:
        """What a record is, for the prompt that writes code rules."""
        return f"One sample of this task, as a dict of its columns: {self._task()}"

    async def _write_rules(
        self,
        records: list[dict[str, object]],
        y: Labels,
        rows: npt.NDArray[np.intp],
        positive: str,
        session: LLMSession,
    ) -> list[Rule]:
        """Code rules written from labelled ``rows``, a prompt for each 30.

        Each prompt shows another draw of ``n_examples`` rows, half of them of
        the class ``positive``, which the rules are to find. A prompt that
        writes nothing is skipped; if none writes any, the fit goes on without.
        """
        if not self.n_code_rules:
            return []
        writer = self._models("generator", "generate")
        seen = take(records, rows)
        labels = [str(label) for label in self.classes_[y[rows]]]
        schema = records_schema(seen, self._rules_description())
        sizes = prompt_sizes(self.n_code_rules)
        seed = self.random_state
        calls = [
            write_rules(
                session,
                writer,
                schema,
                format_samples(
                    seen,
                    labels,
                    self.n_examples,
                    positive=positive,
                    random_state=None if seed is None else seed + draw,
                ),
                size,
                draw=draw,
            )
            for draw, size in enumerate(sizes)
        ]
        try:
            written = await most_written(calls, "rule prompts")
        except NoOutputError as error:
            logger.warning(f"No code rules were written; going on without: {error}")
            return []
        return [rule for batch in written for rule in batch][: self.n_code_rules]

    async def _run_rules(
        self,
        rules: Sequence[Rule],
        records: Sequence[Mapping[str, object]],
        *,
        keep: bool = False,
    ) -> tuple[list[Rule], npt.NDArray[np.float64], dict[str, str]]:
        """Each rule's 1 or 0 (columns) for each record (rows), run off the event loop.

        The one place a model runs rule code: through ``FeatureEvaluator``,
        which checks each rule before it runs, gives it only safe built-ins
        and, with ``rule_timeout``, stops one that runs longer on a record.

        Returns:
            The rules that were not stopped, their columns, and why each of the
            others was stopped, by name. With ``keep``, for ``predict``, a
            stopped rule stays, as a column of 0.
        """
        evaluator = FeatureEvaluator(rules, rule_timeout=self.rule_timeout)
        frame = await asyncio.to_thread(evaluator.evaluate_df, records)
        stopped = evaluator.stopped_rules
        ran = [rule for rule in rules if keep or rule.name not in stopped]
        columns = frame[[rule.name for rule in ran]].to_numpy(dtype=np.float64)
        return ran, columns, stopped


def prompt_sizes(n_rules: int) -> list[int]:
    """Rules asked of each prompt: ``RULES_PER_PROMPT``, the last one the rest."""
    full, rest = divmod(n_rules, RULES_PER_PROMPT)
    return [RULES_PER_PROMPT] * full + ([rest] if rest else [])


def distinct(rules: Sequence[Rule], taken: Sequence[str] = ()) -> list[Rule]:
    """Rules in order, one per expression, each under a name of its own.

    A name met before, or one of ``taken`` (a model's questions), gets ``_2``,
    ``_3``...
    """
    used, expressions = set(taken), set[str]()
    kept: list[Rule] = []
    for rule in rules:
        if (expression := rule.expression.strip()) in expressions:
            continue
        expressions.add(expression)
        name, n = rule.name, 1
        while name in used:
            n += 1
            name = f"{rule.name}_{n}"
        used.add(name)
        kept.append(Rule(name, rule.description, rule.expression))
    return kept


def compiling(rules: Sequence[Rule], *, given: bool) -> list[Rule]:
    """The rules that pass ``FeatureEvaluator``'s checks.

    Raises:
        ValueError: One of your own rules (``given``) does not pass; a rule the
            generator wrote is dropped instead.
    """
    if not rules:
        return []
    errors = FeatureEvaluator(distinct(rules)).compilation_errors
    if given and errors:
        raise ValueError(f"code_rules has rules that cannot run: {errors}.")
    return [rule for rule in distinct(rules) if rule.name not in errors]
