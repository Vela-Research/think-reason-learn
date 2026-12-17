"""RRF with code rules: columns read as data beside the questions a model answers."""

from __future__ import annotations

import asyncio
import json
import pickle
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from think_reason_learn import LLM
from think_reason_learn.core._classifier import run_table
from think_reason_learn.core._data import table_of, to_records
from think_reason_learn.exceptions import (
    BudgetExceededError,
    DataError,
    NoOutputError,
)
from think_reason_learn.features import Rule, _worker
from think_reason_learn.features._prompts import records_schema
from think_reason_learn.llm import Price, Question, Usage, config_context
from think_reason_learn.rrf import RRF
from think_reason_learn.testing import (
    FakeLLM,
    GenerateRequest,
    check_classifier,
    fake_llms,
)

KEYWORDS = {
    "Is the founder an engineer?": "engineer",
    "Is the founder a lawyer?": "lawyer",
}
TRAITS = ["engineer", "lawyer", "chef", "engineer exit", "poet"]
N = 60
FOUNDERS = pd.DataFrame(
    {
        "bio": [f"founder {i}: {TRAITS[i % len(TRAITS)]}" for i in range(N)],
        "revenue": [(i * 7 % 20) * 100_000 for i in range(N)],
        "team": [None if i % 6 == 0 else i % 4 + 1 for i in range(N)],
    }
)
LABELS = ["YES" if revenue > 1_000_000 else "NO" for revenue in FOUNDERS["revenue"]]
"""The label is in a number: no keyword in the text gives it away."""

BIG = Rule(
    "big",
    "Revenue is over a million",
    "lambda record: record.get('revenue', 0) > 1_000_000",
)
SMALL_TEAM = Rule(
    "small_team", "At most two people", "lambda record: record.get('team', 9) <= 2"
)
ESCAPE = Rule("escape", "Reaches for the system", "lambda record: __import__('os')")
NEVER = Rule("never", "Never ends", "lambda record: sum(range(10**12)) > 0")
WRITTEN = [BIG, ESCAPE, SMALL_TEAM]


def write(request: GenerateRequest) -> str | dict[str, object]:
    if request.schema is None:
        return "Look at the founder's background."
    if "rules" in request.schema.model_fields:
        return {
            "rules": [
                {
                    "name": r.name,
                    "description": r.description,
                    "expression": r.expression,
                }
                for r in WRITTEN
            ]
        }
    return {"questions": list(KEYWORDS)}


def answer(sample: str, question: Question) -> str:
    return "YES" if KEYWORDS.get(question.text, "?") in sample else "NO"


rrf = partial(
    RRF,
    task="Will the founder succeed?",
    generator="fake:writer",
    answerer="fake:judge",
    n_prompts=2,
    cv=3,
)


@pytest.fixture
def scripted() -> tuple[FakeLLM, FakeLLM]:
    return FakeLLM(generate=write), FakeLLM(answer=answer)


def test_a_code_rule_is_weighed_beside_the_questions(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    _, judge = fakes
    plain = rrf().fit(FOUNDERS, LABELS)
    assert (plain.predict(FOUNDERS) == np.array(LABELS)).mean() < 0.8
    model = rrf(code_rules=(BIG, SMALL_TEAM)).fit(FOUNDERS, LABELS)
    assert BIG in model.code_rules_
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()
    # The frame lists the rules after the questions, with the code that runs.
    scored = model.questions_
    assert list(scored["question"])[-2:] == [BIG.description, SMALL_TEAM.description]
    assert list(scored["code"]) == ["", "", BIG.expression, SMALL_TEAM.expression]
    # Predicting asks the answerer its questions only: a code rule costs no call.
    before = judge.n_calls
    new = FOUNDERS.iloc[:5]
    columns = model.answers(new)
    assert list(columns.columns) == [
        *model.rules_,
        *(r.name for r in model.code_rules_),
    ]
    assert list(columns["big"]) == [float(r > 1_000_000) for r in new["revenue"]]
    assert judge.n_calls - before == 5 * len(model.rules_)


def test_the_combiner_reads_its_columns_in_order(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    # The rule ranks above the question, so the weights are put back in order:
    # the questions' columns first, then the code rules'.
    labels = [
        "YES" if revenue > 1_000_000 or "lawyer" in bio else "NO"
        for bio, revenue in zip(FOUNDERS["bio"], FOUNDERS["revenue"], strict=True)
    ]
    model = rrf(code_rules=(BIG,)).fit(FOUNDERS, labels)
    assert model.rules_ and model.code_rules_ == (BIG,)
    assert model.combiner_ is not None
    assert len(model.combiner_.coef) == len(model.rules_) + 1
    lawyer = model.rules_.index("Is the founder a lawyer?")
    assert model.combiner_.coef[lawyer] > 0 and model.combiner_.coef[-1] > 0
    assert (model.predict(FOUNDERS) == np.array(labels)).all()


def test_the_vote_counts_code_rules(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = rrf(combiner="vote", code_rules=(BIG,)).fit(FOUNDERS, LABELS)
    assert model.code_rules_ == (BIG,) and model.combiner_ is None
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()


def test_the_generator_writes_rules_in_the_fits_session(
    fakes: tuple[FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    writer, _ = fakes
    model = rrf(n_code_rules=3).fit(FOUNDERS, LABELS)
    # The rule that reaches for the system is refused by the evaluator's checks.
    assert [r.name for r in model.code_rules_] == ["big"]
    assert "escape" in caplog.text and "escape" not in set(model.questions_["question"])
    [asked] = [c for c in writer.calls if c.schema and "rules" in c.schema.model_fields]
    assert '"revenue": int' in (asked.instructions or "")
    prompt = asked.prompt or ""
    assert '"revenue": ' in prompt and "[positive: YES]" in prompt
    # One more call by the generator than without rules, in usage_ and the estimate.
    plain = rrf().fit(FOUNDERS, LABELS)
    assert _writes(model.usage_) == _writes(plain.usage_) + 1
    extra = rrf(n_code_rules=3).estimate_cost(FOUNDERS, LABELS)
    assert _writes(extra) == _writes(rrf().estimate_cost(FOUNDERS, LABELS)) + 1
    more = rrf(n_code_rules=70).estimate_cost(FOUNDERS, LABELS)  # 30, 30 and 10
    assert _writes(more) == _writes(extra) + 2


def _writes(usage: Usage) -> int:
    """Calls by the generator, those answered from the cache included."""
    return sum(record.calls for record in usage if record.role == "generator")


def test_writing_rules_is_under_the_cost_cap() -> None:
    writer = FakeLLM(generate=write, tokens=(6_000, 15_000))
    model = rrf(
        generator=LLM("fake:writer", price=Price(0.5, 2.0)), n_prompts=0, n_code_rules=3
    )
    with (
        fake_llms(writer=writer, judge=FakeLLM(answer=answer)),
        config_context(max_cost_usd=0.001),
        pytest.raises(BudgetExceededError),
    ):
        model.fit(FOUNDERS, LABELS)
    assert writer.n_calls == 0  # refused before it was sent


def test_code_rules_alone_need_no_model(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    writer, judge = fakes
    model = RRF(task="t", answerer="fake:judge", n_prompts=0, code_rules=(BIG,))
    assert model.estimate_cost(FOUNDERS, LABELS).calls == 0
    model.fit(FOUNDERS, LABELS)
    assert model.rules_ == () and model.code_rules_ == (BIG,)
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()
    assert model.estimate_cost(FOUNDERS).calls == 0
    assert writer.n_calls == judge.n_calls == model.usage_.calls == 0


def test_a_rule_of_yours_that_cannot_run_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    with pytest.raises(ValueError, match="code_rules has rules that cannot run"):
        rrf(code_rules=(BIG, ESCAPE)).fit(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_plain_text_has_no_columns_for_code_rules(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    texts = list(FOUNDERS["bio"])
    for model in (rrf(code_rules=(BIG,)), rrf(n_code_rules=3)):
        with pytest.raises(DataError, match="X is plain text"):
            model.fit(texts, LABELS)
        with pytest.raises(DataError, match="X is plain text"):
            model.estimate_cost(texts, LABELS)
    assert writer.n_calls == judge.n_calls == 0
    fitted = rrf(code_rules=(BIG,)).fit(FOUNDERS, LABELS)
    with pytest.raises(DataError, match="X is plain text"):
        fitted.predict(texts)


def test_a_fitted_column_missing_at_predict_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    # A rule would read a missing column as a value left out: 0 on every row.
    _, judge = fakes
    labels = [
        "YES" if revenue > 1_000_000 or "lawyer" in bio else "NO"
        for bio, revenue in zip(FOUNDERS["bio"], FOUNDERS["revenue"], strict=True)
    ]
    model = rrf(code_rules=(BIG,)).fit(FOUNDERS, labels)
    assert model.rules_ and model.code_rules_ == (BIG,)  # it asks and computes
    loaded = RRF.load(model.save(tmp_path / "model"))
    before = judge.n_calls
    without = FOUNDERS[["bio", "team"]]
    for ask in (model.predict, model.predict_proba, model.answers, loaded.predict):
        with pytest.raises(DataError, match="the model was fitted on"):
            ask(without)
        with pytest.raises(DataError, match="X is plain text"):
            ask(list(FOUNDERS["bio"]))
    assert judge.n_calls == before


def test_a_saved_model_runs_its_rules_again(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    model = rrf(n_code_rules=3, code_rules=(SMALL_TEAM,)).fit(FOUNDERS, LABELS)
    proba = model.predict_proba(FOUNDERS)
    folder = model.save(tmp_path / "model")
    saved = json.loads((folder / "model.json").read_text())
    assert BIG.expression in json.dumps(saved["fitted"]["code_rules_"])
    assert saved["summary"]["code_rules"][0]["expression"]
    loaded = RRF.load(folder)
    assert loaded.code_rules_ == model.code_rules_ and loaded.code_rules == (
        SMALL_TEAM,
    )
    assert np.allclose(loaded.predict_proba(FOUNDERS), proba)
    assert np.allclose(pickle.loads(pickle.dumps(model)).predict_proba(FOUNDERS), proba)


def test_a_model_saved_by_0_4_2_still_loads(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    writer, _ = fakes
    model = rrf().fit(FOUNDERS, LABELS)
    assert writer.n_calls == 1 + 2  # the instructions and two prompts, as before
    assert "code" not in model.questions_ and not hasattr(model, "code_rules_")
    file = model.save(tmp_path / "model") / "model.json"
    saved = json.loads(file.read_text())
    assert "code_rules_" not in saved["fitted"] and "code_rules" not in saved["summary"]
    for setting in ("code_rules", "n_code_rules", "rule_timeout"):  # 0.4.2 had none
        del saved["params"][setting]
    file.write_text(json.dumps(saved))
    loaded = RRF.load(file.parent)
    assert (loaded.code_rules, loaded.n_code_rules) == ((), 0)
    assert np.allclose(loaded.predict_proba(FOUNDERS), model.predict_proba(FOUNDERS))
    assert list(loaded.answers(FOUNDERS.iloc[:3]).columns) == list(model.rules_)


def test_two_predictions_at_once_read_their_own_rows(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    model = RRF(task="t", n_prompts=0, code_rules=(BIG,)).fit(FOUNDERS, LABELS)
    first, second = FOUNDERS.iloc[:20], FOUNDERS.iloc[20:].iloc[::-1]

    async def both() -> list[list[str]]:
        found = await asyncio.gather(model.apredict(first), model.apredict(second))
        return [list(labels) for labels in found]

    assert asyncio.run(both()) == [LABELS[:20], LABELS[20:][::-1]]
    assert run_table() is None  # nothing is kept once a run is over


def test_a_rule_that_never_ends_is_stopped_and_named(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    model = rrf(code_rules=(NEVER, BIG), rule_timeout=0.2).fit(FOUNDERS, LABELS)
    assert model.stopped_rules_ == {"never": "ran longer than 0.2 s on one record"}
    assert model.code_rules_ == (BIG,)
    assert NEVER.description not in set(model.questions_["question"])
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()
    loaded = RRF.load(model.save(tmp_path / "model"))
    assert loaded.stopped_rules_ == model.stopped_rules_ and loaded.rule_timeout == 0.2
    # Without a stopped rule the fit says so, and without code rules says nothing.
    assert rrf(code_rules=(BIG,)).fit(FOUNDERS, LABELS).stopped_rules_ == {}
    assert not hasattr(rrf().fit(FOUNDERS, LABELS), "stopped_rules_")


def test_a_written_rule_that_never_ends_does_not_hang_the_fit(
    fakes: tuple[FakeLLM, FakeLLM], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tests.rrf.test_code_rules.WRITTEN", [NEVER, BIG, ESCAPE])
    model = rrf(n_code_rules=3, rule_timeout=0.2).fit(FOUNDERS, LABELS)
    assert list(model.stopped_rules_) == ["never"]
    assert [rule.name for rule in model.code_rules_] == ["big"]
    # With nothing else to weigh, the fit says why it has nothing.
    alone = RRF(task="t", n_prompts=0, code_rules=(NEVER,), rule_timeout=0.2)
    with pytest.raises(NoOutputError, match="Every code rule was stopped"):
        alone.fit(FOUNDERS, LABELS)


def test_a_rule_stopped_at_predict_counts_as_no(
    fakes: tuple[FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    # It ends on every fitted row, and never on a row with a team of 99.
    slow = Rule(
        "slow",
        "Revenue is over a million",
        "lambda record: record.get('revenue', 0) > 1_000_000 "
        "and sum(range(10**12 if record.get('team') == 99 else 1)) >= 0",
    )
    model = RRF(task="t", n_prompts=0, code_rules=(slow,), rule_timeout=0.2)
    model.fit(FOUNDERS, LABELS)
    assert model.code_rules_ == (slow,) and model.stopped_rules_ == {}
    new = FOUNDERS.iloc[:6].assign(team=[1, 2, 99, 3, 4, 1])
    assert list(model.answers(new)["slow"]) == [0.0] * 6
    assert "Rule slow ran longer than 0.2 s" in caplog.text
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()  # tried again


def test_the_limit_costs_one_process_a_run_and_none_when_off(
    fakes: tuple[FakeLLM, FakeLLM], monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Mock(wraps=_worker.subprocess.run)
    monkeypatch.setattr(_worker.subprocess, "run", started)
    assert RRF().rule_timeout == 1.0
    limited = rrf(code_rules=(BIG, SMALL_TEAM)).fit(FOUNDERS, LABELS)
    assert started.call_count == 1
    proba = limited.predict_proba(FOUNDERS)
    assert started.call_count == 2
    rrf().fit(FOUNDERS, LABELS).predict(FOUNDERS)  # no code rules: no process
    free = rrf(code_rules=(BIG, SMALL_TEAM), rule_timeout=None).fit(FOUNDERS, LABELS)
    assert np.array_equal(free.predict_proba(FOUNDERS), proba)
    assert started.call_count == 2


def test_a_limit_that_is_not_positive_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    for limit in (0, -1.0):
        model = rrf(code_rules=(BIG,), rule_timeout=limit)
        with pytest.raises(ValueError, match="rule_timeout must be positive or None"):
            model.fit(FOUNDERS, LABELS)
        with pytest.raises(ValueError, match="rule_timeout must be positive or None"):
            model.estimate_cost(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_code_rules_keep_the_contract(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    check_classifier(lambda: rrf(n_code_rules=3), FOUNDERS, LABELS, tmp_path)


def test_records_are_what_a_prompt_shows() -> None:
    table = pd.DataFrame(
        {
            "revenue": np.array([1.5, np.nan]),
            "staff": np.array([3, 4], dtype=np.int64),
            "founded": [pd.Timestamp("2020-01-02"), pd.NaT],
            "jobs": [[{"role": "CTO"}], []],
            7: ["x", None],
        }
    )
    first, second = to_records(table)
    assert first == {
        "revenue": 1.5,
        "staff": 3,
        "founded": "2020-01-02 00:00:00",
        "jobs": [{"role": "CTO"}],
        "7": "x",
    }
    assert type(first["staff"]) is int and second == {"staff": 4, "jobs": []}
    assert table_of(["a text"]) is None and table_of(np.array([["a"], ["b"]])) is None
    wide = table_of(np.array([[1, 2], [3, 4]]))
    assert wide is not None and to_records(wide)[1] == {"0": 3, "1": 4}


def test_a_schema_is_read_from_the_records() -> None:
    schema = records_schema(to_records(FOUNDERS), "Founders.")
    assert schema.param_name == "record" and schema.example_rules == ()
    assert schema.schema_text.splitlines()[:3] == [
        "record = {",
        '    "bio": str,  # e.g. "founder 0: engineer"',
        '    "revenue": int,  # e.g. 0',
    ]
    mixed = records_schema([{"a": 1}, {"a": "x" * 100, "b": None}], "Mixed.")
    assert '"a": int | str,  # e.g. 1' in mixed.schema_text
