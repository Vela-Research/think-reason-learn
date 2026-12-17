"""Policy Induction with code rules: columns weighed beside the policy's rules."""

from __future__ import annotations

import json
import pickle
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from think_reason_learn.exceptions import DataError
from think_reason_learn.features import Rule, _worker
from think_reason_learn.llm import Question, Usage
from think_reason_learn.policy_induction import PolicyInduction
from think_reason_learn.testing import (
    FakeLLM,
    GenerateRequest,
    check_classifier,
    fake_llms,
)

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
"""The label is in a number: no rule about the text gives it away."""
MIXED = [
    "YES" if revenue > 1_000_000 or "lawyer" in bio else "NO"
    for bio, revenue in zip(FOUNDERS["bio"], FOUNDERS["revenue"], strict=True)
]
"""The policy's rule about lawyers and the code rule ``big`` each carry a part."""
NEW = FOUNDERS.assign(
    bio=[f"newcomer {i}: {TRAITS[i % len(TRAITS)]}" for i in range(N)]
)
"""The same founders under texts no model has answered about, so none is cached."""
POLICY = ("Founders who are lawyers succeed.", "Founders who are engineers succeed.")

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
        return "Judge the founder."
    if request.schema.__name__ == "GeneratedRules":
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
    return {"rules": list(POLICY)}


def judge_answer(sample: str, question: Question) -> float:
    """A decision model: positive when the sample has the rule's trait."""
    trait = "engineer" if "engineer" in question.text else "lawyer"
    return 0.9 if trait in sample else 0.1


policy_induction = partial(
    PolicyInduction,
    task="Will the founder succeed?",
    generator="fake:writer",
    answerer="fake:judge",
    n_samples=12,
    batch_size=4,
    cv=3,
)
"""0.2's method, whose ``"rules"`` predictor weighs each rule."""


@pytest.fixture
def scripted() -> tuple[FakeLLM, FakeLLM]:
    return FakeLLM(generate=write), FakeLLM(answer=judge_answer, kind="decision")


def _coded(usage: Usage) -> int:
    """Calls by the generator, those answered from the cache included."""
    return sum(record.calls for record in usage if record.role == "generator")


def test_a_code_rule_is_weighed_beside_the_policy(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    _, judge = fakes
    plain = policy_induction().fit(FOUNDERS, MIXED)
    assert (plain.predict(FOUNDERS) == np.array(MIXED)).mean() < 0.9
    model = policy_induction(code_rules=(BIG, SMALL_TEAM)).fit(FOUNDERS, MIXED)
    assert model.policy_ == POLICY  # the policy stays text
    assert POLICY[0] in model.weighted_rules_ and BIG in model.code_rules_
    assert model.stopped_rules_ == {}
    # The weights are in the order predict reads the columns: rules, then code rules.
    assert model.combiner_ is not None
    weighed = len(model.weighted_rules_) + len(model.code_rules_)
    assert len(model.combiner_.coef) == weighed
    lawyer = model.weighted_rules_.index(POLICY[0])
    big = len(model.weighted_rules_) + model.code_rules_.index(BIG)
    assert model.combiner_.coef[lawyer] > 0 and model.combiner_.coef[big] > 0
    assert (model.predict(FOUNDERS) == np.array(MIXED)).all()
    # Predicting asks the answerer the weighed rules only, in one call a sample:
    # a code rule costs no call.
    before = judge.n_calls
    model.predict(NEW.iloc[:5])
    assert judge.n_calls - before == 5
    [asked] = {call.questions for call in judge.calls[before:]}
    assert len(asked) == len(model.weighted_rules_)


def test_code_rules_alone_ask_nothing_at_predict() -> None:
    def says_no(sample: str, question: Question) -> float:
        return 0.0  # to every sample: no rule of the policy gets a weight

    judge = FakeLLM(answer=says_no, kind="decision")
    with fake_llms(writer=FakeLLM(generate=write), judge=judge):
        model = policy_induction(code_rules=(BIG,)).fit(FOUNDERS, LABELS)
        assert model.weighted_rules_ == () and model.code_rules_ == (BIG,)
        before = judge.n_calls
        assert (model.predict(NEW) == np.array(LABELS)).all()
        assert judge.n_calls == before and model.estimate_cost(NEW).calls == 0


def test_the_whole_policy_predictor_takes_no_code_rules(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    for model in (
        policy_induction(predictor="policy", code_rules=(BIG,)),
        policy_induction(predictor="policy", n_code_rules=3),
    ):
        for run in (model.fit, model.estimate_cost):
            with pytest.raises(ValueError, match='use predictor="rules"'):
                run(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0
    policy_induction(predictor="policy").fit(FOUNDERS, LABELS)  # as before, without


def test_the_generator_writes_rules_in_the_fits_session(
    fakes: tuple[FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    writer, _ = fakes
    model = policy_induction(n_code_rules=3).fit(FOUNDERS, LABELS)
    # The rule that reaches for the system is refused by the evaluator's checks.
    assert BIG in model.code_rules_ and "escape" in caplog.text
    assert ESCAPE not in model.code_rules_
    [asked] = [c for c in writer.calls if c.schema and c.schema.__name__ != "_Policy"]
    assert '"revenue": int' in (asked.instructions or "")
    prompt = asked.prompt or ""
    assert '"revenue": ' in prompt and "[positive: YES]" in prompt
    # One more call by the generator than without rules, in usage_ and the estimate.
    plain = policy_induction().fit(FOUNDERS, LABELS)
    assert _coded(model.usage_) == _coded(plain.usage_) + 1
    extra = policy_induction(n_code_rules=3).estimate_cost(FOUNDERS, LABELS)
    assert (
        _coded(extra) == _coded(policy_induction().estimate_cost(FOUNDERS, LABELS)) + 1
    )
    # A given policy that is not refined needs a generator again, to write rules.
    given = partial(policy_induction, generator=None, initial_policy=POLICY, n_rounds=0)
    given().fit(FOUNDERS, LABELS)
    with pytest.raises(ValueError, match="needs generator"):
        given(n_code_rules=3).fit(FOUNDERS, LABELS)


def test_a_rule_that_never_ends_is_stopped_and_named(
    fakes: tuple[FakeLLM, FakeLLM], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = policy_induction(code_rules=(NEVER, BIG), rule_timeout=0.2)
    model.fit(FOUNDERS, LABELS)
    assert model.stopped_rules_ == {"never": "ran longer than 0.2 s on one record"}
    assert model.code_rules_ == (BIG,)
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()
    # One the generator wrote is stopped the same way, and the fit goes on.
    monkeypatch.setattr("tests.policy_induction.test_code_rules.WRITTEN", [NEVER, BIG])
    written = policy_induction(n_code_rules=2, rule_timeout=0.2).fit(FOUNDERS, LABELS)
    assert list(written.stopped_rules_) == ["never"] and written.code_rules_ == (BIG,)


def test_the_limit_costs_one_process_a_run(
    fakes: tuple[FakeLLM, FakeLLM], monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Mock(wraps=_worker.subprocess.run)
    monkeypatch.setattr(_worker.subprocess, "run", started)
    assert PolicyInduction().rule_timeout == 1.0
    model = policy_induction(code_rules=(BIG, SMALL_TEAM)).fit(FOUNDERS, MIXED)
    assert started.call_count == 1
    proba = model.predict_proba(FOUNDERS)
    assert started.call_count == 2
    policy_induction().fit(FOUNDERS, MIXED).predict(FOUNDERS)  # no code rules
    free = policy_induction(code_rules=(BIG, SMALL_TEAM), rule_timeout=None)
    assert np.array_equal(free.fit(FOUNDERS, MIXED).predict_proba(FOUNDERS), proba)
    assert started.call_count == 2


def test_what_cannot_run_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    with pytest.raises(ValueError, match="code_rules has rules that cannot run"):
        policy_induction(code_rules=(BIG, ESCAPE)).fit(FOUNDERS, LABELS)
    limited = policy_induction(code_rules=(BIG,), rule_timeout=-1)
    for run in (limited.fit, limited.estimate_cost):
        with pytest.raises(ValueError, match="rule_timeout must be positive or None"):
            run(FOUNDERS, LABELS)
    texts = list(FOUNDERS["bio"])
    for model in (
        policy_induction(code_rules=(BIG,)),
        policy_induction(n_code_rules=3),
    ):
        for run in (model.fit, model.estimate_cost):
            with pytest.raises(DataError, match="X is plain text"):
                run(texts, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_a_fitted_column_missing_at_predict_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    _, judge = fakes
    model = policy_induction(code_rules=(BIG,)).fit(FOUNDERS, MIXED)
    assert model.weighted_rules_ and model.code_rules_ == (BIG,)
    loaded = PolicyInduction.load(model.save(tmp_path / "model"))
    before = judge.n_calls
    without = NEW[["bio", "team"]]
    for ask in (model.predict, model.predict_proba, loaded.predict):
        with pytest.raises(DataError, match="the model was fitted on"):
            ask(without)
        with pytest.raises(DataError, match="X is plain text"):
            ask(list(NEW["bio"]))
    assert judge.n_calls == before


def test_a_saved_model_runs_its_rules_again(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    model = policy_induction(n_code_rules=3, code_rules=(SMALL_TEAM,))
    model.fit(FOUNDERS, MIXED)
    proba = model.predict_proba(FOUNDERS)
    folder = model.save(tmp_path / "model")
    saved = json.loads((folder / "model.json").read_text())
    assert BIG.expression in json.dumps(saved["fitted"]["code_rules_"])
    assert saved["summary"]["code_rules"][0]["expression"]
    loaded = PolicyInduction.load(folder)
    assert loaded.code_rules_ == model.code_rules_ and BIG in loaded.code_rules_
    assert loaded.code_rules == (SMALL_TEAM,) and loaded.stopped_rules_ == {}
    assert np.allclose(loaded.predict_proba(FOUNDERS), proba)
    assert np.allclose(pickle.loads(pickle.dumps(model)).predict_proba(FOUNDERS), proba)


def test_a_model_saved_before_still_loads(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    model = policy_induction().fit(FOUNDERS, MIXED)
    assert not hasattr(model, "code_rules_") and not hasattr(model, "stopped_rules_")
    file = model.save(tmp_path / "model") / "model.json"
    saved = json.loads(file.read_text())
    assert "code_rules_" not in saved["fitted"] and "code_rules" not in saved["summary"]
    for setting in ("code_rules", "n_code_rules", "rule_timeout"):  # not there before
        del saved["params"][setting]
    file.write_text(json.dumps(saved))
    loaded = PolicyInduction.load(file.parent)
    assert (loaded.code_rules, loaded.n_code_rules) == ((), 0)
    assert np.allclose(loaded.predict_proba(FOUNDERS), model.predict_proba(FOUNDERS))


def test_code_rules_keep_the_contract(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    check_classifier(
        lambda: policy_induction(n_code_rules=3), FOUNDERS, LABELS, tmp_path
    )
