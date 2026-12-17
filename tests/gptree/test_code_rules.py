"""GPTree with code rules: columns read as data beside the questions a model answers."""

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

from think_reason_learn.exceptions import DataError, NoOutputError
from think_reason_learn.features import Rule, _worker
from think_reason_learn.gptree import GPTree
from think_reason_learn.llm import Question, Usage, YesNoQuestion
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
MIXED = [
    "YES" if revenue > 1_000_000 or "lawyer" in bio else "NO"
    for bio, revenue in zip(FOUNDERS["bio"], FOUNDERS["revenue"], strict=True)
]
"""A question and the rule ``big`` each carry part of these."""
NEW = FOUNDERS.assign(
    bio=[f"newcomer {i}: {TRAITS[i % len(TRAITS)]}" for i in range(N)]
)
"""The same founders under texts no model has answered about, so none is cached."""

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
    return {"questions": [{"text": text} for text in KEYWORDS]}


def answer(sample: str, question: Question) -> str:
    return "YES" if KEYWORDS.get(question.text, "?") in sample else "NO"


tree = partial(
    GPTree,
    task="Will the founder succeed?",
    generator="fake:writer",
    answerer="fake:judge",
)


@pytest.fixture
def scripted() -> tuple[FakeLLM, FakeLLM]:
    return FakeLLM(generate=write), FakeLLM(answer=answer)


def _asked(model: GPTree) -> int:
    """Training samples at the nodes whose question the answerer is asked."""
    return sum(
        node.n_samples
        for node in model.tree_.nodes
        if not node.is_leaf and node.computed is None
    )


def test_a_code_rule_splits_a_node_at_no_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    _, judge = fakes
    plain = tree().fit(FOUNDERS, LABELS)
    assert (plain.predict(FOUNDERS) == np.array(LABELS)).mean() < 0.9
    model = tree(code_rules=(BIG, SMALL_TEAM)).fit(FOUNDERS, LABELS)
    root = model.tree_.nodes[0]
    assert root.computed == "big" and root.question == YesNoQuestion(BIG.description)
    assert model.code_rules_ == (BIG,) and model.stopped_rules_ == {}
    assert len(model.tree_.nodes) == 3
    # Predicting asks the answerer nothing: the one split is a code rule.
    before = judge.n_calls
    assert (model.predict(NEW) == np.array(LABELS)).all()
    assert judge.n_calls == before and model.estimate_cost(NEW).calls == 0
    # The frame and the figure say which node no model is asked at.
    frame = model.tree_.to_frame(list(model.classes_))
    assert list(frame["computed"]) == ["big", None, None]
    assert "computed" not in plain.tree_.to_frame(list(plain.classes_))
    assert "computed: big" in model.export_graphviz()
    assert "computed" not in plain.export_graphviz()


def test_rules_and_questions_split_one_tree(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    _, judge = fakes
    model = tree(code_rules=(BIG,)).fit(FOUNDERS, MIXED)
    inner = [node for node in model.tree_.nodes if not node.is_leaf]
    assert [node.computed for node in inner] == ["big", None]
    assert inner[1].question == YesNoQuestion("Is the founder a lawyer?")
    # Only the samples that reach the question are put to the answerer.
    before = judge.n_calls
    assert (model.predict(NEW) == np.array(MIXED)).all()
    assert judge.n_calls - before == _asked(model) < len(NEW)
    assert 0 < model.estimate_cost(FOUNDERS).calls <= len(FOUNDERS)
    leaves = model.apply(FOUNDERS)
    assert {int(leaf) for leaf in leaves} == {
        node.id for node in model.tree_.nodes if node.is_leaf
    }


def test_a_code_rule_wins_a_tie_with_a_question(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    # The rule and "Is the founder an engineer?" split the root equally well.
    labels = ["YES" if "engineer" in bio else "NO" for bio in FOUNDERS["bio"]]
    says = Rule(
        "says_engineer",
        "The bio says engineer",
        "lambda record: 'engineer' in record.get('bio', '')",
    )
    asked = tree().fit(FOUNDERS, labels)
    assert asked.tree_.nodes[0].question == YesNoQuestion("Is the founder an engineer?")
    model = tree(code_rules=(says,)).fit(FOUNDERS, labels)
    assert model.tree_.nodes[0].computed == "says_engineer"
    assert len(model.tree_.nodes) == len(asked.tree_.nodes) == 3


def test_the_generator_writes_rules_in_the_fits_session(
    fakes: tuple[FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    writer, _ = fakes
    model = tree(n_code_rules=3).fit(FOUNDERS, LABELS)
    # The rule that reaches for the system is refused by the evaluator's checks.
    assert [r.name for r in model.code_rules_] == ["big"] and "escape" in caplog.text
    [asked] = [c for c in writer.calls if c.schema and "rules" in c.schema.model_fields]
    assert '"revenue": int' in (asked.instructions or "")
    prompt = asked.prompt or ""
    assert '"revenue": ' in prompt and "[positive: YES]" in prompt
    assert sum(r.calls for r in model.usage_ if r.role == "generator") == writer.n_calls
    # One call for each 30 rules, in the estimate too.
    plain = _writes(tree().estimate_cost(FOUNDERS, LABELS))
    assert _writes(tree(n_code_rules=3).estimate_cost(FOUNDERS, LABELS)) == plain + 1
    assert _writes(tree(n_code_rules=70).estimate_cost(FOUNDERS, LABELS)) == plain + 3


def _writes(usage: Usage) -> int:
    """Calls by the generator, those answered from the cache included."""
    return sum(record.calls for record in usage if record.role == "generator")


def test_a_rule_that_never_ends_is_stopped_and_named(
    fakes: tuple[FakeLLM, FakeLLM], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tree(code_rules=(NEVER, BIG), rule_timeout=0.2).fit(FOUNDERS, LABELS)
    assert model.stopped_rules_ == {"never": "ran longer than 0.2 s on one record"}
    assert model.code_rules_ == (BIG,) and model.tree_.nodes[0].computed == "big"
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()
    # One the generator wrote is stopped the same way, and the fit goes on.
    monkeypatch.setattr("tests.gptree.test_code_rules.WRITTEN", [NEVER, BIG])
    written = tree(n_code_rules=2, rule_timeout=0.2).fit(FOUNDERS, LABELS)
    assert list(written.stopped_rules_) == ["never"]
    assert written.code_rules_ == (BIG,)
    # With every rule stopped the tree grows from its questions.
    asked = tree(code_rules=(NEVER,), rule_timeout=0.2).fit(FOUNDERS, MIXED)
    assert asked.code_rules_ == () and list(asked.stopped_rules_) == ["never"]
    assert not any(node.computed for node in asked.tree_.nodes)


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
    model = tree(code_rules=(slow,), rule_timeout=0.2).fit(FOUNDERS, LABELS)
    assert model.tree_.nodes[0].computed == "slow" and model.stopped_rules_ == {}
    new = FOUNDERS.iloc[:6].assign(team=[1, 2, 99, 3, 4, 1])
    assert list(model.predict(new)) == ["NO"] * 6
    assert "Rule slow ran longer than 0.2 s" in caplog.text
    assert (model.predict(FOUNDERS) == np.array(LABELS)).all()  # tried again


def test_the_limit_costs_one_process_a_run(
    fakes: tuple[FakeLLM, FakeLLM], monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Mock(wraps=_worker.subprocess.run)
    monkeypatch.setattr(_worker.subprocess, "run", started)
    assert GPTree().rule_timeout == 1.0
    # However many nodes are split on rules, the rules run once a fit or predict.
    model = tree(code_rules=(BIG, SMALL_TEAM)).fit(FOUNDERS, MIXED)
    assert started.call_count == 1
    proba = model.predict_proba(FOUNDERS)
    assert started.call_count == 2
    free = tree(code_rules=(BIG, SMALL_TEAM), rule_timeout=None).fit(FOUNDERS, MIXED)
    assert np.array_equal(free.predict_proba(FOUNDERS), proba)
    # A tree that no rule splits runs none at predict.
    engineer = ["YES" if "engineer" in bio else "NO" for bio in FOUNDERS["bio"]]
    asked = tree(code_rules=(SMALL_TEAM,)).fit(FOUNDERS, engineer)
    assert asked.code_rules_ == () and started.call_count == 3
    asked.predict(FOUNDERS)
    assert started.call_count == 3


def test_what_cannot_run_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    with pytest.raises(ValueError, match="code_rules has rules that cannot run"):
        tree(code_rules=(BIG, ESCAPE)).fit(FOUNDERS, LABELS)
    limited = tree(code_rules=(BIG,), rule_timeout=0)
    for run in (limited.fit, limited.estimate_cost):
        with pytest.raises(ValueError, match="rule_timeout must be positive or None"):
            run(FOUNDERS, LABELS)
    texts = list(FOUNDERS["bio"])
    for model in (tree(code_rules=(BIG,)), tree(n_code_rules=3)):
        for run in (model.fit, model.estimate_cost):
            with pytest.raises(DataError, match="X is plain text"):
                run(texts, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_written_rules_need_two_classes_and_your_own_do_not(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    bands = [
        "high" if revenue > 1_000_000 else "mid" if revenue > 500_000 else "low"
        for revenue in FOUNDERS["revenue"]
    ]
    for run in (tree(n_code_rules=3).fit, tree(n_code_rules=3).estimate_cost):
        with pytest.raises(DataError, match="one class of two; y has 3"):
            run(FOUNDERS, bands)
    assert writer.n_calls == judge.n_calls == 0
    mid = Rule(
        "mid",
        "Over half a million",
        "lambda record: record.get('revenue', 0) > 500_000",
    )
    model = tree(code_rules=(BIG, mid)).fit(FOUNDERS, bands)
    assert set(model.code_rules_) == {BIG, mid}
    assert (model.predict(FOUNDERS) == np.array(bands)).all()


def test_a_node_without_questions_can_split_on_a_rule(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Half are lawyers, who succeed; of the others, those with a large revenue.
    table = pd.DataFrame(
        {
            "bio": ["lawyer" if i % 2 == 0 else "chef" for i in range(N)],
            "revenue": [2_000_000 if i % 10 == 1 else 0 for i in range(N)],
        }
    )
    labels = ["YES" if i % 2 == 0 or i % 10 == 1 else "NO" for i in range(N)]

    def at_the_root_only(request: GenerateRequest) -> str | dict[str, object]:
        if request.schema is not None and "(this is the root)" not in request.prompt:
            return {"questions": []}
        return write(request)

    fakes = {
        "writer": FakeLLM(generate=at_the_root_only),
        "judge": FakeLLM(answer=answer),
    }
    with fake_llms(**fakes):
        plain = tree().fit(table, labels)
        model = tree(code_rules=(BIG,)).fit(table, labels)
    assert "Node 1 stays a leaf" in caplog.text
    assert [node.computed for node in plain.tree_.nodes] == [None] * 3
    # The question is the better split at the root; below it only the rule is left.
    assert "Node 1 has only what is computed to split on" in caplog.text
    inner = [node for node in model.tree_.nodes if not node.is_leaf]
    assert [(node.id, node.computed) for node in inner] == [(0, None), (1, "big")]
    with fake_llms(**fakes):
        assert (plain.predict(table) == np.array(labels)).mean() < 1
        assert (model.predict(table) == np.array(labels)).all()


def test_the_root_still_needs_questions() -> None:
    def nothing(request: GenerateRequest) -> str | dict[str, object]:
        return {"questions": []} if request.schema is not None else "x"

    with (
        fake_llms(writer=FakeLLM(generate=nothing), judge=FakeLLM(answer=answer)),
        pytest.raises(NoOutputError, match="The tree could not start"),
    ):
        tree(code_rules=(BIG,), insights=False).fit(FOUNDERS, LABELS)


def test_a_fitted_column_missing_at_predict_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    _, judge = fakes
    model = tree(code_rules=(BIG,)).fit(FOUNDERS, MIXED)
    assert model.code_rules_ == (BIG,) and _asked(model)
    loaded = GPTree.load(model.save(tmp_path / "model"))
    before = judge.n_calls
    without = NEW[["bio", "team"]]
    for ask in (model.predict, model.predict_proba, model.apply, loaded.predict):
        with pytest.raises(DataError, match="the model was fitted on"):
            ask(without)
        with pytest.raises(DataError, match="X is plain text"):
            ask(list(NEW["bio"]))
    assert judge.n_calls == before


def test_a_pruned_rule_node_runs_no_rule(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = tree(code_rules=(BIG,)).fit(FOUNDERS, LABELS)
    model.prune(0)
    assert model.tree_.nodes[0].computed is None and model.tree_.nodes[0].is_leaf
    # No node reads a column now, so plain text is enough.
    assert len(model.predict(list(FOUNDERS["bio"]))) == N


def test_a_saved_tree_runs_its_rules_again(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    model = tree(n_code_rules=3, code_rules=(SMALL_TEAM,)).fit(FOUNDERS, MIXED)
    proba = model.predict_proba(FOUNDERS)
    folder = model.save(tmp_path / "model")
    saved = json.loads((folder / "model.json").read_text())
    assert BIG.expression in json.dumps(saved["fitted"]["code_rules_"])
    assert saved["summary"]["code_rules"][0]["expression"] == BIG.expression
    assert saved["summary"]["nodes"][0]["computed"] == "big"
    loaded = GPTree.load(folder)
    assert loaded.code_rules_ == model.code_rules_ == (BIG,)
    assert loaded.code_rules == (SMALL_TEAM,) and loaded.stopped_rules_ == {}
    assert loaded.tree_.nodes[0].computed == "big"
    assert np.array_equal(loaded.predict_proba(FOUNDERS), proba)
    again = pickle.loads(pickle.dumps(model))
    assert np.array_equal(again.predict_proba(FOUNDERS), proba)


def test_a_tree_saved_before_still_loads(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    model = tree().fit(FOUNDERS, MIXED)
    assert not hasattr(model, "code_rules_") and not hasattr(model, "stopped_rules_")
    file = model.save(tmp_path / "model") / "model.json"
    saved = json.loads(file.read_text())
    assert "code_rules_" not in saved["fitted"] and "code_rules" not in saved["summary"]
    assert "computed" not in saved["summary"]["nodes"][0]
    # A file saved before had none of the three settings, and no such field on a node.
    for setting in ("code_rules", "n_code_rules", "rule_timeout"):
        del saved["params"][setting]
    for node in saved["fitted"]["tree_"]["fields"]["nodes"]:
        assert node["fields"].pop("computed") is None
    file.write_text(json.dumps(saved))
    loaded = GPTree.load(file.parent)
    assert (loaded.code_rules, loaded.n_code_rules) == ((), 0)
    assert [node.computed for node in loaded.tree_.nodes] == [None] * len(
        model.tree_.nodes
    )
    assert np.array_equal(loaded.predict_proba(FOUNDERS), model.predict_proba(FOUNDERS))


def test_two_predictions_at_once_read_their_own_rows(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    model = tree(code_rules=(BIG,)).fit(FOUNDERS, LABELS)
    first, second = FOUNDERS.iloc[:20], FOUNDERS.iloc[20:].iloc[::-1]

    async def both() -> list[list[str]]:
        found = await asyncio.gather(model.apredict(first), model.apredict(second))
        return [list(labels) for labels in found]

    assert asyncio.run(both()) == [LABELS[:20], LABELS[20:][::-1]]


def test_code_rules_keep_the_contract(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    check_classifier(lambda: tree(n_code_rules=3), FOUNDERS, LABELS, tmp_path)
