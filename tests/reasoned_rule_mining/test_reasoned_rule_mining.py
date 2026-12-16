"""Reasoned Rule Mining offline: mining, rule questions, calibration, the cascade."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Mapping
from functools import partial
from pathlib import Path

import pytest

from think_reason_learn import testing
from think_reason_learn.exceptions import BudgetExceededError
from think_reason_learn.llm import (
    LLM,
    Answers,
    Endpoint,
    Price,
    Question,
    config_context,
)
from think_reason_learn.llm._adapters import Reply
from think_reason_learn.reasoned_rule_mining import ReasonedRuleMining
from think_reason_learn.testing import (
    FakeLLM,
    GenerateRequest,
    fake_llms,
)

TRAITS = ["engineer, exit", "lawyer", "engineer", "chef", "engineer, exit", "banker"]
FOUNDERS = [f"founder {i}: {TRAITS[i % len(TRAITS)]}" for i in range(48)]
LABELS = ["YES" if "engineer" in f else "NO" for f in FOUNDERS]


def write(request: GenerateRequest) -> str | dict[str, object]:
    if request.schema is None:
        return "YES when the founder is an engineer; otherwise NO."
    if "conditions" in request.schema.model_fields:
        return {"conditions": CONDITIONS}
    label = re.search(r"True class: (\w+)", request.prompt)
    assert label is not None
    return {
        "reasoning": "Engineers build.",
        "rule": f"IF engineer THEN class = {label[1]}",
    }


CONDITIONS: list[dict[str, object]] = [
    {"condition": "The founder is an engineer", "outcome": "YES", "merged": 6},
    {"condition": "The founder had an exit", "outcome": "YES", "merged": 3},
    {"condition": " the founder is an engineer ", "outcome": "YES", "merged": 1},
    {"condition": "  ", "outcome": "NO", "merged": 1},
    {"condition": "The founder is a chef", "outcome": "NO", "merged": 2},
]
"""What the writer merges the mined rules into: one repeat and one blank among them."""

ENGINEER, EXIT, CHEF = (
    "Is this true of the sample? The founder is an engineer",
    "Is this true of the sample? The founder had an exit",
    "Is this true of the sample? The founder is a chef",
)


def judge(sample: str, question: Question) -> float:
    if question.text.startswith("Re-examine"):
        return 0.9 if "exit" in sample else 0.2
    if question.text == EXIT:
        return 0.9 if "exit" in sample else 0.1
    if question.text == CHEF:
        return 0.9 if "chef" in sample else 0.1
    return 0.97 if "engineer" in sample else 0.05


rule_mining = partial(
    ReasonedRuleMining,
    task="Will the founder succeed?",
    generator="fake:writer",
    answerer="fake:judge",
    n_samples=12,
    cv=3,
)


@pytest.fixture
def scripted() -> tuple[FakeLLM, FakeLLM]:
    return FakeLLM(generate=write), FakeLLM(answer=judge, kind="decision")


def test_mines_one_rule_per_sample_from_its_true_class(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    model = rule_mining().fit(FOUNDERS, LABELS)
    assert len(model.mined_rules_) == 12
    assert {label for label, _ in model.mined_rules_} == {"YES", "NO"}
    assert all(rule.endswith(f"= {label}") for label, rule in model.mined_rules_)
    assert model.policy_.startswith("YES when the founder is an engineer")
    assert list(model.predict(["an engineer", "a poet"])) == ["YES", "NO"]


def test_calibrates_on_samples_the_miner_never_saw(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, answerer = fakes
    rule_mining().fit(FOUNDERS, LABELS)
    mined = {
        line.removeprefix("Sample:\n")
        for c in writer.calls
        if c.schema is not None and "rule" in c.schema.model_fields
        for line in [(c.prompt or "").split("\n\n")[1]]
    }
    judged = {c.sample for c in answerer.calls}
    assert len(mined) == 12 and not mined & judged


def test_only_confident_samples_get_the_harsh_look() -> None:
    first, harsh = (
        FakeLLM(answer=judge, kind="decision"),
        FakeLLM(answer=judge, kind="decision"),
    )
    with fake_llms(writer=FakeLLM(generate=write), judge=first, harsh=harsh):
        rule_mining(use_harsh=True, harsh_answerer="fake:harsh").fit(FOUNDERS, LABELS)
    reviewed = {c.sample for c in harsh.calls}
    assert reviewed and all("engineer" in (s or "") for s in reviewed)
    assert not any(c.questions[0].startswith("Re-examine") for c in first.calls)


def test_no_harsh_look_unless_asked(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    _, answerer = fakes
    model = rule_mining().fit(FOUNDERS, LABELS)
    assert not any(
        q.startswith("Re-examine") for c in answerer.calls for q in c.questions
    )
    assert model.harsh_share_ == 0


def test_an_unknown_harsh_level_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, answerer = fakes
    allowed = r"harsh_level must be one of \('light', 'moderate', 'strict'\)"
    for level in ("severe", "Strict"):
        model = rule_mining(harsh_level=level)  # pyright: ignore[reportArgumentType]  # misspelt on purpose
        with pytest.raises(ValueError, match=rf"{allowed}, got '{level}'\."):
            model.fit(FOUNDERS, LABELS)
        with pytest.raises(ValueError, match=rf"{allowed}, got '{level}'\."):
            model.estimate_cost(FOUNDERS, LABELS)
    assert writer.n_calls == answerer.n_calls == 0


def test_reasoning_answerers_vote_in_an_ensemble() -> None:
    voter = FakeLLM(answer=lambda s, q: "YES" if "engineer" in s else "NO")
    with fake_llms(writer=FakeLLM(generate=write), judge=voter):
        rule_mining(ensemble_size=3, n_rule_questions=0).fit(FOUNDERS, LABELS)
    assert voter.n_calls == 3 * (len(FOUNDERS) - 12)


def test_the_defaults() -> None:
    model = ReasonedRuleMining()
    assert (model.harsh_gate, model.harsh_level, model.beta) == (0.8, "strict", 0.5)
    assert (model.ensemble_size, model.random_state) == (3, 42)
    assert (model.use_harsh, model.n_rule_questions) == (False, 30)


def test_the_vote_question_carries_the_task(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    _, answerer = fakes
    rule_mining(use_harsh=True).fit(FOUNDERS, LABELS)
    asked = {q for c in answerer.calls for q in c.questions} - {ENGINEER, EXIT, CHEF}
    assert asked and all(q.count("Task: Will the founder succeed?") == 1 for q in asked)


def test_rare_positives_still_calibrate_on_unmined_samples() -> None:
    founders = [
        f"founder {i}: {'engineer' if i % 10 == 0 else 'chef'}" for i in range(60)
    ]
    labels = ["YES" if "engineer" in f else "NO" for f in founders]
    writer, answerer = FakeLLM(generate=write), FakeLLM(answer=judge, kind="decision")
    with fake_llms(writer=writer, judge=answerer):
        model = rule_mining(n_samples=500, cv=2).fit(founders, labels)
    mined = {
        (c.prompt or "").split("\n\n")[1].removeprefix("Sample:\n")
        for c in writer.calls
        if c.schema and "rule" in c.schema.model_fields
    }
    judged = {c.sample for c in answerer.calls}
    assert {label for label, _ in model.mined_rules_} == {"YES", "NO"}
    assert (
        len([m for m in mined if "engineer" in m]) <= 3
    )  # at most half of 6 positives
    assert not mined & judged


def test_probabilities_are_not_pulled_to_one_half(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    founders = [
        f"founder {i}: {'engineer' if i % 10 == 0 else 'chef'}" for i in range(100)
    ]
    labels = ["YES" if "engineer" in f else "NO" for f in founders]
    model = rule_mining(n_samples=10, cv=3).fit(founders, labels)
    mean_positive = model.predict_proba(founders)[:, 1].mean()
    assert abs(mean_positive - 0.1) < 0.1


def test_an_unweighted_second_look_is_not_paid_for_at_predict(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    _, answerer = fakes
    model = rule_mining(use_harsh=True, n_rule_questions=0).fit(FOUNDERS, LABELS)
    model.combiner_ = type(model.combiner_)(
        model.combiner_.coef * [1, 0, 0], model.combiner_.intercept, model.threshold_
    )
    asked = answerer.n_calls
    model.predict(["founder: engineer, exit"])  # rated highly: would be promoted
    assert answerer.n_calls == asked + 1  # the first pass only
    assert model.estimate_cost(["founder: engineer, exit"]).calls == 1


def test_a_sample_the_miner_skips_does_not_stop_the_fit() -> None:
    mining_calls = iter(range(100))

    def flaky(request: GenerateRequest) -> str | dict[str, object] | None:
        if request.schema is not None and next(mining_calls) == 0:
            return None  # the first mined sample gets no usable rule
        return write(request)

    with fake_llms(
        writer=FakeLLM(generate=flaky), judge=FakeLLM(answer=judge, kind="decision")
    ):
        model = rule_mining().fit(FOUNDERS, LABELS)
    assert len(model.mined_rules_) == 11


def test_the_plan_covers_a_second_look_at_negatives() -> None:
    labels = ["YES" if "exit" in f else "NO" for f in FOUNDERS]  # rated by "engineer"
    with (
        fake_llms(
            writer=FakeLLM(generate=write), judge=FakeLLM(answer=judge, kind="decision")
        ),
        config_context(cache=False),
    ):
        model = rule_mining(use_harsh=True)
        planned = model.estimate_cost(FOUNDERS, labels).calls
        model.fit(FOUNDERS, labels)
    assert model.usage_.calls <= planned


def test_mining_every_sample_calibrates_on_all_without_warning(
    fakes: tuple[FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    rule_mining(n_samples=None).fit(FOUNDERS, LABELS)
    assert "Too few" not in caplog.text


def test_the_mined_rules_become_questions_weighed_beside_the_policy(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, answerer = fakes
    model = rule_mining().fit(FOUNDERS, LABELS)
    assert model.rule_questions_ == (ENGINEER, EXIT, CHEF)  # no repeat, no blank
    merging = [
        c for c in writer.calls if c.schema and "conditions" in c.schema.model_fields
    ]
    assert len(merging) == 1 and (merging[0].prompt or "").count("- [") == 12
    assert len(model.combiner_.coef) == 3 + 3  # the cascade, then one per question
    asked = {c.sample for c in answerer.calls if ENGINEER in c.questions}
    assert len(asked) == len(FOUNDERS) - 12  # the samples the miner never saw
    assert list(model.predict(["an engineer", "a chef"])) == ["YES", "NO"]


def test_rule_questions_can_carry_what_the_policy_misses() -> None:
    labels = [
        "YES" if "exit" in f else "NO" for f in FOUNDERS
    ]  # the policy rates "engineer"
    with fake_llms(
        writer=FakeLLM(generate=write), judge=FakeLLM(answer=judge, kind="decision")
    ):
        alone = rule_mining(n_rule_questions=0).fit(FOUNDERS, labels)
        both = rule_mining().fit(FOUNDERS, labels)
        cases = ["founder: engineer", "founder: engineer, exit"]
        apart = both.predict_proba(cases)[:, 1]
        together = alone.predict_proba(cases)[:, 1]
    assert together[0] == together[1]  # the policy cannot tell them apart
    assert apart[1] - apart[0] > 0.3  # the exit question can


def test_at_most_n_rule_questions(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = rule_mining(n_rule_questions=2).fit(FOUNDERS, LABELS)
    assert model.rule_questions_ == (ENGINEER, EXIT)


def test_no_rule_questions_judges_under_the_policy_alone(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, answerer = fakes
    model = rule_mining(n_rule_questions=0).fit(FOUNDERS, LABELS)
    assert model.rule_questions_ == () and len(model.combiner_.coef) == 3
    assert not any(
        c.schema and "conditions" in c.schema.model_fields for c in writer.calls
    )
    assert all(len(c.questions) == 1 for c in answerer.calls)
    assert answerer.n_calls == len(FOUNDERS) - 12


def test_rule_questions_that_cannot_be_written_do_not_stop_the_fit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def no_merge(request: GenerateRequest) -> str | dict[str, object] | None:
        if request.schema and "conditions" in request.schema.model_fields:
            return None
        return write(request)

    with fake_llms(
        writer=FakeLLM(generate=no_merge), judge=FakeLLM(answer=judge, kind="decision")
    ):
        model = rule_mining().fit(FOUNDERS, LABELS)
        assert list(model.predict(["an engineer", "a poet"])) == ["YES", "NO"]
    assert model.rule_questions_ == () and "No rule questions" in caplog.text


def test_a_pass_the_cap_refuses_leaves_nothing_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = "\n".join(f"Rule {i}: engineers with an exit succeed." for i in range(100))
    reply = testing._FakeAdapter.answer

    async def over_a_network(
        adapter: testing._FakeAdapter,
        endpoint: Endpoint,
        sample: str,
        questions: Mapping[str, Question],
        dropped: frozenset[str],
    ) -> Reply[Answers]:
        await asyncio.sleep(0.01)
        return await reply(adapter, endpoint, sample, questions, dropped)

    with fake_llms(
        writer=FakeLLM(generate=lambda r: policy if r.schema is None else write(r)),
        judge=FakeLLM(answer=judge, kind="decision"),
    ):
        model = rule_mining(answerer=LLM("fake:judge", price=Price(1.0)))
        model.fit(FOUNDERS, LABELS)
        monkeypatch.setattr(testing._FakeAdapter, "answer", over_a_network)
        # Asking 100 founders under the long policy is estimated over the cap,
        # and the three rule questions well under it.
        with (
            config_context(max_cost_usd=0.05),
            pytest.raises(BudgetExceededError, match="Nothing of this pass was sent"),
        ):
            model.predict([f"new founder {i}: engineer" for i in range(100)])
        calls = model.usage_.calls
        time.sleep(0.3)  # what predict left running would call now
    assert model.usage_.calls == calls


def test_the_plan_covers_the_rule_questions(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    with config_context(cache=False):
        model = rule_mining()
        planned = model.estimate_cost(FOUNDERS, LABELS).calls
        model.fit(FOUNDERS, LABELS)
        fitted = model.usage_.calls
        assert fitted <= planned
        assert (
            planned
            > rule_mining(n_rule_questions=0).estimate_cost(FOUNDERS, LABELS).calls
        )
        model.predict(FOUNDERS[:5])
        assert model.usage_.calls - fitted <= model.estimate_cost(FOUNDERS[:5]).calls


def test_saved_rule_questions_load_and_a_model_without_them_still_predicts(
    fakes: tuple[FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    model = rule_mining().fit(FOUNDERS, LABELS)
    loaded = ReasonedRuleMining.load(model.save(tmp_path / "with"))
    assert loaded.rule_questions_ == model.rule_questions_
    cases = ["founder: engineer, exit", "founder: chef"]
    assert list(loaded.predict_proba(cases)[:, 1]) == list(
        model.predict_proba(cases)[:, 1]
    )

    before = rule_mining(n_rule_questions=0).fit(FOUNDERS, LABELS)
    del before.rule_questions_  # as a model saved by 0.3, which had none
    assert list(before.predict(["an engineer", "a poet"])) == ["YES", "NO"]


def test_a_harsh_answerer_without_the_second_look_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    harsh = FakeLLM(answer=judge, kind="decision")
    with fake_llms(
        writer=FakeLLM(generate=write),
        judge=FakeLLM(answer=judge, kind="decision"),
        harsh=harsh,
    ):
        rule_mining(harsh_answerer="fake:harsh").fit(FOUNDERS, LABELS)
    assert harsh.n_calls == 0 and "harsh_answerer is not used" in caplog.text
