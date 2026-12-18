"""RRF offline: generation set, filters, the vote, combiners and the contract."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from think_reason_learn import LLM
from think_reason_learn.exceptions import BudgetExceededError, DataError, LLMError
from think_reason_learn.llm import Price, Question, config_context
from think_reason_learn.rrf import RRF, Combiner
from think_reason_learn.rrf._selection import (
    joint_weights,
    question_stats,
    rank,
    tune_vote,
    vote_grid,
)
from think_reason_learn.testing import (
    FakeLLM,
    GenerateRequest,
    fake_llms,
)

KEYWORDS = {
    "Is the founder an engineer?": "engineer",
    "Does the founder write code?": "engineer",  # same answers as the first: redundant
    "Is the founder a lawyer?": "lawyer",
    "Did the founder exit a company?": "exit",
}
TRAITS = [
    "engineer",
    "engineer exit",
    "lawyer",
    "chef",
    "engineer",
    "banker",
    "lawyer exit",
    "poet",
]
FOUNDERS = [f"founder {i}: {TRAITS[i % len(TRAITS)]}" for i in range(48)]
LABELS = ["YES" if "engineer" in f else "NO" for f in FOUNDERS]


def write(request: GenerateRequest) -> str | dict[str, object]:
    if request.schema is None:
        return "Look at the founder's background."
    return {
        "questions": [*KEYWORDS, "is the founder an engineer?"]
    }  # a repeat, other case


def answer(sample: str, question: Question) -> str:
    keyword = KEYWORDS.get(question.text, question.text.lower())
    return "YES" if keyword in sample else "NO"


rrf = partial(
    RRF,
    task="Will the founder succeed?",
    generator="fake:writer",
    answerer="fake:judge",
    n_prompts=3,
    cv=3,
)


_DEFAULTS_0_2 = {
    "combiner": "elasticnet",
    "beta": 1.0,
    "cv": 3,
    "n_prompts": 10,
    "questions_per_prompt": 10,
    "n_examples": 30,
    "generation_size": None,
    "random_state": 42,
}
"""RRF's defaults in 0.2, tuned in practice; the paper's differ."""


@pytest.fixture
def scripted() -> tuple[FakeLLM, FakeLLM]:
    return FakeLLM(generate=write), FakeLLM(answer=answer)


def test_the_vote_uses_the_question_that_predicts(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    model = rrf(combiner="vote").fit(FOUNDERS, LABELS)
    assert model.rules_ == ("Is the founder an engineer?",)
    assert (model.min_votes_, model.threshold_) == (1, 1.0)
    assert list(model.predict(["an engineer in Paris", "a chef"])) == ["YES", "NO"]
    assert "Does the founder write code?" not in model.rules_  # Hamming duplicate
    assert len(model.questions_) == 4  # the case-insensitive repeat is merged


def test_questions_are_written_and_scored_on_different_samples(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    rrf(generation_size=16).fit(FOUNDERS, LABELS)
    shown = {
        line
        for c in writer.calls
        if c.schema
        for line in (c.prompt or "").splitlines()
        if line.startswith("founder")
    }
    scored = {c.sample for c in judge.calls}
    assert shown and scored and not shown & scored
    assert len(scored) == len(FOUNDERS) - 16


def test_the_vote_drops_weak_questions(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = rrf(combiner="vote").fit(FOUNDERS, LABELS)
    [lawyer] = model.questions_[
        model.questions_["question"] == "Is the founder a lawyer?"
    ].to_dict("records")
    assert lawyer["precision"] == 0 and not lawyer["used"]


def test_predict_asks_only_the_rules(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    _, judge = fakes
    model = rrf().fit(FOUNDERS, LABELS)
    before = judge.n_calls
    model.predict(["new one", "new two"])
    assert judge.n_calls - before == 2 * len(model.rules_)


def test_the_defaults_are_0_2s() -> None:
    params = RRF().get_params()
    assert {k: params[k] for k in _DEFAULTS_0_2} == _DEFAULTS_0_2


def test_elasticnet_combiner(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = rrf().fit(FOUNDERS, LABELS)
    assert model.combiner_ is not None and "Is the founder an engineer?" in model.rules_
    assert list(model.predict(["an engineer", "a poet"])) == ["YES", "NO"]


def test_screening_answers_fewer_questions(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    _, judge = fakes
    rrf().fit(FOUNDERS, LABELS)
    full = judge.n_calls
    screening = FakeLLM(answer=answer)
    with fake_llms(writer=FakeLLM(generate=write), judge=screening):
        model = rrf(screening_size=8, screened_questions=1, random_state=1).fit(
            FOUNDERS, LABELS
        )
    assert screening.n_calls < full
    assert len(model.questions_) == 1


def test_joint_weights_judge_the_questions_as_a_set() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.5
    good, bad, noise = (
        np.where(rng.random(400) < 0.8, y, ~y).astype(float),
        np.where(rng.random(400) < 0.7, ~y, y).astype(float),
        (rng.random(400) < 0.5).astype(float),
    )
    missing = np.full(400, np.nan)
    once, sign, random, never = joint_weights(
        np.column_stack([good, bad, noise, missing]), y, keep=3
    )
    assert once > sign > random  # a YES against the positive class counts
    assert never == 0
    # A question asked three times gets three equal weights.
    copies = joint_weights(np.column_stack([good, good, good, bad]), y, keep=4)
    assert np.allclose(copies[:3], copies[0])
    assert copies[3] > 0


def test_joint_weights_loosen_until_enough_questions_count() -> None:
    rng = np.random.default_rng(1)
    y = rng.random(300) < 0.4
    signal = [np.where(rng.random(300) < p, y, ~y).astype(float) for p in (0.9, 0.8)]
    noise = [(rng.random(300) < 0.5).astype(float) for _ in range(20)]
    sizes = joint_weights(np.column_stack([*signal, *noise]), y, keep=2)
    assert 2 <= np.count_nonzero(sizes) < sizes.size  # stopped before the weakest
    assert set(np.argsort(-sizes)[:2].tolist()) == {0, 1}


@pytest.mark.parametrize(
    ("combiner", "together", "kept"),
    [
        ("elasticnet", True, "Is the founder a lawyer?"),
        ("elasticnet", False, "Did the founder exit a company?"),
        ("vote", True, "Did the founder exit a company?"),
    ],
)
def test_only_screening_together_keeps_a_warning_sign(
    fakes: tuple[FakeLLM, FakeLLM], *, combiner: Combiner, together: bool, kept: str
) -> None:
    labels = ["NO" if "lawyer" in founder else "YES" for founder in FOUNDERS]
    model = rrf(
        generator=None,
        n_prompts=0,
        expert_questions=(
            "Did the founder exit a company?",
            "Is the founder a lawyer?",
        ),
        combiner=combiner,
        screening_size=40,
        screened_questions=1,
        screen_together=together,
    ).fit(FOUNDERS, labels)
    assert list(model.questions_["question"]) == [kept]


def test_screening_samples_of_one_class_still_rank(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    labels = ["YES"] * 3 + ["NO"] * (len(FOUNDERS) - 3)
    model = rrf(screening_size=2, screened_questions=1).fit(FOUNDERS, labels)
    assert len(model.questions_) == 1


def test_expert_questions_alone_need_no_generator(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, _ = fakes
    kept = ("Is the founder an engineer?", "Is the founder a chef?")  # e.g. 0.2's
    model = rrf(generator=None, n_prompts=0, expert_questions=kept)
    assert set(model.fit(FOUNDERS, LABELS).questions_["question"]) == set(kept)
    assert writer.n_calls == 0
    with pytest.raises(ValueError, match="needs expert_questions"):
        rrf(n_prompts=0).fit(FOUNDERS, LABELS)


def test_expert_questions_are_scored_too(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = rrf(
        expert_questions=("Did the founder exit a company?", "Is the founder a chef?")
    ).fit(FOUNDERS, LABELS)
    assert "Is the founder a chef?" in set(model.questions_["question"])


def test_positive_class(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    flipped = rrf(pos_label="NO").fit(FOUNDERS, LABELS)
    assert flipped.rules_ and "engineer" not in flipped.rules_[0]


def test_bad_data_and_settings_fail_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    with pytest.raises(DataError, match="No samples to write questions from"):
        rrf(generation_size=500).fit(["an engineer", "a chef"], ["YES", "NO"])
    with pytest.raises(ValueError, match="example_class_ratio names unknown"):
        rrf(example_class_ratio={"yes": 1.0}).fit(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_an_unknown_combiner_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    for combiner in ("Vote", "votes"):
        model = rrf(combiner=combiner)  # pyright: ignore[reportArgumentType]  # misspelt on purpose
        wrong = rf"combiner must be one of \('vote', 'elasticnet'\), got '{combiner}'\."
        with pytest.raises(ValueError, match=wrong):
            model.fit(FOUNDERS, LABELS)
        with pytest.raises(ValueError, match=wrong):
            model.estimate_cost(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_elasticnet_warns_when_it_weighs_no_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with fake_llms(
        writer=FakeLLM(generate=write),
        judge=FakeLLM(answer=lambda sample, question: 0.5, kind="decision"),
    ):
        model = rrf(combiner="elasticnet", drop_below_base_rate=False).fit(
            FOUNDERS, LABELS
        )
    assert model.rules_ == () and "Every weight is zero" in caplog.text


class TestSelection:
    y = np.array([True, True, False, False])
    answers = np.array([[1, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 1]], dtype=bool)

    def test_stats(self) -> None:
        precision, recall, scores = question_stats(self.answers, self.y, 1.0)
        assert precision.tolist() == [1.0, 0.0, 0.5] and recall.tolist() == [
            1.0,
            0.0,
            1.0,
        ]
        assert scores[0] == 1.0

    def test_rank_drops_weak_and_redundant(self) -> None:
        ranked = rank(
            self.answers,
            self.y,
            beta=0.5,
            drop_below_base_rate=True,
            hamming_threshold=0.15,
        )
        assert ranked == [0]

    def test_vote_grid_and_tuning(self) -> None:
        grid = vote_grid(self.answers[:, [0, 2]], self.y, 1.0)
        assert grid[0, 0] == 1.0 and grid[1, 1] == 1.0
        ranked, n, t = tune_vote(
            self.answers,
            self.y,
            beta=0.5,
            drop_below_base_rate=True,
            hamming_threshold=0.15,
            max_rules=None,
            cv=5,
            random_state=0,
        )
        assert (ranked, n, t) == ([0], 1, 1)


def test_integer_labels_and_pos_label(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    labels = [1 if label == "YES" else 0 for label in LABELS]
    model = rrf(pos_label=1).fit(FOUNDERS, labels)
    assert list(model.predict(["an engineer", "a chef"])) == [1, 0]


def test_screening_reuses_screened_answers() -> None:
    screening = FakeLLM(answer=answer)
    with (
        fake_llms(writer=FakeLLM(generate=write), judge=screening),
        config_context(cache=False),
    ):
        model = rrf(screening_size=8, screened_questions=1, random_state=1).fit(
            FOUNDERS, LABELS
        )
    assert screening.n_calls == 8 * 4 + (len(FOUNDERS) - 8) * len(model.questions_)


def test_no_questions_is_an_error_not_a_silent_no() -> None:
    with (
        fake_llms(
            writer=FakeLLM(generate=lambda r: {"questions": []} if r.schema else "x"),
            judge=FakeLLM(answer=answer),
        ),
        pytest.raises(LLMError, match="no usable questions"),
    ):
        rrf().fit(FOUNDERS, LABELS)


def test_one_failed_prompt_is_skipped() -> None:
    replies = iter([None])  # the first question prompt writes nothing usable

    def flaky(request: GenerateRequest) -> str | dict[str, object] | None:
        if request.schema is None:
            return "x"
        return next(replies, None) or write(request)

    with fake_llms(writer=FakeLLM(generate=flaky), judge=FakeLLM(answer=answer)):
        model = rrf(combiner="vote").fit(FOUNDERS, LABELS)
    assert model.rules_ == ("Is the founder an engineer?",)


def test_a_writer_thinking_long_stays_under_the_cap(
    slow_writes: Callable[[Callable[[str], float]], list[str]],
) -> None:
    # Each writing call costs $0.033, eight times what 0.3.0 held for it, so 0.3.0
    # sent all eleven ($0.36) against a $0.20 cap.
    sent = slow_writes(lambda _: 0.05)
    model = rrf(
        generator=LLM("fake:writer", price=Price(0.5, 2.0)),
        answerer=LLM("fake:judge", price=Price(0.042)),
        n_prompts=10,
    )
    with (
        fake_llms(
            writer=FakeLLM(generate=write, tokens=(6_000, 15_000)),
            judge=FakeLLM(answer=answer),
        ),
        config_context(max_cost_usd=0.2),
        pytest.raises(BudgetExceededError),
    ):
        model.fit(FOUNDERS, LABELS)
    assert len(sent) * 0.033 <= 0.2  # under the cap even if each was billed in full


def test_integer_labels_work_with_scikit_learn_metrics(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    y = [int(label == "YES") for label in LABELS]
    model = rrf().fit(FOUNDERS, y)
    assert model.classes_.dtype.kind == "i"
    assert (model.predict(FOUNDERS) == np.array(y)).all()
