"""Rubric decisions offline: will the recipient love this gift? NO < MAYBE < YES."""

from __future__ import annotations

import itertools
import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    get_scorer,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)
from sklearn.model_selection import (
    cross_val_predict,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
    cross_validate,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)

from think_reason_learn import LLM, Price
from think_reason_learn.exceptions import BudgetExceededError, DataError, NoOutputError
from think_reason_learn.llm import (
    Question,
    Usage,
    config_context,
    estimate_generations,
    resolve_models,
)
from think_reason_learn.rubric_classifier import (
    Criterion,
    Outcome,
    Rubric,
    RubricClassifier,
    TeacherVerdict,
    answer_checks,
    label_cases,
)
from think_reason_learn.rubric_classifier._checks import rubric_checks, weight_bounds
from think_reason_learn.rubric_classifier._labels import (
    TEACHER_REPLY_TOKENS,
    outcome_codes,
)
from think_reason_learn.rubric_classifier._types import Mistake
from think_reason_learn.rubric_classifier._writer import write_checks
from think_reason_learn.testing import (
    FakeFailure,
    FakeLLM,
    GenerateRequest,
    check_classifier,
    fake_llms,
)

type SlowWrites = Callable[[Callable[[str], float]], list[str]]

HOBBY = Criterion("C1", "The gift matches a hobby the recipient has.", "positive")
OWNS = Criterion(
    "C2", "The recipient already owns something like the gift.", "negative"
)
HANDMADE = Criterion("C3", "The gift is handmade.", "positive")
LOCAL = Criterion("C4", "The gift was bought from a local shop.", "neutral")
OUTCOMES = (
    Outcome("NO", "the recipient will not like the gift"),
    Outcome("MAYBE", "the recipient may like the gift"),
    Outcome("YES", "the recipient will love the gift"),
)
GIFTS = Rubric(
    text="Will the recipient love this gift?",
    outcomes=OUTCOMES,
    criteria=(HOBBY, OWNS, HANDMADE, LOCAL),
)
MARKERS = {
    HOBBY.text: "matches a hobby",
    OWNS.text: "already owns",
    HANDMADE.text: "handmade",
}
NEGATIVE = {OWNS.text}


def case(i: int, traits: str) -> str:
    """A gift idea: ``traits`` has h if it matches a hobby, o if the recipient
    owns one already, m if it is handmade."""
    return (
        f"Gift idea {i}: a scarf. "
        + ("It matches a hobby the recipient has. " if "h" in traits else "")
        + ("The recipient already owns one. " if "o" in traits else "")
        + ("It is handmade." if "m" in traits else "It was mass-produced.")
    )


def outcome_of(text: str) -> str:
    score = sum(marker in text for marker in ("matches a hobby", "handmade"))
    score -= "already owns" in text
    return OUTCOMES[min(max(score, 0), 2)].name


TRAITS = [
    "".join(t for t, on in zip("hom", bits, strict=False) if on)
    for bits in itertools.product([0, 1], repeat=3)
]
CASES = [case(i, TRAITS[i % len(TRAITS)]) for i in range(48)]
LABELS = [outcome_of(text) for text in CASES]


def answer(sample: str, question: Question) -> float | None:
    """A literal answerer: yes when the case states the criterion."""
    if "unanswerable" in sample:
        return None
    for text, marker in MARKERS.items():
        if text in question.text:
            has = marker in sample
            judged_alone = question.text.startswith("Policy:")
            if judged_alone and text in NEGATIVE:
                has = not has  # judged by "owns one already" alone, it falls short
            return 0.9 if has else 0.1
    return 0.5


def teach(request: GenerateRequest) -> dict[str, object]:
    text = request.prompt.removeprefix("Case:\n")
    return {
        "outcome": outcome_of(text).lower(),  # matched without regard to case
        "confidence": 0.9,
        "criteria": ["C1", "C3", "not-a-criterion"],
        "unjudged": ["C4"],
        "why": "It fits what the recipient likes.",
    }


def write(request: GenerateRequest) -> dict[str, object]:
    return {
        "checks": [
            {"text": "The gift is handmade.", "kind": "positive"},
            {"text": "the gift is handmade.", "kind": "positive"},  # a repeat
            {"text": " ", "kind": "negative"},  # blank
        ]
    }


@pytest.fixture
def fakes() -> Iterator[tuple[FakeLLM, FakeLLM, FakeLLM]]:
    teacher, writer = FakeLLM(generate=teach), FakeLLM(generate=write)
    judge = FakeLLM(answer=answer, kind="decision")
    with fake_llms(teacher=teacher, writer=writer, judge=judge):
        yield teacher, writer, judge


def model(**settings: object) -> RubricClassifier:
    defaults: dict[str, object] = {
        "rubric": GIFTS,
        "answerer": "fake:judge",
        "teacher": "fake:teacher",
        "cv": 3,
    }
    return RubricClassifier(**{**defaults, **settings})  # pyright: ignore[reportArgumentType]  # settings of the right types


def test_a_rubric_is_checked() -> None:
    with pytest.raises(ValueError, match="2 to 4 outcomes"):
        Rubric("t", outcomes=(Outcome("ONLY"),))
    with pytest.raises(ValueError, match="2 to 4 outcomes"):
        Rubric("t", outcomes=tuple(Outcome(str(i)) for i in range(5)))
    with pytest.raises(ValueError, match="must differ"):
        Rubric("t", outcomes=(Outcome("A"), Outcome("A")))
    with pytest.raises(ValueError, match="ids must differ"):
        Rubric(outcomes=OUTCOMES, criteria=(HOBBY, HOBBY))
    with pytest.raises(ValueError, match="text, criteria"):
        Rubric(outcomes=OUTCOMES)
    with pytest.raises(ValueError, match="kind"):
        Criterion("C9", "text", "sideways")  # pyright: ignore[reportArgumentType]  # the wrong kind on purpose
    assert Rubric(outcomes=OUTCOMES, criteria=(HOBBY,)).names == ("NO", "MAYBE", "YES")
    missing = pd.Series(["YES", None, np.nan, pd.NA], dtype=object)
    assert outcome_codes(GIFTS, missing, 4).tolist() == [2, -1, -1, -1]


def test_templates_build_checks_per_criterion_and_boundary() -> None:
    checks = rubric_checks(GIFTS, ("reach", "applies", "met"))
    ids = [c.id for c in checks if c.group == "C2"]
    assert ids == ["C2.reach1", "C2.reach2", "C2.applies", "C2.met"]
    reach2 = next(c.question for c in checks if c.id == "C1.reach2")
    assert reach2 == (
        f'Policy: "{HOBBY.text}"\nJudged by this policy alone, the case reaches at '
        "least YES: the recipient will love the gift."
    )
    bare = Rubric("Keep it?", (Outcome("NO"), Outcome("YES")), (HOBBY,))
    [plain] = [c.question for c in rubric_checks(bare, ("reach",))][:1]
    assert plain.endswith("the case reaches at least YES.")
    bounds = dict(
        zip([c.id for c in checks], weight_bounds(checks, "criteria"), strict=False)
    )
    assert bounds["C2.reach1"] == (0.0, np.inf)  # reaching an outcome only raises
    assert bounds["C2.met"] == (-np.inf, 0.0)  # a negative criterion only lowers
    assert bounds["C1.met"] == (0.0, np.inf)
    assert bounds["C2.applies"] == bounds["C4.met"] == (-np.inf, np.inf)
    assert set(weight_bounds(checks, "free")) == {(-np.inf, np.inf)}
    whole = rubric_checks(Rubric("Love it or not.", OUTCOMES), ("reach",))
    assert [c.id for c in whole] == ["rubric.reach1", "rubric.reach2"]


def test_it_learns_the_gift_rubric_from_the_teacher(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    clf = model().fit(CASES)
    assert list(clf.outcomes_) == ["NO", "MAYBE", "YES"]  # the rubric's order
    assert (clf.predict(CASES) == np.array(LABELS)).mean() == 1.0
    proba = clf.predict_proba(CASES)
    assert proba.shape == (48, 3) and np.allclose(proba.sum(axis=1), 1)
    reach = np.cumsum(proba[:, ::-1], axis=1)[:, ::-1]
    assert (np.diff(reach, axis=1) <= 1e-12).all()  # P(>=NO) >= P(>=MAYBE) >= P(YES)
    assert set(clf.labels_["source"]) == {"teacher"}
    assert clf.labels_["criteria"][0] == ("C1", "C3")  # unknown ids dropped
    report = clf.report_
    assert report["cases"] == {"gold": 0, "teacher": 48, "unlabelled": 0}
    oof = report["out_of_fold"]
    assert isinstance(oof, dict) and oof["gold"] is None
    assert oof["teacher"]["exact"] == 1.0
    assert report["teacher_consistency"] is None


def test_your_labels_are_never_sent_to_the_teacher(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    teacher, _, _ = fakes
    y = [label if i % 3 == 0 else None for i, label in enumerate(LABELS)]
    clf = model(teacher_check=0).fit(CASES, y)
    judged = {c.prompt for c in teacher.calls}
    gold = {f"Case:\n{text}" for text, label in zip(CASES, y, strict=True) if label}
    assert len(judged) == 32 and not judged & gold
    assert (clf.labels_["source"] == "gold").sum() == 16
    report = clf.report_
    assert report["cases"] == {"gold": 16, "teacher": 32, "unlabelled": 0}
    assert "teacher_vs_labels" not in report
    assert all(c.prefix and "C1 [positive]" in c.prefix for c in teacher.calls)
    # Each call carries one case's text, not a list of them.
    assert all(c.prompt in {f"Case:\n{text}" for text in CASES} for c in teacher.calls)


def test_the_teacher_is_checked_against_your_labels(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    teacher, _, _ = fakes
    y = [label if i % 3 == 0 else None for i, label in enumerate(LABELS)]
    y[0] = "YES"  # the teacher says NO here
    priced = LLM("fake:teacher", price=Price(1.0, 4.0))
    usage = model(teacher=priced, teacher_check=10).estimate_cost(CASES, y)
    assert {(r.role, r.calls) for r in usage} >= {("teacher", 32 + 10)}
    clf = model(teacher_check=10).fit(CASES, y)
    assert teacher.n_calls == 32 + 10
    assert clf.teacher_vs_labels_ is not None and clf.teacher_vs_labels_["n"] == 10
    assert clf.report_["teacher_vs_labels"] == clf.teacher_vs_labels_
    # Measured only: your labels stay, and the teacher's verdicts are not used.
    assert (clf.labels_["source"] == "gold").sum() == 16
    assert clf.labels_["outcome"][0] == "YES"
    everything = model(teacher_check=100).fit(CASES, y)
    assert everything.report_["teacher_vs_labels"] == {
        "n": 16,
        "exact": 15 / 16,
        "kappa": everything.teacher_vs_labels_["kappa"],  # pyright: ignore[reportOptionalSubscript]  # set above
    }
    assert model(teacher=None).fit(CASES, LABELS).teacher_vs_labels_ is None


def test_a_criterion_the_teacher_cannot_judge_is_dropped(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    _, _, judge = fakes
    clf = model().fit(CASES)
    assert "C4" not in set(clf.checks_["group"])
    assert clf.dropped_criteria_ == ("C4",) and clf.unjudged_["C4"] == 1.0
    # Its own checks quote it; the whole-rubric checks still read the rubric as written.
    quoted = f'"{LOCAL.text}"'
    assert not any(quoted in q for c in judge.calls for q in c.questions)
    assert clf.explain(CASES[:1])[0].unassessed == ("C4",)


def test_a_criterion_is_dropped_only_on_enough_teacher_cases(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    y = [label if i < 28 else None for i, label in enumerate(LABELS)]  # 20 to judge
    clf = model(teacher_check=0).fit(CASES, y)
    assert clf.unjudged_["C4"] == 1.0  # reported
    assert clf.dropped_criteria_ == () and "C4" in set(clf.checks_["group"])


def test_reasons_add_up_to_the_points(fakes: tuple[FakeLLM, FakeLLM, FakeLLM]) -> None:
    clf = model().fit(CASES)
    for explained, predicted in zip(
        clf.explain(CASES), clf.predict(CASES), strict=True
    ):
        assert explained.baseline + sum(explained.reasons.values()) == explained.points
        assert np.isclose(sum(explained.checks.values()), explained.points)
        assert explained.outcome == predicted
        assert set(explained.reasons) <= {"C1", "C2", "C3", "rubric"}
        assert list(explained.cutoffs) == ["MAYBE", "YES"]
    [loved] = clf.explain([case(99, "hm")])
    assert loved.outcome == "YES" and loved.reasons["C1"] > 0
    _, unknown = clf.explain([CASES[0], "unanswerable"])
    assert set(unknown.unassessed) >= {"C4", "C1", "C2", "C3"}
    assert unknown.points == 0.0  # no answers: an average case


def test_refit_calls_no_model(fakes: tuple[FakeLLM, FakeLLM, FakeLLM]) -> None:
    teacher, _, judge = fakes
    clf = model().fit(CASES)
    calls, cost = teacher.n_calls + judge.n_calls, clf.usage_.calls
    points = clf.checks_.set_index("id")["points"]
    clf.refit(mute=["C1"], lock=["C3.applies"])
    after = clf.checks_.set_index("id")["points"]
    assert teacher.n_calls + judge.n_calls == calls and clf.usage_.calls == cost
    assert (after[["C1.reach1", "C1.reach2", "C1.applies"]] == 0).all()
    assert np.isclose(after["C3.applies"], points["C3.applies"])
    assert clf.report_["muted"] == ["C1"] and clf.report_["locked"] == ["C3.applies"]
    relabelled = ["YES"] + [None] * 47
    clf.refit(labels=[*relabelled[:1], *LABELS[1:]])
    assert clf.labels_["source"][0] == "gold" and clf.labels_["outcome"][0] == "YES"
    assert clf.labels_["source"][1] == "teacher"
    with pytest.raises(ValueError, match="ids"):
        clf.refit(mute=["C99"])
    labels = clf.labels_
    with pytest.raises(DataError, match="two different outcomes"):
        clf.refit(labels=["NO"] * 48)
    assert clf.labels_ is labels  # a failed refit changes nothing
    # Locked while other cases are left out: its points stay exactly as they were.
    before = clf.checks_.set_index("id")["points"]["C3.applies"]
    handmade = [i for i, text in enumerate(CASES) if "handmade" in text][:10]
    fewer = [None if i in handmade else label for i, label in enumerate(LABELS)]
    clf.refit(labels=fewer, lock=["C3.applies"])  # the handmade answers' spread moves
    assert clf.checks_.set_index("id")["points"]["C3.applies"] == before


def test_refit_says_which_new_labels_it_cannot_use(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    def stuck(request: GenerateRequest) -> dict[str, object]:
        verdict = teach(request)
        if "Gift idea 0:" in request.prompt or "Gift idea 1:" in request.prompt:
            verdict["outcome"] = "NOT AN OUTCOME"  # no usable verdict
        return verdict

    with fake_llms(teacher=FakeLLM(generate=stuck)):
        clf = model(teacher_check=0).fit(CASES)
    assert clf.labels_["outcome"][:2].isna().all()
    with caplog.at_level(logging.WARNING):
        clf.refit(labels=LABELS)
    assert "2 labelled cases are left out" in caplog.text


def test_labels_made_by_label_cases_go_to_a_fit_without_a_teacher(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    teacher, _, _ = fakes
    pool = [case(100 + i, "hm") for i in range(5)]
    labels = label_cases(
        GIFTS, CASES[:24], "fake:teacher", pool=pool, min_per_outcome=6
    )
    labels = labels[labels["outcome"].notna()]
    asked = teacher.n_calls
    clf = RubricClassifier(GIFTS, answerer="fake:judge", cv=3)  # as the docs show
    clf.fit(labels["case"], labels["outcome"], sample_weight=labels["weight"])
    assert teacher.n_calls == asked  # nothing asked of the teacher again
    assert "teacher_vs_labels" not in clf.report_


def test_sample_weights_multiply_the_teachers(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    pool = [case(100 + i, "hm") for i in range(5)]
    labels = label_cases(
        GIFTS, CASES[:24], "fake:teacher", pool=pool, min_per_outcome=6
    )
    clf = model().fit(labels["case"], labels["outcome"], sample_weight=labels["weight"])
    assert np.allclose(clf.labels_["sample_weight"], labels["weight"])
    assert np.allclose(clf.labels_["weight"], labels["weight"])
    assert (clf.labels_["weight"] < 1).any()
    weights = np.linspace(0.5, 1.5, 48)
    clf = model(teacher_check=0).fit(CASES, sample_weight=weights)
    assert np.allclose(clf.labels_["weight"], weights)
    clf.refit(labels=["YES", *LABELS[1:]])
    assert clf.labels_["weight"][0] == clf.labels_["sample_weight"][0] == 0.5
    with pytest.raises(DataError, match="sample_weight"):
        model().fit(CASES, sample_weight=[1.0] * 3)
    with pytest.raises(DataError, match="sample_weight"):
        model().fit(CASES, sample_weight=[-1.0] * 48)


def test_it_warns_when_one_outcome_has_nearly_every_label(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    lopsided = ["NO"] * 45 + ["MAYBE"] * 3
    with caplog.at_level(logging.WARNING):
        model(teacher=None).fit(CASES, lopsided)
    assert "94% of the training labels are NO" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model(teacher=None).fit(CASES, LABELS)
    assert "training labels" not in caplog.text


def test_a_check_with_one_answer_for_every_case_gets_no_weight(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    wrapped = Criterion("Q1", "The gift is wrapped in paper.", "positive")
    clf = model(expert_questions=(wrapped,)).fit(CASES)  # the answerer says 0.5 to all
    [row] = clf.checks_[clf.checks_["id"] == "Q1"].to_dict("records")
    assert row["flat"] and not row["used"] and row["points"] == 0
    assert not clf.checks_[clf.checks_["group"] == "C1"]["flat"].any()


def test_scikit_learn_scorers_read_the_probabilities(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    clf = model(teacher=None).fit(CASES, LABELS)
    assert list(clf.classes_) == ["MAYBE", "NO", "YES"]  # sorted, as scikit-learn's
    assert list(clf.outcomes_) == ["NO", "MAYBE", "YES"]  # the rubric's, lowest first
    proba = clf.predict_proba(CASES)
    assert (clf.classes_[proba.argmax(axis=1)] == clf.predict(CASES)).all()
    [explained] = clf.explain(CASES[5:6])
    assert list(explained.probabilities) == ["NO", "MAYBE", "YES"]
    assert explained.probabilities["MAYBE"] == proba[5, 0]
    assert get_scorer("roc_auc_ovr")(clf, CASES, LABELS) == 1.0
    scores = cross_validate(  # pyright: ignore[reportUnknownVariableType]  # partial annotation
        model(teacher=None), CASES, LABELS, cv=2, scoring="roc_auc_ovr"
    )
    assert np.asarray(scores["test_score"], dtype=float).min() > 0.99
    held_out = np.asarray(
        cross_val_predict(model(teacher=None), CASES, LABELS, cv=2), dtype=object
    )
    assert (held_out == np.asarray(LABELS, dtype=object)).mean() > 0.9
    keep = Rubric(GIFTS.text, (Outcome("RETURN"), Outcome("KEEP")), (HOBBY, OWNS))
    kept = ["KEEP" if "matches a hobby" in text else "RETURN" for text in CASES]
    two = model(rubric=keep, teacher=None).fit(CASES, kept)
    assert list(two.classes_) == ["KEEP", "RETURN"]
    assert get_scorer("roc_auc")(two, CASES, kept) == 1.0


def test_number_labels_are_refused_not_read_in_some_order(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    teacher, _, judge = fakes
    lowest_first = [GIFTS.names.index(label) for label in LABELS]  # NO=0, MAYBE=1...
    with pytest.raises(DataError, match="number 0 as a label") as raised:
        model(teacher=None).fit(CASES, lowest_first)
    assert "NO, MAYBE, YES, lowest first" in str(raised.value)
    assert teacher.n_calls == judge.n_calls == 0
    with pytest.raises(DataError, match="number"):
        model(teacher=None).fit(CASES, np.asarray(lowest_first))
    clf = model(teacher=None).fit(CASES, LABELS)
    with pytest.raises(DataError, match="number"):
        clf.refit([1] * len(LABELS))


def test_cross_val_predict_probabilities_say_why_they_cannot_be_used(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    # scikit-learn sends the labels as numbers in sorted order of those present.
    for_all = model(teacher=None)
    with pytest.raises(DataError, match="cross_val_predict"):
        cross_val_predict(for_all, CASES, LABELS, cv=2, method="predict_proba")
    low_mid = [label if label != "YES" else "MAYBE" for label in LABELS]
    levels = Rubric(
        GIFTS.text,
        (Outcome("LOW"), Outcome("MID"), Outcome("HIGH")),
        GIFTS.criteria,
    )
    named = [{"NO": "LOW", "MAYBE": "MID"}[label] for label in low_mid]
    missing_one = model(rubric=levels, teacher=None)
    with pytest.raises(DataError, match="cross_val_predict"):
        cross_val_predict(missing_one, CASES, named, cv=2, method="predict_proba")


def test_outcomes_named_as_numbers_take_their_names_as_text(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    ratings = Rubric(
        GIFTS.text, (Outcome("1"), Outcome("2"), Outcome("3")), GIFTS.criteria
    )
    as_text = [str(GIFTS.names.index(label) + 1) for label in LABELS]
    clf = model(rubric=ratings, teacher=None).fit(CASES, as_text)
    assert list(clf.outcomes_) == ["1", "2", "3"]
    assert (clf.predict(CASES) == np.asarray(as_text, dtype=object)).mean() > 0.9
    with pytest.raises(DataError, match="as text"):
        model(rubric=ratings, teacher=None).fit(CASES, [int(r) for r in as_text])
    two_present = [r if r != "1" else "2" for r in as_text]
    with pytest.raises(DataError, match="cross_val_predict"):
        cross_val_predict(
            model(rubric=ratings, teacher=None),
            CASES,
            two_present,
            cv=2,
            method="predict_proba",
        )


def test_the_report_says_when_it_could_not_hold_cases_out(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    held_out = model(teacher=None).fit(CASES, LABELS).report_
    assert "in_sample" not in held_out and held_out["out_of_fold"] is not None
    one_yes = LABELS.index("YES")
    labels = [
        label if label != "YES" or i == one_yes else "MAYBE"
        for i, label in enumerate(LABELS)
    ]
    with caplog.at_level(logging.WARNING):
        clf = model(teacher=None, generator="fake:writer").fit(CASES, labels)
    report = clf.report_
    assert report["out_of_fold"] is None and report["cv_auc"] is None
    in_sample = report["in_sample"]
    assert isinstance(in_sample, dict) and in_sample["all"]["cases"] == 48
    assert "among those it learned from" in caplog.text  # what the generator saw


def test_expert_questions_may_be_plain_text(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    wrapped = Criterion("Q1", "The gift is wrapped in paper.", "positive")
    clf = model(expert_questions=("The gift is handmade.", wrapped)).fit(CASES)
    own = clf.checks_[clf.checks_["form"] == "own"]
    assert own[["id", "kind", "question"]].values.tolist() == [
        ["E1", "neutral", "The gift is handmade."],
        ["Q1", "positive", wrapped.text],
    ]


@pytest.mark.parametrize("decision", ["likely", "balanced"])
def test_each_outcome_falls_in_its_cutoffs(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], decision: str
) -> None:
    clf = model(decision=decision).fit(CASES)
    rng = np.random.default_rng(0)
    answers = rng.uniform(0, 1, (300, len(clf.checks_)))  # cases of every score
    fitted = clf.scorer_
    # Close cut-points: MAYBE is never the most probable, so P(>= k) = 0.5 is no
    # longer where the most probable outcome changes.
    close = replace(fitted, thresholds=np.array([0.0, 0.3]) + fitted.thresholds[0])
    for scorer in (fitted, close):
        clf.scorer_ = scorer
        for why in [*clf.explain(CASES), *clf._explanations(answers)]:
            cutoffs = list(why.cutoffs.values())
            band = sum(why.points >= c for c in cutoffs)
            assert clf.outcomes_[band] == why.outcome
            assert cutoffs == sorted(cutoffs)


@pytest.mark.asyncio
async def test_async_twins(fakes: tuple[FakeLLM, FakeLLM, FakeLLM]) -> None:
    clf = await model().afit(CASES)
    [explained] = await clf.aexplain(CASES[5:6])
    assert [explained.outcome] == list(await clf.apredict(CASES[5:6]))


def test_save_and_load_round_trip(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    clf = model(decision="balanced").fit(CASES)
    folder = clf.save(tmp_path / "gifts")
    text = (folder / "model.json").read_text()
    assert "NaN" not in text and json.loads(text)  # strict JSON, NaN answers and all
    loaded = RubricClassifier.load(folder)
    assert loaded.get_params()["rubric"] == GIFTS
    assert (loaded.predict_proba(CASES) == clf.predict_proba(CASES)).all()
    assert (loaded.predict(CASES) == clf.predict(CASES)).all()
    assert loaded.labels_.equals(clf.labels_) and loaded.report_ == clf.report_
    assert loaded.explain(CASES[:2]) == clf.explain(CASES[:2])
    loaded.refit()  # the answers came back too


def test_it_keeps_the_library_contract(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], tmp_path: Path
) -> None:
    def make() -> RubricClassifier:
        judge = LLM("fake:judge", api_key="sk-rubric-secret")
        return RubricClassifier(GIFTS, judge, teacher="fake:teacher", cv=3)

    check_classifier(make, CASES, LABELS, tmp_path)


def test_the_writer_adds_checks_from_the_mistakes(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    _, writer, _ = fakes
    partial = Rubric(GIFTS.text, OUTCOMES, (HOBBY, OWNS))  # handmade is missing
    without = model(rubric=partial).fit(CASES)
    clf = model(rubric=partial, generator="fake:writer").fit(CASES)
    [call] = writer.calls
    assert call.prompt and "model said" in call.prompt and "Gift idea" in call.prompt
    written = clf.checks_[clf.checks_["form"] == "written"]
    assert list(written["id"]) == ["W1-01"] and bool(written["used"].iloc[0])
    assert (clf.predict(CASES) == np.array(LABELS)).mean() == 1.0
    assert (without.predict(CASES) == np.array(LABELS)).mean() < 1.0


def test_a_writer_with_nothing_usable_does_not_stop_the_fit(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    partial = Rubric(GIFTS.text, OUTCOMES, (HOBBY, OWNS))  # so there are mistakes
    silent = FakeLLM(generate=lambda request: None)
    with fake_llms(writer=silent), caplog.at_level(logging.WARNING):
        clf = model(rubric=partial, generator="fake:writer", n_rounds=2)
        clf.fit(CASES)
    assert "wrote nothing usable in round 1" in caplog.text
    assert not (clf.checks_["form"] == "written").any()
    assert clf.predict(CASES).shape == (48,)


def test_two_draws_measure_the_teacher(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    draws = itertools.count()

    def unsure(request: GenerateRequest) -> dict[str, object]:
        verdict = teach(request)
        if next(draws) % 5 == 0:
            verdict["outcome"] = "MAYBE"
        return verdict

    with fake_llms(teacher=FakeLLM(generate=unsure)):
        clf = model(teacher_draws=2).fit(CASES)
    labels = clf.labels_
    disagree = labels["second"] != labels["outcome"]
    assert disagree.any() and (labels["weight"][disagree] == 0.5).all()
    consistency = clf.report_["teacher_consistency"]
    assert isinstance(consistency, float) and 0.5 < consistency < 1


def test_a_teacher_of_your_own(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def mine(rubric: Rubric, text: str) -> TeacherVerdict:
        return TeacherVerdict(outcome_of(text), why="by the rule")

    clf = model(teacher=mine).fit(CASES)
    assert (clf.predict(CASES) == np.array(LABELS)).all()
    with caplog.at_level(logging.WARNING):
        folder = clf.save(tmp_path / "mine")
    assert "cannot be saved" in caplog.text
    assert RubricClassifier.load(folder).teacher is None

    def unknown_outcome(rubric: Rubric, text: str) -> TeacherVerdict:
        return TeacherVerdict("LOVE")

    with pytest.raises(DataError, match="TeacherVerdict"):
        model(teacher=unknown_outcome).fit(CASES)


def test_balanced_cut_offs(fakes: tuple[FakeLLM, FakeLLM, FakeLLM]) -> None:
    clf = model(decision="balanced").fit(CASES)
    assert clf.cut_points_ is not None and len(clf.cut_points_) == 2
    expected = clf.predict_proba(CASES) @ np.arange(3)
    reached = (expected[:, None] >= clf.cut_points_[None, :] - 1e-12).sum(axis=1)
    assert (clf.classes_[reached] == clf.predict(CASES)).all()


def test_two_outcomes(fakes: tuple[FakeLLM, FakeLLM, FakeLLM]) -> None:
    yes_no = Rubric(
        "Will the recipient love this gift?",
        (Outcome("NO"), Outcome("YES")),
        (HOBBY, OWNS, HANDMADE),
    )
    labels = ["YES" if label == "YES" else "NO" for label in LABELS]
    clf = model(rubric=yes_no, teacher=None).fit(CASES, labels)
    assert (clf.predict(CASES) == np.array(labels)).all()
    assert clf.predict_proba(CASES).shape == (48, 2)


def test_problems_are_caught_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    teacher, _, judge = fakes
    with pytest.raises(DataError, match="no label"):
        model(teacher=None).fit(CASES, [None] * 48)
    with pytest.raises(DataError, match="not the rubric's outcomes"):
        model().fit(CASES, ["LOVE"] * 48)
    with pytest.raises(ValueError, match="templates"):
        model(templates=("vibes",)).fit(CASES)
    with pytest.raises(ValueError, match="needs rubric"):
        RubricClassifier(answerer="fake:judge").fit(CASES, LABELS)
    with pytest.raises(ValueError, match="generator"):
        model(n_rounds=1).fit(CASES)
    with pytest.raises(ValueError, match="kept for whole-rubric"):
        model(expert_questions=(Criterion("rubric", "Is it wrapped?"),)).fit(CASES)
    assert teacher.n_calls == judge.n_calls == 0


def test_cost_estimates_and_the_cap(fakes: tuple[FakeLLM, FakeLLM, FakeLLM]) -> None:
    teacher, _, judge = fakes
    priced = model(
        teacher=LLM("fake:teacher", price=Price(1.0, 4.0)),
        answerer=LLM("fake:judge", price=Price(1.0)),
    )
    usage = priced.estimate_cost(CASES, [None] * 48)
    calls = {(r.role, r.calls) for r in usage}
    assert ("teacher", 48) in calls and ("answerer", 48) in calls
    assert teacher.n_calls == judge.n_calls == 0
    with config_context(max_cost_usd=1e-6), pytest.raises(BudgetExceededError):
        priced.fit(CASES)


def test_seventy_teacher_calls_fit_a_cap_their_real_cost_fits(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], slow_writes: SlowWrites
) -> None:
    # Priced like a large model: each call holds its worst case, about $0.13,
    # and costs about $0.008. Seventy at once hold $9; they spend $0.56.
    slow_writes(lambda prompt: 0.01)  # so the calls are in flight together
    large = LLM("fake:large", price=Price(4.0, 20.0))
    teacher = FakeLLM(generate=teach, tokens=(1_500, 100))
    cases = [case(i, TRAITS[i % len(TRAITS)]) for i in range(70)]
    [endpoint] = resolve_models(large, param="teacher", task="generate")
    held = estimate_generations(
        [endpoint], 300, calls=70, reply_tokens=TEACHER_REPLY_TOKENS
    )
    assert held.cost_usd is not None and held.cost_usd > 5.0
    usage = Usage()
    with fake_llms(large=teacher), config_context(max_cost_usd=1.0):
        labels = label_cases(GIFTS, cases, large, usage=usage)
    assert teacher.n_calls == 70 and labels["outcome"].notna().all()
    assert usage.cost_usd <= 1.0


def test_teacher_and_generator_calls_hold_their_reply_size(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    quick = {"reasoning_effort": "none", "price": Price(1.0, 4.0)}
    clf = model(
        teacher=LLM("fake:teacher", **quick),  # pyright: ignore[reportArgumentType]  # the settings above
        generator=LLM("fake:writer", **quick),  # pyright: ignore[reportArgumentType]  # the settings above
    )
    planned = {r.role: r for r in clf.estimate_cost(CASES, [None] * 48)}
    assert planned["teacher"].output_tokens == 48 * TEACHER_REPLY_TOKENS == 48 * 400
    assert planned["generator"].output_tokens == 60 * 30 + 200


def test_each_case_keeps_why_the_teacher_failed(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    def fenced(request: GenerateRequest) -> dict[str, object] | str:
        if "Gift idea 0:" in request.prompt:
            return '```json\n{"outcome": "YES"}\n```'  # JSON in a code fence
        if "Gift idea 1:" in request.prompt:
            return {**teach(request), "outcome": "LOVE IT"}
        return teach(request)

    with fake_llms(teacher=FakeLLM(generate=fenced)), caplog.at_level(logging.WARNING):
        labels = label_cases(GIFTS, CASES[:6], "fake:teacher")
    failure: list[str | None] = labels["failure"].tolist()
    assert failure[0] is not None and "is not a valid _Verdict" in failure[0]
    assert failure[0].startswith("fake:teacher: no usable output (")
    assert (
        failure[1]
        == "the outcome 'LOVE IT' is not one of the rubric's ['NO', 'MAYBE', 'YES']"
    )
    assert labels["failure"][2:].isna().all() and labels["outcome"][2:].notna().all()
    assert "Most common reason (1 of 2)" in caplog.text


def test_a_teacher_that_always_fails_raises_its_reason(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    failures: list[FakeFailure] = [
        "empty",
        "empty",
        "empty",
        "bad_request",
        "bad_request",
    ]
    empty = FakeLLM(generate=teach, failures=failures)
    with fake_llms(teacher=empty), pytest.raises(NoOutputError) as raised:
        label_cases(GIFTS, CASES[:5], "fake:teacher")
    message = str(raised.value)
    assert "no usable verdict for any of the 5 cases" in message
    assert "Most common reason (3 of 5)" in message and "the reply was empty" in message
    assert len(raised.value.reasons) == 5
    silent = FakeLLM(generate=teach, failures=["empty"] * 20)
    with fake_llms(teacher=silent), pytest.raises(NoOutputError, match="any of the"):
        model().fit(CASES[:8])  # the fit says so too, instead of an empty frame


def test_a_writer_that_fails_raises_its_reason(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    mistakes = [Mistake(CASES[5], "YES", "MAYBE", "Handmade gifts are loved.")]
    prose = FakeLLM(generate=lambda request: "Here are some checks: ...")
    with fake_llms(writer=prose), pytest.raises(NoOutputError) as raised:
        write_checks(GIFTS, mistakes, "fake:writer")
    assert "is not a valid _Checks" in str(raised.value)
    assert "'Here are some checks" in str(raised.value)


def test_label_cases_tops_up_a_short_outcome(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    few = [text for text in CASES if outcome_of(text) != "YES"][:20]
    pool = [case(100 + i, "hm") for i in range(5)] + CASES[:20]
    usage = Usage()
    labels = label_cases(
        GIFTS,
        few,
        "fake:teacher",
        y=[outcome_of(few[0]), *[None] * 19],
        pool=pool,
        min_per_outcome=3,
        usage=usage,
    )
    assert labels["source"][0] == "gold" and usage.calls > 0
    added = labels[labels["pool"]]
    assert len(added) >= 3 and set(added["outcome"]) == {"YES"}
    yes = labels[labels["outcome"] == "YES"]
    assert (yes["sampling_weight"] < 1).all()
    assert (labels[labels["outcome"] == "NO"]["sampling_weight"] == 1).all()
    assert list(labels.columns[:2]) == ["case", "outcome"]


def test_answer_checks_returns_a_matrix(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    answers = answer_checks(
        [CASES[5], "unanswerable"], [HOBBY.text, HANDMADE.text], "fake:judge"
    )
    assert answers.shape == (2, 2) and np.isnan(answers[1]).all()
    assert np.allclose(
        answers[0],
        [0.9 if m in CASES[5] else 0.1 for m in ("matches a hobby", "handmade")],
    )


def test_write_checks_names_and_dedupes(
    fakes: tuple[FakeLLM, FakeLLM, FakeLLM],
) -> None:
    mistakes = [Mistake(CASES[5], "YES", "MAYBE", "Handmade gifts are loved.")]
    checks = write_checks(GIFTS, mistakes, "fake:writer", prefix="N")
    assert checks == (Criterion("N01", "The gift is handmade.", "positive"),)
    again = write_checks(
        GIFTS, mistakes, "fake:writer", current=["The gift is handmade."]
    )
    assert again == ()
    assert write_checks(GIFTS, [], "fake:writer") == ()


@pytest.mark.parametrize(
    ("said", "outcome"),
    [
        ("YES", "YES"),
        ("maybe", "MAYBE"),
        ("NO: the recipient will not like the gift", "NO"),
        ("Yes - they'll love it", "YES"),
        ("MAYBE – may like it", "MAYBE"),
        ("NOPE", None),
        ("YES-ish", None),
    ],
)
def test_a_teacher_outcome_written_with_its_meaning_counts(
    said: str, outcome: str | None
) -> None:
    """A model sometimes adds the outcome's meaning.

    Seen with a long rubric: "REJECT: not a fit".
    """
    from think_reason_learn.rubric_classifier._labels import _Verdict, _verdict

    got = _verdict(_Verdict(outcome=said), GIFTS)
    if outcome is None:
        assert isinstance(got, str) and "is not one of the rubric's" in got
    else:
        assert not isinstance(got, str) and got.outcome == outcome


def test_the_teacher_sends_one_case_before_the_rest() -> None:
    """The rubric is cached by the first call: the rest go together only after it."""
    import asyncio

    from think_reason_learn.rubric_classifier._labels import _Verdict, verdicts

    in_flight: set[str] = set()
    started_with: dict[str, set[str]] = {}

    class Session:
        async def generate(self, models: object, prompt: str, **kw: object) -> _Verdict:
            started_with[prompt] = set(in_flight)
            in_flight.add(prompt)
            await asyncio.sleep(0.01)
            in_flight.discard(prompt)
            return _Verdict(outcome="YES")

    cases = [f"gift {i}" for i in range(4)]
    got = asyncio.run(verdicts(Session(), (), GIFTS, cases, draw=0))  # type: ignore[arg-type]
    assert [v.outcome for v in got if not isinstance(v, str)] == ["YES"] * 4
    first, *rest = [p for p in started_with]
    assert started_with[first] == set()  # alone
    assert all(first not in started_with[p] for p in rest)  # finished before the rest
    assert any(started_with[p] for p in rest)  # and the rest overlap
