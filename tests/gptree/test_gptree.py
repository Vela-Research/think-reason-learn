"""GPTree offline: growth, paper defaults, routing, the critic, the contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial

import numpy as np
import numpy.typing as npt
import pytest

from think_reason_learn.exceptions import LLMError, NoOutputError
from think_reason_learn.gptree import GPTree
from think_reason_learn.gptree._gptree import _auc, _sample_weights
from think_reason_learn.gptree._split import Split, best_split, impurity
from think_reason_learn.llm import (
    Answer,
    ChoiceQuestion,
    LLMSession,
    Question,
    config_context,
)
from think_reason_learn.testing import (
    FakeLLM,
    GenerateRequest,
    fake_llms,
)

FOUNDERS = [
    "an engineer from MIT",
    "a lawyer from Yale",
    "an engineer and second-time founder",
    "a chef from Lyon",
    "an engineer and designer",
    "a banker in London",
    "an engineer who sold a company",
    "a lawyer turned investor",
]
LABELS = ["hit" if "engineer" in f else "miss" for f in FOUNDERS]
QUESTIONS: dict[str, object] = {
    "questions": [
        {"text": "Is the founder an engineer?"},
        {"text": "Did the founder study law?"},
    ]
}


def write(request: GenerateRequest) -> str | dict[str, object]:
    if request.schema is not None:
        return QUESTIONS
    return "Engineers tend to do well."


def answer(sample: str, question: Question) -> str | None:
    if isinstance(question, ChoiceQuestion):
        return "big" if "engineer" in sample else "small"
    if "engineer" in question.text:
        return "YES" if "engineer" in sample else "NO"
    return "YES" if "lawyer" in sample else "NO"


tree = partial(
    GPTree,
    task="Will the founder succeed?",
    generator="fake:writer",
    answerer="fake:judge",
)


@pytest.fixture
def scripted() -> tuple[FakeLLM, FakeLLM]:
    return FakeLLM(generate=write), FakeLLM(answer=answer)


def test_splits_on_the_question_that_separates_the_classes(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    model = tree().fit(FOUNDERS, LABELS)
    root = model.tree_.nodes[0]
    assert (
        root.question is not None
        and root.question.text == "Is the founder an engineer?"
    )
    assert model.tree_.n_leaves == 2
    assert list(model.predict(["an engineer in Berlin", "a poet"])) == ["hit", "miss"]
    assert "Is the founder an engineer?" in model.export_graphviz()
    assert model.tree_.to_frame(list(model.classes_)).loc[0, "n_samples"] == 8


def test_the_defaults() -> None:
    model = GPTree()
    assert (model.max_depth, model.min_samples_leaf, model.max_choices) == (None, 1, 3)
    assert (model.routing, model.validation_fraction) == ("soft", 0.2)
    assert (model.beta, model.random_state) == (None, 42)
    assert model.insights and model.answerer == "jev"


def test_prompts_hold_samples_not_answers(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    writer, _ = fakes
    mixed = [
        *LABELS[:4],
        "miss",
        *LABELS[5:],
    ]  # one engineer missed: the YES child splits again
    tree(max_depth=3, min_samples_leaf=1).fit(FOUNDERS, mixed)
    node_prompts = [c.prompt or "" for c in writer.calls if c.schema is not None]
    assert len(node_prompts) >= 2
    child = node_prompts[1]
    assert "- Is the founder an engineer? -> " in child
    assert "label: " in child and ": YES" not in child.split("Examples at this node")[1]


def test_unanswered_samples_follow_the_largest_branch() -> None:
    def flaky(sample: str, question: Question) -> str | None:
        return None if sample == "a chef from Lyon" else answer(sample, question)

    with fake_llms(writer=FakeLLM(generate=write), judge=FakeLLM(answer=flaky)):
        model = tree().fit(FOUNDERS, LABELS)
    root, children = model.tree_.nodes[0], model.tree_.nodes[1:]
    assert sum(c.n_samples for c in children) == root.n_samples == 8


def test_critic_reviews_without_adding_questions() -> None:
    def critic(request: GenerateRequest) -> dict[str, object]:
        return {"questions": [{"text": "Is the founder an engineer?"}]}

    reviewer = FakeLLM(generate=critic)
    with fake_llms(
        writer=FakeLLM(generate=write), judge=FakeLLM(answer=answer), reviewer=reviewer
    ):
        model = tree(use_critic=True, critic="fake:reviewer").fit(FOUNDERS, LABELS)
    assert reviewer.n_calls >= 1
    assert model.tree_.nodes[0].candidates == ("Is the founder an engineer?",)
    assert "critic" in set(model.usage_.by("role")["role"])


def test_choice_questions_when_allowed() -> None:
    def write_choice(request: GenerateRequest) -> str | dict[str, object]:
        if request.schema is None:
            return "notes"
        return {
            "questions": [
                {
                    "text": "How large is the founder's network?",
                    "options": ["big", "small", "none"],
                }
            ]
        }

    with fake_llms(writer=FakeLLM(generate=write_choice), judge=FakeLLM(answer=answer)):
        model = tree(max_choices=3).fit(FOUNDERS, LABELS)
    root = model.tree_.nodes[0]
    assert isinstance(root.question, ChoiceQuestion)
    assert set(root.children) == {"big", "small"}  # the empty "none" branch is dropped


def test_leaf_and_size_limits(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    assert tree(max_leaf_nodes=1).fit(FOUNDERS, LABELS).tree_.n_leaves == 1
    assert tree(min_samples_leaf=0.6).fit(FOUNDERS, LABELS).tree_.n_leaves == 1
    assert tree(max_depth=0).fit(FOUNDERS, LABELS).tree_.n_leaves == 1


def test_write_instructions_then_fit_reuses_them(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, _ = fakes
    model = tree(insights=False)
    assert model.write_instructions() == "Engineers tend to do well."
    model.instructions = "Look at the founder's training."
    model.fit(FOUNDERS, LABELS)
    assert model.instructions_ == "Look at the founder's training."
    assert (
        sum(c.schema is None for c in writer.calls) == 1
    )  # no second instructions call


def test_insights_summarise_each_class(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = tree().fit(FOUNDERS, LABELS)
    assert model.insights_.startswith("hit:") and "miss:" in model.insights_
    assert tree(insights=False).fit(FOUNDERS, LABELS).insights_ == ""


def test_predicting_training_samples_reuses_answers(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    _, judge = fakes
    model = tree().fit(FOUNDERS, LABELS)
    before = judge.n_calls
    model.predict(FOUNDERS)
    assert judge.n_calls == before


def test_prune_and_apply(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = tree().fit(FOUNDERS, LABELS)
    assert set(model.apply(FOUNDERS)) == {1, 2}
    model.prune(0)
    assert model.tree_.n_leaves == 1 and set(model.apply(FOUNDERS)) == {0}


def test_task_is_required(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    with pytest.raises(ValueError, match="needs task"):
        GPTree(generator="fake:writer", answerer="fake:judge").fit(FOUNDERS, LABELS)


class TestSplit:
    def test_impurity(self) -> None:
        assert impurity(np.array([5.0, 5.0]), "gini") == 0.5
        assert impurity(np.array([5.0, 5.0]), "entropy") == 1.0
        assert impurity(np.array([4.0, 0.0]), "gini") == 0.0

    def test_best_split_and_limits(self) -> None:
        y = np.array([0, 0, 1, 1])
        w = np.ones(4)
        answers = {
            "good": ["YES", "YES", "NO", "NO"],
            "noise": ["YES", "NO", "YES", "NO"],
        }

        def split(min_leaf: int) -> Split | None:
            return best_split(
                answers,
                y,
                w,
                n_classes=2,
                criterion="gini",
                min_samples_leaf=min_leaf,
                min_impurity_decrease=0.0,
                total_weight=4.0,
            )

        best = split(1)
        assert best is not None and (best.qid, best.decrease) == ("good", 0.5)
        assert split(3) is None

    def test_balanced_class_weights(self) -> None:
        y = np.array([0, 0, 0, 1])
        weights = _sample_weights(y, np.array(["a", "b"], dtype=object), "balanced")
        assert weights.tolist() == [4 / 6, 4 / 6, 4 / 6, 2.0]


def test_prune_keeps_surviving_ids(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    mixed = [*LABELS[:4], "miss", *LABELS[5:]]
    model = tree(max_depth=3, min_samples_leaf=1).fit(FOUNDERS, mixed)
    before = [
        (n.id, n.question.text if n.question else None) for n in model.tree_.nodes
    ]
    leaf = next(n.id for n in model.tree_.nodes if n.is_leaf)
    model.prune(leaf)
    after = [(n.id, n.question.text if n.question else None) for n in model.tree_.nodes]
    assert after == before


def test_a_node_without_answers_does_not_fail(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    model = tree().fit(FOUNDERS, LABELS)
    with fake_llms(judge=FakeLLM(answer=lambda sample, question: None)):
        assert len(model.predict(["someone new"])) == 1


def test_beta_tunes_the_papers_leaf_threshold(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    assert tree().fit(FOUNDERS, LABELS).threshold_ is None  # 0.2: the majority
    assert tree(beta=0.5).fit(FOUNDERS, LABELS).threshold_ is not None
    three = tree(beta=0.5).fit(FOUNDERS, [*LABELS[:7], "other"])
    assert three.threshold_ is None


def test_a_tree_that_never_splits_predicts_the_majority(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    labels = ["miss", *LABELS[1:]]  # 3 hits of 8
    model = tree(beta=0.5, max_depth=0).fit(FOUNDERS, labels)
    assert model.threshold_ is None
    assert set(model.predict(["an engineer", "a poet"])) == {"miss"}


def test_leaf_budget_stops_growth_early(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    writer, _ = fakes
    mixed = [*LABELS[:4], "miss", *LABELS[5:]]
    tree(max_leaf_nodes=2, min_samples_leaf=1, insights=False).fit(FOUNDERS, mixed)
    assert sum(c.schema is not None for c in writer.calls) == 1


def test_bad_settings_fail_before_any_call(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    writer, judge = fakes
    with pytest.raises(ValueError, match="pos_label"):
        tree(pos_label="HIT").fit(FOUNDERS, LABELS)
    with pytest.raises(ValueError, match="example_class_ratio names unknown"):
        tree(example_class_ratio={"HIT": 1.0}).fit(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_an_unknown_criterion_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    for criterion in ("Gini", "gin"):
        model = tree(criterion=criterion)  # pyright: ignore[reportArgumentType]  # misspelt on purpose
        wrong = rf"criterion must be one of \('gini', 'entropy'\), got '{criterion}'\."
        with pytest.raises(ValueError, match=wrong):
            model.fit(FOUNDERS, LABELS)
        with pytest.raises(ValueError, match=wrong):
            model.estimate_cost(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


def test_a_failed_critic_keeps_the_written_questions() -> None:
    with fake_llms(
        writer=FakeLLM(generate=write),
        judge=FakeLLM(answer=answer),
        reviewer=FakeLLM(generate=lambda request: None),
    ):
        model = tree(use_critic=True, critic="fake:reviewer").fit(FOUNDERS, LABELS)
    assert not model.tree_.nodes[0].is_leaf


def test_a_failed_insight_is_left_out() -> None:
    def no_hit_insight(request: GenerateRequest) -> str | dict[str, object] | None:
        return None if "Samples labelled hit" in request.prompt else write(request)

    with fake_llms(
        writer=FakeLLM(generate=no_hit_insight), judge=FakeLLM(answer=answer)
    ):
        model = tree().fit(FOUNDERS, LABELS)
    assert model.insights_.startswith("miss:") and "hit:" not in model.insights_


def test_yes_no_options_make_a_yes_no_question(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    options: dict[str, object] = {
        "questions": [{"text": "Is the founder an engineer?", "options": ["Yes", "No"]}]
    }
    with fake_llms(
        writer=FakeLLM(generate=lambda r: options if r.schema else "x"),
        judge=FakeLLM(answer=answer),
    ):
        model = tree().fit(FOUNDERS, LABELS)
    question = model.tree_.nodes[0].question
    assert question is not None and question.text == "Is the founder an engineer?"


def test_a_root_without_usable_questions_is_an_error_not_a_tree() -> None:
    writer = FakeLLM(generate=lambda r: None if r.schema else "Some guidance.")
    with (
        fake_llms(writer=writer, judge=FakeLLM(answer=answer)),
        pytest.raises(LLMError, match="could not start"),
    ):
        tree().fit(FOUNDERS, LABELS)


def test_a_deeper_node_whose_questions_fail_stays_a_leaf() -> None:
    calls = iter(range(1000))

    def write(request: GenerateRequest) -> str | dict[str, object] | None:
        if request.schema is None:
            return "Some guidance."
        return QUESTIONS if next(calls) == 0 else None  # only the root's work

    mixed = [*LABELS[:4], "miss", *LABELS[5:]]  # the YES child would split again
    with fake_llms(writer=FakeLLM(generate=write), judge=FakeLLM(answer=answer)):
        model = tree(insights=False).fit(FOUNDERS, mixed)
    assert model.tree_.n_leaves == 2


def test_class_weights_by_label_and_unknown_labels() -> None:
    y = np.array([0, 0, 1])
    weights = _sample_weights(y, np.array([0, 1]), {1: 5.0})
    assert list(weights) == [1.0, 1.0, 5.0]
    with pytest.raises(ValueError, match="unknown classes"):
        _sample_weights(y, np.array(["no", "yes"]), {"YES": 5.0})


def test_a_budget_stop_inside_the_tree_stops_the_fit(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    from think_reason_learn.exceptions import BudgetExceededError
    from think_reason_learn.llm import LLM, Price

    priced = LLM("fake:judge", price=Price(input=1e6))  # a dollar a token
    writer = LLM("fake:writer", price=Price(input=0.0))
    with config_context(max_cost_usd=0.01), pytest.raises(BudgetExceededError):
        tree(generator=writer, answerer=priced).fit(FOUNDERS, LABELS)


def test_the_plan_bounds_a_tree_that_peels_one_sample_a_level() -> None:
    founders = [f"founder {i}" for i in range(12)]
    labels = ["hit" if i % 3 == 0 else "miss" for i in range(12)]

    def ask_each(request: GenerateRequest) -> str | dict[str, object]:
        if request.schema is None:
            return "Notes."
        return {"questions": [{"text": f"Is this {f}?"} for f in founders]}

    def is_it(sample: str, question: Question) -> str:
        return "YES" if question.text == f"Is this {sample}?" else "NO"

    judge = FakeLLM(answer=is_it)
    model = tree(max_questions=12, max_depth=18, insights=False)
    with (
        fake_llms(writer=FakeLLM(generate=ask_each), judge=judge),
        config_context(cache=False),
    ):
        planned = model.estimate_cost(founders, labels)
        model.fit(founders, labels)
    assert model.tree_.n_leaves > 3  # one hit peeled off per level
    assert judge.n_calls <= sum(r.calls for r in planned if r.role == "answerer")


def test_written_text_cannot_add_attributes_to_the_graph() -> None:
    import re

    from think_reason_learn.gptree._tree import Tree
    from think_reason_learn.llm import YesNoQuestion

    hostile = 'Bad"]; 9 [image="/etc/passwd"]; x [label="\\'
    tree = Tree()
    root = tree.add(depth=0, value=(1.0, 1.0), n_samples=2)
    root.question = YesNoQuestion(hostile)
    for answer in (hostile, "NO"):
        root.children[answer] = tree.add(depth=1, value=(1.0, 0.0), n_samples=1).id
    dot = tree.export_graphviz(["a", 'b"'])
    quoted = r'"(?:[^"\\]|\\.)*"'
    for line in dot.splitlines()[2:-1]:
        assert re.fullmatch(rf"  \d+( -> \d+)? \[label={quoted}\];", line), line


def test_node_examples_do_not_depend_on_other_draws() -> None:
    def root_examples(*, insights: bool) -> str:
        writer = FakeLLM(generate=write)
        with fake_llms(writer=writer, judge=FakeLLM(answer=answer)):
            tree(max_depth=1, n_examples=3, insights=insights).fit(FOUNDERS, LABELS)
        prompts = [c.prompt or "" for c in writer.calls if c.schema is not None]
        return prompts[0].split("Examples at this node")[1]

    assert root_examples(insights=False) == root_examples(insights=True)


def test_soft_routing_with_certain_answers_gives_the_paths_scores(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    model = tree(max_depth=3, routing="path").fit(FOUNDERS, LABELS)
    path = model.predict_proba(["an engineer in Berlin", "a poet", "a lawyer"])
    model.routing = "soft"
    soft = model.predict_proba(["an engineer in Berlin", "a poet", "a lawyer"])
    assert np.allclose(path, soft)


def test_soft_routing_weights_each_leaf_by_the_probability_of_reaching_it() -> None:
    def judge(sample: str, question: Question) -> float:
        if sample == "a probe":
            return 0.3
        hit = (
            "engineer" in sample if "engineer" in question.text else "lawyer" in sample
        )
        return 0.9 if hit else 0.1

    with fake_llms(
        writer=FakeLLM(generate=write), judge=FakeLLM(answer=judge, kind="decision")
    ):
        model = tree(max_depth=1, routing="path").fit(FOUNDERS, LABELS)
        root = model.tree_.nodes[0]
        yes, no = (model.tree_.proba(root.children[b]) for b in ("YES", "NO"))
        path = model.predict_proba(["a probe"])[0]
        model.routing = "soft"
        soft = model.predict_proba(["a probe"])[0]
    assert np.allclose(path, no)  # a probability of .3 follows the NO branch
    assert np.allclose(soft, 0.3 * yes + 0.7 * no)


def test_soft_routing_asks_a_decision_model_every_question_in_one_call() -> None:
    both = [
        "hit" if "engineer" in f or "lawyer" in f else "miss" for f in FOUNDERS
    ]  # needs both questions
    judge = FakeLLM(answer=lambda s, q: float(answer(s, q) == "YES"), kind="decision")
    with fake_llms(writer=FakeLLM(generate=write), judge=judge):
        model = tree(max_depth=3, routing="soft").fit(FOUNDERS, both)
        asked = {n.question.text for n in model.tree_.nodes if n.question is not None}
        before = len(judge.calls)
        model.predict_proba(["a poet", "a sculptor"])
    new = judge.calls[before:]
    assert len(asked) > 1 and len(new) == 2
    assert all(set(c.questions) == asked for c in new)


def test_soft_routing_sends_an_unanswered_sample_the_default_way() -> None:
    def judge(sample: str, question: Question) -> str | None:
        return None if sample == "a probe" else answer(sample, question)

    with fake_llms(writer=FakeLLM(generate=write), judge=FakeLLM(answer=judge)):
        model = tree(max_depth=1, routing="soft").fit(FOUNDERS, LABELS)
        root = model.tree_.nodes[0]
        default = model.tree_.proba(root.children[root.default or ""])
        assert np.allclose(model.predict_proba(["a probe"])[0], default)


def test_an_unknown_routing_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    model = tree(routing="leaves")  # pyright: ignore[reportArgumentType]  # unknown on purpose
    with pytest.raises(
        ValueError, match=r"routing must be one of \('path', 'soft'\), got 'leaves'\."
    ):
        model.fit(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


NUMBERED = [f"engineer {i}" for i in range(12)] + [f"chef {i}" for i in range(12)]
# Of the engineers grown on (0 to 7) the even ones hit; of those held out (8 to 11) the
# odd ones do, so a split on parity fits the growing samples and fails the held-out.
PARITY = ["hit" if i < 12 and (i % 2 == 0) == (i < 8) else "miss" for i in range(24)]
HELD = np.array([8, 9, 10, 11, 20, 21, 22, 23], dtype=np.intp)


def write_parity(request: GenerateRequest) -> str | dict[str, object]:
    if request.schema is not None:
        return {
            "questions": [
                {"text": "Is the founder an engineer?"},
                {"text": "Is the number odd?"},
            ]
        }
    return "Engineers tend to do well."


def answer_parity(sample: str, question: Question) -> str:
    if "engineer" in question.text:
        return "YES" if "engineer" in sample else "NO"
    return "YES" if int(sample.split()[-1]) % 2 else "NO"


@pytest.fixture
def parity_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold out ``HELD`` whenever GPTree holds samples out."""
    from think_reason_learn.gptree import _gptree

    grow = np.array([i for i in range(24) if i not in HELD], dtype=np.intp)
    real = _gptree._holdout

    def holdout(
        y: npt.NDArray[np.intp], fraction: float | None, seed: int | None
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        return (grow, HELD) if fraction else real(y, fraction, seed)

    monkeypatch.setattr(_gptree, "_holdout", holdout)


@pytest.mark.usefixtures("parity_split")
def test_held_out_samples_pick_the_depth_and_all_samples_are_recounted() -> None:
    with fake_llms(
        writer=FakeLLM(generate=write_parity), judge=FakeLLM(answer=answer_parity)
    ):
        picked = tree(max_depth=3).fit(NUMBERED, PARITY)
        grown = tree(max_depth=3, validation_fraction=None).fit(NUMBERED, PARITY)
    assert max(n.depth for n in grown.tree_.nodes) == 2  # parity splits the engineers
    assert max(n.depth for n in picked.tree_.nodes) == 1  # and fails the held-out ones
    assert picked.tree_.nodes[0].n_samples == 16  # grown on 16 of 24
    assert np.isclose(sum(picked.tree_.nodes[0].value), 24)  # recounted on all 24
    leaves = [sum(n.value) for n in picked.tree_.nodes if n.is_leaf]
    assert np.isclose(sum(leaves), 24)


def test_too_few_samples_to_hold_out_grow_on_every_sample(
    fakes: tuple[FakeLLM, FakeLLM], caplog: pytest.LogCaptureFixture
) -> None:
    model = tree().fit(FOUNDERS, LABELS)  # a fifth of 4 samples a class is under 2
    assert model.tree_.nodes[0].n_samples == 8
    assert "Too few samples of a class" in caplog.text


def test_a_bad_validation_fraction_fails_before_any_call(
    fakes: tuple[FakeLLM, FakeLLM],
) -> None:
    writer, judge = fakes
    for fraction in (0.0, 1.0, 1.5):
        with pytest.raises(
            ValueError, match="validation_fraction must be between 0 and 1"
        ):
            tree(validation_fraction=fraction).fit(FOUNDERS, LABELS)
    assert writer.n_calls == judge.n_calls == 0


@pytest.mark.usefixtures("parity_split")
def test_no_answers_to_the_tree_keep_its_grown_depth(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def refuse(*_: object) -> object:
        raise NoOutputError("no model answered")

    monkeypatch.setattr(GPTree, "_tree_answers", refuse)
    with fake_llms(
        writer=FakeLLM(generate=write_parity), judge=FakeLLM(answer=answer_parity)
    ):
        model = tree(max_depth=3).fit(NUMBERED, PARITY)
    assert max(n.depth for n in model.tree_.nodes) == 2  # parity is not cut
    assert "No answers to the tree; it keeps its grown depth." in caplog.text


type TreeAnswers = Sequence[Mapping[str, Answer | None]]


@pytest.mark.usefixtures("parity_split")
def test_a_sample_missing_an_answer_counts_for_nothing_in_the_recount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = GPTree._tree_answers

    async def first_unanswered(
        self: GPTree, texts: list[str], session: LLMSession
    ) -> TreeAnswers:
        answers = list(await real(self, texts, session))
        answers[0] = dict.fromkeys(answers[0])  # sample 0 (grown on) got no answer
        return answers

    monkeypatch.setattr(GPTree, "_tree_answers", first_unanswered)
    with fake_llms(
        writer=FakeLLM(generate=write_parity), judge=FakeLLM(answer=answer_parity)
    ):
        model = tree(max_depth=3).fit(NUMBERED, PARITY)
    assert np.isclose(sum(model.tree_.nodes[0].value), 23)


@pytest.mark.usefixtures("parity_split")
def test_a_node_no_sample_reaches_keeps_the_counts_it_grew_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = GPTree._tree_answers

    async def all_no_at_the_root(
        self: GPTree, texts: list[str], session: LLMSession
    ) -> TreeAnswers:
        answers = await real(self, texts, session)
        no = next(a for g in answers if (a := g["n0"]) is not None and a.label == "NO")
        return [{**g, "n0": no} for g in answers]

    monkeypatch.setattr(GPTree, "_tree_answers", all_no_at_the_root)
    with fake_llms(
        writer=FakeLLM(generate=write_parity), judge=FakeLLM(answer=answer_parity)
    ):
        model = tree(max_depth=3, routing="path").fit(NUMBERED, PARITY)
    assert all(sum(n.value) > 0 for n in model.tree_.nodes if n.is_leaf)


def test_estimate_cost_counts_the_held_out_pass(fakes: tuple[FakeLLM, FakeLLM]) -> None:
    def answer_calls(fraction: float | None) -> int:
        planned = tree(validation_fraction=fraction).estimate_cost(NUMBERED, PARITY)
        return sum(r.calls for r in planned if r.role == "answerer")

    assert answer_calls(0.2) > answer_calls(None)


def test_auc_counts_ranked_pairs_with_ties_as_half() -> None:
    def pairs(hit: npt.NDArray[np.bool_], score: npt.NDArray[np.float64]) -> float:
        diff = np.subtract.outer(score[hit], score[~hit])
        return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 60)
    counts = rng.integers(1, 4, (60, 3)).astype(float)  # small counts, so scores tie
    proba = counts / counts.sum(1, keepdims=True)
    binary = np.c_[1 - proba[:, 1], proba[:, 1]]
    assert np.isclose(
        _auc((y == 1).astype(np.intp), binary), pairs(y == 1, proba[:, 1])
    )
    each = [pairs(y == c, proba[:, c]) for c in range(3)]
    assert np.isclose(_auc(y, proba), np.mean(each))
