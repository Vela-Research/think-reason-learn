"""VerifiableRL: the contract, the fixes from the audit, episodes and the supervisor."""

from __future__ import annotations

import asyncio
import math
import pickle
import time
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from pydantic import BaseModel
from sklearn.exceptions import NotFittedError

from think_reason_learn import testing
from think_reason_learn.core._combine import best_threshold
from think_reason_learn.core._sklearn import check_constructor, clone_estimator
from think_reason_learn.exceptions import DataError, ProviderAuthError
from think_reason_learn.llm import Endpoint, LLMSession, Usage, resolve_models
from think_reason_learn.llm._adapters import Reply
from think_reason_learn.testing import FakeLLM, GenerateRequest, fake_llms
from think_reason_learn.verifiable_rl import VerifiableRL
from think_reason_learn.verifiable_rl._episodes import Sample, Search, rollouts, targets
from think_reason_learn.verifiable_rl._networks import Classifier, PolicyNet
from think_reason_learn.verifiable_rl._supervisor import Supervisor, boost, is_uncertain

SLOTS = {"signal": 2, "noise": 2, "more_noise": 2}
rng = np.random.default_rng(0)
X = rng.normal(size=(60, 6)).astype(np.float32)
Y = np.where(X[:, 0] > 0, "hit", "miss")

fast = partial(
    VerifiableRL,
    SLOTS,
    policy_hidden=16,
    clf_hidden=16,
    max_steps=3,
    max_depth=2,
    n_rollouts=2,
    min_queries=1,
    update_every=10,
    policy_lr=1e-2,
    clf_lr=1e-2,
    pretrain_epochs=30,
    pretrain_lr=1e-2,
    freeze_clf_updates=0,
    pos_label="hit",
    random_state=0,
)


def test_contract(tmp_path: Path) -> None:
    check_constructor("VerifiableRL", fast)
    with pytest.raises(NotFittedError):
        fast().predict(X)
    model = fast()
    clone_estimator(model)
    assert model.fit(X, Y) is model
    proba = model.predict_proba(X)
    assert proba.shape == (60, 2) and np.allclose(proba.sum(axis=1), 1)
    predicted = model.predict(X)
    assert set(predicted) <= {"hit", "miss"}
    assert (pickle.loads(pickle.dumps(model)).predict(X) == predicted).all()
    folder = model.save(tmp_path / "m")
    assert sorted(p.name for p in folder.iterdir()) == ["model.json", "weights.pt"]
    assert (VerifiableRL.load(folder).predict(X) == predicted).all()


def test_learns_from_the_informative_slot() -> None:
    model = fast(n_iterations=3).fit(X, Y)
    assert (model.predict(X) == Y).mean() >= 0.8


def test_never_reveals_a_slot_twice() -> None:
    paths = fast().fit(X, Y).decision_paths(X)
    assert all(len(path) == len(set(path)) for path in paths)
    assert all(path for path in paths)  # predict_min_queries=1


def test_a_saturated_stop_still_never_repeats_a_slot() -> None:
    model = fast(predict_min_queries=3).fit(X, Y)
    _always_stop(model.policy_)  # P(STOP) rounds to 1 in float32
    assert all(sorted(path) == sorted(SLOTS) for path in model.decision_paths(X[:5]))


def _always_stop(policy: PolicyNet) -> PolicyNet:
    head = policy.net[-1]
    assert isinstance(head, nn.Linear)
    with torch.no_grad():
        head.weight[-1] = 0.0
        head.bias[-1] = 40.0
    return policy


def test_rollouts_reveal_min_queries_before_stopping() -> None:
    search = Search(2, 20, 2, 1.0, 4.0, 4.0, -16.0, 0.0, -0.25, -0.1, -5.0, 0.3)
    sample = Sample(torch.ones(6), np.repeat(np.arange(3), 2), np.zeros(3))
    start = np.array([[True, False, False]] * 8)
    _, finals = rollouts(
        sample,
        start,
        1,
        (_always_stop(PolicyNet(6, 3, 16)), Classifier(6, 16)),
        1,
        search,
        np.random.default_rng(0),
    )
    assert ((finals != 0).sum(dim=1) >= 4).all()  # two slots of two columns


def test_supervisor_is_not_asked_when_stop_wins_anyway() -> None:
    advisor = FakeLLM(generate=lambda r: {"slot": "noise"})
    with fake_llms(advisor=advisor):
        models = resolve_models("fake:advisor", param="supervisor", task="generate")
        texts = {name: ["text"] for name in SLOTS}
        supervisor = Supervisor(models, LLMSession(), list(SLOTS), texts, 1.0, 0.5)
        masks = np.zeros((2, 3), dtype=bool)
        allowed = np.ones((2, 4), dtype=bool)
        probs = np.array([[0.1, 0.1, 0.1, 0.7], [0.3, 0.3, 0.3, 0.1]])
        nudged = supervisor.nudge(probs, allowed, masks, [0, 0])
    assert advisor.n_calls == 1  # only the second row
    assert np.array_equal(nudged[0], probs[0]) and nudged[1, 1] > nudged[1, 0]


def test_a_supervisor_error_leaves_nothing_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    advisor = FakeLLM(generate=lambda r: {"slot": "noise"}, failures=["auth"])
    reply = testing._FakeAdapter.generate

    async def over_a_network(
        adapter: testing._FakeAdapter,
        endpoint: Endpoint,
        request: GenerateRequest,
        dropped: frozenset[str],
    ) -> Reply[str | BaseModel | None]:
        if not advisor.failures:  # the first call fails at once, the rest take a while
            await asyncio.sleep(0.05)
        return await reply(adapter, endpoint, request, dropped)

    monkeypatch.setattr(testing._FakeAdapter, "generate", over_a_network)
    with fake_llms(advisor=advisor):
        models = resolve_models("fake:advisor", param="supervisor", task="generate")
        texts = {name: [f"text {i}" for i in range(8)] for name in SLOTS}
        supervisor = Supervisor(models, LLMSession(), list(SLOTS), texts, 1.0, 0.5)
        masks = np.zeros((8, 3), dtype=bool)
        masks[:, 0] = True  # each sample's own text is shown, so no two prompts match
        probs, allowed = np.full((8, 4), 0.25), np.ones((8, 4), dtype=bool)
        with pytest.raises(ProviderAuthError):
            supervisor.nudge(probs, allowed, masks, range(8))
        calls = advisor.n_calls
        time.sleep(0.3)  # what nudge left running would call now
    assert advisor.n_calls == calls == 1


def test_deterministic_without_touching_global_torch_state() -> None:
    torch.default_generator.manual_seed(123)
    before = torch.get_rng_state()
    first, second = fast().fit(X, Y), fast().fit(X, Y)
    assert torch.equal(before, torch.get_rng_state())
    assert np.allclose(first.predict_proba(X), second.predict_proba(X))


def test_dict_and_array_inputs_agree() -> None:
    model = fast().fit(X, Y)
    by_slot = {"signal": X[:, :2], "noise": X[:, 2:4], "more_noise": X[:, 4:]}
    assert np.allclose(model.predict_proba(by_slot), model.predict_proba(X))


def test_input_checks() -> None:
    with pytest.raises(DataError, match="columns"):
        fast().fit(X[:, :5], Y)
    with pytest.raises(ValueError, match="slots"):
        VerifiableRL().fit(X, Y)
    with pytest.raises(DataError, match="two classes"):
        fast().fit(X, np.arange(60) % 3)


SEARCH = Search(2, 2, 1, 1.0, 4.0, 4.0, -16.0, 0.0, -0.25, -0.1, -5.0, 0.3)


def _networks() -> tuple[PolicyNet, Classifier]:
    return PolicyNet(6, 3, 16), Classifier(6, 16)


def test_slot_costs_lower_the_return() -> None:
    columns = np.repeat(np.arange(3), 2)
    free = Sample(torch.ones(6), columns, np.zeros(3))
    costly = Sample(torch.ones(6), columns, np.array([1.0, 0.0, 0.0]))
    masks = np.array([[True, False, False]])
    gen = np.random.default_rng(0)
    paid = rollouts(costly, masks, 2, _networks(), 1, SEARCH, gen)[0]
    unpaid = rollouts(free, masks, 2, _networks(), 1, SEARCH, np.random.default_rng(0))[
        0
    ]
    assert math.isclose(paid[0], unpaid[0] - 1.0)


def test_targets_are_two_part() -> None:
    sample = Sample(torch.ones(6), np.repeat(np.arange(3), 2), np.zeros(3))
    info, stop, finals = targets(
        sample,
        np.zeros(3, dtype=bool),
        _networks(),
        1,
        SEARCH,
        np.random.default_rng(0),
    )
    assert info.shape == (3,) and math.isclose(float(info.sum()), 1.0, rel_tol=1e-6)
    assert stop < 1e-6  # no slot revealed yet: min_queries forbids stopping
    assert finals.shape == (3 * SEARCH.n_rollouts, 6)


def test_supervisor_boost_adds_to_the_pick_and_keeps_stop() -> None:
    probs = np.array([0.3, 0.3, 0.2, 0.2])
    boosted = boost(probs, 3, 1, 0.05)
    assert boosted[3] == 0.2 and math.isclose(boosted[:3].sum(), 0.8)
    assert math.isclose(boosted[1] / boosted[0], 0.35 / 0.3)
    assert is_uncertain(probs, 3, 0.01) and not is_uncertain(
        np.array([0.6, 0.1, 0.1, 0.2]), 3, 0.01
    )


def test_the_defaults_are_0_2s_but_for_the_threshold() -> None:
    model = VerifiableRL()
    assert (model.llm_bias, model.random_state) == (0.05, 42)
    tuning = (model.threshold, model.beta, model.threshold_metric)
    assert tuning == (None, 0.5, "f_beta") and not model.resample_threshold


def test_the_threshold_is_tuned_by_default_and_a_number_fixes_it() -> None:
    tuned, fixed = fast().fit(X, Y), fast(threshold=0.3).fit(X, Y)
    scores, hit = tuned.predict_proba(X)[:, 0], Y == "hit"  # "hit" sorts first
    assert tuned.threshold_ == best_threshold(scores, hit, 0.5)
    assert fixed.threshold_ == 0.3
    balanced = fast(threshold_metric="balanced_accuracy").fit(X, Y)
    assert balanced.threshold_ == best_threshold(scores, hit, 0.5, "balanced_accuracy")


def test_a_resampled_threshold_repeats_with_the_seed() -> None:
    first, again = (fast(resample_threshold=True).fit(X, Y) for _ in range(2))
    scores = first.predict_proba(X)[:, 0]
    assert first.threshold_ == again.threshold_
    assert scores.min() <= first.threshold_ <= scores.max()
    assert fast(threshold=0.3, resample_threshold=True).fit(X, Y).threshold_ == 0.3


def test_an_unknown_threshold_metric_fails_before_training() -> None:
    for metric in ("f1", "Balanced_accuracy"):
        model = fast(threshold_metric=metric)  # pyright: ignore[reportArgumentType]  # misspelt on purpose
        wrong = (
            r"threshold_metric must be one of \('f_beta', 'balanced_accuracy'\), "
            rf"got '{metric}'\."
        )
        with pytest.raises(ValueError, match=wrong):
            model.fit(X, Y)
        assert not hasattr(model, "classifier_")


def test_supervisor_sees_only_revealed_slots() -> None:
    prompts: list[str] = []

    def pick(request: GenerateRequest) -> dict[str, object]:
        prompts.append(request.prompt)
        return {"slot": "noise"}

    texts = {name: [f"{name} text {i}" for i in range(60)] for name in SLOTS}
    with fake_llms(advisor=FakeLLM(generate=pick)):
        model = fast(supervisor="fake:advisor", uncertain_delta=1.0, max_steps=2).fit(
            X[:20], Y[:20]
        )
        model.predict(X[:5], slot_texts=texts)
    assert prompts
    for prompt in prompts:
        revealed, _, offered = prompt.partition("\n\nSlots you may reveal next: ")
        shown = {line.split(":")[0] for line in revealed.splitlines()[1:]}
        assert not shown & set(offered.split(", "))


def test_a_fit_makes_every_call_in_one_session(monkeypatch: pytest.MonkeyPatch) -> None:
    import think_reason_learn.verifiable_rl._verifiable_rl as module

    opened: list[LLMSession] = []

    class Counted(LLMSession):
        def __init__(self, *, usage: Usage | None = None) -> None:
            super().__init__(usage=usage)
            opened.append(self)

    monkeypatch.setattr(module, "LLMSession", Counted)
    texts = {name: [f"{name} text {i}" for i in range(20)] for name in SLOTS}
    with fake_llms(advisor=FakeLLM(generate=lambda request: {"slot": "noise"})):
        fast(supervisor="fake:advisor", uncertain_delta=1.0, threshold=None).fit(
            X[:20], Y[:20], slot_texts=texts
        )
    assert len(opened) == 1  # one budget covers training and tuning the threshold


def test_a_failed_refit_leaves_no_model() -> None:
    model = fast().fit(X, Y)
    with pytest.raises(DataError):
        model.fit(X, np.arange(60) % 3)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_a_failed_fit_keeps_what_it_spent() -> None:
    texts = {name: ["text"] * 60 for name in SLOTS}
    model = fast(supervisor="fake:advisor", uncertain_delta=1.0)
    with (
        fake_llms(advisor=FakeLLM(failures=["auth"])),
        pytest.raises(ProviderAuthError),
    ):
        model.fit(X, Y, slot_texts=texts)
    assert hasattr(model, "usage_")


def test_integer_labels() -> None:
    labels = (Y == "hit").astype(int)
    model = fast(pos_label=1).fit(X, labels)
    assert model.predict(X).dtype.kind == "i"


def test_a_supervisor_without_slot_texts_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fast(supervisor="fake:advisor").fit(X[:20], Y[:20])
    assert "pass slot_texts=" in caplog.text


def test_missing_values_and_wrong_slot_widths_are_refused() -> None:
    with_nan = X.copy()
    with_nan[0, 0] = np.nan
    with pytest.raises(DataError, match="missing"):
        fast().fit(with_nan, Y)
    widths = list(SLOTS.values())
    swapped = {  # right in total, wrong per slot
        name: X[:, :1] if i == 0 else X[:, 1 : 1 + widths[0] + widths[1] - 1]
        for i, name in enumerate(list(SLOTS)[:2])
    }
    swapped |= {
        name: X[:, sum(widths[:i]) : sum(widths[: i + 1])]
        for i, name in enumerate(SLOTS)
        if i >= 2
    }
    with pytest.raises(DataError, match="as wide as stated"):
        fast().fit(swapped, Y)


def test_fits_at_once_build_the_same_networks() -> None:
    import threading

    def first_weights(out: list[torch.Tensor]) -> None:
        for _ in range(20):
            model = fast()
            model.slot_names_, model.columns_ = list(SLOTS), np.arange(len(SLOTS))
            model._build_networks(np.random.default_rng(0))
            out.append(next(model.classifier_.parameters()).detach().clone())

    runs: list[list[torch.Tensor]] = [[], []]
    threads = [threading.Thread(target=first_weights, args=(r,)) for r in runs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(torch.equal(runs[0][0], w) for run in runs for w in run)
