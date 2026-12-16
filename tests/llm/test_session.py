"""LLMSession: fallbacks, the reply cache, retries, budgets and usage, offline."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel

from think_reason_learn.exceptions import (
    BudgetExceededError,
    LLMError,
    ProviderAuthError,
    ProviderDownError,
)
from think_reason_learn.llm import (
    LLM,
    ChoiceQuestion,
    Endpoint,
    LLMSession,
    Price,
    YesNoQuestion,
    config_context,
    get_config,
    resolve_models,
    run_sync,
    set_limits,
)
from think_reason_learn.llm._cache import open_cache
from think_reason_learn.llm._estimate import call_tokens, generate_output_tokens
from think_reason_learn.llm._usage import TokenCounts
from think_reason_learn.testing import (
    FakeFailure,
    FakeLLM,
    GenerateRequest,
    fake_llms,
    scripted,
)

type SlowWrites = Callable[[Callable[[str], float]], list[str]]

QUESTIONS = {
    "tech": YesNoQuestion("Is the founder technical?"),
    "stage": ChoiceQuestion("What stage is the company?", ("seed", "series_a")),
}


class Topics(BaseModel):
    topics: list[str]


def _answer(sample: str, question: YesNoQuestion | ChoiceQuestion) -> str:
    if isinstance(question, ChoiceQuestion):
        return "seed"
    return "YES" if "engineer" in sample else "NO"


def _writers(*names: str) -> tuple[LLM, ...]:
    return tuple(LLM(f"fake:{name}") for name in names)


def test_generate_text_and_schema() -> None:
    writer = FakeLLM(generate=lambda r: Topics(topics=["a"]) if r.schema else "hello")
    with fake_llms(writer=writer):
        session = LLMSession()
        models = resolve_models("fake:writer", param="generator", task="generate")
        assert run_sync(session.generate(models, "Say hi", role="generator")) == "hello"
        topics = run_sync(
            session.generate(models, "List", role="generator", schema=Topics)
        )
    assert topics == Topics(topics=["a"])
    assert [r.role for r in session.usage] == ["generator", "generator"]


def test_generate_falls_back_when_a_model_gives_nothing() -> None:
    empty, good = FakeLLM(generate=lambda r: "  "), FakeLLM(generate=lambda r: "ok")
    with fake_llms(empty=empty, good=good):
        output = run_sync(
            LLMSession().generate(_resolved("empty", "good"), "p", role="generator")
        )
    assert output == "ok"
    assert (empty.n_calls, good.n_calls) == (1, 1)


def test_generate_raises_when_every_model_fails() -> None:
    with (
        fake_llms(bad=FakeLLM(failures=["bad_request"])),
        pytest.raises(LLMError, match="fake bad request"),
    ):
        run_sync(LLMSession().generate(_resolved("bad"), "p", role="generator"))


def test_generation_is_cached_per_draw() -> None:
    writer = FakeLLM(generate=scripted(["first", "second"]))
    with fake_llms(writer=writer):
        models = _resolved("writer")
        again = [
            run_sync(LLMSession().generate(models, "p", role="g")) for _ in range(2)
        ]
        other = run_sync(LLMSession().generate(models, "p", role="g", draw=1))
    assert again == ["first", "first"] and other == "second"
    assert writer.n_calls == 2


def test_answers_from_a_reasoning_model_are_certain() -> None:
    judge = FakeLLM(answer=_answer)
    with fake_llms(judge=judge):
        results = run_sync(
            LLMSession().answer(
                _resolved("judge"),
                ["an engineer", "a lawyer"],
                QUESTIONS,
                role="answerer",
            )
        )
    assert [r["tech"].label for r in results if r["tech"]] == ["YES", "NO"]
    first = results[0]["stage"]
    assert first is not None and first.probabilities == {"seed": 1.0, "series_a": 0.0}
    assert judge.n_calls == 4  # one question per call by default


def test_decision_models_give_probabilities_in_one_call_per_sample() -> None:
    jev = FakeLLM(
        answer=lambda s, q: 0.8 if isinstance(q, YesNoQuestion) else "seed",
        kind="decision",
    )
    with fake_llms(jev=jev):
        [result] = run_sync(
            LLMSession().answer(
                _resolved("jev"), ["an engineer"], QUESTIONS, role="answerer"
            )
        )
    tech = result["tech"]
    assert tech is not None and (tech.label, tech.probability()) == ("YES", 0.8)
    assert jev.n_calls == 1


def test_questions_per_call_groups_questions() -> None:
    judge = FakeLLM(answer=_answer)
    with fake_llms(judge=judge):
        models = resolve_models(
            LLM("fake:judge", questions_per_call=2), param="answerer", task="answer"
        )
        run_sync(LLMSession().answer(models, ["a", "b"], QUESTIONS, role="answerer"))
    assert judge.n_calls == 2


def test_unanswered_questions_fall_back_to_the_next_model() -> None:
    first = FakeLLM(answer=lambda s, q: "YES" if isinstance(q, YesNoQuestion) else None)
    second = FakeLLM(answer=_answer)
    with fake_llms(first=first, second=second):
        [result] = run_sync(
            LLMSession().answer(
                _resolved("first", "second"), ["x"], QUESTIONS, role="a"
            )
        )
    assert result["tech"] is not None and result["stage"] is not None
    assert [c.questions for c in second.calls] == [(QUESTIONS["stage"].text,)]


def test_nothing_answered_raises() -> None:
    with (
        fake_llms(mute=FakeLLM(answer=lambda s, q: None)),
        pytest.raises(LLMError, match="No answers"),
    ):
        run_sync(LLMSession().answer(_resolved("mute"), ["x"], QUESTIONS, role="a"))


def test_answers_are_never_paid_for_twice() -> None:
    judge = FakeLLM(answer=_answer)
    with fake_llms(judge=judge):
        models = _resolved("judge")
        run_sync(LLMSession().answer(models, ["x", "x"], QUESTIONS, role="a"))
        assert judge.n_calls == 2  # identical samples are asked once
        session = LLMSession()
        run_sync(session.answer(models, ["x", "y"], QUESTIONS, role="a"))
    assert judge.n_calls == 4  # only "y" is new
    [hits] = [r for r in session.usage if r.cached]
    assert (hits.calls, hits.cost_usd) == (2, 0.0)


def test_unreadable_cache_entries_are_asked_again(tmp_path: Path) -> None:
    judge = FakeLLM(answer=_answer)
    with fake_llms(judge=judge):
        models = _resolved("judge")
        run_sync(LLMSession().answer(models, ["x"], QUESTIONS, role="a"))
        cache = open_cache(get_config().cache_path)
        assert cache is not None
        rows = cache._db.execute("SELECT key FROM replies").fetchall()
        cache.put_many({key.hex(): {"label": "corrupt"} for (key,) in rows})
        [result] = run_sync(LLMSession().answer(models, ["x"], QUESTIONS, role="a"))
    assert all(answer is not None for answer in result.values())
    assert judge.n_calls == 4


def test_no_cache_asks_again() -> None:
    judge = FakeLLM(answer=_answer)
    with fake_llms(judge=judge), config_context(cache=False):
        for _ in range(2):
            run_sync(
                LLMSession().answer(_resolved("judge"), ["x"], QUESTIONS, role="a")
            )
    assert judge.n_calls == 4


@pytest.mark.parametrize("failure", ["rate_limit", "server_error", "timeout"])
def test_temporary_failures_are_retried(failure: FakeFailure) -> None:
    judge = FakeLLM(answer=_answer, failures=[failure])
    with fake_llms(judge=judge):
        [result] = run_sync(
            LLMSession().answer(
                _resolved("judge"), ["x"], {"tech": QUESTIONS["tech"]}, role="a"
            )
        )
    assert result["tech"] is not None and judge.n_calls == 2


@pytest.mark.parametrize("failure", ["auth", "quota"])
def test_a_rejected_key_stops_the_run(failure: FakeFailure) -> None:
    judge = FakeLLM(answer=_answer, failures=[failure])
    with (
        fake_llms(judge=judge),
        pytest.raises(ProviderAuthError),
    ):
        run_sync(LLMSession().answer(_resolved("judge"), ["x"], QUESTIONS, role="a"))


def test_a_missing_model_is_abandoned_for_the_next() -> None:
    gone = FakeLLM(answer=_answer, failures=["unavailable"] * 50)
    good = FakeLLM(answer=_answer)
    samples = [f"engineer {i}" for i in range(50)]
    with fake_llms(gone=gone, good=good):
        results = run_sync(
            LLMSession().answer(
                _resolved("gone", "good"),
                samples,
                {"tech": QUESTIONS["tech"]},
                role="a",
            )
        )
    assert all(r["tech"] is not None for r in results)
    assert gone.n_calls <= 8 and good.n_calls == 50


def test_a_fatal_error_sends_nothing_more() -> None:
    judge = FakeLLM(answer=_answer, failures=["auth"])
    with (
        fake_llms(judge=judge),
        pytest.raises(ProviderAuthError),
    ):
        run_sync(
            LLMSession().answer(
                _resolved("judge"),
                [f"s{i}" for i in range(50)],
                {"tech": QUESTIONS["tech"]},
                role="a",
            )
        )
    assert judge.n_calls <= 8


def test_a_switched_served_model_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    session = LLMSession()
    with fake_llms(judge=FakeLLM(answer=_answer)):
        endpoint = _resolved("judge")[0]
    for served in ("m-2025", "m-2025", "m-2026"):
        session._engine._check_served(endpoint, served)
    assert "m-2026" in caplog.text


def test_token_estimate_counts_non_latin_text() -> None:
    assert call_tokens("abcd" * 100) == 200
    assert call_tokens("创业" * 100) == 300


def test_budget_refuses_work_estimated_over_the_cap() -> None:
    judge = FakeLLM(answer=_answer)
    with fake_llms(judge=judge), config_context(max_cost_usd=0.0001):
        models = resolve_models(
            LLM("fake:judge", price=Price(input=10.0)), param="a", task="answer"
        )
        with pytest.raises(BudgetExceededError, match="Nothing of this pass was sent"):
            run_sync(LLMSession().answer(models, ["x" * 4000], QUESTIONS, role="a"))
    assert judge.n_calls == 0


def test_budget_stops_once_spending_passes_the_cap() -> None:
    writer = FakeLLM(generate=lambda r: "ok", tokens=(1_000_000, 0))
    with fake_llms(writer=writer), config_context(max_cost_usd=0.5):
        models = resolve_models(
            LLM("fake:writer", price=Price(input=1.0)), param="g", task="generate"
        )
        with pytest.raises(BudgetExceededError, match="cap"):
            run_sync(LLMSession().generate(models, "p", role="g"))


_CAP = 0.10
_THINKER = LLM("fake:writer", reasoning_effort="none", price=Price(0.5, 2.0))
"""Estimated not to think, so every queued call fits under the cap when reserved."""
_REPLY = TokenCounts(input=1_000, output=15_000)
"""What the writer really spends a call: $0.0305, three times a call's hold."""


def _write_under_the_cap(
    slow_writes: SlowWrites, calls: int, concurrency: int
) -> tuple[LLMSession, list[str | BaseException], list[float]]:
    """``calls`` writing calls at once; the session, replies, and spend at each send."""
    set_limits("fake:writer", max_concurrency=concurrency)
    with config_context(max_cost_usd=_CAP):
        session = LLMSession()
        models = resolve_models(_THINKER, param="g", task="generate")
    spent_at_send: list[float] = []

    def note_spending(prompt: str) -> float:
        spent_at_send.append(session.usage.cost_usd)
        return 0.01  # seconds a call takes

    slow_writes(note_spending)

    async def write_all() -> list[str | BaseException]:
        writes = (session.generate(models, f"p{i}", role="g") for i in range(calls))
        return await asyncio.gather(*writes, return_exceptions=True)

    return session, run_sync(write_all()), spent_at_send


def test_calls_waiting_for_a_slot_are_refused_once_spending_passes_the_cap(
    slow_writes: SlowWrites,
) -> None:
    writer = FakeLLM(generate=lambda r: "ok", tokens=(_REPLY.input, _REPLY.output))
    with fake_llms(writer=writer):
        session, replies, _ = _write_under_the_cap(slow_writes, 8, concurrency=1)
    # One at a time: after three calls $0.0915 is spent and the fourth's $0.0045
    # hold still fits; after the fourth ($0.122) the other four are refused unsent.
    refused = [r for r in replies if "the next call" in str(r)]
    assert writer.n_calls == 4 and len(refused) == 4
    assert all(isinstance(r, BudgetExceededError) for r in refused)
    assert len(session.usage) == session.usage.calls == 4  # refused: not recorded
    assert math.isclose(session.usage.cost_usd, 4 * Price(0.5, 2.0).cost(_REPLY))


def test_the_bill_passes_the_cap_by_at_most_the_calls_in_flight(
    slow_writes: SlowWrites,
) -> None:
    writer = FakeLLM(generate=lambda r: "ok", tokens=(_REPLY.input, _REPLY.output))
    with fake_llms(writer=writer):
        session, replies, spent_at_send = _write_under_the_cap(
            slow_writes, 12, concurrency=3
        )
    assert all(spent <= _CAP for spent in spent_at_send)  # none sent past the cap
    refused = [r for r in replies if "the next call" in str(r)]
    assert refused and writer.n_calls + len(refused) == 12
    # At most three calls are in flight when spending crosses the cap.
    assert session.usage.cost_usd <= _CAP + 3 * Price(0.5, 2.0).cost(_REPLY)


def test_work_is_refused_for_what_is_spent_not_for_calls_in_flight(
    slow_writes: SlowWrites,
) -> None:
    writer, judge = FakeLLM(generate=lambda r: "ok"), FakeLLM(answer=_answer)
    slow_writes(lambda prompt: 0.05)
    samples = [f"founder {i}: " + "x" * 400 for i in range(80)]
    with fake_llms(writer=writer, judge=judge), config_context(max_cost_usd=0.04):
        session = LLMSession()
        write = resolve_models(
            LLM("fake:writer", price=Price(1.0, 4.0)), param="g", task="generate"
        )
        ask = resolve_models(
            LLM("fake:judge", price=Price(1.0)), param="a", task="answer"
        )

        async def both() -> None:
            # The writing call holds $0.032 of the $0.04 cap while the answers,
            # estimated at $0.02, are checked; it spends next to nothing.
            await asyncio.gather(
                session.generate(write, "p", role="g"),
                session.answer(ask, samples, {"tech": QUESTIONS["tech"]}, role="a"),
            )

        run_sync(both())
    assert judge.n_calls == len(samples)


def test_writing_calls_hold_what_earlier_ones_wrote() -> None:
    writer = FakeLLM(generate=lambda r: "ok", tokens=(10, 15_000))
    with fake_llms(writer=writer):
        models = resolve_models(_THINKER, param="g", task="generate")
        session = LLMSession()
        planned = generate_output_tokens(models[0])
        assert session._engine.writing_output(models[0]) == planned
        run_sync(session.generate(models, "p", role="g"))
    assert session._engine.writing_output(models[0]) > 15_000


def test_short_and_long_replies_are_sized_apart() -> None:
    writer = FakeLLM(generate=lambda r: "ok", tokens=(10, 80))
    with fake_llms(writer=writer):
        models = resolve_models(
            LLM("fake:writer", reasoning_effort="none"), param="g", task="generate"
        )
        session = LLMSession()
        assert session._engine.writing_output(models[0], 400) == 400
        run_sync(session.generate(models, "p", role="g", reply_tokens=400))
    assert session._engine.writing_output(models[0], 400) == math.ceil(80 * 1.25)
    # A long reply is not held at what short ones wrote.
    assert session._engine.writing_output(models[0], 2_000) == 2_000


def test_usage_records_cost_and_roles() -> None:
    judge = FakeLLM(answer=_answer, tokens=(1_000, 100))
    with fake_llms(judge=judge):
        models = resolve_models(
            LLM("fake:judge", price=Price(input=1.0, output=2.0)),
            param="a",
            task="answer",
        )
        session = LLMSession()
        run_sync(session.answer(models, ["x"], QUESTIONS, role="answerer"))
    assert session.usage.calls == 2
    assert math.isclose(session.usage.cost_usd, 2 * (1_000 * 1.0 + 100 * 2.0) / 1e6)
    summary = session.usage.by("role", "model")
    assert summary.to_dict("records")[0]["calls"] == 2


def test_unknown_price_is_reported_not_zero() -> None:
    with fake_llms(judge=FakeLLM(answer=_answer)):
        session = LLMSession()
        run_sync(session.answer(_resolved("judge"), ["x"], QUESTIONS, role="a"))
    assert session.usage.unpriced == {"fake:judge"}


def test_progress_counts_answers() -> None:
    seen: list[int] = []
    with fake_llms(judge=FakeLLM(answer=_answer)):
        run_sync(
            LLMSession(progress=seen.append).answer(
                _resolved("judge"), ["x", "y"], QUESTIONS, role="a"
            )
        )
    assert sum(seen) == 4


@pytest.mark.asyncio
async def test_works_inside_a_running_event_loop() -> None:
    """A notebook cell runs inside an event loop; sync calls still work there."""
    with fake_llms(writer=FakeLLM(generate=lambda r: "ok")):

        async def cell() -> str:
            return run_sync(LLMSession().generate(_resolved("writer"), "p", role="g"))

        assert await cell() == "ok"


def test_generate_request_reaches_the_model() -> None:
    seen: list[GenerateRequest] = []

    def reply(request: GenerateRequest) -> str:
        seen.append(request)
        return "ok"

    with fake_llms(writer=FakeLLM(generate=reply)):
        run_sync(
            LLMSession().generate(
                _resolved("writer"),
                "p",
                role="g",
                instructions="be brief",
                prefix="Sample: x",
            )
        )
    assert (seen[0].instructions, seen[0].prefix) == ("be brief", "Sample: x")


def _resolved(*names: str) -> tuple[Endpoint, ...]:
    return resolve_models(_writers(*names), param="models", task="answer")


def test_a_broken_cache_folder_runs_without_the_cache(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    judge = FakeLLM(answer=_answer)
    with fake_llms(judge=judge), config_context(cache_dir=blocker / "cache"):
        [result] = run_sync(
            LLMSession().answer(_resolved("judge"), ["x"], QUESTIONS, role="a")
        )
    assert all(answer is not None for answer in result.values())


def test_a_dead_model_is_skipped_after_a_few_failures() -> None:
    dead = FakeLLM(answer=_answer, failures=["server_error"] * 1000)
    good = FakeLLM(answer=_answer)
    samples = [f"engineer {i}" for i in range(40)]
    with fake_llms(dead=dead, good=good):
        results = run_sync(
            LLMSession().answer(
                _resolved("dead", "good"),
                samples,
                {"tech": QUESTIONS["tech"]},
                role="a",
            )
        )
    assert all(r["tech"] is not None for r in results)
    assert dead.n_calls < 3 * 40  # retries stop once the model looks dead


def test_the_last_model_keeps_trying_after_a_failure() -> None:
    flaky = FakeLLM(answer=_answer, failures=["unavailable"])
    samples = [f"engineer {i}" for i in range(20)]
    with fake_llms(flaky=flaky):
        results = run_sync(
            LLMSession().answer(
                _resolved("flaky"), samples, {"tech": QUESTIONS["tech"]}, role="a"
            )
        )
    assert sum(r["tech"] is not None for r in results) == 19


def test_the_last_model_stops_the_run_after_failures_in_a_row() -> None:
    down = FakeLLM(answer=_answer, failures=["unavailable"] * 40)
    samples = [f"engineer {i}" for i in range(40)]
    with fake_llms(down=down), pytest.raises(ProviderDownError, match="rerun"):
        run_sync(
            LLMSession().answer(
                _resolved("down"), samples, {"tech": QUESTIONS["tech"]}, role="a"
            )
        )
    assert down.n_calls < 40  # it stopped instead of failing every sample


def test_answers_missing_without_an_error_are_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    judge = FakeLLM(answer=lambda s, q: None if "chef" in s else "YES")
    with fake_llms(judge=judge):
        run_sync(
            LLMSession().answer(
                _resolved("judge"),
                ["a chef", "an engineer"],
                {"tech": QUESTIONS["tech"]},
                role="a",
            )
        )
    assert "1 of 2 answers are missing (replies were refused" in caplog.text


def test_retries_stop_at_max_retry_time() -> None:
    judge = FakeLLM(answer=_answer, failures=["server_error"] * 3)
    with (
        fake_llms(judge=judge),
        config_context(max_retry_time=0.0),
        pytest.raises(LLMError),
    ):
        run_sync(
            LLMSession().answer(
                _resolved("judge"), ["x"], {"tech": QUESTIONS["tech"]}, role="a"
            )
        )
    assert judge.n_calls == 1  # 5 retries were allowed, but not the time


def test_bad_requests_do_not_hand_over_to_the_next_model() -> None:
    picky = FakeLLM(answer=_answer, failures=["bad_request"] * 5)
    good = FakeLLM(answer=_answer)
    samples = [f"engineer {i}" for i in range(20)]
    with fake_llms(picky=picky, good=good):
        results = run_sync(
            LLMSession().answer(
                _resolved("picky", "good"),
                samples,
                {"tech": QUESTIONS["tech"]},
                role="a",
            )
        )
    assert all(r["tech"] is not None for r in results)
    assert (picky.n_calls, good.n_calls) == (20, 5)


def test_probabilities_outside_0_to_1_are_not_answers() -> None:
    broken = FakeLLM(kind="decision", answer=lambda sample, question: 7.5)
    good = FakeLLM(answer=_answer)
    with fake_llms(broken=broken, good=good):
        [result] = run_sync(
            LLMSession().answer(
                _resolved("broken", "good"),
                ["engineer"],
                {"tech": QUESTIONS["tech"]},
                role="a",
            )
        )
    answer = result["tech"]
    assert answer is not None and answer.probability() == 1.0 and good.n_calls == 1


def test_fakes_never_answer_from_an_earlier_block() -> None:
    for expected in ("YES", "NO"):
        judge = FakeLLM(answer=lambda sample, question, label=expected: label)
        with fake_llms(judge=judge):
            [result] = run_sync(
                LLMSession().answer(
                    _resolved("judge"), ["x"], {"tech": QUESTIONS["tech"]}, role="a"
                )
            )
        answer = result["tech"]
        assert answer is not None and answer.label == expected


def test_large_runs_go_in_chunks_without_retrying_a_dead_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from think_reason_learn.llm import _session

    monkeypatch.setattr(_session, "_CHUNK_CELLS", 10)  # 5 samples of 2 questions
    dead = FakeLLM(answer=_answer, failures=["unavailable"] * 100)
    good = FakeLLM(answer=_answer)
    samples = [f"engineer {i}" for i in range(30)]
    with fake_llms(dead=dead, good=good):
        results = run_sync(
            LLMSession().answer(_resolved("dead", "good"), samples, QUESTIONS, role="a")
        )
    assert all(a is not None for r in results for a in r.values())
    assert dead.n_calls == 1 and good.n_calls == 60


def test_answers_paid_for_reach_the_cache_when_a_run_stops() -> None:
    judge = FakeLLM(answer=_answer, tokens=(1_000_000, 0))
    priced = LLM("fake:judge", price=Price(input=1.0))  # a dollar a call
    samples = [f"engineer {i}" for i in range(20)]
    with fake_llms(judge=judge):
        models = resolve_models(priced, param="a", task="answer")
        with config_context(max_cost_usd=5.5), pytest.raises(BudgetExceededError):
            run_sync(LLMSession().answer(models, samples, QUESTIONS, role="a"))
        paid = judge.n_calls
        run_sync(LLMSession().answer(models, samples, QUESTIONS, role="a"))
    assert 0 < paid < 40 and judge.n_calls == 40  # none asked twice


def test_a_model_refusing_every_request_stops_the_run() -> None:
    broken = FakeLLM(answer=_answer, failures=["bad_request"] * 1000)
    samples = [f"engineer {i}" for i in range(300)]
    with fake_llms(broken=broken), pytest.raises(ProviderDownError):
        run_sync(
            LLMSession().answer(
                _resolved("broken"), samples, {"tech": QUESTIONS["tech"]}, role="a"
            )
        )
    assert broken.n_calls < 300


def test_choice_descriptions_are_part_of_the_cache_key() -> None:
    """Asked with descriptions, a question is another question; without them, the
    key is as before, so answers already cached still match."""
    judge = FakeLLM(answer=_answer)
    plain = QUESTIONS["stage"]
    described = ChoiceQuestion(plain.text, plain.labels, {"seed": "no priced round"})
    emptied = ChoiceQuestion(plain.text, plain.labels, {})
    with fake_llms(judge=judge):
        for question in (plain, emptied, described, described):
            run_sync(
                LLMSession().answer(
                    _resolved("judge"), ["x"], {"stage": question}, role="a"
                )
            )
    assert judge.n_calls == 2


def test_choice_descriptions_are_for_its_labels() -> None:
    with pytest.raises(ValueError, match=r"\['pre_seed'\] are not among them"):
        ChoiceQuestion("Stage?", ("seed", "series_a"), {"pre_seed": "no money yet"})
    question = ChoiceQuestion(
        "Stage?", ("seed", "series_a"), {"series_a": "a priced round", "seed": "none"}
    )
    assert question.descriptions == {"seed": "none", "series_a": "a priced round"}
    assert list(question.descriptions or ()) == ["seed", "series_a"]  # label order
    assert ChoiceQuestion("Stage?", ("seed", "series_a"), {}).descriptions is None
    assert question != ChoiceQuestion("Stage?", ("seed", "series_a"))
    assert hash(question) == hash(ChoiceQuestion("Stage?", ("seed", "series_a")))
