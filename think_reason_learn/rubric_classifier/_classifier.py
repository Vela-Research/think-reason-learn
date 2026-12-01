"""RubricClassifier: a written rubric, labelled cases or both, as ordered outcomes.

Fitting runs four steps, each using the library's sessions, cache and cost cap:

1. Labels: your labels are kept; a teacher applies the rubric to the rest.
2. Checks: yes/no checks built from the rubric's criteria by templates, plus
   checks of your own; a criterion the teacher could not judge on most cases
   is dropped.
3. Written checks (with a generator): a model reads the cases the current checks
   get wrong, out of fold, and writes new checks; repeated for each round.
4. Weights: the answerer answers every check for every labelled case, and an
   ordinal model (``core.fit_ordinal``) weighs them, one weight per check.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection, Mapping, Sequence
from typing import Final, Literal, Self

import numpy as np
import numpy.typing as npt
import pandas as pd

from think_reason_learn.core._answers import yes_probabilities
from think_reason_learn.core._classifier import Labels, Proba, TRLClassifier
from think_reason_learn.core._data import Classes, LabelInput, TextInput, take, to_texts
from think_reason_learn.core._ordinal import (
    CS,
    MIN_SPREAD,
    OrdinalScorer,
    answer_spread,
    balanced_accuracy,
    balanced_cuts,
    boundary_aucs,
    decide,
    decision_bounds,
    expected_outcome,
    fit_ordinal,
    mean_auc,
    quadratic_kappa,
)
from think_reason_learn.core._sklearn import require_fitted
from think_reason_learn.exceptions import DataError, NoOutputError
from think_reason_learn.llm import (
    LLM,
    QUESTION_TOKENS,
    Endpoint,
    LLMSession,
    Models,
    UsageRecord,
    estimate_answers,
    estimate_generations,
    mean_tokens,
    resolve_models,
    run_async,
    run_sync,
    text_tokens,
)

from ._checks import (
    FORMS,
    OWN,
    RUBRIC_GROUP,
    SIGNS,
    WRITTEN,
    Check,
    Form,
    Signs,
    from_frame,
    own_checks,
    rubric_checks,
    to_frame,
    weight_bounds,
)
from ._labels import (
    MIN_JUDGED,
    TEACHER_REPLY_TOKENS,
    UNJUDGED_SHARE,
    UNLABELLED,
    TeacherSpec,
    label_rows,
    most_common,
    outcome_codes,
    resolve_teacher,
    unjudged_shares,
    verdicts,
)
from ._prompts import TEACHER_INSTRUCTIONS, rubric_block
from ._types import Criterion, Explanation, Mistake, Rubric, Teacher, TeacherVerdict
from ._writer import CHECKS_PER_ROUND, writer_reply_tokens, written_checks

logger = logging.getLogger(__name__)

type Decision = Literal["likely", "balanced"]
"""How probabilities become an outcome: the most probable one, or cut-offs on
the expected outcome tuned out of fold for balanced accuracy."""
type Floats = npt.NDArray[np.float64]
type SampleWeight = Sequence[float] | pd.Series | npt.NDArray[np.float64]
"""One weight per case."""

DECISIONS: Final[tuple[Decision, ...]] = ("likely", "balanced")
POINTS: Final = 10.0
"""Points per unit of the ordinal model's score, so explanations read as whole
numbers."""
LOPSIDED_SHARE: Final = 0.9
"""Above this share of the training labels on one outcome, fit warns."""
_SHOWN_TOKENS: Final = 25
"""Cases the generator is shown in full, for estimates."""


class RubricClassifier(TRLClassifier):
    """A decision with 2 to 4 ordered outcomes, from a written rubric, labels or both.

    Each case gets yes/no checks built from the rubric's criteria (and any of
    your own), a cheap answerer answers them, and an ordinal model weighs the
    answers, one weight per check. The labels it learns from are yours where
    you give them and a teacher's elsewhere: a strong model applying the
    rubric. With a generator, a model also writes new checks from the cases the
    current ones get wrong. Every prediction can be explained in points, by
    criterion.

    As in scikit-learn, ``classes_`` holds the outcomes sorted and
    ``predict_proba``'s columns follow it; ``outcomes_`` holds them lowest
    first, as the rubric orders them.

    Labels are outcome names, never numbers, so scikit-learn's
    ``cross_val_predict(method="predict_proba")``, which numbers the labels it
    sees, is refused. ``cross_val_predict`` with ``method="predict"``,
    ``cross_validate`` and scorers such as ``"roc_auc_ovr"`` work.

    Args:
        rubric: The rubric: its text, its ordered outcomes and its criteria.
        answerer: Model(s) that answer the checks. Defaults to Jev.
        teacher: Reasoning model(s) that label the cases with no label by
            applying the rubric, or your own function ``(rubric, case_text) ->
            TeacherVerdict``. Needed when a case has no label.
        generator: Reasoning model(s) that write new checks from the cases the
            current ones get wrong. ``None`` writes none.
        templates: The checks built from each criterion (see ``Form``):
            ``"reach"`` (once per boundary), ``"applies"``, ``"met"``, and
            ``"rubric"`` (the whole rubric, once per boundary); all four by
            default. A rubric with no criteria is judged as a whole.
        n_rounds: Rounds of written checks; ``None`` is 1 with a generator
            and 0 without.
        expert_questions: Yes/no checks of your own, asked as written: a
            ``Criterion(id, text, kind)``, or a text (ids ``E1``, ``E2``... in
            order, kind ``"neutral"``).
        signs: ``"criteria"`` bounds each weight by what its check says (a
            positive check may only raise the outcome, a negative one only
            lower it; see ``weight_bounds``); ``"free"`` does not.
        decision: ``"likely"`` predicts the most probable outcome;
            ``"balanced"`` cuts the expected outcome where balanced accuracy is
            best, out of fold, which predicts rare outcomes more often.
        cv: Folds for choosing the regularisation and for the report.
        Cs: Inverse L2 strengths to choose from.
        teacher_draws: 2 asks the teacher twice per case; a case it judges two
            ways weighs half, and the report gives its consistency.
        teacher_check: How many of your labelled cases the teacher also
            judges, to measure how well it follows your labels
            (``report_["teacher_vs_labels"]``). Only measured: your labels stay
            as they are and its verdicts are not learned from. 0 for none.
        random_state: Seed for the folds.
        verbose: Show progress when above 0.
    """

    def __init__(
        self,
        rubric: Rubric | None = None,
        answerer: Models = "jev",
        *,
        teacher: Models | Teacher | None = None,
        generator: Models | None = None,
        templates: tuple[Form, ...] = ("reach", "applies", "met", "rubric"),
        n_rounds: int | None = None,
        expert_questions: tuple[str | Criterion, ...] = (),
        signs: Signs = "criteria",
        decision: Decision = "likely",
        cv: int = 5,
        Cs: tuple[float, ...] = CS,
        teacher_draws: int = 1,
        teacher_check: int = 50,
        random_state: int | None = 42,
        verbose: int = 0,
    ) -> None:
        self.rubric = rubric
        self.answerer = answerer
        self.teacher = teacher
        self.generator = generator
        self.templates = templates
        self.n_rounds = n_rounds
        self.expert_questions = expert_questions
        self.signs = signs
        self.decision = decision
        self.cv = cv
        self.Cs = Cs
        self.teacher_draws = teacher_draws
        self.teacher_check = teacher_check
        self.random_state = random_state
        self.verbose = verbose

    templates: tuple[Form, ...]
    signs: Signs
    decision: Decision
    outcomes_: Classes
    labels_: pd.DataFrame
    checks_: pd.DataFrame
    answers_: pd.DataFrame
    scorer_: OrdinalScorer
    cut_points_: Floats | None
    unjudged_: dict[str, float]
    teacher_vs_labels_: dict[str, float | int | None] | None
    dropped_criteria_: tuple[str, ...]
    report_: dict[str, object]
    _fit_weights: Floats | None = None
    """The running fit's ``sample_weight``; never saved."""

    def fit(
        self,
        X: TextInput,
        y: LabelInput | None = None,
        sample_weight: SampleWeight | None = None,
    ) -> Self:
        """Fit the model.

        Args:
            X: The cases: one text each, or a DataFrame (rows as ``column:
                value``).
            y: Each case's outcome name, ``None`` for a case the teacher
                labels. With no ``y`` the teacher labels every case.
            sample_weight: A weight per case, 1 each by default. It multiplies
                the half weight of a case the teacher judged two ways. Pass
                ``label_cases(...)["weight"]`` to undo a pool top-up.

        Returns:
            The fitted model.
        """
        return run_sync(self._weighted_fit(X, y, sample_weight))

    async def afit(
        self,
        X: TextInput,
        y: LabelInput | None = None,
        sample_weight: SampleWeight | None = None,
    ) -> Self:
        """Fit the model, from async code. See ``fit``."""
        return await run_async(self._weighted_fit(X, y, sample_weight))

    def explain(self, X: TextInput) -> list[Explanation]:
        """Why each case gets its outcome: points by criterion, and what is unknown.

        Answers the checks for ``X`` (those with a weight), as ``predict`` does.
        """
        return self._explanations(self._run(X, "explaining", self._answered))

    async def aexplain(self, X: TextInput) -> list[Explanation]:
        """Explain the cases, from async code. See ``explain``."""
        require_fitted(self)
        answers = await run_async(self._arun(X, "explaining", self._answered))
        return self._explanations(answers)

    def refit(
        self,
        labels: LabelInput | None = None,
        *,
        mute: Collection[str] = (),
        lock: Collection[str] = (),
    ) -> Self:
        """Weigh the checks again from the answers kept at fit: no model is called.

        Args:
            labels: New outcomes for the training cases, in ``labels_`` order
                (``None`` for a case to leave out). A changed label counts as
                yours (``"gold"``). By default the current ones.
            mute: Check or criterion ids to give no weight.
            lock: Check or criterion ids whose weights stay as fitted.

        Returns:
            The refitted model.

        Raises:
            ValueError: An id is unknown, or both muted and locked.
        """
        require_fitted(self)
        rubric = self._rubric()
        frame = self.labels_
        if labels is not None:
            codes = outcome_codes(rubric, labels, len(frame))
            frame = _relabelled(frame, rubric, codes)
        checks = from_frame(self.checks_)
        fixed = self._fixed(checks, mute, lock)
        previous, self.labels_ = self.labels_, frame
        try:
            self._weigh(
                checks,
                self.answers_.to_numpy(dtype=float),
                fixed,
                muted=sorted(mute),
                locked=sorted(lock),
                unjudged=self.unjudged_,
            )
        except BaseException:
            self.labels_ = previous  # nothing else was changed yet
            raise
        return self

    # The fit.

    async def _weighted_fit(
        self, X: TextInput, y: LabelInput | None, sample_weight: SampleWeight | None
    ) -> Self:
        """``_fit`` with ``sample_weight``, checked first and held for ``_afit``."""
        n = len(to_texts(X)[0])
        self._fit_weights = _checked_weights(sample_weight, n)
        try:
            return await self._fit(X, [None] * n if y is None else y)
        finally:
            del self._fit_weights

    def _encode_labels(self, texts: list[str], y: LabelInput) -> tuple[Classes, Labels]:
        rubric = self._rubric()
        codes = outcome_codes(rubric, y, len(texts))
        if (codes == UNLABELLED).any() and self.teacher is None:
            raise DataError(
                f"{int((codes == UNLABELLED).sum())} cases have no label: give "
                "teacher=... to label them by the rubric, or a label for every case."
            )
        return np.unique(np.asarray(rubric.names)), codes

    def _task(self) -> str:
        return self._rubric().text

    def _check_classes(self, classes: Classes) -> None:
        """Check every setting before any call."""
        rubric = self._rubric()
        if unknown := set(self.templates) - set(FORMS):
            raise ValueError(f"templates {sorted(unknown)} are not among {FORMS}.")
        if self.signs not in SIGNS:
            raise ValueError(f"signs must be one of {SIGNS}, got {self.signs!r}.")
        if self.decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}.")
        if self.teacher_draws not in (1, 2):
            raise ValueError(f"teacher_draws must be 1 or 2, got {self.teacher_draws}.")
        if self.teacher_check < 0:
            raise ValueError(f"teacher_check must be 0 or more: {self.teacher_check}.")
        if self.cv < 2 or not self.Cs or min(self.Cs) <= 0:
            raise ValueError("cv needs 2 or more folds, and Cs values above 0.")
        if self.n_rounds is not None and self.n_rounds < 0:
            raise ValueError(f"n_rounds must be 0 or more: {self.n_rounds}.")
        checks = self._starting_checks(rubric, ())
        if not checks and not self._rounds():
            raise ValueError(
                "No checks to ask: give templates=, expert_questions= or a generator."
            )
        _check_ids(checks, rubric)
        self._models("answerer", "answer")
        self._writer()
        if self.teacher is not None:
            resolve_teacher(self.teacher)

    async def _afit(self, texts: list[str], y: Labels, session: LLMSession) -> None:
        rubric = self._rubric()
        self.outcomes_ = np.asarray(rubric.names)
        answerer = self._models("answerer", "answer")
        teacher = resolve_teacher(self.teacher) if self.teacher is not None else None
        labels = await self._labels(session, rubric, texts, y, teacher)
        self.teacher_vs_labels_ = await self._check_teacher(
            session, rubric, texts, y, teacher
        )
        shares, dropped = _droppable(labels, rubric)
        checks = self._starting_checks(rubric, dropped)
        if not checks and not self._rounds():
            raise DataError("Every criterion was dropped: no checks are left to ask.")
        rows = _labelled_rows(labels, rubric)
        answers = np.full((len(texts), len(checks)), np.nan)
        answers[rows] = await self._ask(session, answerer, take(texts, rows), checks)
        self.labels_ = labels
        self.unjudged_, self.dropped_criteria_ = shares, tuple(dropped)
        checks, answers = await self._written_rounds(
            session, answerer, texts, rows, checks, answers
        )
        await asyncio.to_thread(
            self._weigh, checks, answers, {}, muted=[], locked=[], unjudged=shares
        )

    async def _labels(
        self,
        session: LLMSession,
        rubric: Rubric,
        texts: list[str],
        y: Labels,
        teacher: TeacherSpec | None,
    ) -> pd.DataFrame:
        """Your labels and the teacher's, with ``sample_weight`` applied."""
        labels = await label_rows(
            session, rubric, texts, y, teacher, draws=self.teacher_draws
        )
        labels.insert(len(labels.columns) - 1, "sample_weight", 1.0)
        if (weights := self._fit_weights) is not None:
            labels["sample_weight"] = weights
            labels["weight"] = labels["weight"] * weights
        return labels

    async def _written_rounds(
        self,
        session: LLMSession,
        answerer: tuple[Endpoint, ...],
        texts: list[str],
        rows: npt.NDArray[np.intp],
        checks: list[Check],
        answers: Floats,
    ) -> tuple[list[Check], Floats]:
        """``checks`` and their ``answers``, with each round's written checks added."""
        for round_ in range(1, self._rounds() + 1):
            try:
                written = await self._write(
                    session, texts, rows, checks, answers, round_
                )
            except NoOutputError as error:
                logger.warning(
                    f"The generator wrote nothing usable in round {round_} ({error}); "
                    "fitting with the checks so far."
                )
                break
            if not written:
                break
            more = np.full((len(texts), len(written)), np.nan)
            more[rows] = await self._ask(session, answerer, take(texts, rows), written)
            checks, answers = [*checks, *written], np.hstack([answers, more])
        return checks, answers

    def _gold_checked(self, y: Labels) -> npt.NDArray[np.intp]:
        """The labelled cases the teacher also judges: a seeded sample of them."""
        gold = np.flatnonzero(y != UNLABELLED)
        if self.teacher is None or not self.teacher_check or not len(gold):
            return np.empty(0, dtype=np.intp)
        rng = np.random.default_rng(self.random_state)
        picked = rng.permutation(gold)[: self.teacher_check]
        return np.sort(picked).astype(np.intp)

    async def _check_teacher(
        self,
        session: LLMSession,
        rubric: Rubric,
        texts: list[str],
        y: Labels,
        teacher: TeacherSpec | None,
    ) -> dict[str, float | int | None] | None:
        """How often the teacher gives your label, on a sample of your cases."""
        rows = self._gold_checked(y)
        if teacher is None or not len(rows):
            return None
        found = await verdicts(session, teacher, rubric, take(texts, rows), draw=0)
        pairs = [
            (int(y[r]), rubric.names.index(v.outcome))
            for r, v in zip(rows.tolist(), found, strict=True)
            if isinstance(v, TeacherVerdict)
        ]
        if not pairs:
            failures = [v for v in found if isinstance(v, str)]
            logger.warning(
                "The teacher gave no usable verdict on any of your labelled cases, "
                f"so it is not measured against them. {most_common(failures)}"
            )
            return None
        labelled = np.array([gold for gold, _ in pairs], dtype=np.intp)
        judged = np.array([verdict for _, verdict in pairs], dtype=np.intp)
        return {
            "n": len(pairs),
            "exact": float((labelled == judged).mean()),
            "kappa": quadratic_kappa(labelled, judged, len(rubric.names)),
        }

    async def _write(
        self,
        session: LLMSession,
        texts: list[str],
        rows: npt.NDArray[np.intp],
        checks: list[Check],
        answers: Floats,
        round_: int,
    ) -> list[Check]:
        """Checks written from the cases the current ones get wrong, out of fold."""
        rubric = self._rubric()
        codes = outcome_codes(rubric, self.labels_["outcome"], len(texts))[rows]
        scorer, out_of_fold = await asyncio.to_thread(
            self._fit_scorer, checks, answers[rows], codes, {}, rows
        )
        if scorer.cv_auc is None:
            logger.warning(
                "The generator is shown the cases the model gets wrong among those "
                "it learned from: too few cases of an outcome for folds."
            )
        predicted = decide(out_of_fold, self._oof_cuts(out_of_fold, codes))
        mistakes = _mistakes(
            rubric, texts, rows, codes, predicted, out_of_fold, self.labels_["why"]
        )
        written = await written_checks(
            session,
            self._writer(),
            rubric,
            mistakes,
            current=[c.question for c in checks],
            prefix=f"W{round_}-",
        )
        taken = {c.id for c in checks}
        return [c for c in own_checks(written, WRITTEN) if c.id not in taken]

    async def _ask(
        self,
        session: LLMSession,
        answerer: tuple[Endpoint, ...],
        texts: Sequence[str],
        checks: Sequence[Check],
    ) -> Floats:
        return await yes_probabilities(
            session, answerer, texts, [c.question for c in checks], missing=np.nan
        )

    def _weigh(
        self,
        checks: list[Check],
        answers: Floats,
        fixed: Mapping[int, tuple[float, float]],
        *,
        muted: list[str],
        locked: list[str],
        unjudged: Mapping[str, float],
    ) -> None:
        """Fit the weights on the labelled, answered cases; set what depends on them."""
        rubric = self._rubric()
        codes = outcome_codes(rubric, self.labels_["outcome"], len(self.labels_))
        rows = _fit_rows(codes, answers)
        _warn_if_lopsided(codes[rows], rubric)
        # A locked weight means what it meant at fit only on the fit's scale.
        kept = (self.scorer_.mean, self.scorer_.scale) if locked else None
        scorer, out_of_fold = self._fit_scorer(
            checks, answers[rows], codes[rows], fixed, rows, standardise=kept
        )
        self.scorer_ = scorer
        self.cut_points_ = self._oof_cuts(out_of_fold, codes[rows])
        self.checks_ = _checks_frame(checks, scorer, answers[rows])
        self.answers_ = pd.DataFrame(answers, columns=pd.Index(self.checks_["id"]))
        self.report_ = self._report(
            rows, codes[rows], out_of_fold, checks, muted=muted, locked=locked
        )
        self.report_["unjudged"] = dict(unjudged)  # what the teacher could not judge
        if not self.checks_["used"].any():
            logger.warning(
                "Every weight is zero, so the model gives every case the same "
                "outcome. Try more labelled cases or other checks."
            )

    def _fit_scorer(
        self,
        checks: list[Check],
        answers: Floats,
        codes: Labels,
        fixed: Mapping[int, tuple[float, float]],
        rows: npt.NDArray[np.intp],
        *,
        standardise: tuple[Floats, Floats] | None = None,
    ) -> tuple[OrdinalScorer, Floats]:
        bounds = weight_bounds(checks, self.signs)
        bounds = [fixed.get(j, b) for j, b in enumerate(bounds)]
        weights = self.labels_["weight"].to_numpy(dtype=float)[rows]
        return fit_ordinal(
            answers,
            codes,
            n_outcomes=len(self._rubric().outcomes),
            bounds=bounds,
            Cs=self.Cs,
            cv=self.cv,
            sample_weight=weights,
            random_state=self.random_state,
            standardise=standardise,
        )

    def _oof_cuts(self, out_of_fold: Floats, codes: Labels) -> Floats | None:
        """The ``"balanced"`` cut-offs, tuned on out-of-fold expected outcomes."""
        if self.decision != "balanced":
            return None
        return balanced_cuts(expected_outcome(out_of_fold), codes, out_of_fold.shape[1])

    def _report(
        self,
        rows: npt.NDArray[np.intp],
        codes: Labels,
        proba: Floats,
        checks: list[Check],
        *,
        muted: list[str],
        locked: list[str],
    ) -> dict[str, object]:
        """How well the model agrees with its labels, out of fold, and with what.

        ``proba`` is out of fold unless there were too few cases of an outcome
        for folds: then the agreement is under ``"in_sample"``, and
        ``"out_of_fold"`` is ``None``.
        """
        n_outcomes = len(self._rubric().names)
        predicted = decide(proba, self.cut_points_)
        source = self.labels_["source"].to_numpy(dtype=object)[rows]
        agreement = {
            part: _agreement(codes[mask], predicted[mask], proba[mask], n_outcomes)
            for part, mask in (
                ("all", np.ones(len(rows), dtype=bool)),
                ("gold", source == "gold"),
                ("teacher", source == "teacher"),
            )
        }
        held_out = self.scorer_.cv_auc is not None
        vs_labels = self.teacher_vs_labels_
        return {
            **_label_summary(self.labels_, self._rubric()),
            "out_of_fold": agreement if held_out else None,
            **({} if held_out else {"in_sample": agreement}),
            "dropped_criteria": list(self.dropped_criteria_),
            "checks": {
                "asked": len(checks),
                "used": int((self.scorer_.coef != 0).sum()),
                "written": sum(c.form == WRITTEN for c in checks),
            },
            "C": self.scorer_.C,
            "cv_auc": self.scorer_.cv_auc,
            **({"teacher_vs_labels": vs_labels} if vs_labels is not None else {}),
            "muted": muted,
            "locked": locked,
        }

    def _fixed(
        self, checks: list[Check], mute: Collection[str], lock: Collection[str]
    ) -> dict[int, tuple[float, float]]:
        """Bounds that hold muted weights at 0 and locked ones as fitted."""
        known = {c.id for c in checks} | {c.group for c in checks}
        if unknown := (set(mute) | set(lock)) - known:
            raise ValueError(f"No check or criterion has the ids {sorted(unknown)}.")
        if both := set(mute) & set(lock):
            raise ValueError(f"{sorted(both)} cannot be both muted and locked.")
        fixed: dict[int, tuple[float, float]] = {}
        for j, check in enumerate(checks):
            if {check.id, check.group} & set(mute):
                fixed[j] = (0.0, 0.0)
            elif {check.id, check.group} & set(lock):
                weight = float(self.scorer_.coef[j])
                fixed[j] = (weight, weight)
        return fixed

    # Predicting and explaining.

    async def _apredict_proba(self, texts: list[str], session: LLMSession) -> Proba:
        proba = self.scorer_.proba(await self._answered(texts, session))
        in_classes = np.empty_like(proba)
        in_classes[:, self._class_columns()] = proba
        return in_classes

    async def _answered(self, texts: list[str], session: LLMSession) -> Floats:
        """Answers to every check, asking only those with a weight (NaN elsewhere)."""
        checks = from_frame(self.checks_)
        used = np.flatnonzero(self.checks_["used"].to_numpy(dtype=bool))
        answers = np.full((len(texts), len(checks)), np.nan)
        if len(used):
            answerer = self._models("answerer", "answer")
            indices: list[int] = used.tolist()
            asked = [checks[j] for j in indices]
            answers[:, used] = await self._ask(session, answerer, texts, asked)
        return answers

    def _decide(self, proba: Proba) -> Labels:
        """Class codes from probabilities in ``classes_`` order."""
        columns = self._class_columns()
        return columns[decide(proba[:, columns], self.cut_points_)]

    def _class_columns(self) -> npt.NDArray[np.intp]:
        """Where each outcome, lowest first, sits in ``classes_``."""
        classes: list[str] = self.classes_.tolist()
        return np.array([classes.index(o) for o in self.outcomes_.tolist()], np.intp)

    def _explanations(self, answers: Floats) -> list[Explanation]:
        rubric = self._rubric()
        used = self.checks_["used"].to_numpy(dtype=bool)
        kept = [(j, c) for j, c in enumerate(from_frame(self.checks_)) if used[j]]
        points = POINTS * self.scorer_.contributions(answers)
        proba = self.scorer_.proba(answers)
        outcomes = decide(proba, self.cut_points_)
        bounds = decision_bounds(self.scorer_.thresholds, self.cut_points_)
        cutoffs = {
            name: float(POINTS * bound)
            for name, bound in zip(rubric.names[1:], bounds, strict=True)
        }
        explanations: list[Explanation] = []
        for i in range(len(answers)):
            by_check, reasons, unanswered = _reasons(kept, points[i], answers[i])
            baseline = 0.0
            explanations.append(
                Explanation(
                    outcome=rubric.names[int(outcomes[i])],
                    probabilities={
                        n: float(p) for n, p in zip(rubric.names, proba[i], strict=True)
                    },
                    points=baseline + sum(reasons.values()),
                    baseline=baseline,
                    cutoffs=cutoffs,
                    reasons=reasons,
                    checks=by_check,
                    unassessed=(*self.dropped_criteria_, *unanswered),
                )
            )
        return explanations

    # Plans, settings and saving.

    def _fit_plan(
        self, texts: list[str], y: Labels, classes: Classes
    ) -> list[UsageRecord]:
        rubric = self._rubric()
        answerer = self._models("answerer", "answer")
        checks = self._starting_checks(rubric, ())
        return [
            *self._teacher_plan(rubric, texts, y),
            estimate_answers(answerer, texts, [c.question for c in checks]),
            *self._generator_plan(rubric, texts, answerer, len(checks)),
        ]

    def _teacher_plan(
        self, rubric: Rubric, texts: list[str], y: Labels
    ) -> list[UsageRecord]:
        """The teacher's calls: a draw per unlabelled case, one per checked label."""
        asked = int((y == UNLABELLED).sum())
        checked = len(self._gold_checked(y))
        teacher = resolve_teacher(self.teacher) if self.teacher is not None else None
        if not asked + checked or teacher is None or callable(teacher):
            return []
        prompt = (
            text_tokens(TEACHER_INSTRUCTIONS)
            + text_tokens(rubric_block(rubric))
            + mean_tokens(texts)
        )
        return [
            estimate_generations(
                teacher,
                prompt,
                calls=asked * self.teacher_draws + checked,
                role="teacher",
                reply_tokens=TEACHER_REPLY_TOKENS,
            )
        ]

    def _generator_plan(
        self,
        rubric: Rubric,
        texts: list[str],
        answerer: tuple[Endpoint, ...],
        n_checks: int,
    ) -> list[UsageRecord]:
        """Each round's call to the generator, and the answers to what it writes."""
        if not (rounds := self._rounds()):
            return []
        prompt = (
            text_tokens(rubric_block(rubric))
            + _SHOWN_TOKENS * mean_tokens(texts)
            + (n_checks + rounds * CHECKS_PER_ROUND) * QUESTION_TOKENS
        )
        return [
            estimate_generations(
                self._writer(),
                prompt,
                calls=rounds,
                role="generator",
                reply_tokens=writer_reply_tokens(CHECKS_PER_ROUND),
            ),
            estimate_answers(
                answerer, texts, [QUESTION_TOKENS] * CHECKS_PER_ROUND, times=rounds
            ),
        ]

    def _predict_plan(self, texts: list[str]) -> list[UsageRecord]:
        answerer = self._models("answerer", "answer")
        return [estimate_answers(answerer, texts, self._used_questions())]

    def _used_questions(self) -> list[str]:
        """The questions of the checks with a weight, the only ones asked to predict."""
        used: list[bool] = self.checks_["used"].tolist()
        checks = from_frame(self.checks_)
        return [c.question for c, u in zip(checks, used, strict=True) if u]

    def _rubric(self) -> Rubric:
        if self.rubric is None:
            raise ValueError(
                "RubricClassifier needs rubric=Rubric(text=..., outcomes=..., "
                "criteria=...)."
            )
        if not isinstance(self.rubric, Rubric):  # pyright: ignore[reportUnnecessaryIsInstance]  # settings can be set to anything
            raise TypeError(f"rubric must be a Rubric, got {type(self.rubric)}.")
        return self.rubric

    def _starting_checks(self, rubric: Rubric, dropped: Collection[str]) -> list[Check]:
        """The checks from templates and your own, before any are written."""
        built = rubric_checks(rubric, self.templates, skip=dropped)
        return [*built, *own_checks(_expert_criteria(self.expert_questions), OWN)]

    def _rounds(self) -> int:
        if self.n_rounds is None:
            return 1 if self.generator is not None else 0
        return self.n_rounds

    def _writer(self) -> tuple[Endpoint, ...]:
        """The generator's models; none when no checks are written."""
        if not self._rounds():
            return ()
        if self.generator is None:
            raise ValueError("n_rounds needs generator=..., a reasoning model.")
        return resolve_models(self.generator, param="generator", task="generate")

    def _saved_params(self) -> Mapping[str, object]:
        """The settings, without a teacher function, which cannot be saved."""
        params = dict(super()._saved_params())
        if params["teacher"] is not None and not isinstance(
            params["teacher"], (str, LLM, tuple)
        ):
            logger.warning(
                "The teacher is a function, which cannot be saved; the saved model "
                "has teacher=None. It predicts and refits without one."
            )
            params["teacher"] = None
        return params

    def _summary(self) -> Mapping[str, object]:
        return {
            "outcomes": list(self._rubric().names),
            "checks": self.checks_[["id", "group", "points", "used"]].to_dict(
                "records"
            ),
            "cut_points": self.cut_points_,
            "report": self.report_,
        }


def _warn_if_lopsided(codes: Labels, rubric: Rubric) -> None:
    """Warn when one outcome has nearly every training label."""
    shares = np.bincount(codes, minlength=len(rubric.names)) / len(codes)
    top = int(np.argmax(shares))
    if shares[top] > LOPSIDED_SHARE:
        logger.warning(
            f"{shares[top]:.0%} of the training labels are {rubric.names[top]}, so "
            "there is little to learn the other outcomes from: the rubric may be "
            "too strict or too loose for these cases."
        )


def _relabelled(frame: pd.DataFrame, rubric: Rubric, codes: Labels) -> pd.DataFrame:
    """``frame`` with new outcomes; a changed one becomes yours, its weight kept."""
    old = outcome_codes(rubric, frame["outcome"], len(frame)).tolist()
    rows: list[dict[str, object]] = frame.to_dict("records")  # pyright: ignore[reportAssignmentType]  # string column names
    for i, (new, before) in enumerate(zip(codes.tolist(), old, strict=True)):
        if new == before:
            continue
        weight = rows[i]["sample_weight"]
        rows[i] = {
            "outcome": None if new == UNLABELLED else rubric.names[new],
            "source": None if new == UNLABELLED else "gold",
            "confidence": np.nan if new == UNLABELLED else 1.0,
            "why": "",
            "criteria": (),
            "unjudged": (),
            "second": None,
            "failure": None,
            "sample_weight": weight,
            "weight": 0.0 if new == UNLABELLED else weight,
        }
    return pd.DataFrame(rows, columns=frame.columns)


def _checked_weights(sample_weight: SampleWeight | None, n: int) -> Floats | None:
    """``sample_weight`` as floats, one per case, finite and 0 or more."""
    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=float)
    if weights.shape != (n,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise DataError(
            f"sample_weight needs one finite weight of 0 or more per case, for {n}; "
            f"got shape {weights.shape}."
        )
    return weights


def _expert_criteria(questions: Sequence[str | Criterion]) -> list[Criterion]:
    """Your checks as criteria: a text gets the id ``E<n>``, by its place."""
    return [
        q if isinstance(q, Criterion) else Criterion(f"E{n}", q)
        for n, q in enumerate(questions, 1)
    ]


def _check_ids(checks: Sequence[Check], rubric: Rubric) -> None:
    ids = [c.id for c in checks]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"Check ids must differ; repeated: {repeated}.")
    taken = any(c.group == RUBRIC_GROUP and c.form != "rubric" for c in checks)
    if taken or RUBRIC_GROUP in {c.id for c in rubric.criteria}:
        raise ValueError(f"The id {RUBRIC_GROUP!r} is kept for whole-rubric checks.")


def _droppable(
    labels: pd.DataFrame, rubric: Rubric
) -> tuple[dict[str, float], list[str]]:
    """Per criterion, the share of the teacher's cases it could not judge.

    Also the criteria dropped for it, if the teacher labelled enough cases.
    """
    shares = unjudged_shares(labels, rubric)
    judged = int(((labels["source"] == "teacher") & labels["outcome"].notna()).sum())
    dropped = [cid for cid, share in shares.items() if share > UNJUDGED_SHARE]
    if dropped and judged < MIN_JUDGED:
        logger.warning(
            f"The teacher could not judge criteria {dropped} on most of its "
            f"{judged} cases; they are kept, since fewer than {MIN_JUDGED} "
            "cases cannot show a criterion is unjudgeable."
        )
        return shares, []
    if dropped:
        logger.warning(
            f"The teacher could not judge criteria {dropped} on more than "
            f"{UNJUDGED_SHARE:.0%} of the cases; their checks are dropped."
        )
    return shares, dropped


def _labelled_rows(labels: pd.DataFrame, rubric: Rubric) -> npt.NDArray[np.intp]:
    """The cases with an outcome, which must have at least two between them."""
    codes = outcome_codes(rubric, labels["outcome"], len(labels))
    rows = np.flatnonzero(codes != UNLABELLED)
    if len(np.unique(codes[rows])) < 2:
        raise DataError(
            "The labelled cases need at least two different outcomes to learn "
            f"from; they have {sorted(set(labels['outcome'].dropna()))}."
        )
    return rows


def _fit_rows(codes: Labels, answers: Floats) -> npt.NDArray[np.intp]:
    """The labelled cases with an answer to some check, the rows weights fit on."""
    answered = (
        ~np.isnan(answers).all(axis=1)
        if answers.shape[1]
        else np.ones(len(codes), dtype=bool)
    )
    rows = np.flatnonzero((codes != UNLABELLED) & answered)
    if unasked := int(((codes != UNLABELLED) & ~answered).sum()):
        logger.warning(
            f"{unasked} labelled cases are left out: no check was answered for "
            "them at fit (they had no label then, or every answer failed). Fit "
            "again to use them."
        )
    if len(np.unique(codes[rows])) < 2:
        raise DataError("The labelled cases need at least two different outcomes.")
    return rows


def _checks_frame(
    checks: list[Check], scorer: OrdinalScorer, answers: Floats
) -> pd.DataFrame:
    """The checks as ``checks_``, with their points and whether each is used.

    ``flat`` marks a check too flat on ``answers`` (the training rows') to say
    anything.
    """
    frame = to_frame(checks)
    frame["points"] = POINTS * scorer.coef / scorer.scale
    frame["used"] = scorer.coef != 0
    frame["flat"] = answer_spread(answers) < MIN_SPREAD
    return frame


def _agreement(
    y: Labels, predicted: Labels, proba: Floats, n_outcomes: int
) -> dict[str, object] | None:
    """How well ``predicted`` and ``proba`` agree with ``y``; ``None`` with no rows."""
    if not len(y):
        return None
    reach = np.cumsum(proba[:, ::-1], axis=1)[:, ::-1][:, 1:]  # P(>= k)
    aucs = boundary_aucs(y, reach, n_outcomes)
    return {
        "cases": len(y),
        "exact": float((y == predicted).mean()),
        "balanced": balanced_accuracy(y, predicted),
        "kappa": quadratic_kappa(y, predicted, n_outcomes),
        "boundary_auc": aucs,
        "mean_boundary_auc": mean_auc(aucs),
    }


def _label_summary(labels: pd.DataFrame, rubric: Rubric) -> dict[str, object]:
    """The report's part on the labels.

    How many cases have each source, each outcome's share by source, and how
    often the teacher's two draws agree.
    """
    source = labels["source"].to_numpy(dtype=object)
    outcome = labels["outcome"].to_numpy(dtype=object)
    labelled = labels["outcome"].notna().to_numpy(dtype=bool)
    drawn = (source == "teacher") & labelled & labels["second"].notna().to_numpy()
    second = labels["second"].to_numpy(dtype=object)
    return {
        "cases": {
            "gold": int((source == "gold").sum()),
            "teacher": int(((source == "teacher") & labelled).sum()),
            "unlabelled": int((~labelled).sum()),
        },
        "outcome_shares": {
            kind: _shares(outcome[(source == kind) & labelled], rubric)
            for kind in ("gold", "teacher")
        },
        "teacher_consistency": (
            float((second[drawn] == outcome[drawn]).mean()) if drawn.any() else None
        ),
    }


def _shares(
    outcomes: npt.NDArray[np.object_], rubric: Rubric
) -> dict[str, float] | None:
    """Each outcome's share of ``outcomes``; ``None`` if there are none."""
    if not len(outcomes):
        return None
    return {name: float((outcomes == name).mean()) for name in rubric.names}


def _reasons(
    kept: Sequence[tuple[int, Check]], points: Floats, answers: Floats
) -> tuple[dict[str, float], dict[str, float], tuple[str, ...]]:
    """One case's points by check, and by criterion (largest effect first).

    Also the criteria none of whose checks the case answered.
    """
    by_check = {c.id: float(points[j]) for j, c in kept}
    reasons: dict[str, float] = {}
    unanswered: dict[str, bool] = {}
    for j, check in kept:
        reasons[check.group] = reasons.get(check.group, 0.0) + by_check[check.id]
        missing = bool(np.isnan(answers[j]))
        unanswered[check.group] = unanswered.get(check.group, True) and missing
    ordered = dict(sorted(reasons.items(), key=lambda kv: -abs(kv[1])))
    return by_check, ordered, tuple(g for g, gone in unanswered.items() if gone)


def _mistakes(
    rubric: Rubric,
    texts: list[str],
    rows: npt.NDArray[np.intp],
    codes: Labels,
    predicted: Labels,
    proba: Floats,
    why: pd.Series,
) -> list[Mistake]:
    """The cases of ``rows`` predicted wrong, least sure of the right one first.

    ``codes``, ``predicted`` and ``proba`` have one entry per row of ``rows``.
    """
    wrong = np.flatnonzero(predicted != codes)
    wrong = wrong[np.argsort(proba[wrong, codes[wrong]], kind="stable")]
    reasons: list[str] = why.tolist()
    return [
        Mistake(
            texts[rows[i]],
            rubric.names[int(codes[i])],
            rubric.names[int(predicted[i])],
            reasons[rows[i]],
        )
        for i in wrong.tolist()
    ]
