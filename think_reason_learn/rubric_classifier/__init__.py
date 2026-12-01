"""Rubric decisions: 2 to 4 ordered outcomes, from a written rubric, labels or both.

``RubricClassifier`` builds yes/no checks from a rubric's criteria, has a cheap
answerer answer them, and weighs the answers with an ordinal model, so every
prediction comes with points by criterion. The cases it learns from are labelled
by you, by a teacher that applies the rubric, or both. ``label_cases`` and
``answer_checks`` are two of its steps, usable on their own.
"""

from ._answers import aanswer_checks, answer_checks
from ._classifier import RubricClassifier
from ._labels import alabel_cases, label_cases
from ._types import (
    Criterion,
    Explanation,
    Outcome,
    Rubric,
    Teacher,
    TeacherVerdict,
)

__all__ = [
    "Criterion",
    "Explanation",
    "Outcome",
    "Rubric",
    "RubricClassifier",
    "Teacher",
    "TeacherVerdict",
    "aanswer_checks",
    "alabel_cases",
    "answer_checks",
    "label_cases",
]
