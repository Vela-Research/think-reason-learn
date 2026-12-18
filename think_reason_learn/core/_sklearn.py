"""Typed doors into scikit-learn, whose own annotations are partial.

Each function states the types this library relies on. The few ``pyright:
ignore`` comments that scikit-learn's partial annotations need sit here, so the
rest of the code is checked strictly. So do the workarounds for scikit-learn
versions.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Final, NotRequired, TypedDict

import numpy as np
import numpy.typing as npt
import sklearn
from sklearn.base import (
    clone,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)
from sklearn.utils import Tags
from sklearn.utils.estimator_checks import (
    check_get_params_invariance,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
    check_no_attributes_set_in_init,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
    check_set_params,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)
from sklearn.utils.validation import (
    check_is_fitted,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)

type Floats = npt.NDArray[np.float64]
type Bools = npt.NDArray[np.bool_]

_ALPHA: Final = "alpha" in inspect.signature(LogisticRegression).parameters
"""scikit-learn 1.10 regularises with ``alpha``, which is ``1 / C``, and
deprecates ``C``. The fits are identical; the library keeps speaking of ``C``."""

_LEGACY: Final = inspect.signature(LogisticRegressionCV).parameters.get(
    "use_legacy_attributes"
)
_NEW_CV_ATTRIBUTES: Final = _LEGACY is not None and _LEGACY.default == "warn"
"""1.8 and 1.9 warn unless asked for the new attributes; 1.10 has only those."""


def clone_estimator[E](estimator: E) -> E:
    """An unfitted copy with the same settings, as ``sklearn.clone``."""
    return clone(estimator)  # pyright: ignore[reportReturnType, reportUnknownVariableType]  # clone keeps the type; its annotation does not say so


def check_constructor(name: str, make: Callable[[], object]) -> None:
    """scikit-learn's checks that a constructor stores its settings untouched."""
    # Each check is wrapped by ignore_warnings, which pyright reads as an object.
    check_no_attributes_set_in_init(name, make())  # pyright: ignore[reportCallIssue]
    check_get_params_invariance(name, make())  # pyright: ignore[reportCallIssue]
    check_set_params(name, make())  # pyright: ignore[reportCallIssue]


def text_tags(tags: Tags) -> Tags:
    """scikit-learn's ``tags``, marked for text input and answers that vary."""
    tags.input_tags.string = True
    tags.non_deterministic = True
    return tags


def require_fitted(estimator: object) -> None:
    """Raise ``NotFittedError`` unless ``estimator`` is fitted."""
    check_is_fitted(estimator)


def penalty() -> dict[str, str]:
    """The ``penalty`` argument to pass, if any, for an elastic net.

    Before scikit-learn 1.8 it must be ``"elasticnet"``. 1.8 and 1.9 deprecate
    it, and passing its default avoids a warning. 1.10 removed it: ``l1_ratio``
    alone picks the penalty, so nothing is passed.
    """
    match = re.match(r"(\d+)\.(\d+)", sklearn.__version__)
    if match is None or (int(match.group(1)), int(match.group(2))) < (1, 8):
        return {"penalty": "elasticnet"}
    parameter = inspect.signature(LogisticRegression).parameters.get("penalty")
    if parameter is None:
        return {}
    default: str = parameter.default
    return {"penalty": default}


class Strength(TypedDict):
    """How strongly a logistic regression is regularised: ``C`` or ``alpha``."""

    C: NotRequired[float]
    alpha: NotRequired[float]


class Strengths(TypedDict):
    """A search's grid of strengths: ``Cs`` or ``alphas``."""

    Cs: NotRequired[int | list[float]]
    alphas: NotRequired[int | list[float]]


def strength(c: float) -> Strength:
    """The argument that sets a logistic regression's inverse strength ``C``."""
    return Strength(alpha=1 / c) if _ALPHA else Strength(C=c)


def set_strength(model: LogisticRegression, c: float) -> LogisticRegression:
    """``model`` with inverse strength ``c``, keeping its fit for a warm start."""
    model.set_params(**strength(c))  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    return model


def strengths(cs: int | list[float]) -> Strengths:
    """The argument that sets a search's grid: that many values, or these ``C``."""
    if not _ALPHA:
        return Strengths(Cs=cs)
    return Strengths(alphas=cs if isinstance(cs, int) else [1 / c for c in cs])


def stratified_folds(
    splitter: StratifiedKFold, features: npt.NDArray[np.generic], y: Bools
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """(train, held-out) row indices of each fold."""
    folds = splitter.split(features, y)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    return [
        (np.asarray(train, dtype=np.intp), np.asarray(held_out, dtype=np.intp))
        for train, held_out in folds
    ]


def fit(model: LogisticRegression, features: Floats, y: Bools) -> LogisticRegression:
    """``model`` fitted on ``features`` and ``y``."""
    model.fit(features, y)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    return model


def positive_proba(model: LogisticRegression, features: Floats) -> Floats:
    """The fitted model's probability of the positive class."""
    proba = model.predict_proba(features)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # partial annotation
    return np.asarray(proba, dtype=float)[:, 1]


def weights(model: LogisticRegression) -> tuple[Floats, float]:
    """The fitted model's coefficients and intercept."""
    coef = np.asarray(model.coef_, dtype=float)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    intercept = np.asarray(model.intercept_, dtype=float)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    return coef[0], float(intercept.ravel()[0])


def out_of_fold_proba(
    model: LogisticRegression, features: Floats, y: Bools, cv: StratifiedKFold
) -> Floats:
    """Positive-class probabilities, each from a model not fitted on its row."""
    proba = cross_val_predict(model, features, y, cv=cv, method="predict_proba")  # pyright: ignore[reportUnknownVariableType]  # partial annotation
    return np.asarray(proba, dtype=float)[:, 1]


def chosen(
    search: LogisticRegressionCV, features: Floats, y: Bools
) -> tuple[float, float]:
    """The ``C`` and ``l1_ratio`` a cross-validated search chooses, once fitted."""
    if _NEW_CV_ATTRIBUTES:  # 1.8 and 1.9 warn that its attributes change
        search.set_params(use_legacy_attributes=False)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    search.fit(features, y)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    if _ALPHA:
        alpha = np.asarray(search.alpha_, dtype=float).ravel()[0]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # 1.10's; the locked 1.7 has only C_
        return float(1 / alpha), _l1_ratio(search)
    c = np.asarray(search.C_, dtype=float).ravel()[0]  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    return float(c), _l1_ratio(search)


def _l1_ratio(search: LogisticRegressionCV) -> float:
    """The ``l1_ratio`` a fitted search chose."""
    l1_ratio = np.asarray(search.l1_ratio_, dtype=float).ravel()[0]  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    return float(l1_ratio)
