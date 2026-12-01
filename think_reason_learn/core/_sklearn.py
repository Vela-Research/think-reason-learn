"""Typed doors into scikit-learn and SciPy, whose own annotations are partial.

Each function states the types this library relies on. The few ``pyright:
ignore`` comments that scikit-learn's partial annotations need sit here, so the
rest of the code is checked strictly. So do the workarounds for scikit-learn
versions.
"""

from __future__ import annotations

import inspect
import re
import warnings
from collections.abc import Callable, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
import sklearn
from scipy.optimize import (
    minimize,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)
from sklearn.base import (
    clone,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    balanced_accuracy_score,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
    cohen_kappa_score,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
    roc_auc_score,  # pyright: ignore[reportUnknownVariableType]  # partial annotation
)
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
type Codes = npt.NDArray[np.intp]
type Objective = Callable[[Floats], tuple[float, Floats]]
"""A loss and its gradient at a point."""

_NEW_CV_ATTRIBUTES: Final = (
    "use_legacy_attributes" in inspect.signature(LogisticRegressionCV).parameters
)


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


def penalty() -> str:
    """The ``penalty`` to pass: ``"elasticnet"`` before scikit-learn 1.8.

    Later versions deprecate ``penalty``; passing its default avoids a warning.
    """
    match = re.match(r"(\d+)\.(\d+)", sklearn.__version__)
    if match is None or (int(match.group(1)), int(match.group(2))) < (1, 8):
        return "elasticnet"
    default: str = inspect.signature(LogisticRegression).parameters["penalty"].default
    return default


def stratified_folds(
    splitter: StratifiedKFold, features: npt.NDArray[np.generic], y: Bools | Codes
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
    if _NEW_CV_ATTRIBUTES:  # scikit-learn 1.9 warns that its attributes change
        search.set_params(use_legacy_attributes=False)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    search.fit(features, y)  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    c = np.asarray(search.C_, dtype=float).ravel()[0]  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    l1_ratio = np.asarray(search.l1_ratio_, dtype=float).ravel()[0]  # pyright: ignore[reportUnknownMemberType]  # partial annotation
    return float(c), float(l1_ratio)


def minimize_bounded(
    objective: Objective,
    start: Floats,
    bounds: Sequence[tuple[float | None, float | None]],
    *,
    max_iter: int,
) -> Floats:
    """The point L-BFGS-B reaches from ``start``, within ``bounds``.

    ``objective`` returns the loss and its gradient together.
    """
    result = minimize(  # pyright: ignore[reportUnknownVariableType]  # partial annotation
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=list(bounds),
        options={"maxiter": max_iter},
    )
    return np.asarray(result.x, dtype=float)  # pyright: ignore[reportUnknownMemberType]  # partial annotation


def kappa(y: Codes, predicted: Codes, n_outcomes: int) -> float:
    """Cohen's kappa with quadratic weights over outcomes ``0 .. n_outcomes - 1``.

    NaN when chance alone agrees perfectly.
    """
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")  # the undefined case, returned as NaN
        score = cohen_kappa_score(  # pyright: ignore[reportUnknownVariableType]  # partial annotation
            y, predicted, labels=np.arange(n_outcomes), weights="quadratic"
        )
    return float(score)  # pyright: ignore[reportUnknownArgumentType]  # partial annotation


def balanced_accuracy(y: Codes, predicted: Codes) -> float:
    """The mean recall over the outcomes ``y`` has."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # predicted outcomes y lacks count for none
        score = balanced_accuracy_score(y, predicted)  # pyright: ignore[reportUnknownVariableType]  # partial annotation
    return float(score)  # pyright: ignore[reportUnknownArgumentType]  # partial annotation


def roc_auc(positive: Bools, scores: Floats) -> float:
    """The area under the ROC curve of ``scores``, ties counted half."""
    return float(roc_auc_score(positive, scores))  # pyright: ignore[reportUnknownArgumentType]  # partial annotation
