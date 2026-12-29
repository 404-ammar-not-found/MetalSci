"""Explicit dense training paths for the optional scikit-learn adapter."""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ._core.creation import tensor
from ._validation import real_array, require_finite
from .linalg import tall_qr


def result(x):
    values = x.numpy()
    require_finite(values, "Metal result")
    return values


def fit_linear(model, X, y, alpha):
    if not np.isscalar(alpha) or not 0 <= alpha < np.inf or model.positive:
        raise ValueError(
            "expected scalar nonnegative alpha and unconstrained coefficients"
        )
    x, targets = validate_data(
        model, X, y, dtype=float, multi_output=True, y_numeric=True
    )
    targets = real_array(targets).astype(float, copy=False)
    require_finite(targets, "targets")
    if model.fit_intercept:
        center = x.mean(axis=0)
        offset = targets.mean(axis=0)
        x = x - center
        targets = targets - offset
    rhs = tensor(targets.reshape(len(x), -1))
    if alpha:
        design = tensor(x)
        gram = result(design.view().T @ design).astype(float)
        gram.flat[:: len(gram) + 1] += alpha
        lower = np.linalg.cholesky(gram)
        cross = result(design.view().T @ rhs)
        coef = np.linalg.solve(lower.T, np.linalg.solve(lower, cross))
    else:
        q, r = (
            tall_qr(x, block_rows=max(4096, x.shape[1]))
            if len(x) >= x.shape[1]
            else np.linalg.qr(x)
        )
        cross = result(tensor(q).view().T @ rhs)
        coef, _, model.rank_, model.singular_ = np.linalg.lstsq(
            r, cross, rcond=None
        )
    model.coef_ = coef.T if targets.ndim == 2 else coef[:, 0]
    model.intercept_ = (
        offset - model.coef_ @ center if model.fit_intercept else 0.0
    )
    return model


def fit_logistic(model, X, y, l2):
    x, labels = validate_data(model, X, y, dtype=np.float32)
    check_classification_targets(labels)
    classes, codes = np.unique(labels, return_inverse=True)
    if len(classes) < 2 or not 0 <= l2 < np.inf:
        raise ValueError("expected multiple classes and finite nonnegative l2")
    n = x.shape[1]
    if model.fit_intercept:
        x = np.column_stack((x, np.ones(len(x), dtype=np.float32)))
    design = tensor(x)
    transposed = design.view().T
    binary = len(classes) == 2
    width = 1 if binary else len(classes)
    rows = np.arange(len(x))

    def objective(flat):
        weights = flat.reshape(-1, width)
        scores = result(design @ tensor(weights)).astype(float)
        if binary:
            scores = np.column_stack((np.zeros(len(x)), scores))
        normalizer = logsumexp(scores, axis=1)
        loss = (normalizer - scores[rows, codes]).sum()
        errors = np.exp(scores - normalizer[:, None])
        errors[rows, codes] -= 1
        gradient = result(transposed @ tensor(errors[:, -width:])).astype(
            float
        )
        gradient[:n] += l2 * weights[:n]
        return loss + 0.5 * l2 * np.sum(weights[:n] ** 2), gradient.ravel()

    fit = minimize(
        objective,
        np.zeros(x.shape[1] * width),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": model.max_iter, "gtol": model.tol},
    )
    if not fit.success:
        warnings.warn(str(fit.message), ConvergenceWarning, stacklevel=3)
    weights = fit.x.reshape(-1, width)
    model.classes_ = classes
    model.coef_ = weights[:n].T
    model.intercept_ = weights[n] if model.fit_intercept else np.zeros(width)
    model.n_iter_ = np.array([fit.nit])
    return model
