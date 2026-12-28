"""Optional scikit-learn estimators with dense Metal transforms and predictions."""

import numpy as np
from sklearn import decomposition, linear_model, metrics, preprocessing, random_projection
from sklearn.gaussian_process import GaussianProcessRegressor as _GP
from sklearn.gaussian_process.kernels import RBF
from sklearn.utils.validation import check_is_fitted, validate_data

from ._core.creation import tensor
from ._core.mask import where
from ._core.pointwise import sqrt
from ._core.scientific import squared_sum
from ._validation import real_array, require_finite
from .linalg import tall_qr
from ._metal_regression import result as _result, fit_linear, fit_logistic

__all__ = [
    "GaussianProcessRegressor",
    "StandardScaler",
    "MinMaxScaler",
    "Normalizer",
    "fit_resident",
    "LinearRegression",
    "Ridge",
    "LogisticRegression",
    "PCA",
    "IncrementalPCA",
    "KernelPCA",
    "GaussianRandomProjection",
    "randomized_svd",
    "train_test_split",
    "classification_metrics",
    "regression_metrics",
]


def _features(model, x):
    check_is_fitted(model)
    return tensor(validate_data(model, x, reset=False, dtype=np.float32))


class GaussianProcessRegressor(_GP):
    """Exact RBF GP. Host Cholesky fit, Metal cross-kernel for posterior mean and variance."""

    def __init__(self, *, length_scale=1.0, alpha=1e-6, normalize_y=False):
        self.length_scale = length_scale
        super().__init__(alpha=alpha, normalize_y=normalize_y, optimizer=None)

    def fit(self, X, y):
        """Fit a scalar target with fixed positive length scale and diagonal noise alpha."""
        if not 0 < self.length_scale < np.inf or np.ndim(y) != 1:
            raise ValueError("expected positive length_scale and one target per row")
        self.kernel = RBF(self.length_scale, length_scale_bounds="fixed")
        return super().fit(X, y)

    def predict(self, X, return_std=False, return_cov=False):
        """Return posterior means and optional standard deviations or full covariance."""
        from scipy.linalg import solve_triangular
        from .spatial import cdist

        check_is_fitted(self)
        if return_std and return_cov:
            raise ValueError("choose return_std or return_cov")
        x = validate_data(self, X, reset=False)
        scale = -0.5 / self.kernel_.length_scale**2
        cross = np.exp(scale * cdist(x, self.X_train_, "sqeuclidean").astype(float))
        mean = self._y_train_mean + self._y_train_std * (cross @ self.alpha_)
        if not (return_std or return_cov):
            return mean
        v = solve_triangular(self.L_, cross.T, lower=True)
        if return_cov:
            return mean, (self.kernel_(x) - v.T @ v) * self._y_train_std**2
        return mean, np.sqrt(np.maximum(0, 1 - (v * v).sum(axis=0))) * self._y_train_std


class StandardScaler(preprocessing.StandardScaler):
    """Fit feature moments on the CPU and standardise dense rows on Metal."""

    def transform(self, X, copy=None):
        """Return a new float32 matrix, regardless of the copy hint."""
        x = _features(self, X)
        if self.with_mean:
            x = x - tensor(self.mean_)
        if self.with_std:
            x = x / tensor(self.scale_)
        return _result(x)


class MinMaxScaler(preprocessing.MinMaxScaler):
    """Learn feature ranges on the CPU and apply them on Metal."""

    def transform(self, X):
        """Rescale dense features and optionally clip to the training range."""
        y = _result(_features(self, X) * tensor(self.scale_) + tensor(self.min_))
        return np.clip(y, *self.feature_range) if self.clip else y


class Normalizer(preprocessing.Normalizer):
    """Normalise dense rows on Metal with the L2 norm."""

    def __init__(self):
        super().__init__(norm="l2")

    def transform(self, X, copy=None):
        """Return unit-length rows, preserving all-zero rows."""
        x = _features(self, X)
        norms = sqrt(squared_sum(x, 1, keepdims=True))
        return _result(x / where(norms > 0, norms, 1.0))


def classification_metrics(y_true, y_pred, *, average="weighted"):
    """Return host accuracy, precision, recall, F1 and the confusion matrix."""
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )
    return dict(
        accuracy=metrics.accuracy_score(y_true, y_pred),
        precision=precision,
        recall=recall,
        f1=f1,
        confusion_matrix=metrics.confusion_matrix(y_true, y_pred),
    )


def regression_metrics(y_true, y_pred):
    """Return host MSE, MAE and R-squared for one or more targets."""
    return dict(
        mse=metrics.mean_squared_error(y_true, y_pred),
        mae=metrics.mean_absolute_error(y_true, y_pred),
        r2=metrics.r2_score(y_true, y_pred),
    )


def _linear_scores(model, X):
    x = _features(model, X)
    return _result(x @ tensor(np.atleast_2d(model.coef_).T)) + model.intercept_


def fit_resident(
    x, y, *, loss="squared", l2=0.0, learning_rate=0.1, steps=100, fit_intercept=True, solver="gd"
):
    """Train dense linear, ridge or binary logistic weights on Metal. Return (features + bias, targets)."""
    from ._core.arrays import concatenate
    from ._core.creation import full, ones, zeros
    from ._core.tensor import Tensor
    from .optimize import conjugate_gradient, gradient_descent

    if not isinstance(x, Tensor) or not isinstance(y, Tensor):
        raise TypeError("expected resident float32 training data")
    if x.ndim != 2 or y.ndim not in (1, 2) or x.shape[0] != y.shape[0]:
        raise ValueError("expected features and targets with matching sample counts")
    if loss not in ("squared", "logistic") or not 0 <= l2 <= np.finfo(np.float32).max:
        raise ValueError("expected squared or logistic loss and nonnegative finite l2")
    if solver not in ("gd", "cg") or (solver == "cg" and loss != "squared"):
        raise ValueError("expected gd, or cg for squared loss")
    n, d = x.shape
    targets = y.reshape(n, y.size // n)
    penalty = full((d, 1), l2)
    if fit_intercept:
        x = concatenate([x, ones((n, 1))], axis=1)
        penalty = concatenate([penalty, zeros((1, 1))])

    # Reuse XᵀX and Xᵀy for tall problems instead of rereading X every step.
    gram = loss == "squared" and n >= 4 * x.shape[1] and x.shape[1] <= 2048
    if gram:
        targets = x.view().T @ targets
        x = x.view().T @ x

    if solver == "cg":
        from operator import index
        from ._capi.learning import ridge_cg

        steps = index(steps)
        if not 1 <= steps < 2**31:
            raise ValueError("expected positive int32 steps")
        if gram and x.shape[1] <= 256:
            result = Tensor(targets.shape)
            ridge_cg(
                *targets.shape,
                steps,
                x._buffer(),
                targets._buffer(),
                penalty._buffer(),
                result._buffer(),
            )
            return result

        def product(w, design, decay):
            image = design @ w
            return (image if gram else design.T @ image) + w * decay

        rhs = targets if gram else x.view().T @ targets
        return conjugate_gradient(product, rhs, x, penalty, steps=steps)

    def gradient(w, design, truth, decay):
        scores = design @ w
        if loss == "logistic":
            # Form 1/(1+exp(-s)) without overflowing for large negative scores.
            scores = ((scores - abs(scores)) * 0.5).exp() / ((-abs(scores)).exp() + 1)
        residual = scores - truth
        direction = residual if gram else design.T @ residual
        return (direction + w * decay) / n

    return gradient_descent(
        gradient,
        zeros((x.shape[1], targets.shape[1])),
        x,
        targets,
        penalty,
        learning_rate=learning_rate,
        steps=steps,
    )


class _LinearPrediction:
    def predict(self, X):
        """Return one prediction per row and output."""
        y = _linear_scores(self, X)
        return y[:, 0] if self.coef_.ndim == 1 else y


class LinearRegression(_LinearPrediction, linear_model.LinearRegression):
    """Ordinary least squares with dense Metal prediction."""

    def fit_metal(self, X, y):
        """Host QR and least squares with the Q-transpose target product on Metal."""
        return fit_linear(self, X, y, 0.0)


class Ridge(_LinearPrediction, linear_model.Ridge):
    """Regularised least squares with dense Metal prediction."""

    def fit_metal(self, X, y):
        """Compute regularised normal products on Metal and solve on the host."""
        return fit_linear(self, X, y, self.alpha)


class LogisticRegression(linear_model.LogisticRegression):
    """Binary or multiclass logistic regression with Metal decision scores."""

    def fit_metal(self, X, y, *, l2=1.0):
        """Fit binary or multinomial log loss with Metal products and host L-BFGS.

        The explicit l2 coefficient applies to the summed loss, excluding the
        intercept. Only fit_intercept, max_iter and tol affect this training path.
        """
        return fit_logistic(self, X, y, l2)

    def decision_function(self, X):
        """Compute the fitted linear scores before probability calibration."""
        y = _linear_scores(self, X)
        return y[:, 0] if y.shape[1] == 1 else y


class _Projection:
    def transform(self, X):
        """Project centred rows on Metal, including optional whitening."""
        x = _features(self, X) - tensor(self.mean_)
        y = x @ tensor(self.components_.T)
        if self.whiten:
            scale = np.maximum(np.sqrt(self.explained_variance_), np.finfo(np.float32).eps)
            y = y / tensor(scale)
        return _result(y)


class PCA(_Projection, decomposition.PCA):
    """Host principal components with Metal projection of dense observations."""

    def fit_transform(self, X, y=None):
        """Fit and project training rows without overwriting the source."""
        return self.fit(X if self.copy else X.copy(), y).transform(X)


class IncrementalPCA(_Projection, decomposition.IncrementalPCA):
    """Learn components in host batches with partial_fit, then project on Metal."""


class GaussianRandomProjection(random_projection.GaussianRandomProjection):
    """Seeded Gaussian projection with a dense Metal product."""

    def transform(self, X):
        """Project rows using the fitted random basis."""
        return _result(_features(self, X) @ tensor(self.components_.T))


class KernelPCA(decomposition.KernelPCA):
    """Kernel PCA with a Metal RBF kernel and host eigensolver."""

    def __init__(self, n_components=None, *, gamma=None, random_state=None):
        super().__init__(
            n_components=n_components, kernel="rbf", gamma=gamma, random_state=random_state
        )

    def _get_kernel(self, X, Y=None):
        from .spatial import cdist

        d = cdist(X, X if Y is None else Y, "sqeuclidean")
        return np.exp(-self.gamma_ * d.astype(np.float64))


def randomized_svd(x, n_components, *, oversamples=10, n_iter=2, random_state=None):
    """Metal range products, reorthogonalised host QR and a small host SVD."""
    from operator import index

    a = real_array(x)
    k, extra, iterations = map(index, (n_components, oversamples, n_iter))
    if a.ndim != 2 or not 1 <= k <= min(a.shape) or min(extra, iterations) < 0:
        raise ValueError("invalid matrix, component count, oversampling or iteration count")
    require_finite(a, "x")
    rng = np.random.default_rng(random_state)
    width = min(k + extra, *a.shape)
    matrix = tensor(a)
    transposed = matrix.view().T

    def basis(product):
        return tensor(tall_qr(_result(product), block_rows=max(4096, width))[0])

    q = basis(matrix @ tensor(rng.standard_normal((a.shape[1], width))))
    for _ in range(iterations):
        q = basis(matrix @ basis(transposed @ q))
    u, s, vt = np.linalg.svd(_result(q.view().T @ matrix), full_matrices=False)
    return _result(q @ tensor(u[:, :k])), s[:k], vt[:k]


def train_test_split(*arrays, **options):
    """Split paired host arrays with scikit-learn's shuffling and stratification rules."""
    from sklearn.model_selection import train_test_split as split

    return split(*arrays, **options)
