"""ModelCore: transparent NumPy implementations of three foundational estimators.

No scikit-learn estimator is used here. The benchmark uses scikit-learn only
for splitting, metrics and independent reference implementations.
"""
from __future__ import annotations

import numpy as np


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("X must be a non-empty two-dimensional matrix")
    return x


def _finite_matrix(x):
    x = _matrix(x)
    if not np.isfinite(x).all():
        raise ValueError("X must be finite; fit a training-only preprocessor first")
    return x


def _target(y, n):
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("y must be a one-dimensional target matching X")
    return y


def _numeric_target(y, n):
    y = _target(y, n).astype(float)
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    return y


class Standardizer:
    """Training-fitted median imputation and population standardization."""

    def fit(self, X):
        X = _matrix(X)
        finite = np.where(np.isfinite(X), X, np.nan)
        self.n_features_in_ = X.shape[1]
        self.median_ = np.array([np.nanmedian(col) if np.isfinite(col).any() else 0.0
                                 for col in finite.T])
        filled = np.where(np.isfinite(X), X, self.median_)
        self.mean_ = filled.mean(axis=0)
        self.scale_ = filled.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        if not hasattr(self, "median_"):
            raise RuntimeError("fit the Standardizer before transform")
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("feature count differs from the training matrix")
        filled = np.where(np.isfinite(X), X, self.median_)
        return (filled - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class KNNClassifier:
    """Euclidean KNN with stable distance ordering and deterministic class ties."""

    def __init__(self, k=5, batch_size=256):
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.k, self.batch_size = int(k), int(batch_size)

    def fit(self, X, y):
        X = _finite_matrix(X)
        y = _target(y, len(X))
        if self.k > len(X):
            raise ValueError("k exceeds training sample count")
        self.X_ = X.copy()
        self.classes_, self.y_index_ = np.unique(y, return_inverse=True)
        return self

    def predict_proba(self, X):
        if not hasattr(self, "X_"):
            raise RuntimeError("fit KNN before prediction")
        X = _finite_matrix(X)
        if X.shape[1] != self.X_.shape[1]:
            raise ValueError("feature count differs from training data")
        out = np.empty((len(X), len(self.classes_)))
        norm_train = np.sum(self.X_**2, axis=1)
        for i in range(0, len(X), self.batch_size):
            block = X[i:i+self.batch_size]
            # Squared Euclidean distances, clipped against small roundoff errors.
            d2 = np.maximum(np.sum(block**2, axis=1)[:, None] + norm_train
                            - 2 * block @ self.X_.T, 0)
            nearest = np.argsort(d2, axis=1, kind="stable")[:, :self.k]
            votes = self.y_index_[nearest]
            out[i:i+len(block)] = np.stack([
                np.bincount(row, minlength=len(self.classes_)) / self.k for row in votes
            ])
        return out

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def sigmoid(z):
    """Stable sigmoid for large positive or negative logits."""
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -z))


def linear_loss_grad(theta, X, y, l2):
    """Half mean squared error + L2; intercept is never penalized."""
    residual = X @ theta[1:] + theta[0] - y
    loss = .5 * np.mean(residual**2) + .5 * l2 * np.dot(theta[1:], theta[1:])
    grad = np.r_[residual.mean(), X.T @ residual / len(y) + l2 * theta[1:]]
    return float(loss), grad


def logistic_loss_grad(theta, X, y, l2):
    """Mean binary negative log-likelihood + L2, using stable softplus."""
    z = X @ theta[1:] + theta[0]
    residual = sigmoid(z) - y
    loss = np.mean(np.logaddexp(0.0, z) - y*z) + .5*l2*np.dot(theta[1:], theta[1:])
    grad = np.r_[residual.mean(), X.T @ residual / len(y) + l2 * theta[1:]]
    return float(loss), grad


def gradient_descent(objective, theta, *, max_iter=2000, tol=1e-7, initial_step=1.0):
    """Batch gradient descent with Armijo backtracking and convergence diagnostics.

    Moving in the negative gradient direction guarantees descent for sufficiently
    small steps. Backtracking avoids relying on an arbitrary fixed learning rate.
    """
    if max_iter < 1 or tol <= 0 or initial_step <= 0:
        raise ValueError("invalid optimization controls")
    theta = np.asarray(theta, dtype=float).copy()
    loss, grad = objective(theta)
    if not np.isfinite(loss) or not np.isfinite(grad).all():
        raise ValueError("initial objective is not finite")
    history = [loss]
    step = initial_step
    reason = "max_iter"
    for _ in range(max_iter):
        norm = np.linalg.norm(grad)
        if norm <= tol:
            reason = "gradient_tolerance"
            break
        step *= 1.25  # cautiously expand the previous successful step
        for _backtrack in range(60):
            candidate = theta - step * grad
            new_loss, new_grad = objective(candidate)
            if (np.isfinite(new_loss) and np.isfinite(new_grad).all()
                    and new_loss <= loss - 1e-4 * step * norm**2):
                break
            step *= .5
        else:
            reason = "line_search_stalled"
            break
        theta, loss, grad = candidate, new_loss, new_grad
        history.append(loss)
    norm = float(np.linalg.norm(grad))
    if norm <= tol:
        reason = "gradient_tolerance"
    return theta, np.array(history), {"iterations": len(history)-1,
                                     "gradient_norm": norm, "stop_reason": reason,
                                     "converged": reason == "gradient_tolerance"}


class _GradientModel:
    def __init__(self, l2=.01, max_iter=2000, tol=1e-7):
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and nonnegative")
        self.l2, self.max_iter, self.tol = float(l2), max_iter, tol

    def _fit(self, X, y, loss_fn, initial_intercept):
        theta = np.zeros(X.shape[1]+1)
        theta[0] = initial_intercept
        theta, self.loss_history_, self.optimization_ = gradient_descent(
            lambda w: loss_fn(w, X, y, self.l2), theta,
            max_iter=self.max_iter, tol=self.tol,
        )
        self.intercept_, self.coef_ = float(theta[0]), theta[1:]
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit the model before prediction")
        X = _finite_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("feature count differs from training data")
        return X @ self.coef_ + self.intercept_


class LinearRegressor(_GradientModel):
    """Multivariate ridge regression, optimized entirely with NumPy."""

    def fit(self, X, y):
        X = _finite_matrix(X)
        y = _numeric_target(y, len(X))
        return self._fit(X, y, linear_loss_grad, float(y.mean()))

    def predict(self, X):
        return self.decision_function(X)


class LogisticClassifier(_GradientModel):
    """Binary L2 logistic regression with explicit probabilities and log loss."""

    def fit(self, X, y):
        X = _finite_matrix(X)
        y = _numeric_target(y, len(X))
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("binary logistic regression requires both labels 0 and 1")
        prevalence = y.mean()
        return self._fit(X, y, logistic_loss_grad, float(np.log(prevalence/(1-prevalence))))

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1-p, p])

    def predict(self, X, threshold=.5):
        if not 0 < threshold < 1:
            raise ValueError("threshold must be strictly between 0 and 1")
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
