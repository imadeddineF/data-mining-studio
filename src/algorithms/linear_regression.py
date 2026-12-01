"""TP4 — Linear regression by ordinary least squares (OLS)."""

import math

import numpy as np


def ols_simple(x, y):
    """Y = aX + b.   a = cov(X, Y) / var(X),   b = mean(Y) - a × mean(X)."""
    x_mean, y_mean = x.mean(), y.mean()
    cov = np.sum((x - x_mean) * (y - y_mean))  # covariance (without dividing, it cancels)
    var = np.sum((x - x_mean) ** 2)  # variance of X (same)
    a = cov / var if var > 0 else 0.0  # a constant feature predicts the mean
    b = y_mean - a * x_mean  # intercept
    return float(a), float(b)


def ols_multiple(X, y):
    """Fit Y = b0 + b1·X1 + ... + bn·Xn by least squares.

    Solve with the design matrix directly to preserve precision when
    features are strongly correlated or have very different scales.
    """
    A = np.column_stack([np.ones(len(X)), X])  # [1, X1, X2, ...]
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(beta[0]), beta[1:]  # b0, then b1..bn


def regression_metrics(y, y_hat):
    """MAE, MSE, RMSE and R² = 1 - SS_res / SS_tot."""
    err = y - y_hat  # residuals
    mae = np.mean(np.abs(err))  # mean absolute error
    mse = np.mean(err**2)  # mean squared error
    rmse = math.sqrt(mse)  # back to the unit of Y
    ss_res = np.sum(err**2)  # what the model does not explain
    ss_tot = np.sum((y - y.mean()) ** 2)  # total variation of Y
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"MAE": float(mae), "MSE": float(mse), "RMSE": float(rmse), "R²": float(r2)}
