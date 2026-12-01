"""TP4 — Linear regression by ordinary least squares (OLS)."""

import math

import numpy as np


def ols_simple(x, y):
    """Y = aX + b.   a = cov(X, Y) / var(X),   b = mean(Y) - a × mean(X)."""
    x_mean = x.mean()
    y_mean = y.mean()
    x_centered = x - x_mean
    y_centered = y - y_mean
    cross_product_sum = np.sum(x_centered * y_centered)
    squared_x_sum = np.sum(x_centered ** 2)

    if squared_x_sum > 0:
        slope = cross_product_sum / squared_x_sum
    else:
        slope = 0.0  # A constant feature predicts the mean.
    intercept = y_mean - slope * x_mean
    return float(slope), float(intercept)


def ols_multiple(X, y):
    """Fit Y = b0 + b1·X1 + ... + bn·Xn by least squares.

    Solve with the design matrix directly to preserve precision when
    features are strongly correlated or have very different scales.
    """
    intercept_column = np.ones(len(X))
    design_matrix = np.column_stack([intercept_column, X])
    coefficients, _, _, _ = np.linalg.lstsq(design_matrix, y, rcond=None)
    intercept = float(coefficients[0])
    feature_coefficients = coefficients[1:]
    return intercept, feature_coefficients


def regression_metrics(y, y_hat):
    """MAE, MSE, RMSE and R² = 1 - SS_res / SS_tot."""
    residuals = y - y_hat
    absolute_errors = np.abs(residuals)
    squared_errors = residuals ** 2
    mae = absolute_errors.mean()
    mse = squared_errors.mean()
    rmse = math.sqrt(mse)

    residual_sum_of_squares = squared_errors.sum()
    deviations_from_mean = y - y.mean()
    total_sum_of_squares = np.sum(deviations_from_mean ** 2)
    if total_sum_of_squares > 0:
        unexplained_fraction = residual_sum_of_squares / total_sum_of_squares
        r2 = 1 - unexplained_fraction
    else:
        r2 = 0.0

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R²": float(r2),
    }
