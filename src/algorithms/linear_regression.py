"""TP4 — Linear regression by ordinary least squares (OLS)."""

import numpy as np


def ols_simple(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit Y = aX + b.   a = cov(X, Y) / var(X),   b = mean(Y) - a · mean(X)."""
    a = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    b = y.mean() - a * x.mean()
    return float(a), float(b)


def ols_multiple(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit Y = b0 + b1·X1 + … + bn·Xn.   β = (XᵀX)⁻¹ Xᵀy.

    A column of 1s is added so that b0 (the intercept) is learned too.
    lstsq solves the same equations but stays stable when XᵀX is nearly
    singular (strongly correlated variables).
    """
    A = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    intercept, coefficients = beta[0], beta[1:]
    return float(intercept), coefficients


def regression_metrics(y: np.ndarray, y_hat: np.ndarray) -> dict:
    """MAE, MSE, RMSE and R² = 1 - SS_res / SS_tot."""
    err = y - y_hat
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"MAE": mae, "MSE": mse, "RMSE": mse**0.5, "R²": r2}
