"""RMSE, MAPE and MAE."""
import numpy as np
import pandas as pd

MODELS = {
    "last_month": "Last month (baseline)",
    "last_month_adjusted": "Last month, adjusted for 4- or 5-week months",
    "last_year": "Same month last year",
    "xgboost": "XGBoost",
}


def score(actual, predicted) -> dict:
    """MAPE is undefined when the actual is 0, so those rows are left out of it only."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    nonzero = actual > 0
    mape = 100 * np.mean(np.abs(error[nonzero]) / actual[nonzero]) if nonzero.any() else np.nan
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE": float(mape),
        "MAE": float(np.mean(np.abs(error))),
        "n": len(actual),
        "n_mape": int(nonzero.sum()),
    }


def score_models(predictions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {name: score(predictions["actual"], predictions[name]) for name in MODELS}
    ).T
