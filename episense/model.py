"""Features, baselines and the XGBoost model.

Every row is an *origin* month t for one district. Features use data up to and including
t only; the target is month t+1.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

LAGS = [0, 1, 2, 3, 5, 11]
SEED = 7

# Chosen by `python -m episense.tune` on 2021-2023 only. See results/tuning.csv.
PARAMS = {"max_depth": 1, "eta": 0.03, "min_child_weight": 5}
ROUNDS = 100


def make_features(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per district and origin month, including the latest (its target is NaN)."""
    df = panel.sort_values(["district", "month"], ignore_index=True).copy()
    df["log_cases"] = np.log1p(df["cases"])
    state = df.groupby("month")["cases"].sum().pipe(np.log1p)
    by = df.groupby("district", sort=False)

    out = pd.DataFrame({"district": df["district"], "origin": df["month"]})
    out["target_month"] = out["origin"] + 1

    now = df["log_cases"]
    for lag in LAGS:
        out[f"lag_{lag}"] = by["log_cases"].shift(lag)
    out["change_1"] = now - out["lag_1"]
    out["change_3"] = now - out["lag_3"]
    out["mean_3"] = by["log_cases"].transform(lambda s: s.rolling(3).mean())
    out["mean_12"] = by["log_cases"].transform(lambda s: s.rolling(12).mean())

    # Usual change from this calendar month to the next, from past years only.
    step = by["log_cases"].shift(-1) - now
    out["usual_step"] = (
        step.groupby([df["district"], df["month"].dt.month])
        .transform(lambda s: s.shift(1).expanding().mean())
    )
    out["state_now"] = df["month"].map(state)
    out["state_change"] = df["month"].map(state.diff())

    angle = 2 * np.pi * out["target_month"].dt.month / 12
    out["month_sin"], out["month_cos"] = np.sin(angle), np.cos(angle)
    out["district_code"] = df["district"].astype("category").cat.codes

    # Known at the origin: what the baselines need.
    out["cases_now"] = df["cases"]
    out["cases_last_year"] = by["cases"].shift(11)
    # The outcome.
    out["target_log_cases"] = by["log_cases"].shift(-1)
    out["actual"] = by["cases"].shift(-1)
    return out


FEATURES = [f"lag_{k}" for k in LAGS] + [
    "change_1", "change_3", "mean_3", "mean_12", "usual_step",
    "state_now", "state_change", "month_sin", "month_cos", "district_code",
]


def fit(rows: pd.DataFrame, params=None, rounds=ROUNDS) -> xgb.Booster:
    """Train on the change in log cases, so predicting 0 equals the baseline."""
    rows = rows.dropna(subset=["target_log_cases", "lag_11"])
    label = rows["target_log_cases"] - rows["lag_0"]
    settings = {
        "objective": "reg:squarederror", "tree_method": "hist", "subsample": 0.8,
        "colsample_bytree": 0.8, "seed": SEED, **(params or PARAMS),
    }
    return xgb.train(settings, xgb.DMatrix(rows[FEATURES], label=label), rounds)


def predict_cases(model: xgb.Booster, rows: pd.DataFrame) -> np.ndarray:
    change = model.predict(xgb.DMatrix(rows[FEATURES]))
    return np.expm1(rows["lag_0"].to_numpy() + change).clip(min=0)


def walk_forward(features, first, last, params=None, rounds=ROUNDS) -> pd.DataFrame:
    """Predict each month from `first` to `last`, retraining on earlier months every time."""
    parts = []
    for month in pd.period_range(first, last, freq="M"):
        # target_month < month means every training outcome was known at the origin.
        train = features[features["target_month"] < month]
        test = features[features["target_month"] == month]
        model = fit(train, params, rounds)
        parts.append(pd.DataFrame({
            "district": test["district"],
            "month": month,
            "actual": test["actual"],
            "last_month": test["cases_now"],
            "last_year": test["cases_last_year"],
            "xgboost": predict_cases(model, test),
        }))
    return pd.concat(parts, ignore_index=True)
