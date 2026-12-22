"""Score every model on the held-out window and save the results the app shows."""
from pathlib import Path

import pandas as pd

from .data import load_monthly
from .metrics import MODELS, score, score_models
from .model import make_features, walk_forward

# Set before any model was scored: the district file agrees with the official national
# totals in this window, but not in 2021-2023 (see README, "Data quality").
FIRST, LAST = "2024-01", "2026-08"
RESULTS = Path(__file__).resolve().parent.parent / "results"


def by_district(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for district, g in pred.groupby("district"):
        base, ours = score(g.actual, g.last_month), score(g.actual, g.xgboost)
        rows.append({
            "district": district, "mean_cases": g.actual.mean(),
            "rmse_last_month": base["RMSE"], "rmse_xgboost": ours["RMSE"],
            "mape_last_month": base["MAPE"], "mape_xgboost": ours["MAPE"],
        })
    return pd.DataFrame(rows).sort_values("mean_cases", ascending=False, ignore_index=True)


def main():
    pred = walk_forward(make_features(load_monthly()), FIRST, LAST)
    overall, districts = score_models(pred), by_district(pred)
    RESULTS.mkdir(exist_ok=True)
    pred.round({m: 2 for m in ["actual", *MODELS]}).to_csv(RESULTS / "predictions.csv", index=False)
    overall.rename_axis("model").round(3).to_csv(RESULTS / "metrics.csv")
    districts.round(2).to_csv(RESULTS / "metrics_by_district.csv", index=False)

    show = overall.rename(index=MODELS).round(1)
    print(f"All districts, {FIRST} to {LAST}\n{show.to_string()}\n")
    print("Without months that contain an estimated week")
    print(score_models(pred[~pred.estimated]).rename(index=MODELS).round(1).to_string(), "\n")
    print("By year")
    for year, g in pred.groupby(pred.month.dt.year):
        print(year, score_models(g)[["RMSE", "MAPE"]].round(1).to_dict("index"))
    for metric in ["rmse", "mape"]:
        wins = (districts[f"{metric}_xgboost"] < districts[f"{metric}_last_month"]).sum()
        print(f"XGBoost has lower {metric.upper()} in {wins} of {len(districts)} districts")


if __name__ == "__main__":
    main()
