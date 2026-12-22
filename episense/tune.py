"""Pick XGBoost settings on 2021-2023. The 2024-2025 test window is never read here."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

from .data import load_monthly
from .metrics import score
from .model import make_features, walk_forward

FIRST, LAST = "2021-01", "2023-12"


def main():
    panel = load_monthly()
    features = make_features(panel[panel["month"] <= LAST])

    def run(combo):
        depth, eta, child, rounds = combo
        params = {"max_depth": depth, "eta": eta, "min_child_weight": child, "nthread": 1}
        pred = walk_forward(features, FIRST, LAST, params, rounds)
        ours, base = score(pred.actual, pred.xgboost), score(pred.actual, pred.last_month)
        return {
            "max_depth": depth, "eta": eta, "min_child_weight": child, "rounds": rounds,
            "RMSE": ours["RMSE"], "MAPE": ours["MAPE"],
            # Average of the two ratios to the baseline: neither metric dominates.
            "score": (ours["RMSE"] / base["RMSE"] + ours["MAPE"] / base["MAPE"]) / 2,
        }

    grid = list(product([1, 2, 3, 4], [0.03], [5, 20], [25, 50, 100, 200]))
    with ThreadPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(run, grid)).sort_values("score", ignore_index=True)
    out = Path(__file__).resolve().parent.parent / "results" / "tuning.csv"
    table.round(4).to_csv(out, index=False)
    print(table.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
