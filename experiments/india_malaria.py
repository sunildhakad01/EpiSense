"""Trial: the same comparison on malaria in 639 districts across India.

Not used by the app; see README, "All-India trial". Downloads the open HMIS panel by Ali,
Venkatesh and Ahmed (CC BY 4.0, https://doi.org/10.5281/zenodo.23525577).

Run from the repository root: python -m experiments.india_malaria
"""
import hashlib
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pandas as pd
import xgboost as xgb

from episense.metrics import score
from episense.model import FEATURES, SEED, make_features, predict_cases

URL = ("https://zenodo.org/api/records/23525577/files/"
       "malaria-climate-india_repository.zip/content")
MD5 = "d3266d1e85952b0033d687bbf53ebed4"
CSV = "malaria-climate-india/data/malaria_climate_district_month_panel_2017_2022.csv"
TUNE, TEST = ("2019-04", "2020-03"), ("2020-04", "2021-03")


def load() -> pd.DataFrame:
    blob = urllib.request.urlopen(URL, timeout=120).read()
    if hashlib.md5(blob).hexdigest() != MD5:
        raise ValueError("The download does not match the published checksum")
    raw = pd.read_csv(zipfile.ZipFile(io.BytesIO(blob)).open(CSV))
    raw["month"] = pd.PeriodIndex(
        raw["year"].astype(str) + "-" + raw["month"].astype(str).str.zfill(2), freq="M")
    raw["district"] = raw["DISTRICT"] + ", " + raw["ST_NM"]
    # As the authors advise, months with no tests count as missing, not as zero cases.
    raw["cases"] = raw["pos"].where(raw["tests"] > 0)
    # Reporting is complete only to March 2021.
    return raw.loc[raw["month"] <= TEST[1], ["district", "month", "cases"]]


def walk_forward(rows, first, last, depth, child, rounds) -> pd.DataFrame:
    """Like episense.model.walk_forward, but tolerates missing months."""
    known = rows[["lag_0", "lag_3", "target_log_cases"]].notna().all(axis=1)
    params = {"objective": "reg:squarederror", "tree_method": "hist", "subsample": 0.8,
              "colsample_bytree": 0.8, "seed": SEED, "nthread": 1, "eta": 0.03,
              "max_depth": depth, "min_child_weight": child}
    parts = []
    for month in pd.period_range(first, last, freq="M"):
        train = rows[known & (rows["target_month"] < month)]
        test = rows[(rows["target_month"] == month) & rows["actual"].notna()
                    & rows["cases_now"].notna()]
        label = train["target_log_cases"] - train["lag_0"]
        model = xgb.train(params, xgb.DMatrix(train[FEATURES], label=label), rounds)
        parts.append(pd.DataFrame({
            "district": test["district"], "month": month, "actual": test["actual"],
            "last_month": test["cases_now"], "xgboost": predict_cases(model, test)}))
    return pd.concat(parts, ignore_index=True)


def main():
    rows = make_features(load())

    def tune(setting):
        pred = walk_forward(rows, *TUNE, *setting)
        ours, base = score(pred.actual, pred.xgboost), score(pred.actual, pred.last_month)
        return (ours["RMSE"] / base["RMSE"] + ours["MAPE"] / base["MAPE"]) / 2, setting

    with ThreadPoolExecutor(4) as pool:
        best = min(pool.map(tune, product([1, 2, 4, 6], [5, 20], [50, 100, 200])))[1]
    pred = walk_forward(rows, *TEST, *best)
    print("Settings (depth, min_child_weight, rounds):", best)

    gwalior = pred["district"] == "Gwalior, Madhya Pradesh"
    for name, part in {"All districts": pred, "Without Gwalior": pred[~gwalior]}.items():
        print(f"\n{name}: {len(part)} forecasts, {(part.actual == 0).sum()} with zero cases")
        print(pd.DataFrame({m: score(part.actual, part[m]) for m in ["last_month", "xgboost"]})
              .T[["RMSE", "MAPE", "MAE"]].round(1).to_string())


if __name__ == "__main__":
    main()
