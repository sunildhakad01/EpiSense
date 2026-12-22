import numpy as np
import pandas as pd
import pytest

from episense.data import broken_weeks, load_monthly, load_weekly, to_monthly, weeks_in_month
from episense.metrics import score, score_models
from episense.model import FEATURES, make_features, walk_forward


@pytest.fixture(scope="module")
def panel():
    return load_monthly()


def test_panel_is_complete(panel):
    assert panel["district"].nunique() == 26
    assert panel["month"].min() == pd.Period("2007-01")
    assert panel["month"].max() == pd.Period("2026-08")  # September 2026 is partial
    assert len(panel) == 26 * panel["month"].nunique()
    assert panel["weeks"].isin([4, 5]).all()
    assert (panel["cases"] >= 0).all()


def test_monthly_totals_match_weekly_file(panel):
    weekly = load_weekly()
    expected = weekly["Colombo"].groupby(weekly.index.to_period("M")).sum()
    got = panel[(panel["district"] == "Colombo") & ~panel["estimated"]].set_index("month")["cases"]
    np.testing.assert_allclose(got, expected.loc[got.index])


def test_repeated_week_is_replaced_by_the_mean_of_the_others():
    ends = pd.date_range("2020-01-03", "2020-03-27", freq="7D")
    weekly = pd.DataFrame({"A": range(10, 10 + len(ends)), "B": range(20, 20 + len(ends))}, index=ends)
    weekly = weekly.astype(float)
    weekly.loc["2020-02-14"] = weekly.loc["2020-02-07"]
    assert broken_weeks(weekly).to_dict() == {pd.Timestamp("2020-02-14"): "repeat"}
    monthly = to_monthly(weekly).set_index(["district", "month"])
    feb = monthly.loc[("A", pd.Period("2020-02"))]
    others = weekly.loc[["2020-02-07", "2020-02-21", "2020-02-28"], "A"]
    assert feb["estimated"] and feb["cases"] == pytest.approx(others.mean() * 4)


def test_weeks_in_month_matches_history(panel):
    weekly = load_weekly()
    assert weeks_in_month(weekly, pd.Period("2026-08")) == 5
    assert weeks_in_month(weekly, pd.Period("2026-09")) == 4


def test_features_do_not_use_the_future(panel):
    cut = pd.Period("2024-06")
    changed = panel.copy()
    changed.loc[changed["month"] > cut, ["rate", "cases"]] *= 50
    before, after = make_features(panel), make_features(changed)
    known = before["origin"] <= cut
    pd.testing.assert_frame_equal(before.loc[known, FEATURES], after.loc[known, FEATURES])


def test_walk_forward_does_not_use_the_target_month(panel):
    month = pd.Period("2024-06")
    changed = panel.copy()
    changed.loc[changed["month"] >= month, ["rate", "cases"]] *= 50
    a = walk_forward(make_features(panel), month, month)
    b = walk_forward(make_features(changed), month, month)
    np.testing.assert_allclose(a["xgboost"], b["xgboost"])
    assert not np.allclose(a["actual"], b["actual"])


def test_baselines_are_what_they_say(panel):
    pred = walk_forward(make_features(panel), "2024-06", "2024-06").set_index("district")
    cases = panel.pivot(index="month", columns="district", values="cases")
    np.testing.assert_allclose(pred["last_month"], cases.loc["2024-05", pred.index])
    np.testing.assert_allclose(pred["last_year"], cases.loc["2023-06", pred.index])


def test_score():
    s = score([10, 0, 20], [12, 3, 10])
    assert s["RMSE"] == pytest.approx(np.sqrt((4 + 9 + 100) / 3))
    assert s["MAPE"] == pytest.approx((20 + 50) / 2)  # the zero month is left out
    assert (s["n"], s["n_mape"]) == (3, 2)


def test_saved_metrics_match_saved_predictions():
    pred = pd.read_csv("results/predictions.csv")
    saved = pd.read_csv("results/metrics.csv", index_col="model")
    pd.testing.assert_frame_equal(score_models(pred), saved, atol=0.01, check_names=False)
