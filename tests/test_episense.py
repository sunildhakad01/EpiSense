import numpy as np
import pandas as pd
import pytest

from episense.data import load_monthly
from episense.metrics import score, score_models
from episense.model import FEATURES, make_features, walk_forward


@pytest.fixture(scope="module")
def panel():
    return load_monthly()


def test_panel_is_complete(panel):
    assert panel["district"].nunique() == 14
    assert panel["month"].min() == pd.Period("2016-01")
    assert panel["month"].max() == pd.Period("2025-12")
    assert len(panel) == 14 * 120


def test_yearly_totals_match_the_national_programme(panel):
    """Kerala totals published by NCVBDC, as compiled by OpenDengue V1.4."""
    totals = panel.groupby(panel["month"].dt.year)["cases"].sum()
    for year, official in {2018: 4083, 2019: 4652, 2021: 3251, 2022: 4432, 2024: 20674}.items():
        assert totals[year] == pytest.approx(official, rel=0.01)


def test_missing_month_is_rejected(tmp_path):
    rows = pd.DataFrame({"month": ["2020-01", "2020-02", "2020-03"] * 2,
                         "district": ["A"] * 3 + ["B"] * 3, "cases": range(6)})
    rows.drop(index=1).to_csv(tmp_path / "gap.csv", index=False)
    with pytest.raises(ValueError, match="A has missing"):
        load_monthly(tmp_path / "gap.csv")


def test_features_do_not_use_the_future(panel):
    cut = pd.Period("2024-06")
    changed = panel.copy()
    changed.loc[changed["month"] > cut, "cases"] *= 50
    before, after = make_features(panel), make_features(changed)
    known = before["origin"] <= cut
    pd.testing.assert_frame_equal(before.loc[known, FEATURES], after.loc[known, FEATURES])


def test_walk_forward_does_not_use_the_target_month(panel):
    month = pd.Period("2024-06")
    changed = panel.copy()
    changed.loc[changed["month"] >= month, "cases"] *= 50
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
