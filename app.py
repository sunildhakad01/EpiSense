"""EpiSense: one-month-ahead dengue forecasts for Kerala's 14 districts."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from episense.data import load_monthly
from episense.metrics import MODELS, score_models
from episense.model import fit, make_features, predict_cases

RESULTS = Path(__file__).parent / "results"

st.set_page_config(page_title="EpiSense", page_icon=":material/monitoring:", layout="wide")

DARK = st.context.theme.type == "dark"
INK = "#efefef" if DARK else "#191919"
BLUE = "#338ced" if DARK else "#257de0"
ORANGE = "#e76624" if DARK else "#f47230"
SURFACE = "#191919" if DARK else "#ffffff"


@st.cache_data
def next_month_forecast() -> tuple[pd.DataFrame, pd.DataFrame, pd.Period]:
    """Train on every complete month and forecast the one after."""
    panel = load_monthly()
    features = make_features(panel)
    target = panel["month"].max() + 1
    rows = features[features["target_month"] == target]
    forecast = pd.DataFrame({
        "district": rows["district"].to_numpy(),
        "last_month": rows["cases_now"].to_numpy(),
        "xgboost": predict_cases(fit(features), rows),
    })
    return panel, forecast, target


@st.cache_data
def load_backtest() -> pd.DataFrame:
    pred = pd.read_csv(RESULTS / "predictions.csv")
    pred["month"] = pd.PeriodIndex(pred["month"], freq="M")
    return pred


def style(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        height=380, margin=dict(l=0, r=10, t=40, b=0), hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0),
    )
    fig.update_yaxes(title="Cases per month", rangemode="tozero", tickformat=",")
    fig.update_xaxes(hoverformat="%b %Y")
    return fig


def line(name, frame, column, color, width=2, dash=None):
    return go.Scatter(
        x=frame["month"].dt.to_timestamp(), y=frame[column], name=name, mode="lines",
        line=dict(color=color, width=width, dash=dash), hovertemplate="%{y:,.0f}",
    )


panel, forecast, target = next_month_forecast()
backtest = load_backtest()
first, last = backtest["month"].min(), backtest["month"].max()
target_name = target.strftime("%B %Y")

st.title("EpiSense")
st.write(
    f"Dengue cases next month in each of Kerala's 14 districts, India. "
    f"Data runs to {panel['month'].max().strftime('%B %Y')}, so the forecast is for {target_name}."
)

names = sorted(panel["district"].unique())
district = st.selectbox("District", names, index=names.index("Thiruvananthapuram"))
history = panel[panel["district"] == district]
tested = backtest[backtest["district"] == district]
now = forecast.set_index("district").loc[district]

# Range that held the middle 80% of this district's past forecast misses.
miss = np.log1p(tested["actual"]) - np.log1p(tested["xgboost"])
low, high = np.expm1(np.log1p(now["xgboost"]) + miss.quantile([0.1, 0.9])).clip(lower=0)

a, b, c = st.columns(3)
a.metric(f"XGBoost forecast, {target_name}", f"{now['xgboost']:,.0f}")
b.metric("Likely range", f"{low:,.0f} to {high:,.0f}",
         help=f"Holds the middle 80% of this district's forecast misses, {first} to {last}.")
c.metric("Baseline: same as last month", f"{now['last_month']:,.0f}")

st.subheader(f"Monthly cases in {district}")
years = st.segmented_control(
    "Show", ["3 years", "5 years", "All"], default="3 years", label_visibility="collapsed"
)
window = {"3 years": 36, "5 years": 60}.get(years, len(history))
fig = go.Figure(line("Confirmed cases", history.tail(window), "cases", INK))
fig.add_scatter(
    x=[target.to_timestamp()], y=[now["xgboost"]], name="XGBoost forecast", mode="markers",
    marker=dict(color=BLUE, size=11, line=dict(color=SURFACE, width=2)),
    error_y=dict(type="data", symmetric=False, array=[high - now["xgboost"]],
                 arrayminus=[now["xgboost"] - low], color=BLUE, thickness=2),
    hovertemplate="%{y:,.0f}",
)
fig.add_scatter(
    x=[target.to_timestamp()], y=[now["last_month"]], name="Baseline", mode="markers",
    marker=dict(color=ORANGE, size=11, symbol="diamond", line=dict(color=SURFACE, width=2)),
    hovertemplate="%{y:,.0f}",
)
st.plotly_chart(style(fig), width="stretch")

st.subheader("How accurate were past forecasts?")
st.write(
    f"Each month from {first.strftime('%B %Y')} to {last.strftime('%B %Y')} was forecast using "
    "only earlier months. Lower RMSE and MAPE are better."
)
scope = st.segmented_control("Scores for", [district, "All districts"], default=district)
scores = score_models(tested if scope == district else backtest).rename(index=MODELS)
st.dataframe(
    scores[["RMSE", "MAPE", "MAE"]].rename_axis("Model"),
    column_config={
        "RMSE": st.column_config.NumberColumn("RMSE (cases)", format="%.1f"),
        "MAPE": st.column_config.NumberColumn("MAPE", format="%.1f%%"),
        "MAE": st.column_config.NumberColumn("MAE (cases)", format="%.1f"),
    },
    width="stretch",
)

fig = go.Figure([
    line("Confirmed cases", tested, "actual", INK, 2.5),
    line("XGBoost", tested, "xgboost", BLUE),
    line("Baseline: same as last month", tested, "last_month", ORANGE, dash="dot"),
])
st.plotly_chart(style(fig), width="stretch")

with st.expander("Forecasts and scores for every district"):
    table = forecast.merge(pd.read_csv(RESULTS / "metrics_by_district.csv"), on="district")
    st.dataframe(
        table[["district", "last_month", "xgboost", "rmse_last_month", "rmse_xgboost",
               "mape_last_month", "mape_xgboost"]].sort_values("xgboost", ascending=False),
        column_config={
            "district": "District",
            "last_month": st.column_config.NumberColumn("Last month", format="%.0f"),
            "xgboost": st.column_config.NumberColumn(f"Forecast, {target_name}", format="%.0f"),
            "rmse_last_month": st.column_config.NumberColumn("RMSE, baseline", format="%.1f"),
            "rmse_xgboost": st.column_config.NumberColumn("RMSE, XGBoost", format="%.1f"),
            "mape_last_month": st.column_config.NumberColumn("MAPE, baseline", format="%.1f%%"),
            "mape_xgboost": st.column_config.NumberColumn("MAPE, XGBoost", format="%.1f%%"),
        },
        hide_index=True, width="stretch",
    )

with st.expander("Limits of this forecast"):
    st.markdown(
        "- **It can miss the size of the monsoon peak.** It was too low in July 2024 and May "
        "2025, and too high in July 2025. In 2025 alone, the baseline had the lower RMSE.\n"
        "- **Only lab-confirmed cases are counted.** Suspected cases are several times higher, "
        "and changes in testing look like changes in dengue.\n"
        "- **MAPE is unstable in small districts**, where being off by ten cases can be a "
        "100% error. Use RMSE or MAE there.\n"
        "- This is a demonstration, not a tool for public health decisions."
    )

st.caption(
    "Data: confirmed dengue cases from the "
    "[Kerala Health Department dashboard](https://health.kerala.gov.in/static_disease_prevalence), "
    "via [CareGrid Sentinel](https://github.com/nikhilasds25-bit/caregrid-sentinel-kerala-disease-surveillance)."
)
