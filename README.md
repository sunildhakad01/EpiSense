# EpiSense

EpiSense forecasts next month's dengue cases in each of Sri Lanka's 26 health districts. It
compares XGBoost with a simple baseline, "next month equals last month".

![EpiSense showing the Colombo forecast](docs/screenshot.png)

## Results

Each month from January 2024 to August 2026 was forecast using only earlier months. That gives
832 forecasts: 26 districts over 32 months.

| Model | RMSE (cases) | MAPE | MAE (cases) |
|---|---:|---:|---:|
| Last month (baseline) | 298.6 | 59.6% | 106.9 |
| Last month, adjusted for 4- or 5-week months | 351.5 | 58.6% | 111.2 |
| Same month last year | 401.9 | 98.7% | 159.2 |
| **XGBoost** | **275.4** | **49.8%** | **90.5** |

- XGBoost has 8% lower RMSE than the baseline, and its MAPE is 10 percentage points lower.
- It has lower RMSE in 21 of 26 districts and lower MAPE in 23.
- **It does not predict outbreaks.** Cases doubled in June 2026 and peaked in July. Both models
  missed the rise and the fall. June to August 2026 dominates the RMSE: without those three
  months it is 104.1 for XGBoost and 141.5 for the baseline.
- MAPE leaves out the one district-month with zero cases, where it is undefined. It is
  also unstable in small districts: in Kilinochchi it is above 200% for both models.

Scores for each district are in [`results/metrics_by_district.csv`](results/metrics_by_district.csv).

## Run it

Needs Python 3.11 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To reproduce the results and run the tests:

```bash
python -m episense.backtest
```

```bash
pip install -r requirements-dev.txt && pytest
```

## Why Sri Lanka and not India

The public Indian data checked for this project cannot support monthly forecasts by district:

- **EpiClim** (India's IDSP outbreak reports, 2009 to 2022) lists outbreaks, not routine counts.
  Its best-covered district has dengue reports in 27 of 168 months, and a missing month means
  "no outbreak reported", not zero cases.
- **OpenDengue** has India by state and year, but not by district and month.

Sri Lanka publishes counts for every district every week, and has a similar monsoon-driven
dengue season. To use another country, produce the same weekly table in `episense/data.py`.

## How it works

1. **Monthly totals.** Each reporting week counts toward the month it ends in, so months have 4
   or 5 weeks. Splitting weeks across months would leak a few days of the future into the features.
2. **Features.** Recent case levels and changes, 3- and 12-month averages, the usual change at
   this time of year in past years, the national level and trend, the calendar month and the
   district. There is no weather data.
3. **Model.** One XGBoost model for all districts. It predicts the change in log weekly cases,
   so a prediction of zero is the week-adjusted baseline.
4. **Tuning.** Settings were chosen on 2018 to 2020 only
   ([`results/tuning.csv`](results/tuning.csv)). The 2024 to 2026 window was used only for scoring.
5. **Likely range.** The app shows the range that held the middle 80% of a district's past
   forecast misses. It rests on 32 months per district, so treat it as a rough guide.

## Data quality

- **Under-counting in 2021 to 2023.** The weekly bulletins total 31,674 cases for 2022; the
  official monthly figures in OpenDengue total 76,689. The two agree within about 7% in 2017 to
  2020 and in 2024 to 2026, which is why testing starts in 2024. The low years are still in the
  training data.
- **Five broken weeks.** Four repeat the previous week exactly in every district, and one falls
  to a tenth of its neighbours. They are replaced with the mean of the other weeks in that month,
  as is one missing week in Puttalam. This affects 53 of the 832 test rows; without them the RMSE
  is 268.2 for XGBoost and 295.8 for the baseline.
- Bulletins can be revised or arrive late, and the backtest uses the figures as later published.

This is a demonstration, not a tool for public health decisions.

## Files

| Path | What it does |
|---|---|
| `app.py` | Streamlit app |
| `episense/data.py` | Loads and cleans the weekly data, builds monthly totals |
| `episense/model.py` | Features, baselines, XGBoost and walk-forward testing |
| `episense/tune.py`, `episense/backtest.py` | Choose settings; score the models |
| `data/` | Source data and its [licence and origin](data/README.md) |
