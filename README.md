# EpiSense

EpiSense forecasts next month's dengue cases in each of Kerala's 14 districts, in India. It
compares XGBoost with a simple baseline, "next month equals last month".

**[Open the live app](https://sunildhakad01-episense-app-q7mhup.streamlit.app/)**

![EpiSense showing the Thiruvananthapuram forecast](docs/screenshot.png)

## Results

Each month from January 2024 to December 2025 was forecast using only earlier months. That gives
336 forecasts: 14 districts over 24 months.

| Model | RMSE (cases) | MAPE | MAE (cases) |
|---|---:|---:|---:|
| Last month (baseline) | 74.5 | 59.5% | 42.7 |
| Same month last year | 118.9 | 137.6% | 72.4 |
| **XGBoost** | **56.9** | **45.7%** | **32.5** |

- XGBoost has 24% lower RMSE than the baseline, and its MAPE is 14 percentage points lower.
- It has lower RMSE in 10 of 14 districts and lower MAPE in all 14.
- **The RMSE gain comes from 2024.** In 2025 the baseline had slightly lower RMSE (50.3 against
  53.3), because XGBoost forecast 2,832 cases for July and 1,785 were confirmed. XGBoost still had
  the lower MAPE in 2025 (51.6% against 63.9%).
- MAPE leaves out the two district-months with zero cases, where it is undefined. It is also
  high in small districts, where being off by a few cases is a large percentage.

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

## Data

Confirmed dengue cases by district and month, January 2016 to December 2025, from the Kerala
Health Department's public dashboard. See [`data/README.md`](data/README.md) for the exact origin.

Yearly totals were checked against the national programme's (NCVBDC) figures for Kerala, as
compiled by [OpenDengue](https://github.com/OpenDengue/master-repo):

| Year | EpiSense | NCVBDC |
|---|---:|---:|
| 2016 | 7,238 | 7,439 |
| 2017 | 21,993 | 19,994 |
| 2018 | 4,090 | 4,083 |
| 2019 | 4,651 | 4,652 |
| 2020 | 2,723 | 4,399 |
| 2021 | 3,251 | 3,251 |
| 2022 | 4,468 | 4,432 |
| 2023 | 16,766 | 17,426 |
| 2024 | 20,674 | 20,674 |

The large gap in 2020 is unexplained. That year is used for training, not for scoring. In May 2016 the
districts add up to 20 more cases than the dashboard's own state total.

**Why only Kerala?** Other Indian sources were checked:

- **Karnataka:** the district file found has 13,052 cases for 2024; the national figure is 32,886.
- **EpiClim** (all India) lists outbreaks, not routine counts. Its best-covered district has dengue
  reports in 27 of 168 months.
- **HMIS** (all India, monthly by district) covers the whole country, but is old and noisy. See below.

### All-India trial

The same comparison was run on malaria in 639 districts, using an
[open HMIS dataset](https://doi.org/10.5281/zenodo.23525577) by Ali, Venkatesh and Ahmed
(CC BY 4.0). Settings were tuned on April 2019 to March 2020 and scored on April 2020 to March 2021,
the last year with complete reporting. That year includes the COVID-19 lockdowns.

| | RMSE, baseline | RMSE, XGBoost | MAPE, baseline | MAPE, XGBoost |
|---|---:|---:|---:|---:|
| All districts | 239.2 | 187.0 | 432.2% | 128.4% |
| Without Gwalior | 151.5 | 133.3 | 339.3% | 126.3% |

XGBoost wins, but the app does not use this data:

- **It is out of date.** Reporting in the file is complete only to March 2021.
- **It has likely entry errors.** Gwalior goes from 81 cases to 11,221 and back to 3. That one
  district accounts for much of the apparent RMSE gain.
- **It does not match official totals.** It has 664,884 cases for 2018 and 370,833 for 2020; the
  national programme reported 429,928 and 186,532.

[IndiaDiseaseWatch](https://huggingface.co/datasets/judicialmind/IndiaDiseaseWatch) includes dengue
and is also built from HMIS, up to March 2022. It needs an access request and allows only
non-commercial use, so it was not tested.

To rerun the trial (downloads 3 MB, takes about a minute):

```bash
python -m experiments.india_malaria
```

## How it works

1. **Features.** Recent case levels and changes, 3- and 12-month averages, the usual change at
   this time of year in past years, the state level and trend, the calendar month and the
   district. There is no weather data.
2. **Model.** One XGBoost model for all districts. It predicts the change in log cases, so a
   prediction of zero is the baseline.
3. **Tuning.** Settings were chosen on 2021 to 2023 only
   ([`results/tuning.csv`](results/tuning.csv)). The 2024 to 2025 window was used only for scoring.
4. **Likely range.** The app shows the range that held the middle 80% of a district's past
   forecast misses. It rests on 24 months per district, so treat it as a rough guide.

## Limits

- The data ends in December 2025, so the app's forecast is for January 2026.
- Only confirmed cases are counted. Suspected cases are several times higher, and changes in
  testing look like changes in dengue.
- The backtest uses figures as they stood in November 2026. Figures available at the time may
  have been lower.
- This is a demonstration, not a tool for public health decisions.

## Files

| Path | What it does |
|---|---|
| `app.py` | Streamlit app |
| `episense/data.py` | Loads and checks the monthly data |
| `episense/model.py` | Features, baselines, XGBoost and walk-forward testing |
| `episense/tune.py`, `episense/backtest.py` | Choose settings; score the models |
| `experiments/india_malaria.py` | All-India malaria trial, not used by the app |
| `data/` | Source data and its [origin](data/README.md) |
