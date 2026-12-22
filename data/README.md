# Data

`kerala_dengue_monthly.csv` has 1,680 rows: 14 districts by 120 months, January 2016 to December
2025. Columns: `month`, `district`, `cases` (confirmed dengue cases).

- **Original source:** Kerala Health Department,
  [disease prevalence dashboard](https://health.kerala.gov.in/static_disease_prevalence)
  (`disease_data.json`, retrieved 10 November 2026).
- **Copied from:** `data/candidates/kerala_district_monthly_disease_dashboard_2016_2025.csv` in
  [CareGrid Sentinel](https://github.com/nikhilasds25-bit/caregrid-sentinel-kerala-disease-surveillance),
  commit `7bbf30046bb48fa8e913dfe08ed55a28abb23554`. Only the rows for confirmed dengue were kept,
  and no value was changed.
- **Licence:** neither source states one. Check with the Kerala Health Department before
  republishing the data elsewhere.

To update, replace the file with newer rows in the same format, change `LAST` in
`episense/backtest.py`, and run `python -m episense.backtest`.
