# Data

`srilanka_weekly_dengue.csv` is an unmodified copy of `data-raw/srilanka_weekly_data.csv` from
[thiyangt/denguedatahub](https://github.com/thiyangt/denguedatahub) by Thiyanga S. Talagala,
commit `6fd04ff513a5586b2338d02af759e06e3aa771d2`. That package is licensed GPL-3
([text](LICENSE-GPL-3.txt)). The original source is the Weekly Epidemiological Report of the
Epidemiology Unit, Ministry of Health, Sri Lanka.

Columns: `year`, `week`, `start.date`, `end.date`, `district`, `cases`. To update, replace the
file with a newer copy, then run `python -m episense.backtest` after changing `LAST` in
`episense/backtest.py`.
