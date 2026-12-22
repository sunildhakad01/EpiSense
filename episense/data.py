"""Load Kerala's monthly confirmed dengue cases by district."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "kerala_dengue_monthly.csv"


def load_monthly(path=DATA_PATH) -> pd.DataFrame:
    """One row per district and month: district, month, cases."""
    panel = pd.read_csv(path)
    panel["month"] = pd.PeriodIndex(panel["month"], freq="M")
    panel["cases"] = panel["cases"].astype(float)
    panel = panel.sort_values(["district", "month"], ignore_index=True)

    # Lags are taken by row, so a missing or repeated month would silently shift them.
    months = pd.period_range(panel["month"].min(), panel["month"].max(), freq="M")
    for district, rows in panel.groupby("district"):
        if list(rows["month"]) != list(months):
            raise ValueError(f"{district} has missing or repeated months")
    if panel["cases"].isna().any() or (panel["cases"] < 0).any():
        raise ValueError("Cases must be present and not negative")
    return panel
