"""Load the weekly district bulletins and turn them into a clean monthly panel."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "srilanka_weekly_dengue.csv"

# A week whose national total is below this share of its neighbours is a broken parse.
BROKEN_WEEK_RATIO = 0.2

DISTRICT_NAMES = {
    "Hambanthota": "Hambantota",
    "Kalmune": "Kalmunai",
    "Monaragala": "Moneragala",
    "NuwaraEliya": "Nuwara Eliya",
}


def load_weekly(path=DATA_PATH) -> pd.DataFrame:
    """Weekly cases as a table: one row per week-ending date, one column per district."""
    raw = pd.read_csv(path)
    raw["week_end"] = pd.to_datetime(raw["end.date"], format="mixed")
    raw["district"] = raw["district"].replace(DISTRICT_NAMES)
    return raw.pivot(index="week_end", columns="district", values="cases").sort_index()


def broken_weeks(weekly: pd.DataFrame) -> pd.Series:
    """Weeks that cannot be real, with the reason.

    * "repeat": all districts have exactly the same counts as the week before.
    * "collapse": the national total falls to a fraction of the surrounding weeks.
    """
    repeat = (weekly == weekly.shift()).all(axis=1)
    national = weekly.sum(axis=1)
    collapse = national < BROKEN_WEEK_RATIO * national.rolling(5, center=True).median()
    reason = pd.Series("", index=weekly.index)
    reason[collapse] = "collapse"
    reason[repeat] = "repeat"
    return reason[reason != ""]


def to_monthly(weekly: pd.DataFrame) -> pd.DataFrame:
    """Long monthly panel with columns district, month, weeks, rate, cases, estimated.

    Each week belongs to the month it *ends* in. Splitting a week across two months would
    put a few days of the next month into this month's features, which is a leak.

    `weeks` is 4 or 5. `rate` is mean cases per week over usable weeks, and
    `cases = rate * weeks`, so a missing week is filled with the mean of that month's
    other weeks. `estimated` marks the months where that happened.
    """
    clean = weekly.copy()
    clean.loc[broken_weeks(weekly).index] = float("nan")
    month = clean.index.to_period("M")

    rate = clean.groupby(month).mean()
    usable = clean.groupby(month).count()
    weeks = pd.Series(1, index=month).groupby(level=0).sum()

    # Drop a first or last month that the file only partly covers.
    first, last = clean.index[0], clean.index[-1]
    keep = rate.index
    if (first - pd.Timedelta(days=7)).to_period("M") == keep[0]:
        keep = keep[1:]
    if (last + pd.Timedelta(days=7)).to_period("M") == keep[-1]:
        keep = keep[:-1]

    panel = rate.loc[keep].stack().rename("rate").reset_index()
    panel.columns = ["month", "district", "rate"]
    panel["weeks"] = panel["month"].map(weeks).astype(int)
    panel["cases"] = panel["rate"] * panel["weeks"]
    used = usable.loc[keep].stack().rename("used").reset_index(drop=True)
    panel["estimated"] = used < panel["weeks"]
    return panel.sort_values(["district", "month"], ignore_index=True)


def weeks_in_month(weekly: pd.DataFrame, month: pd.Period) -> int:
    """How many reporting weeks will end in a month, following the current weekly schedule."""
    last = weekly.index[-1]
    past = weekly.index[weekly.index.to_period("M") == month]
    ends = pd.date_range(last + pd.Timedelta(days=7), month.end_time, freq="7D")
    return len(past) + int((ends.to_period("M") == month).sum())


def load_monthly(path=DATA_PATH) -> pd.DataFrame:
    return to_monthly(load_weekly(path))
