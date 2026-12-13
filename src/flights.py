"""Download US DOT/BTS on-time performance data and build the experiment tables.

Task: predict, at booking/schedule time, how late a flight will arrive.
Only features known before departure are used (no DepDelay, taxi times, etc.).

  regression     target `arr_delay`   minutes late at arrival (negative = early)
  classification target `delayed15`   1 if arrival delay >= 15 min (the DOT definition)

Split is temporal: the test set is the most recent month; the training pool is
the most recent N flights before it (N = 10M by default).
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "flights" / "raw"
PROC = ROOT / "data" / "flights"
URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
)

RAW_COLS = [
    "FlightDate", "Month", "DayofMonth", "DayOfWeek", "Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
    "ArrDelay", "Cancelled", "Diverted",
]
CAT_FEATURES = ["airline", "origin", "dest"]
FEATURES = [
    "month", "day_of_month", "day_of_week", "dep_minute", "arr_minute",
    "sched_minutes", "distance", "airline", "origin", "dest",
]


def months(start: str, end: str) -> list[tuple[int, int]]:
    p = pd.period_range(start, end, freq="M")
    return [(x.year, x.month) for x in p]


def download_month(y: int, m: int) -> Path:
    out = RAW / f"{y}_{m:02d}.parquet"
    if out.exists():
        return out
    RAW.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL.format(y=y, m=m), timeout=600)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=RAW_COLS, low_memory=False)
    df.to_parquet(out, index=False)
    print(f"  {y}-{m:02d}: {len(df):,} rows")
    return out


def hhmm_to_min(x: pd.Series) -> pd.Series:
    x = x.fillna(0).astype(int) % 2400
    return (x // 100) * 60 + x % 100


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[(df.Cancelled == 0) & (df.Diverted == 0) & df.ArrDelay.notna()]
    out = pd.DataFrame({
        "flight_date": pd.to_datetime(df.FlightDate),
        "month": df.Month.astype("int8"),
        "day_of_month": df.DayofMonth.astype("int8"),
        "day_of_week": df.DayOfWeek.astype("int8"),
        "dep_minute": hhmm_to_min(df.CRSDepTime).astype("int16"),
        "arr_minute": hhmm_to_min(df.CRSArrTime).astype("int16"),
        "sched_minutes": df.CRSElapsedTime.astype("float32"),
        "distance": df.Distance.astype("float32"),
        "airline": df.Reporting_Airline.astype(str),
        "origin": df.Origin.astype(str),
        "dest": df.Dest.astype(str),
        "arr_delay": df.ArrDelay.astype("float32"),
    })
    out["delayed15"] = (out.arr_delay >= 15).astype("int8")
    return out


def build(start: str, end: str, test_month: str, pool_rows: int,
          test_rows: int, seed: int) -> None:
    print(f"Downloading {start}..{end} from BTS")
    frames = [clean(pd.read_parquet(download_month(y, m))) for y, m in months(start, end)]
    df = pd.concat(frames, ignore_index=True).sort_values(
        ["flight_date", "dep_minute"], kind="stable", ignore_index=True)

    # Integer-code categoricals with one shared vocabulary (unseen -> -1 never
    # happens for train; rare in test and handled by the model as a new code).
    for c in CAT_FEATURES:
        df[c] = df[c].astype("category").cat.codes.astype("int32")

    tm = pd.Period(test_month, freq="M")
    is_test = df.flight_date.dt.to_period("M") == tm
    before = df.flight_date < tm.start_time
    pool = df[before].tail(pool_rows).reset_index(drop=True)
    test = df[is_test].sample(n=min(test_rows, int(is_test.sum())),
                              random_state=seed).reset_index(drop=True)

    # Nested random subsamples: a fixed permutation, so the 100k set is a
    # subset of the 1M set, which is a subset of the full pool.
    rng = np.random.default_rng(seed)
    pool["perm_rank"] = rng.permutation(len(pool)).astype("int64")

    PROC.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(PROC / "train_pool.parquet", index=False)
    test.to_parquet(PROC / "test.parquet", index=False)
    print(f"train pool: {len(pool):,} flights "
          f"{pool.flight_date.min().date()} .. {pool.flight_date.max().date()}")
    print(f"test:       {len(test):,} flights sampled from {test_month} "
          f"(of {int(is_test.sum()):,})")
    print(f"delay rate train {pool.delayed15.mean():.3f}  test {test.delayed15.mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01")
    ap.add_argument("--end", default="2026-09")
    ap.add_argument("--test-month", default="2026-09")
    ap.add_argument("--pool-rows", type=int, default=10_000_000)
    ap.add_argument("--test-rows", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.start, a.end, a.test_month, a.pool_rows, a.test_rows, a.seed)
