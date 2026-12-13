"""Backblaze Drive Stats -> "will this drive fail in the next 30 days?"

Data: daily snapshot of every drive in Backblaze's data centres (one row per
drive per day) with its S.M.A.R.T. health counters. Source: Backblaze,
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
(free to use with attribution; the raw data may not be sold).

Pipeline
  1. extract: stream each daily CSV out of the quarterly ZIPs, keep the columns
     below, write one Parquet file per day (data/backblaze/days/).
  2. build (DuckDB): label every drive-day with fail30 = drive is reported failed
     within [day, day+29]; add 7-day change features; then
       train pool = 10M random drive-days from the training window
       test       = every positive drive-day of the test month + random negatives,
                    negatives carry weight = 1 / sampling rate so metrics reflect
                    the real class balance; `group` = drive serial for bootstrap.

Train window and test month are separated by a gap of one month so that no
failure seen in a training label lies inside the test month.
"""

from __future__ import annotations

import argparse
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "backblaze"
ZIPS = BASE / "zips"
DAYS = BASE / "days"
PROC = BASE
QUARTERS = ["Q3_2025", "Q4_2025", "Q1_2026", "Q2_2026", "Q3_2026"]
URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{q}.zip"

# Raw SMART counters that are populated across vendors and that the drive
# reliability literature (and Backblaze's own blog) points to.
SMART = [1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 192, 193, 194, 197, 198, 199, 240, 241, 242]
SMART_COLS = [f"smart_{i}_raw" for i in SMART]
DELTA = [5, 187, 197, 198, 199]          # error counters: 7-day change
KEEP = ["date", "serial_number", "model", "capacity_bytes", "failure", "datacenter"] + SMART_COLS

CAT_FEATURES = ["model", "datacenter"]
FEATURES = (["model", "datacenter", "capacity_tb"] + SMART_COLS
            + [f"d7_smart_{i}" for i in DELTA])


def _extract_day(args):
    zpath, member = args
    out = DAYS / (Path(member).stem + ".parquet")
    if out.exists():
        return
    with zipfile.ZipFile(zpath) as z, z.open(member) as f:
        types = {c: pa.float64() for c in SMART_COLS}
        types.update(capacity_bytes=pa.float64(), failure=pa.int8(),
                     serial_number=pa.string(), model=pa.string(), datacenter=pa.string())
        t = pcsv.read_csv(f, convert_options=pcsv.ConvertOptions(
            include_columns=KEEP, include_missing_columns=True, column_types=types))
    tmp = out.with_suffix(".tmp")
    pq.write_table(t, tmp)
    tmp.rename(out)


def extract(workers: int = 4) -> None:
    DAYS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for q in QUARTERS:
        zpath = ZIPS / f"data_{q}.zip"
        if not (ZIPS / f"data_{q}.zip.done").exists():
            print(f"  {q}: not downloaded yet, skipping")
            continue
        with zipfile.ZipFile(zpath) as z:
            jobs += [(zpath, m) for m in z.namelist()
                     if m.endswith(".csv") and not Path(m).name.startswith(".")]
    with ProcessPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(_extract_day, jobs), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} days", flush=True)
    print(f"extracted {len(jobs)} days")


def build(train_start: str, train_end: str, test_month: str, pool_rows: int,
          test_rows: int, seed: int) -> None:
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET memory_limit='8GB'; SET temp_directory='{BASE / 'duckdb_tmp'}'")
    # Deterministic pseudo-random key per drive-day: reproducible sampling.
    h = lambda salt: f"(hash(serial_number || '|' || date::VARCHAR || '|{seed}|{salt}') % 1000000007)"  # noqa: E731
    days = f"read_parquet('{DAYS}/*.parquet')"

    con.execute(f"""
        CREATE TEMP TABLE fails AS
        SELECT serial_number, min(date) AS fail_date FROM {days}
        WHERE failure = 1 GROUP BY 1""")
    nf = con.execute("SELECT count(*) FROM fails").fetchone()[0]
    print(f"failed drives in whole period: {nf:,}")

    test_lo = f"DATE '{test_month}-01'"
    test_hi = f"({test_lo} + INTERVAL 1 MONTH)"
    lag = ", ".join(f"d.smart_{i}_raw - l.smart_{i}_raw AS d7_smart_{i}" for i in DELTA)
    lag_cols = ", ".join(f"smart_{i}_raw" for i in DELTA)

    def labelled(where: str) -> str:
        return f"""
        SELECT d.date, d.serial_number, d.model, d.datacenter,
               d.capacity_bytes / 1e12 AS capacity_tb,
               {', '.join('d.' + c for c in SMART_COLS)}, {lag},
               (f.fail_date IS NOT NULL AND f.fail_date >= d.date
                AND f.fail_date < d.date + INTERVAL 30 DAY)::INT AS fail30
        FROM (SELECT * FROM {days} WHERE {where}) d
        LEFT JOIN fails f USING (serial_number)
        LEFT JOIN (SELECT serial_number, date, {lag_cols} FROM {days}) l
               ON l.serial_number = d.serial_number AND l.date = d.date - INTERVAL 7 DAY"""

    # ---- train pool: uniform random drive-days from the training window ----
    win = f"date >= DATE '{train_start}' AND date <= DATE '{train_end}'"
    n_win = con.execute(f"SELECT count(*) FROM {days} WHERE {win}").fetchone()[0]
    frac = min(1.0, pool_rows * 1.02 / n_win)
    print(f"training window {train_start}..{train_end}: {n_win:,} drive-days; "
          f"sampling {frac:.2%}")
    con.execute(f"""
        CREATE TEMP TABLE pool AS
        SELECT *, row_number() OVER (ORDER BY {h('rank')}) - 1 AS perm_rank
        FROM ({labelled(win + f" AND {h('sample')} < {int(frac * 1000000007)}")})
        QUALIFY perm_rank < {pool_rows}""")

    # ---- test: all positives of the test month + weighted random negatives ----
    con.execute(f"""CREATE TEMP TABLE testall AS
        {labelled(f'date >= {test_lo} AND date < {test_hi}')}""")
    n_pos, n_all = con.execute(
        "SELECT sum(fail30), count(*) FROM testall").fetchone()
    n_neg_keep = max(0, test_rows - n_pos)
    neg_w = (n_all - n_pos) / n_neg_keep
    con.execute(f"""
        CREATE TEMP TABLE test AS
        SELECT *, 1.0::DOUBLE AS weight FROM testall WHERE fail30 = 1
        UNION ALL
        SELECT * FROM (SELECT *, {neg_w}::DOUBLE AS weight FROM testall WHERE fail30 = 0
                       ORDER BY {h('test')} LIMIT {n_neg_keep})""")

    # Shared integer codes for categoricals (vocabulary from train + test).
    for c in CAT_FEATURES:
        con.execute(f"""CREATE TEMP TABLE voc_{c} AS
            SELECT v, (row_number() OVER (ORDER BY v)) - 1 AS code FROM
            (SELECT DISTINCT {c} AS v FROM pool UNION SELECT DISTINCT {c} FROM test)""")
    sel = ", ".join(f"voc_{c}.code::INT AS {c}" for c in CAT_FEATURES)
    joins = " ".join(f"LEFT JOIN voc_{c} ON voc_{c}.v = t.{c}" for c in CAT_FEATURES)
    other = ", ".join(f"t.{c}" for c in FEATURES if c not in CAT_FEATURES)
    for name, extra in [("train_pool", "t.perm_rank"), ("test", "t.weight, t.serial_number AS \"group\"")]:
        con.execute(f"""COPY (SELECT t.date, {sel}, {other}, t.fail30, {extra}
                       FROM {'pool' if name == 'train_pool' else 'test'} t {joins})
                       TO '{PROC / (name + '.parquet')}' (FORMAT parquet)""")

    p = con.execute("SELECT count(*), sum(fail30), count(DISTINCT CASE WHEN fail30=1 THEN serial_number END) FROM pool").fetchone()
    t = con.execute("SELECT count(*), sum(fail30), count(DISTINCT CASE WHEN fail30=1 THEN serial_number END) FROM test").fetchone()
    print(f"train pool: {p[0]:,} drive-days, {p[1]:,} positive ({p[1]/p[0]:.3%}) "
          f"from {p[2]:,} failing drives")
    print(f"test {test_month}: {t[0]:,} rows = {t[1]:,} positive (all, from {t[2]:,} failing drives) "
          f"+ {n_neg_keep:,} negatives weighted x{neg_w:.1f}; "
          f"true positive rate in month {n_pos / n_all:.3%} of {n_all:,} drive-days")
    for k in (1, 10, 100):
        n = min(k * 100_000, p[0])
        c = con.execute(f"SELECT sum(fail30), count(DISTINCT CASE WHEN fail30=1 THEN serial_number END) FROM pool WHERE perm_rank < {n}").fetchone()
        print(f"  first {n:>10,} rows of pool: {c[0]:,} positive rows from {c[1]:,} drives")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "build", "all"])
    ap.add_argument("--train-start", default="2025-07-08")  # 7 days in, so lag features exist
    ap.add_argument("--train-end", default="2026-06-30")
    ap.add_argument("--test-month", default="2026-08")      # labels need data to 2026-09-29
    ap.add_argument("--pool-rows", type=int, default=10_000_000)
    ap.add_argument("--test-rows", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.step in ("extract", "all"):
        extract(a.workers)
    if a.step in ("build", "all"):
        build(a.train_start, a.train_end, a.test_month, a.pool_rows, a.test_rows, a.seed)
