"""Download 1h klines for every pair in cryptolab.data.pairs.PAIRS, Oct 2022 to
now, verify checksums, convert to UTC, dedupe, report gaps, and write one
Parquet file per pair under data/parquet/. Also fetches the Fear &
Greed index.

Run from the repository root:
    python -m cryptolab.data.download_all
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from cryptolab.data.binance_klines import fetch_daily, fetch_monthly, month_range
from cryptolab.data.fear_greed import fetch_fear_greed
from cryptolab.data.pairs import PAIRS

DATA_ROOT = Path("data")
PARQUET_DIR = DATA_ROOT / "parquet"
RAW_DIR = DATA_ROOT / "raw"

INTERVAL = "1h"
START_YEAR, START_MONTH = 2022, 10
GAP_THRESHOLD = pd.Timedelta(hours=2)

FINAL_COLUMNS = [
    "ts",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "taker_buy_quote",
]


def _last_full_month(now: datetime) -> tuple[int, int]:
    if now.month == 1:
        return now.year - 1, 12
    return now.year, now.month - 1


def download_pair(symbol: str, now: datetime) -> dict:
    frames = []
    unavailable_months = []  # pair not listed yet / archive missing
    first_month = None

    last_year, last_month = _last_full_month(now)
    for y, m in month_range(START_YEAR, START_MONTH, last_year, last_month):
        res = fetch_monthly(symbol, INTERVAL, y, m)
        if not res.found:
            unavailable_months.append(f"{y:04d}-{m:02d}")
            continue
        if first_month is None:
            first_month = f"{y:04d}-{m:02d}"
        if len(res.df):
            frames.append(res.df)

    # Current (in-progress) month: only daily archives are published for it.
    day = date(now.year, now.month, 1)
    today = now.date()
    missing_days = []
    while day <= today:
        res = fetch_daily(symbol, INTERVAL, day)
        if res.found:
            if first_month is None:
                first_month = f"{day.year:04d}-{day.month:02d}"
            if len(res.df):
                frames.append(res.df)
        else:
            missing_days.append(day.isoformat())
        day += timedelta(days=1)

    if not frames:
        return {
            "symbol": symbol,
            "error": "no data found at all",
            "unavailable_months": unavailable_months,
        }

    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="ts").sort_values("ts").reset_index(drop=True)
    df = df[FINAL_COLUMNS]

    gaps = []
    if len(df) > 1:
        diffs = df["ts"].diff()
        gap_idx = diffs[diffs > GAP_THRESHOLD].index
        for idx in gap_idx:
            gaps.append(
                {
                    "after": df["ts"].iloc[idx - 1].isoformat(),
                    "before": df["ts"].iloc[idx].isoformat(),
                    "hours": diffs.loc[idx].total_seconds() / 3600.0,
                }
            )

    out_path = PARQUET_DIR / f"{symbol}.parquet"
    df.to_parquet(out_path, index=False)

    # missing_days in the last day or two are expected (archive lag), not a
    # data problem -- only flag ones more than 1 day before "now".
    stale_cutoff = today - timedelta(days=1)
    unexpected_missing_days = [d for d in missing_days if date.fromisoformat(d) < stale_cutoff]

    return {
        "symbol": symbol,
        "n_rows": len(df),
        "first_ts": df["ts"].iloc[0].isoformat() if len(df) else None,
        "last_ts": df["ts"].iloc[-1].isoformat() if len(df) else None,
        "first_available_month": first_month,
        "unavailable_months_before_listing": unavailable_months,
        "gaps_over_2h": gaps,
        "missing_daily_files": unexpected_missing_days,
    }


def main() -> None:
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)

    print(f"Fetching Fear & Greed index ...", file=sys.stderr)
    fng = fetch_fear_greed()
    fng.to_parquet(PARQUET_DIR / "fear_greed.parquet", index=False)
    print(f"  {len(fng)} days, {fng['date'].min()} .. {fng['date'].max()}", file=sys.stderr)

    reports = []
    for i, symbol in enumerate(PAIRS, 1):
        print(f"[{i}/{len(PAIRS)}] {symbol} ...", file=sys.stderr)
        report = download_pair(symbol, now)
        reports.append(report)
        if "error" in report:
            print(f"  ERROR: {report['error']}", file=sys.stderr)
        else:
            print(
                f"  {report['n_rows']} rows, {report['first_ts']} .. {report['last_ts']}, "
                f"{len(report['gaps_over_2h'])} gaps>2h",
                file=sys.stderr,
            )

    with open(RAW_DIR / "download_report.json", "w") as f:
        json.dump(reports, f, indent=2, default=str)
    print(f"Wrote {RAW_DIR / 'download_report.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
