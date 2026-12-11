"""Time-based train/validate/test split, never random, with a purge at each
boundary so no label window (up to HORIZON_BARS hours forward, see
cryptolab/labels.py) can reach into the next period.

| Period | Use |
|---|---|
| Oct 2022 - Dec 2024 | train |
| Jan - Jun 2025 | validate |
| Jul 2025 - now | test (touched once, at the gate) |
"""
from __future__ import annotations

import pandas as pd

from cryptolab import config

TRAIN_START = pd.Timestamp(config.TRAIN_START, tz="UTC")
TRAIN_END = pd.Timestamp(config.TRAIN_END, tz="UTC")
VAL_START = pd.Timestamp(config.VAL_START, tz="UTC")
VAL_END = pd.Timestamp(config.VAL_END, tz="UTC")
TEST_START = pd.Timestamp(config.TEST_START, tz="UTC")
PURGE = pd.Timedelta(hours=config.PURGE_HOURS)


def assign_split(ts: pd.Series) -> pd.Series:
    """One of "train" / "val" / "test" / "purged" / "unassigned" per timestamp.

    "purged" rows are the PURGE_HOURS immediately before the train/val and
    val/test boundaries: their label window (up to HORIZON_BARS hours
    forward) could otherwise reach into the next period. Purged rows are
    dropped entirely -- never moved into the next split.
    """
    ts = pd.to_datetime(ts, utc=True)
    out = pd.Series("unassigned", index=ts.index, dtype=object)

    out[(ts >= TRAIN_START) & (ts <= TRAIN_END)] = "train"
    out[(ts >= VAL_START) & (ts <= VAL_END)] = "val"
    out[ts >= TEST_START] = "test"

    purged_before_val = (ts >= (VAL_START - PURGE)) & (ts < VAL_START)
    out[purged_before_val & (out == "train")] = "purged"

    purged_before_test = (ts >= (TEST_START - PURGE)) & (ts < TEST_START)
    out[purged_before_test & (out == "val")] = "purged"

    return out
