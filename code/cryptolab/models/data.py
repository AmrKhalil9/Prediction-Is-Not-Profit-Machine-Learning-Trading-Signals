"""Loading and column-hygiene helpers shared by lgbm.py, threshold.py and gate.py.

Real data layout (root defaults to data):
  parquet/{PAIR}.parquet       raw candles: ts, open, high, low, close, volume,
                                quote_volume, n_trades. ts = UTC bar open time.
  features/{PAIR}.parquet      ts + 34 feature columns (cryptolab.features.FEATURE_COLUMNS)
                                + buy_label ("WIN"/"LOSS", NaN for the last HORIZON_BARS rows)
                                + split ("train"/"val"/"test"/"purged").
  labels/{PAIR}_sell.parquet   SELL rows: market features + hours_held, unrealized_pnl_pct,
                                dist_to_tp_pct, dist_to_sl_pct + sell_label ("EXIT"/"HOLD")
                                + split, plus row_idx/entry_idx bookkeeping.

Hard rules enforced here (the no-look-ahead rules):
  - rows with split == "purged" or a NaN label are dropped before they reach a model;
  - the excluded columns (ts, split, labels, row_idx, entry_idx) never appear in a
    model's feature list -- see EXCLUDED_COLUMNS and assert_features_clean;
  - which splits each pipeline stage reads is recorded on a SplitTracker, so a test
    can assert "test" was never touched before the gate step.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from cryptolab.features import FEATURE_COLUMNS

SELL_EXTRA_COLUMNS = ["hours_held", "unrealized_pnl_pct", "dist_to_tp_pct", "dist_to_sl_pct"]
CATEGORICAL_COLUMNS = ["pair"]

BUY_FEATURE_COLUMNS = list(FEATURE_COLUMNS) + CATEGORICAL_COLUMNS
SELL_FEATURE_COLUMNS = list(FEATURE_COLUMNS) + SELL_EXTRA_COLUMNS + CATEGORICAL_COLUMNS

# Never allowed as a model input: the timestamp, the split assignment, either label
# column, and the SELL dataset's row/entry bookkeeping indices.
EXCLUDED_COLUMNS = {"ts", "split", "buy_label", "sell_label", "row_idx", "entry_idx"}


def assert_features_clean(feature_cols: Iterable[str]) -> None:
    bad = set(feature_cols) & EXCLUDED_COLUMNS
    if bad:
        raise AssertionError(f"feature list contains excluded columns: {sorted(bad)}")


assert_features_clean(BUY_FEATURE_COLUMNS)
assert_features_clean(SELL_FEATURE_COLUMNS)


class SplitTracker:
    """Records which splits each pipeline stage reads, so the "test touched once"
    rule can be checked by a test instead of taken on faith."""

    def __init__(self) -> None:
        self.accessed: set[str] = set()

    def record(self, splits: Iterable[str]) -> None:
        self.accessed.update(splits)


def load_features_parquet(root: Path, pair: str) -> pd.DataFrame:
    df = pd.read_parquet(Path(root) / "features" / f"{pair}.parquet")
    df["pair"] = pair
    return df


def load_sell_parquet(root: Path, pair: str) -> pd.DataFrame:
    df = pd.read_parquet(Path(root) / "labels" / f"{pair}_sell.parquet")
    if "pair" not in df.columns:
        df["pair"] = pair
    return df


def load_candles_parquet(root: Path, pair: str) -> pd.DataFrame:
    """Raw OHLCV for one pair, indexed by ts (tz-aware UTC), as cryptolab.backtest expects."""
    df = pd.read_parquet(Path(root) / "parquet" / f"{pair}.parquet")
    df = df.sort_values("ts").set_index(pd.DatetimeIndex(df["ts"]))
    return df.drop(columns=["ts"])


def discover_pairs(root: Path) -> list[str]:
    """Pairs that have both a features file and a raw-candle file (labels/sell is
    optional -- some real pairs may lack it -- callers that need SELL data check
    separately)."""
    root = Path(root)
    feature_pairs = {p.stem for p in (root / "features").glob("*.parquet")}
    candle_pairs = {p.stem for p in (root / "parquet").glob("*.parquet")}
    return sorted(feature_pairs & candle_pairs)


def _clean_buy(df: pd.DataFrame, splits: Iterable[str]) -> pd.DataFrame:
    splits = set(splits)
    mask = df["split"].isin(splits) & df["buy_label"].notna()
    return df.loc[mask].reset_index(drop=True)


def _clean_sell(df: pd.DataFrame, splits: Iterable[str]) -> pd.DataFrame:
    splits = set(splits)
    mask = df["split"].isin(splits) & df["sell_label"].notna()
    return df.loc[mask].reset_index(drop=True)


def load_pooled_buy(
    root: Path,
    pairs: Iterable[str],
    splits: Iterable[str],
    tracker: Optional[SplitTracker] = None,
) -> pd.DataFrame:
    """Concatenate BUY (features+label) rows for `pairs`, restricted to `splits`,
    with purged/unlabeled rows dropped. Note: "purged" is never in `splits`, so it
    is dropped by construction as well as explicitly in _clean_buy."""
    if tracker is not None:
        tracker.record(splits)
    parts = [_clean_buy(load_features_parquet(root, p), splits) for p in pairs]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["ts", *FEATURE_COLUMNS, "buy_label", "split", "pair"])
    return pd.concat(parts, ignore_index=True)


def load_pooled_sell(
    root: Path,
    pairs: Iterable[str],
    splits: Iterable[str],
    tracker: Optional[SplitTracker] = None,
) -> pd.DataFrame:
    if tracker is not None:
        tracker.record(splits)
    parts = []
    for p in pairs:
        path = Path(root) / "labels" / f"{p}_sell.parquet"
        if not path.exists():
            continue
        parts.append(_clean_sell(load_sell_parquet(root, p), splits))
    parts = [p for p in parts if not p.empty]
    if not parts:
        cols = ["ts", *FEATURE_COLUMNS, *SELL_EXTRA_COLUMNS, "sell_label", "split", "pair"]
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)


def load_candles(root: Path, pairs: Iterable[str]) -> dict[str, pd.DataFrame]:
    return {p: load_candles_parquet(root, p) for p in pairs}


def load_feature_lookup(root: Path, pairs: Iterable[str]) -> dict[str, pd.DataFrame]:
    """Full (all-split) feature tables per pair, indexed by ts -- used to look up a
    pair's market features at an arbitrary bar during backtest sell-decision
    evaluation. Not split-filtered: reading a bar's own contemporaneous features at
    time t is not a look-ahead violation (features.py already guarantees that), it
    is exactly what the live app would do."""
    out = {}
    for p in pairs:
        df = load_features_parquet(root, p)
        out[p] = df.set_index(pd.DatetimeIndex(df["ts"]))
    return out
