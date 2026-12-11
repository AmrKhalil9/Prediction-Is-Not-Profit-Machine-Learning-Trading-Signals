"""Shared synthetic-data helpers for the test suite. Deliberately synthetic
(not the real downloaded parquet) so tests are fast, deterministic, and don't
depend on the data pull having finished."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def make_synthetic_ohlcv(n=2000, start="2022-10-01", freq="1h", seed=0):
    """A synthetic but OHLC-consistent 1h candle series: random-walk close,
    with open/high/low derived so high >= max(open,close), low <= min(open,close)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=n, freq=freq, tz="UTC")
    log_returns = rng.normal(loc=0.0, scale=0.01, size=n)
    close = 100.0 * np.exp(np.cumsum(log_returns))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    intrabar_range = np.abs(rng.normal(loc=0.0, scale=0.006, size=n)) * close
    high = np.maximum(open_, close) + intrabar_range
    low = np.minimum(open_, close) - intrabar_range
    low = np.maximum(low, 0.01)
    volume = rng.uniform(10, 1000, size=n)
    quote_volume = volume * close
    df = pd.DataFrame(
        {
            "ts": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": quote_volume,
        }
    )
    return df


@pytest.fixture
def ohlcv_df():
    return make_synthetic_ohlcv()


@pytest.fixture
def fear_greed_df(ohlcv_df):
    days = pd.date_range(
        start=ohlcv_df["ts"].min().normalize() - pd.Timedelta(days=2),
        end=ohlcv_df["ts"].max().normalize() + pd.Timedelta(days=2),
        freq="1D",
        tz="UTC",
    )
    rng = np.random.default_rng(42)
    values = rng.integers(0, 101, size=len(days))
    classes = np.where(values < 25, "Extreme Fear", np.where(values < 50, "Fear", np.where(values < 75, "Greed", "Extreme Greed")))
    return pd.DataFrame({"date": days, "value": values, "classification": classes})


# --- Backtest/baseline helpers (from the cloud/backtest branch) ---



def make_df(rows, start="2023-01-01T00:00:00Z", freq="1h"):
    """rows: list of (open, high, low, close[, volume]) tuples -> hourly OHLCV DataFrame
    with a tz-aware UTC DatetimeIndex of bar open times."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    cols = {"open": [], "high": [], "low": [], "close": [], "volume": []}
    for r in rows:
        o, h, l, c = r[0], r[1], r[2], r[3]
        v = r[4] if len(r) > 4 else 1.0
        cols["open"].append(o)
        cols["high"].append(h)
        cols["low"].append(l)
        cols["close"].append(c)
        cols["volume"].append(v)
    return pd.DataFrame(cols, index=idx)


def make_signal(pair, time, prob=0.9):
    return pd.DataFrame({"pair": [pair], "time": [time], "prob": [prob]})


def flat_candles(n, price=100.0, start="2023-01-01T00:00:00Z"):
    """A dead-flat series: open=high=low=close=price for every bar."""
    return make_df([(price, price, price, price) for _ in range(n)], start=start)


def random_walk_candles(n, seed, sigma=0.004, wick_sigma=0.0015, start="2023-01-01T00:00:00Z"):
    """A zero-drift geometric random walk with independent intrabar wicks, for sanity
    checks on the backtest engine itself (not a specific model)."""
    rng = np.random.default_rng(seed)
    log_ret = rng.normal(0.0, sigma, size=n)
    closes = 100.0 * np.exp(np.cumsum(log_ret))
    opens = np.empty(n)
    opens[0] = 100.0
    opens[1:] = closes[:-1]
    wick_up = np.abs(rng.normal(0.0, wick_sigma, size=n))
    wick_dn = np.abs(rng.normal(0.0, wick_sigma, size=n))
    highs = np.maximum(opens, closes) * (1 + wick_up)
    lows = np.minimum(opens, closes) * (1 - wick_dn)
    rows = list(zip(opens, highs, lows, closes))
    return make_df(rows, start=start)


@pytest.fixture
def make_candles_df():
    return make_df


@pytest.fixture
def signal_df():
    return make_signal


# --- Full-pipeline synthetic dataset, in the exact real on-disk layout ---
# (for cryptolab.models.gate's end-to-end smoke test; see the paper
# and the task's "real data layout"). Calendar dates are dictated by
# cryptolab.config (TRAIN_START/VAL_START/VAL_END/TEST_START are fixed, real
# dates), so this necessarily spans years of hourly bars just like the real data.


def write_gate_dataset(root, pairs, end="2025-10-15", seed_base=0):
    """Write parquet/{pair}.parquet, features/{pair}.parquet and
    labels/{pair}_sell.parquet under `root`, for every pair in `pairs`, using
    plain random-walk OHLCV (no engineered edge) run through the project's own
    features.py/labels.py/split.py -- so the fixture is guaranteed to match the
    real on-disk schema and to honor the no-look-ahead / split-purge invariants
    those modules already have dedicated tests for."""
    from cryptolab.features import compute_features
    from cryptolab.labels import compute_buy_labels, compute_sell_dataset
    from cryptolab.split import assign_split

    root = Path(root)
    (root / "parquet").mkdir(parents=True, exist_ok=True)
    (root / "features").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)

    start = "2022-10-01"
    n_bars = int((pd.Timestamp(end, tz="UTC") - pd.Timestamp(start, tz="UTC")) / pd.Timedelta(hours=1))

    btc_df = make_synthetic_ohlcv(n=n_bars, start=start, freq="1h", seed=seed_base + 900)
    eth_df = make_synthetic_ohlcv(n=n_bars, start=start, freq="1h", seed=seed_base + 901)

    days = pd.date_range(
        start=pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=2),
        end=pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=2),
        freq="1D",
    )
    rng = np.random.default_rng(seed_base + 902)
    fear_greed = pd.DataFrame({
        "date": days,
        "value": rng.integers(0, 101, size=len(days)),
        "classification": "n/a",
    })

    for i, pair in enumerate(pairs):
        df = make_synthetic_ohlcv(n=n_bars, start=start, freq="1h", seed=seed_base + i)
        raw = df.copy()
        raw["n_trades"] = np.random.default_rng(seed_base + i + 1).integers(1, 500, size=len(raw))
        raw.to_parquet(root / "parquet" / f"{pair}.parquet", index=False)

        feats = compute_features(df, btc_df=btc_df, eth_df=eth_df, fear_greed=fear_greed, symbol=pair)
        buy_label = compute_buy_labels(df)
        split = assign_split(feats["ts"])
        feats_out = feats.copy()
        feats_out["buy_label"] = buy_label.to_numpy()
        feats_out["split"] = split.to_numpy()
        feats_out.to_parquet(root / "features" / f"{pair}.parquet", index=False)

        from cryptolab.features import FEATURE_COLUMNS

        sell_df = compute_sell_dataset(df)
        sell_df["ts"] = feats["ts"].to_numpy()[sell_df["row_idx"].to_numpy()]
        sell_df["split"] = assign_split(sell_df["ts"]).to_numpy()
        feat_block = pd.DataFrame(
            feats[FEATURE_COLUMNS].to_numpy()[sell_df["row_idx"].to_numpy()], columns=FEATURE_COLUMNS
        )
        sell_out = pd.concat([sell_df.reset_index(drop=True), feat_block], axis=1)
        sell_out.to_parquet(root / "labels" / f"{pair}_sell.parquet", index=False)
# --- Runner helpers (cryptolab/runner/) ------------------------------------------------


def make_fear_greed_table(start_ts, end_ts, seed=42):
    """Same shape as the fear_greed_df fixture above, but for an explicit [start, end] span
    so runner tests can build one table covering a whole synthetic candle history up front."""
    days = pd.date_range(
        start=pd.Timestamp(start_ts).normalize() - pd.Timedelta(days=2),
        end=pd.Timestamp(end_ts).normalize() + pd.Timedelta(days=2),
        freq="1D", tz="UTC",
    )
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 101, size=len(days))
    classes = np.where(values < 25, "Extreme Fear", np.where(values < 50, "Fear", np.where(values < 75, "Greed", "Extreme Greed")))
    return pd.DataFrame({"date": days, "value": values, "classification": classes})


class FakeFeed:
    """Feeds cryptolab.runner.engine.Engine cycle-by-cycle from pre-built synthetic candle
    history, standing in for binance.fetch_klines / fear_greed.fetch_fear_greed with no
    network. `idx` is the number of CLOSED candles visible so far; advance() moves it
    forward one bar at a time, the same way real cycles arrive one candle close at a time.
    """

    def __init__(self, candles: dict, fear_greed_full: pd.DataFrame, start_idx: int):
        self.candles = candles
        self.fear_greed_full = fear_greed_full
        self.idx = start_idx

    def klines_fn(self, pair, interval, limit, **kwargs):
        df = self.candles[pair]
        window = df.iloc[max(0, self.idx - limit): self.idx]
        return window.reset_index(drop=True)

    def fng_fn(self, limit=30, **kwargs):
        any_pair = next(iter(self.candles))
        ts = self.candles[any_pair]["ts"]
        cutoff = ts.iloc[self.idx - 1] if self.idx > 0 else ts.iloc[0]
        sub = self.fear_greed_full[self.fear_greed_full["date"] <= cutoff + pd.Timedelta(days=2)]
        return sub.tail(60).reset_index(drop=True)

    def advance(self, n: int = 1) -> None:
        self.idx += n
