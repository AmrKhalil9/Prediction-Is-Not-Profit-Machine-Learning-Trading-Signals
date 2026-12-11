"""The one feature module, shared unchanged by training and the live app.

Every feature at bar t is a function of bars <= t only -- never t+1 or later.
This is the single most important rule in the project .
Concretely that means:
  - every rolling/ewm op below uses only backward-looking windows
    (no `center=True`, no negative `.shift()`, no `.shift(-1)`);
  - the Fear & Greed join looks up the PREVIOUS UTC day's value, never today's;
  - BTC/ETH context series are aligned with `merge_asof(direction="backward")`,
    which can only pick a timestamp <= the target bar.

`compute_features(df, ...)` works identically whether `df` is the full 3-year
history (batch/training) or just the last N candles (live) -- see
tests/test_live_equals_batch.py. Rolling/EMA features need `N` large enough to
warm up (the live app uses N=300, comfortably more than the longest window
used here, EMA-200).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cryptolab import config

REQUIRED_OHLCV = ["ts", "open", "high", "low", "close", "volume", "quote_volume"]


def _align_asof(target_ts: pd.Series, other: pd.DataFrame, value_col: str, out_name: str) -> pd.Series:
    """Look up `other[value_col]` as of each `target_ts`, never from the future.

    `merge_asof(direction="backward")` matches each target timestamp to the
    latest row in `other` with ts <= target -- so a gap or a different candle
    grid in `other` can only make the join return an OLDER value, never a
    newer (future) one.
    """
    # Different parquet files can round-trip with different datetime64
    # resolutions (e.g. ms vs us) depending on how they were written; pandas
    # (>=2.x) requires an exact dtype match for merge_asof, so normalize both
    # sides to the same resolution here rather than at every call site.
    other_sorted = other[["ts", value_col]].sort_values("ts").copy()
    other_sorted["ts"] = pd.DatetimeIndex(other_sorted["ts"]).as_unit("ns")
    left = pd.DataFrame({"ts": pd.DatetimeIndex(target_ts).as_unit("ns")})
    merged = pd.merge_asof(
        left,
        other_sorted,
        on="ts",
        direction="backward",
    )
    return merged[value_col].rename(out_name).set_axis(target_ts.index)


def _ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average, seeded with the simple moving average of
    the first `span` values in whatever series is passed in -- the standard
    technical-analysis convention -- rather than pandas' `ewm(adjust=False)`
    default of seeding from a single raw value.

    Why it matters here: EMA has, in principle, infinite memory (each value
    depends recursively on everything before it), so a finite live window
    (the app fetches the last 300 candles) can only ever *converge* towards
    the true full-history batch value, never match it exactly -- the error
    after k recursive steps decays like (1-alpha)^k * seed_error. Seeding
    with an SMA gives a seed that is already a smoothed price estimate
    (close to a true EMA), instead of one noisy raw price, which roughly
    halves that residual error for the same amount of live warm-up. See
    tests/test_live_equals_batch.py for the measured convergence.
    """
    values = series.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan)
    valid = ~np.isnan(values)
    if not valid.any():
        return pd.Series(out, index=series.index)
    start = int(np.argmax(valid))  # first non-NaN index; handles a leading NaN
    # prefix (e.g. MACD's signal line, seeded on top of an already-warming-up MACD)
    if n - start < span:
        return pd.Series(out, index=series.index)
    alpha = 2.0 / (span + 1)
    seed_idx = start + span - 1
    out[seed_idx] = np.mean(values[start : start + span])
    for i in range(seed_idx + 1, n):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index)


def _rsi(close: pd.Series, period: int) -> pd.Series:
    """Cutler's RSI: a plain rolling mean of gains/losses over a fixed window,
    not Wilder's exponential smoothing. Deliberate choice: a fixed-size
    rolling window gives bar-exact live == batch parity once warmed up (see
    tests/test_live_equals_batch.py); Wilder smoothing is a recursive EMA and
    can only ever *converge* towards the batch value from a finite live
    window, never match it exactly."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Wilder's convention: if there were no losses at all in the window, RSI = 100.
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def _macd_hist(close: pd.Series) -> pd.Series:
    ema_fast = _ema(close, config.MACD_FAST)
    ema_slow = _ema(close, config.MACD_SLOW)
    macd = ema_fast - ema_slow
    signal = _ema(macd, config.MACD_SIGNAL)
    return macd - signal


def _atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr / close


def compute_features(
    df: pd.DataFrame,
    *,
    btc_df: pd.DataFrame,
    eth_df: pd.DataFrame,
    fear_greed: pd.DataFrame,
    symbol: str,
) -> pd.DataFrame:
    """Compute the full feature set for one pair.

    Parameters
    ----------
    df : columns ts (UTC, tz-aware), open, high, low, close, volume, quote_volume.
        Sorted by ts, one row per bar. May be the full history or just the
        last N candles (live) -- see module docstring.
    btc_df, eth_df : same OHLCV shape, for BTCUSDT / ETHUSDT. Pass `df` itself
        when `symbol` already is BTCUSDT/ETHUSDT (correlation to BTC is then
        trivially 1.0 -- documented, harmless).
    fear_greed : raw daily table from cryptolab.data.fear_greed.fetch_fear_greed
        (columns date, value, classification), NOT pre-lagged.
    symbol : the pair this df is for, e.g. "BTCUSDT". Not used in the math,
        kept for logging/debugging and to make the call self-documenting.

    Returns
    -------
    DataFrame indexed like `df`, with `ts` plus all feature columns. Rows
    within the warm-up window of the longest lookback (EMA-200) will have NaN
    for the features that need it -- callers drop those before training.
    """
    missing = set(REQUIRED_OHLCV) - set(df.columns)
    if missing:
        raise ValueError(f"compute_features: df missing columns {missing}")

    out = pd.DataFrame({"ts": df["ts"].reset_index(drop=True)})
    close = df["close"].reset_index(drop=True)
    high = df["high"].reset_index(drop=True)
    low = df["low"].reset_index(drop=True)
    open_ = df["open"].reset_index(drop=True)
    volume = df["volume"].reset_index(drop=True)
    quote_volume = df["quote_volume"].reset_index(drop=True)

    # --- returns ---------------------------------------------------------
    for h in config.RETURN_HOURS:
        out[f"return_{h}h"] = close.pct_change(h)

    # --- volatility --------------------------------------------------------
    out["atr_pct"] = _atr_pct(high, low, close, config.ATR_PERIOD)
    ret_1h = close.pct_change(1)
    out["return_std_24h"] = ret_1h.rolling(config.RETURN_STD_WINDOW, min_periods=config.RETURN_STD_WINDOW).std()

    # --- volume --------------------------------------------------------
    vol_mean = volume.rolling(config.VOLUME_Z_WINDOW, min_periods=config.VOLUME_Z_WINDOW).mean()
    vol_std = volume.rolling(config.VOLUME_Z_WINDOW, min_periods=config.VOLUME_Z_WINDOW).std()
    out["volume_zscore"] = (volume - vol_mean) / vol_std.replace(0.0, np.nan)
    out["quote_volume_change"] = quote_volume.pct_change(1)

    # --- momentum / trend --------------------------------------------------------
    out["rsi_14"] = _rsi(close, config.RSI_PERIOD)
    out["macd_hist"] = _macd_hist(close)
    for span in config.EMA_SPANS:
        ema = _ema(close, span)
        out[f"dist_ema_{span}"] = (close - ema) / ema

    # --- Bollinger position --------------------------------------------------------
    bb_mid = close.rolling(config.BOLLINGER_WINDOW, min_periods=config.BOLLINGER_WINDOW).mean()
    bb_std = close.rolling(config.BOLLINGER_WINDOW, min_periods=config.BOLLINGER_WINDOW).std()
    bb_upper = bb_mid + config.BOLLINGER_STD * bb_std
    bb_lower = bb_mid - config.BOLLINGER_STD * bb_std
    band_width = (bb_upper - bb_lower).replace(0.0, np.nan)
    out["bollinger_pos"] = (close - bb_lower) / band_width

    # --- price position: distance to N-bar high/low --------------------------------------------------------
    for label, window in config.HIGH_LOW_WINDOWS.items():
        roll_high = high.rolling(window, min_periods=window).max()
        roll_low = low.rolling(window, min_periods=window).min()
        out[f"dist_high_{label}"] = (close - roll_high) / roll_high
        out[f"dist_low_{label}"] = (close - roll_low) / roll_low

    # --- candle shape --------------------------------------------------------
    candle_range = (high - low).replace(0.0, np.nan)
    out["body_ratio"] = (close - open_).abs() / candle_range
    out["upper_wick_ratio"] = (high - close.where(close >= open_, open_)) / candle_range
    out["lower_wick_ratio"] = (close.where(close <= open_, open_) - low) / candle_range

    # --- market context: BTC / ETH returns + correlation --------------------------------------------------------
    btc_close_aligned = _align_asof(out["ts"], btc_df, "close", "btc_close")
    eth_close_aligned = _align_asof(out["ts"], eth_df, "close", "eth_close")
    btc_ret = btc_close_aligned.pct_change(1)
    eth_ret = eth_close_aligned.pct_change(1)
    out["btc_return_1h"] = btc_ret
    out["eth_return_1h"] = eth_ret
    out["corr_btc"] = ret_1h.rolling(config.BTC_CORR_WINDOW, min_periods=config.BTC_CORR_WINDOW).corr(btc_ret)

    # --- Fear & Greed, lagged one day so a bar never sees today's value --------------------------------------------------------
    fg = fear_greed[["date", "value"]].copy()
    fg["date"] = pd.to_datetime(fg["date"], utc=True).dt.normalize()
    fg = fg.sort_values("date")
    fg["lagged_date"] = fg["date"] + pd.Timedelta(days=1)  # value published for `date` becomes usable from `lagged_date`
    bar_day = out["ts"].dt.normalize()
    fg_lookup = fg.rename(columns={"lagged_date": "ts", "value": "fear_greed"})[["ts", "fear_greed"]]
    out["fear_greed"] = _align_asof(bar_day, fg_lookup, "fear_greed", "fear_greed")

    # --- calendar --------------------------------------------------------
    out["hour_of_day"] = out["ts"].dt.hour
    out["day_of_week"] = out["ts"].dt.dayofweek

    # --- strategy flags (features, not rules) --------------------------------------------------------
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    out["ema_cross_state"] = np.sign(ema20 - ema50)
    out["rsi_oversold"] = (out["rsi_14"] < config.RSI_OVERSOLD).astype(float)
    out["rsi_overbought"] = (out["rsi_14"] > config.RSI_OVERBOUGHT).astype(float)
    prior_high = high.shift(1).rolling(config.BREAKOUT_WINDOW, min_periods=config.BREAKOUT_WINDOW).max()
    prior_low = low.shift(1).rolling(config.BREAKOUT_WINDOW, min_periods=config.BREAKOUT_WINDOW).min()
    out["breakout_up"] = (close > prior_high).astype(float)
    out["breakout_down"] = (close < prior_low).astype(float)
    out["volume_spike"] = (out["volume_zscore"] > config.VOLUME_SPIKE_Z).astype(float)

    return out


FEATURE_COLUMNS = [
    "return_1h", "return_4h", "return_24h", "return_72h", "return_168h",
    "atr_pct", "return_std_24h",
    "volume_zscore", "quote_volume_change",
    "rsi_14", "macd_hist",
    "dist_ema_20", "dist_ema_50", "dist_ema_200",
    "bollinger_pos",
    "dist_high_24h", "dist_low_24h", "dist_high_7d", "dist_low_7d",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "btc_return_1h", "eth_return_1h", "corr_btc",
    "fear_greed",
    "hour_of_day", "day_of_week",
    "ema_cross_state", "rsi_oversold", "rsi_overbought",
    "breakout_up", "breakout_down", "volume_spike",
]
