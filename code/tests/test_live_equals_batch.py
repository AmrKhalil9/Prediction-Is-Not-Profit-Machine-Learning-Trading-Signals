"""Features computed on only the last 300 candles (as the live app fetches)
must equal the batch features for those bars, once warm-up is past.

Fixed-window features (rolling mean/std/max/min, returns, RSI-14 which is
implemented as a fixed rolling window on purpose -- see features.py --,
Bollinger, volume z-score, candle shape, distance to N-bar high/low, the BTC/
ETH context join, Fear & Greed) need only their own window's worth of warm-up
and match to a tight numerical tolerance (see the rtol=1e-9 note below).

EMA/MACD-derived features are recursive with, in principle, infinite memory:
a finite 300-bar live window can only converge towards the true (full-history)
batch value, never match it exactly, because it has to start its recursion
from *some* seed (features.py seeds with an SMA of the first `span` values,
which converges faster than pandas' default single-value seed, but doesn't
eliminate the gap). The error after k recursive steps decays like
(1-alpha)^k * seed_error. EMA-20/50 and MACD (span <= 26) get well over 100
recursion steps within a 300-bar window and converge tight; EMA-200 only gets
~100 steps after its own 200-bar warm-up and is measured (below) to still be
off by ~2% -- a known, documented property of EMA in a finite window, not a
bug. If this ever needs to be tighter, the fix is a longer live fetch window,
not this test module.
"""
import numpy as np
import pandas as pd

from cryptolab.features import compute_features
from tests.conftest import make_synthetic_ohlcv

LIVE_WINDOW = 300
EXACT_COLUMNS = [
    "return_1h", "return_4h", "return_24h", "return_72h", "return_168h",
    "atr_pct", "return_std_24h",
    "volume_zscore", "quote_volume_change",
    "rsi_14",
    "bollinger_pos",
    "dist_high_24h", "dist_low_24h", "dist_high_7d", "dist_low_7d",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "btc_return_1h", "eth_return_1h", "corr_btc",
    "fear_greed",
    "hour_of_day", "day_of_week",
    "rsi_oversold", "rsi_overbought", "breakout_up", "breakout_down", "volume_spike",
]
TIGHT_APPROX_COLUMNS = ["macd_hist", "dist_ema_20", "dist_ema_50"]
LOOSE_APPROX_COLUMNS = ["dist_ema_200"]  # ~100 recursion steps only; see module docstring
# longest fixed window used anywhere is the 7d high/low (168 bars); give it
# margin before comparing exact columns.
WARMUP = 200
TAIL_FOR_APPROX = 20


def test_live_matches_batch_on_fixed_window_features(fear_greed_df):
    df_full = make_synthetic_ohlcv(n=2000, seed=11)
    df_live = df_full.iloc[-LIVE_WINDOW:].reset_index(drop=True)

    feats_batch = compute_features(df_full, btc_df=df_full, eth_df=df_full, fear_greed=fear_greed_df, symbol="BTCUSDT")
    feats_live = compute_features(df_live, btc_df=df_live, eth_df=df_live, fear_greed=fear_greed_df, symbol="BTCUSDT")

    batch_tail = feats_batch.iloc[-LIVE_WINDOW:].reset_index(drop=True)

    # rtol=1e-9, not bit-for-bit: pandas' rolling std/var use an incremental
    # update internally, so results can differ in the last float ulp or two
    # depending on how many prior rows were accumulated -- not a real leak.
    pd.testing.assert_frame_equal(
        batch_tail[EXACT_COLUMNS].iloc[WARMUP:].reset_index(drop=True),
        feats_live[EXACT_COLUMNS].iloc[WARMUP:].reset_index(drop=True),
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )


def test_live_converges_to_batch_on_ema_features(fear_greed_df):
    df_full = make_synthetic_ohlcv(n=2000, seed=11)
    df_live = df_full.iloc[-LIVE_WINDOW:].reset_index(drop=True)

    feats_batch = compute_features(df_full, btc_df=df_full, eth_df=df_full, fear_greed=fear_greed_df, symbol="BTCUSDT")
    feats_live = compute_features(df_live, btc_df=df_live, eth_df=df_live, fear_greed=fear_greed_df, symbol="BTCUSDT")

    batch_tail = feats_batch.iloc[-LIVE_WINDOW:].reset_index(drop=True)

    batch_tight = batch_tail[TIGHT_APPROX_COLUMNS].iloc[-TAIL_FOR_APPROX:].to_numpy(dtype=float)
    live_tight = feats_live[TIGHT_APPROX_COLUMNS].iloc[-TAIL_FOR_APPROX:].to_numpy(dtype=float)
    np.testing.assert_allclose(live_tight, batch_tight, rtol=1e-2, atol=1e-4)

    batch_loose = batch_tail[LOOSE_APPROX_COLUMNS].iloc[-TAIL_FOR_APPROX:].to_numpy(dtype=float)
    live_loose = feats_live[LOOSE_APPROX_COLUMNS].iloc[-TAIL_FOR_APPROX:].to_numpy(dtype=float)
    np.testing.assert_allclose(live_loose, batch_loose, rtol=5e-2, atol=1e-3)
