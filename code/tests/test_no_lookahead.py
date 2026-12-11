"""The most important test in the project (see the paper).

A feature at bar t must be a pure function of bars <= t. We prove this two
ways: appending brand-new future rows must not change any earlier feature
value, and perturbing existing future rows (to wild, unrealistic values) must
not change any earlier feature value either. Both checks run over the WHOLE
feature dataframe, so every feature -- including every rolling and EMA one --
is covered, not just a hand-picked subset.

Compared with a tight numerical tolerance (rtol=1e-9), not bit-for-bit: pandas'
rolling std/var use an incremental (Welford-style) update internally, so the
same 24-bar window can differ in its last 1-2 float ulps depending on how many
prior rows were accumulated before it -- a benign floating-point artifact, not
a look-ahead leak. 1e-9 is far tighter than anything a real leak would produce.
"""
import numpy as np
import pandas as pd

from cryptolab.features import FEATURE_COLUMNS, compute_features
from tests.conftest import make_synthetic_ohlcv

CUTOFF = 300


def _features_for(df, fear_greed, symbol="BTCUSDT"):
    return compute_features(df, btc_df=df, eth_df=df, fear_greed=fear_greed, symbol=symbol)


def test_every_declared_feature_column_is_produced(fear_greed_df):
    df = make_synthetic_ohlcv(n=400)
    feats = _features_for(df, fear_greed_df)
    for col in FEATURE_COLUMNS:
        assert col in feats.columns, f"missing feature column: {col}"
    assert "ts" in feats.columns


def test_appending_future_rows_does_not_change_past_features(fear_greed_df):
    df_full = make_synthetic_ohlcv(n=500)
    df_short = df_full.iloc[:CUTOFF].reset_index(drop=True)

    feats_short = _features_for(df_short, fear_greed_df)
    feats_full = _features_for(df_full, fear_greed_df)

    pd.testing.assert_frame_equal(
        feats_short.reset_index(drop=True),
        feats_full.iloc[:CUTOFF].reset_index(drop=True),
        check_exact=False, rtol=1e-9, atol=1e-12,
    )


def test_perturbing_future_rows_does_not_change_past_features(fear_greed_df):
    df_full = make_synthetic_ohlcv(n=500)
    df_perturbed = df_full.copy()
    rng = np.random.default_rng(999)
    future_mask = df_perturbed.index >= CUTOFF
    n_future = int(future_mask.sum())
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df_perturbed.loc[future_mask, col] = df_perturbed.loc[future_mask, col] * rng.uniform(
            0.3, 3.0, size=n_future
        )

    feats_orig = _features_for(df_full, fear_greed_df)
    feats_perturbed = _features_for(df_perturbed, fear_greed_df)

    pd.testing.assert_frame_equal(
        feats_orig.iloc[:CUTOFF].reset_index(drop=True),
        feats_perturbed.iloc[:CUTOFF].reset_index(drop=True),
        check_exact=False, rtol=1e-9, atol=1e-12,
    )


def test_perturbing_btc_eth_context_future_rows_does_not_change_past_features(fear_greed_df):
    """The BTC/ETH context join (merge_asof) is a second place look-ahead
    could sneak in: perturb the *context* series' future values only."""
    df = make_synthetic_ohlcv(n=500, seed=1)
    btc_full = make_synthetic_ohlcv(n=500, seed=2)
    btc_perturbed = btc_full.copy()
    rng = np.random.default_rng(7)
    future_mask = btc_perturbed.index >= CUTOFF
    btc_perturbed.loc[future_mask, "close"] = btc_perturbed.loc[future_mask, "close"] * rng.uniform(
        0.2, 5.0, size=int(future_mask.sum())
    )

    feats_orig = compute_features(df, btc_df=btc_full, eth_df=btc_full, fear_greed=fear_greed_df, symbol="ETHUSDT")
    feats_perturbed = compute_features(
        df, btc_df=btc_perturbed, eth_df=btc_perturbed, fear_greed=fear_greed_df, symbol="ETHUSDT"
    )

    pd.testing.assert_frame_equal(
        feats_orig.iloc[:CUTOFF].reset_index(drop=True),
        feats_perturbed.iloc[:CUTOFF].reset_index(drop=True),
        check_exact=False, rtol=1e-9, atol=1e-12,
    )


def test_features_survive_mixed_datetime64_resolutions(fear_greed_df):
    """Regression test: real parquet files round-trip with different
    datetime64 resolutions (e.g. ms for klines written via `unit="ms"`, us or
    ns elsewhere), and pandas' merge_asof rejects a resolution mismatch
    outright. compute_features must not depend on every caller happening to
    hand it the same resolution everywhere."""
    df = make_synthetic_ohlcv(n=400, seed=5)
    df_ms = df.copy()
    df_ms["ts"] = pd.DatetimeIndex(df_ms["ts"]).as_unit("ms")
    btc_us = df.copy()
    btc_us["ts"] = pd.DatetimeIndex(btc_us["ts"]).as_unit("us")
    fg_ns = fear_greed_df.copy()
    fg_ns["date"] = pd.DatetimeIndex(fg_ns["date"]).as_unit("ns")

    feats = compute_features(df_ms, btc_df=btc_us, eth_df=btc_us, fear_greed=fg_ns, symbol="BTCUSDT")
    assert len(feats) == len(df)
    assert feats["fear_greed"].notna().any()


def test_future_fear_greed_values_do_not_affect_past_bars():
    df = make_synthetic_ohlcv(n=400, seed=3)
    days = pd.date_range(
        df["ts"].min().normalize() - pd.Timedelta(days=2),
        df["ts"].max().normalize() + pd.Timedelta(days=2),
        freq="1D",
        tz="UTC",
    )
    fg_a = pd.DataFrame({"date": days, "value": [50] * len(days), "classification": ["Neutral"] * len(days)})
    fg_b = fg_a.copy()

    # Change only the F&G value that feeds the LAST bar's day (bar_day - 1,
    # per the one-day lag). Every bar on an earlier calendar day must be
    # completely unaffected; only bars on the last calendar day should change.
    last_bar_day = df["ts"].max().normalize()
    target_lag_day = last_bar_day - pd.Timedelta(days=1)
    fg_b.loc[fg_b["date"] == target_lag_day, "value"] = 1

    feats_a = compute_features(df, btc_df=df, eth_df=df, fear_greed=fg_a, symbol="BTCUSDT")
    feats_b = compute_features(df, btc_df=df, eth_df=df, fear_greed=fg_b, symbol="BTCUSDT")

    unaffected = df["ts"].dt.normalize() != last_bar_day
    pd.testing.assert_series_equal(
        feats_a.loc[unaffected, "fear_greed"].reset_index(drop=True),
        feats_b.loc[unaffected, "fear_greed"].reset_index(drop=True),
    )
    affected = ~unaffected
    assert affected.any(), "test needs at least one bar on the last calendar day"
    assert (feats_a.loc[affected, "fear_greed"] != feats_b.loc[affected, "fear_greed"]).all()
