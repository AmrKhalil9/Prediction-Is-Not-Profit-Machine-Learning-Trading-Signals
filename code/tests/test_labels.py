"""Hand-built candle sequences for the BUY label's four cases: TP first, SL
first, both touched in one bar (must be LOSS), and timeout. Also basic shape
checks for the SELL simulated-position dataset.
"""
import numpy as np
import pandas as pd

from cryptolab import config
from cryptolab.labels import compute_buy_labels, compute_sell_dataset


def _bars(rows):
    """rows: list of (open, high, low, close). Returns a minimal OHLC df."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    return df


def _entry_and_horizon(entry_price=100.0, horizon=None):
    horizon = horizon or config.HORIZON_BARS
    tp = entry_price * (1 + config.TP_PCT)
    sl = entry_price * (1 + config.SL_PCT)
    return entry_price, tp, sl, horizon


def test_buy_label_tp_first_is_win():
    entry_price, tp, sl, horizon = _entry_and_horizon()
    # bar 0 = the labeled bar t; bar 1 = entry bar (open=entry_price); TP touched at bar 2, SL never.
    rows = [(99, 100, 98, entry_price)]  # bar t (open irrelevant to the label)
    rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))  # bar t+1, entry bar
    rows.append((entry_price, tp + 1, entry_price - 0.1, tp))  # bar t+2: high clears TP, low stays above SL
    for _ in range(horizon - 2):
        rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))  # flat filler, never touches SL
    df = _bars(rows)
    labels = compute_buy_labels(df)
    assert labels.iloc[0] == "WIN"


def test_buy_label_sl_first_is_loss():
    entry_price, tp, sl, horizon = _entry_and_horizon()
    rows = [(99, 100, 98, entry_price)]
    rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))  # entry bar
    rows.append((entry_price, entry_price + 0.1, sl - 1, sl))  # bar t+2: low clears SL, high stays below TP
    for _ in range(horizon - 2):
        rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))
    df = _bars(rows)
    labels = compute_buy_labels(df)
    assert labels.iloc[0] == "LOSS"


def test_buy_label_both_touched_in_one_bar_is_loss():
    entry_price, tp, sl, horizon = _entry_and_horizon()
    rows = [(99, 100, 98, entry_price)]
    rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))  # entry bar
    rows.append((entry_price, tp + 1, sl - 1, entry_price))  # bar t+2 touches BOTH tp and sl
    for _ in range(horizon - 2):
        rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))
    df = _bars(rows)
    labels = compute_buy_labels(df)
    assert labels.iloc[0] == "LOSS"


def test_buy_label_timeout_is_loss():
    entry_price, tp, sl, horizon = _entry_and_horizon()
    rows = [(99, 100, 98, entry_price)]
    rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))  # entry bar
    # every subsequent bar stays strictly between SL and TP: neither ever touched
    for _ in range(horizon - 1):
        rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))
    df = _bars(rows)
    labels = compute_buy_labels(df)
    assert labels.iloc[0] == "LOSS"


def test_buy_label_nan_when_not_enough_future_data():
    entry_price, tp, sl, horizon = _entry_and_horizon()
    rows = [(entry_price, entry_price + 0.1, entry_price - 0.1, entry_price) for _ in range(5)]
    df = _bars(rows)
    labels = compute_buy_labels(df)
    # bar 0 needs bars 1..horizon to exist; with only 5 bars total that's impossible
    assert pd.isna(labels.iloc[0])


def test_sell_dataset_exit_on_sl_path():
    entry_price, tp, sl, horizon = _entry_and_horizon()
    rows = [(99, 100, 98, entry_price)]  # sampled entry bar (index 0)
    rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))  # entry bar (t+1)
    # price drifts down for a few bars, then SL is hit
    rows.append((entry_price, entry_price + 0.1, entry_price - 0.5, entry_price - 0.5))
    rows.append((entry_price - 0.5, entry_price - 0.4, sl - 1, sl))  # SL hit here
    for _ in range(horizon - 3):
        rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))
    df = _bars(rows)
    sell_df = compute_sell_dataset(df)
    pos = sell_df[sell_df["entry_idx"] == 1].sort_values("hours_held")
    assert len(pos) == 3  # hours 0,1,2 -- position closes the bar SL is hit (hour 2)
    assert pos["sell_label"].tolist() == ["EXIT", "EXIT", "EXIT"]  # SL is always ahead from every one of these hours


def test_sell_dataset_hold_on_path_to_tp():
    entry_price, tp, sl, horizon = _entry_and_horizon()
    rows = [(99, 100, 98, entry_price)]
    rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))  # entry bar
    rows.append((entry_price, entry_price + 0.2, entry_price - 0.1, entry_price + 0.1))
    rows.append((entry_price, tp + 1, entry_price - 0.1, tp))  # TP hit here, SL never touched
    for _ in range(horizon - 3):
        rows.append((entry_price, entry_price + 0.1, entry_price - 0.1, entry_price))
    df = _bars(rows)
    sell_df = compute_sell_dataset(df)
    pos = sell_df[sell_df["entry_idx"] == 1].sort_values("hours_held")
    assert len(pos) == 3
    assert pos["sell_label"].tolist() == ["HOLD", "HOLD", "HOLD"]


def test_sell_dataset_sampling_stride_and_columns():
    n = 200
    rows = [(100, 101, 99, 100) for _ in range(n)]
    df = _bars(rows)
    sell_df = compute_sell_dataset(df)
    expected_entries = sorted(set(sell_df["entry_idx"]))
    # entries are sampled every SELL_ENTRY_STRIDE_BARS bars, at e+1 for e = 0, stride, 2*stride, ...
    implied_e = [idx - 1 for idx in expected_entries]
    assert implied_e == list(range(0, max(implied_e) + 1, config.SELL_ENTRY_STRIDE_BARS))
    for col in ["row_idx", "entry_idx", "hours_held", "unrealized_pnl_pct", "dist_to_tp_pct", "dist_to_sl_pct", "sell_label"]:
        assert col in sell_df.columns
    # flat price never hits TP/SL -> every position runs the full horizon and times out;
    # with a perfectly flat close, "timeout close < current close" is False everywhere -> HOLD
    assert set(sell_df["sell_label"]) == {"HOLD"}
    assert (sell_df.groupby("entry_idx").size() == config.HORIZON_BARS).all()
