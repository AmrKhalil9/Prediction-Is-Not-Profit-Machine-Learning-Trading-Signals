"""Triple-barrier labels for the BUY model, and the simulated-position dataset
for the SELL (exit-decision) model. All parameters live in cryptolab.config.

These are training TARGETS, not features: they look forward in time on
purpose (that's what a label is). The no-look-ahead rule in the protocol is about
cryptolab/features.py, never about this module. What labels.py must get right
instead is: never look further forward than HORIZON_BARS, and never use a
different horizon in the label than the one the split's purge is sized for
(cryptolab/split.py purges exactly HORIZON_BARS hours at each boundary).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cryptolab import config

OHLC_COLS = ["open", "high", "low", "close"]


def compute_buy_labels(df: pd.DataFrame, cfg=config) -> pd.Series:
    """BUY label for every bar t: enter at open[t+1]. WIN if the high reaches
    TP (entry * (1+TP_PCT)) before the low reaches SL (entry * (1+SL_PCT))
    within HORIZON_BARS bars (t+1 .. t+HORIZON_BARS). A bar that touches both
    levels counts as LOSS (the conservative choice). Timeout (neither touched)
    also counts as LOSS.

    `cfg` supplies TP_PCT/SL_PCT/HORIZON_BARS -- defaults to cryptolab.config
    (the 1h run's fixed parameters), but any object with those three
    attributes works (e.g. a barrier candidate namespace for the 5m run's
    val-only comparison in cryptolab.config_5m.BARRIER_CANDIDATES).

    Returns a Series aligned to df.index: "WIN" / "LOSS", or NaN for the last
    `HORIZON_BARS + 1` rows where there isn't enough future data to know the
    outcome (no look-ahead violation -- those rows just can't be labeled yet).
    """
    missing = set(OHLC_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"compute_buy_labels: df missing columns {missing}")

    n = len(df)
    horizon = cfg.HORIZON_BARS
    open_ = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    labels = np.full(n, np.nan, dtype=object)
    last_valid_e = n - 1 - horizon  # need bars e+1 .. e+horizon to all exist
    for e in range(0, max(last_valid_e + 1, 0)):
        entry_price = open_[e + 1]
        tp_price = entry_price * (1 + cfg.TP_PCT)
        sl_price = entry_price * (1 + cfg.SL_PCT)
        window_hi = high[e + 1 : e + 1 + horizon]
        window_lo = low[e + 1 : e + 1 + horizon]
        tp_hit = window_hi >= tp_price
        sl_hit = window_lo <= sl_price
        combined = tp_hit | sl_hit
        if combined.any():
            k = int(np.argmax(combined))  # first bar (in time) touching either level
            labels[e] = "LOSS" if sl_hit[k] else "WIN"
        else:
            labels[e] = "LOSS"  # timeout

    return pd.Series(labels, index=df.index, name="buy_label")


def compute_sell_dataset(df: pd.DataFrame, cfg=config) -> pd.DataFrame:
    """Simulated long positions for the SELL (exit-decision) model.

    A position is opened every SELL_ENTRY_STRIDE_BARS bars, entered at
    open[e+1] exactly like the BUY label, with the same TP/SL/horizon. It then
    generates one row per held hour (r = 0, 1, 2, ... = hours since entry)
    until the position actually closes -- TP hit, SL hit, or the horizon
    timeout, whichever comes first in reality.

    Each row's label is the EXIT/HOLD decision as seen FROM that hour, looking
    at what remains of the *same* original horizon:
      EXIT if, from this hour onward, SL would be touched at-or-before TP
            within the remaining horizon, OR neither is touched and the
            timeout bar's close is below this hour's close (holding to the
            end would leave you worse off than exiting now);
      HOLD otherwise (including "TP would be reached first").

    Columns: row_idx (absolute bar index the hour falls on, for joining
    market features), entry_idx, hours_held, unrealized_pnl_pct,
    dist_to_tp_pct, dist_to_sl_pct, sell_label.
    """
    missing = set(OHLC_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"compute_sell_dataset: df missing columns {missing}")

    n = len(df)
    horizon = cfg.HORIZON_BARS
    stride = cfg.SELL_ENTRY_STRIDE_BARS
    open_ = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    last_valid_e = n - 1 - horizon
    rows = []
    for e in range(0, max(last_valid_e + 1, 0), stride):
        entry_idx = e + 1
        entry_price = open_[entry_idx]
        tp_price = entry_price * (1 + cfg.TP_PCT)
        sl_price = entry_price * (1 + cfg.SL_PCT)

        window_hi = high[entry_idx : entry_idx + horizon]
        window_lo = low[entry_idx : entry_idx + horizon]
        window_close = close[entry_idx : entry_idx + horizon]
        tp_hit = window_hi >= tp_price
        sl_hit = window_lo <= sl_price
        combined = tp_hit | sl_hit
        timeout_close = window_close[-1]

        for r in range(horizon):
            cur_close = window_close[r]
            rest = combined[r:]
            if rest.any():
                k = r + int(np.argmax(rest))
                exit_now = bool(sl_hit[k])  # SL at-or-before TP from here -> EXIT
            else:
                exit_now = bool(timeout_close < cur_close)

            rows.append(
                {
                    "row_idx": entry_idx + r,
                    "entry_idx": entry_idx,
                    "hours_held": r,
                    "unrealized_pnl_pct": (cur_close - entry_price) / entry_price,
                    "dist_to_tp_pct": (tp_price - cur_close) / cur_close,
                    "dist_to_sl_pct": (cur_close - sl_price) / cur_close,
                    "sell_label": "EXIT" if exit_now else "HOLD",
                }
            )

            if combined[r] or r == horizon - 1:
                break  # position actually closed (TP/SL hit, or timeout)

    return pd.DataFrame(
        rows,
        columns=[
            "row_idx",
            "entry_idx",
            "hours_held",
            "unrealized_pnl_pct",
            "dist_to_tp_pct",
            "dist_to_sl_pct",
            "sell_label",
        ],
    )
