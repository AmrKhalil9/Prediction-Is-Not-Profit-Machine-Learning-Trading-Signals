"""Pick the BUY probability threshold on val only, maximising expected net return
per trade after costs -- never touches test.

Per-trade expected net return at threshold t is estimated directly from the val
BUY labels (WIN/LOSS), not from a backtest: win_rate(t) * TP + (1 - win_rate(t)) * SL
- round_trip_cost. This is the same arithmetic the task's break-even numbers are
built from (TP=+3%, SL=-2%, ~0.3% costs -> ~46% break-even win rate vs. a ~28% base
rate), and it only needs the label, not a candle-level simulation, so it is cheap to
sweep a fine grid of thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cryptolab import config

# fee + slippage on both sides of a round trip, matching cryptolab.backtest.BacktestConfig's
# defaults (0.1% fee and 0.05% slippage per side): 2*(0.001+0.0005) = 0.003 (~0.3%).
ROUND_TRIP_COST = 0.003


@dataclass
class ThresholdResult:
    threshold: float
    n_signals: int
    win_rate: float
    expected_net_return: float
    curve: pd.DataFrame


def pick_buy_threshold(
    probs: np.ndarray,
    wins: np.ndarray,
    thresholds: np.ndarray | None = None,
    tp: float = config.TP_PCT,
    sl: float = config.SL_PCT,
    cost: float = ROUND_TRIP_COST,
    min_signals: int = 100,
) -> ThresholdResult:
    """`probs`: calibrated P(WIN) per val row. `wins`: boolean/0-1 array, same length,
    True where the row's BUY label is WIN. Returns the threshold in `thresholds` (or a
    default 0.01-step grid over [0.05, 0.95]) with at least `min_signals` val rows at
    or above it, that maximises the expected net return per trade; raises if no
    threshold clears `min_signals`."""
    probs = np.asarray(probs, dtype=float)
    wins = np.asarray(wins, dtype=bool)
    if len(probs) != len(wins):
        raise ValueError("probs and wins must be the same length")
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 4)

    n_total = len(probs)
    rows = []
    for t in thresholds:
        mask = probs >= t
        n = int(mask.sum())
        if n == 0:
            win_rate = float("nan")
            expected_net_return = float("nan")
        else:
            win_rate = float(wins[mask].mean())
            expected_net_return = win_rate * tp + (1.0 - win_rate) * sl - cost
        rows.append({
            "threshold": float(t),
            "n_signals": n,
            "coverage": (n / n_total) if n_total else 0.0,
            "precision": win_rate,
            "expected_net_return": expected_net_return,
        })
    curve = pd.DataFrame(rows)

    eligible = curve[curve["n_signals"] >= min_signals]
    if eligible.empty:
        raise ValueError(
            f"no threshold yields >= {min_signals} val signals "
            f"(best available: {int(curve['n_signals'].max())})"
        )
    best = eligible.loc[eligible["expected_net_return"].idxmax()]
    return ThresholdResult(
        threshold=float(best["threshold"]),
        n_signals=int(best["n_signals"]),
        win_rate=float(best["precision"]),
        expected_net_return=float(best["expected_net_return"]),
        curve=curve,
    )
