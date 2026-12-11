"""Single source of truth for feature/label/split parameters.

Kept in one place, so nothing downstream (LightGBM,
backtest, live app) can silently disagree with what the data/labels/split were
built with.
"""
from __future__ import annotations

# --- features.py ---------------------------------------------------------
RETURN_HOURS = (1, 4, 24, 72, 168)
ATR_PERIOD = 14
RETURN_STD_WINDOW = 24  # rolling std of 1h returns ("rolling std" volatility feature)
VOLUME_Z_WINDOW = 20
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
EMA_SPANS = (20, 50, 200)
BOLLINGER_WINDOW = 20
BOLLINGER_STD = 2.0
HIGH_LOW_WINDOWS = {"24h": 24, "7d": 168}
BTC_CORR_WINDOW = 24  # rolling correlation of 1h returns vs BTC
BREAKOUT_WINDOW = 24  # close breaks above/below the prior 24h range
VOLUME_SPIKE_Z = 2.0  # volume z-score above this counts as a "spike" flag
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

# --- labels.py (Phase 3) --------------------------------------------------
# One set of triple-barrier parameters, shared by the BUY label and the SELL
# (exit-decision) simulation -- both are about the same hypothetical position.
TP_PCT = 0.03
SL_PCT = -0.02
HORIZON_BARS = 24
SELL_ENTRY_STRIDE_BARS = 4  # a simulated SELL-side position is opened every N bars

# --- split.py (Phase 4) ---------------------------------------------------
TRAIN_START = "2022-10-01"
TRAIN_END = "2024-12-31 23:59:59"
VAL_START = "2025-01-01"
VAL_END = "2025-06-30 23:59:59"
TEST_START = "2025-07-01"
PURGE_HOURS = 24
