"""Baselines run through the same backtest engine and config as any model, so their
numbers are directly comparable to a model's: buy-and-hold, random entries, and a
classic EMA/RSI rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cryptolab.backtest import BacktestConfig, run_backtest


def buy_and_hold(
    candles: dict[str, pd.DataFrame],
    cfg: BacktestConfig = BacktestConfig(),
) -> tuple[pd.DataFrame, float]:
    """Buy at the first open and sell at the last close of each pair's series, once,
    with the same fee/slippage round-trip cost as any other trade. Returns a per-pair
    DataFrame and the equal-weight average return across pairs."""
    rows = []
    for pair, df in candles.items():
        if len(df) < 2:
            continue
        entry_px = df["open"].iloc[0] * (1 + cfg.slippage)
        exit_px = df["close"].iloc[-1] * (1 - cfg.slippage)
        gross_ret = exit_px / entry_px - 1
        net_ret = (1 - cfg.fee) / (1 + cfg.fee) * (1 + gross_ret) - 1
        rows.append({
            "pair": pair,
            "entry_time": df.index[0],
            "exit_time": df.index[-1],
            "net_ret": net_ret,
        })
    per_pair = pd.DataFrame(rows)
    equal_weight_ret = per_pair["net_ret"].mean() if not per_pair.empty else float("nan")
    return per_pair, equal_weight_ret


def random_entries(
    candles: dict[str, pd.DataFrame],
    model_signals: pd.DataFrame,
    cfg: BacktestConfig = BacktestConfig(),
    n_repeats: int = 100,
    seed: int = 0,
    sell_fn=None,
) -> dict:
    """Random-entry baseline: same signal count, pairs and period as `model_signals`,
    repeated `n_repeats` times with a seeded RNG. Reports the mean and 5th/95th
    percentile of each headline metric across repeats, plus the raw per-repeat table."""
    n_signals = len(model_signals)
    pairs = model_signals["pair"].unique().tolist()
    if n_signals == 0 or not pairs:
        empty = pd.DataFrame()
        return {"runs": empty, "mean": {}, "p05": {}, "p95": {}}

    lo, hi = model_signals["time"].min(), model_signals["time"].max()

    # Pool of (pair, time) candidates within the model's period and pair set, restricted
    # to bars that actually have a next bar to enter on (same constraint run_backtest
    # applies), so a random draw is never wasted on an unusable signal.
    pool = []
    for pair in pairs:
        df = candles.get(pair)
        if df is None:
            continue
        in_period = df.index[(df.index >= lo) & (df.index <= hi)]
        usable = in_period[:-1] if len(in_period) else in_period
        pool.extend((pair, t) for t in usable)
    pool = np.array(pool, dtype=object)

    rng = np.random.default_rng(seed)
    metric_keys = ["n_trades", "win_rate", "avg_net_ret", "median_net_ret",
                   "profit_factor", "compounded_return", "max_drawdown", "sharpe", "exposure"]
    records = []
    for rep in range(n_repeats):
        draw_idx = rng.choice(len(pool), size=min(n_signals, len(pool)), replace=False)
        draw = pool[draw_idx]
        sig = pd.DataFrame({
            "pair": [d[0] for d in draw],
            "time": [d[1] for d in draw],
            "prob": 1.0,
        })
        _, metrics = run_backtest(candles, sig, cfg=cfg, sell_fn=sell_fn)
        records.append({"repeat": rep, **{k: metrics[k] for k in metric_keys}})

    runs = pd.DataFrame(records)
    mean = runs[metric_keys].mean().to_dict()
    p05 = runs[metric_keys].quantile(0.05).to_dict()
    p95 = runs[metric_keys].quantile(0.95).to_dict()
    return {"runs": runs, "mean": mean, "p05": p05, "p95": p95}


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothed moving average: causal, first value is a simple mean of the
    first `period` observations, then an exponential-style rolling update."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return pd.Series(out, index=series.index)
    out[period - 1] = values[:period].mean()
    for i in range(period, len(values)):
        out[i] = (out[i - 1] * (period - 1) + values[i]) / period
    return pd.Series(out, index=series.index)


def _rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff().fillna(0.0)  # first bar has no prior close to diff against
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = _wilder_rma(gain, period)
    avg_loss = _wilder_rma(loss, period)
    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    rsi[(avg_loss == 0) & (avg_gain > 0)] = 100.0
    rsi[(avg_loss == 0) & (avg_gain == 0)] = 50.0
    return rsi


def ema_rsi_signals(candles: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Classic rule, computed with no look-ahead (EMA and Wilder RSI are both causal —
    each bar's value depends only on bars up to and including it): EMA50 > EMA200 and
    RSI-14 < 35. Fires a signal on every bar where the condition holds; the backtest
    engine itself skips repeat signals while a pair already has an open position."""
    rows = []
    for pair, df in candles.items():
        close = df["close"]
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean()
        rsi14 = _rsi_wilder(close, 14)
        cond = (ema50 > ema200) & (rsi14 < 35)
        times = df.index[cond.to_numpy()]
        rows.extend({"pair": pair, "time": t, "prob": 1.0} for t in times)
    return pd.DataFrame(rows, columns=["pair", "time", "prob"])


def ema_rsi_rule(
    candles: dict[str, pd.DataFrame],
    cfg: BacktestConfig = BacktestConfig(),
    sell_fn=None,
) -> tuple[pd.DataFrame, dict]:
    signals = ema_rsi_signals(candles)
    return run_backtest(candles, signals, cfg=cfg, sell_fn=sell_fn)
