"""Backtest simulator — the project's go/no-go gate.

Given hourly candles and BUY signals, simulates paper trades under a triple-barrier
exit rule (take-profit / stop-loss / timeout, plus an optional SELL-model hook) with
fees and slippage on both sides, and reports trade-level and portfolio-level metrics.

Correctness beats features here: a wrong simulator makes a bad model look profitable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

TRADE_COLUMNS = [
    "pair",
    "signal_time",
    "entry_time",
    "entry_px",
    "exit_time",
    "exit_px",
    "exit_reason",
    "gross_ret",
    "net_ret",
    "bars_held",
]


@dataclass(frozen=True)
class BacktestConfig:
    tp: float = 0.03
    sl: float = 0.02
    horizon: int = 24
    fee: float = 0.001
    slippage: float = 0.0005
    max_concurrent: int = 10
    one_position_per_pair: bool = True


@dataclass
class OpenPosition:
    """Read-only view of an open trade, passed into sell_fn."""

    pair: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_px: float


SellFn = Callable[[str, pd.Timestamp, OpenPosition], bool]


def _net_ret(entry_px: float, exit_px: float, fee: float) -> tuple[float, float]:
    # gross_ret already carries the slippage baked into entry_px/exit_px (both fills are
    # moved against us). Fees are a further round-trip cost: paid on the notional at entry
    # (raises the cost basis) and again at exit (reduces the proceeds), so the net multiplier
    # is (1-fee)/(1+fee) applied to the gross multiplier.
    gross_ret = exit_px / entry_px - 1
    net_ret = (1 - fee) / (1 + fee) * (1 + gross_ret) - 1
    return gross_ret, net_ret


def resolve_hard_exit(
    entry_px: float,
    tp_level: float,
    sl_level: float,
    is_last_bar: bool,
    open_px: float,
    high_px: float,
    low_px: float,
    close_px: float,
    fee: float,
    slippage: float,
) -> Optional[dict]:
    """The hard TP/SL/timeout rule for a single bar of an open position, shared verbatim by
    the batch backtest (`_simulate_trade`) and the live runner (`cryptolab/runner/engine.py`)
    so the two can never silently disagree on a fill. Returns a dict with exit_px,
    exit_reason, gross_ret, net_ret if this bar closes the position, else None (meaning:
    keep holding / ask the SELL model).

    Exit order within the bar: barrier touches (this bar's high/low) are decided before
    anything else, since they can happen at any instant within the bar. SL is checked
    first, so a bar that touches both TP and SL counts as SL (conservative). Timeout is
    checked last, only on the horizon's final bar, so it never preempts a same-bar
    barrier touch.
    """
    hit_sl = low_px <= sl_level
    hit_tp = high_px >= tp_level

    if hit_sl:
        # If the bar opened already below the stop (a gap), the market never traded at the
        # stop price: the realistic fill is that open, not the barrier. Taking the lower of
        # the two keeps gap-downs from being recorded as a clean -sl loss.
        exit_px = min(sl_level, open_px) * (1 - slippage)  # selling: slippage against us
        gross_ret, net_ret = _net_ret(entry_px, exit_px, fee)
        return {"exit_px": exit_px, "exit_reason": "sl", "gross_ret": gross_ret, "net_ret": net_ret}
    if hit_tp:
        exit_px = tp_level * (1 - slippage)
        gross_ret, net_ret = _net_ret(entry_px, exit_px, fee)
        return {"exit_px": exit_px, "exit_reason": "tp", "gross_ret": gross_ret, "net_ret": net_ret}
    if is_last_bar:
        exit_px = close_px * (1 - slippage)
        gross_ret, net_ret = _net_ret(entry_px, exit_px, fee)
        return {"exit_px": exit_px, "exit_reason": "timeout", "gross_ret": gross_ret, "net_ret": net_ret}
    return None


def _simulate_trade(
    pair: str,
    df: pd.DataFrame,
    entry_idx: int,
    signal_time: pd.Timestamp,
    cfg: BacktestConfig,
    sell_fn: Optional[SellFn],
    delisting: str = "none",
) -> Optional[dict]:
    """Simulate one trade forward from its entry bar. With delisting="none" (default) this returns
    None if there are not enough future bars in `df` to honor the full horizon window (the signal is
    skipped rather than the trade being truncated). With delisting="liquidate" the trade runs to the
    last available bar of `df` and exits there at its close with exit_reason "delisted" when the data
    ends before a barrier or the horizon is reached (the caller handles administrative censoring)."""
    n = len(df)
    last_idx = entry_idx + cfg.horizon - 1
    if last_idx >= n and delisting == "none":
        return None
    end_idx = min(last_idx, n - 1)

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    idx = df.index

    entry_px = opens[entry_idx] * (1 + cfg.slippage)  # buying: slippage moves the fill against us
    entry_time = idx[entry_idx]
    tp_level = entry_px * (1 + cfg.tp)
    sl_level = entry_px * (1 - cfg.sl)
    position = OpenPosition(pair=pair, signal_time=signal_time, entry_time=entry_time, entry_px=entry_px)

    for i in range(entry_idx, end_idx + 1):
        bars_held = i - entry_idx + 1
        hard = resolve_hard_exit(
            entry_px, tp_level, sl_level, i == end_idx,
            opens[i], highs[i], lows[i], closes[i], cfg.fee, cfg.slippage,
        )
        if hard is not None:
            if hard["exit_reason"] == "timeout" and i < last_idx:
                hard["exit_reason"] = "delisted"  # data ended before the horizon: liquidate at last close
            return {
                "pair": pair, "signal_time": signal_time, "entry_time": entry_time,
                "entry_px": entry_px, "exit_time": idx[i], "bars_held": bars_held,
                **hard,
            }

        if sell_fn is not None and sell_fn(pair, idx[i], position):
            # sell_fn is evaluated at this bar's close; the exit fills at the next bar's open.
            exit_px = opens[i + 1] * (1 - cfg.slippage)
            gross_ret, net_ret = _net_ret(entry_px, exit_px, cfg.fee)
            return {
                "pair": pair, "signal_time": signal_time, "entry_time": entry_time,
                "entry_px": entry_px, "exit_time": idx[i + 1], "exit_px": exit_px,
                "exit_reason": "sell_fn", "gross_ret": gross_ret, "net_ret": net_ret,
                "bars_held": bars_held,
            }

    return None  # pragma: no cover — the i == last_idx branch above always returns first


def run_backtest(
    candles: dict[str, pd.DataFrame],
    signals: pd.DataFrame,
    cfg: BacktestConfig = BacktestConfig(),
    sell_fn: Optional[SellFn] = None,
    *,
    delisting: str = "none",
    sample_end: Optional[pd.Timestamp] = None,
) -> tuple[pd.DataFrame, dict]:
    """Simulate paper trades for every signal and return (trades_df, metrics).

    delisting="none" (default): an entry needs its full horizon in its pair's data.
    delisting="liquidate": an entry needs only its next bar. If a pair's data ends before a barrier or the
    horizon, the trade exits at the last close ("delisted"). Entries whose horizon runs past `sample_end`
    (the global end of the study, default: latest bar across `candles`) are skipped as "censored" when the
    pair's data reaches that end; pair-specific ends are delistings, not censoring. Pass the untruncated
    candles: a pair's data end is its last bar in `candles`.
    """
    if delisting not in ("none", "liquidate"):
        raise ValueError(f"unknown delisting policy {delisting!r}")
    if delisting != "none" and sample_end is None and candles:
        sample_end = max(df.index[-1] for df in candles.values())
    # Resolve each signal to its entry bar (the bar after the signal's bar) up front, then
    # process in entry-time order so the concurrency/one-per-pair bookkeeping is causal:
    # a signal's acceptance never depends on anything happening after its own entry.
    prepared = []
    skips = {"signal_not_found": 0, "insufficient_data": 0, "pair_open": 0, "max_concurrent": 0}
    if delisting != "none":
        skips["censored"] = 0
    for row in signals.itertuples(index=False):
        pair, sig_time = row.pair, row.time
        df = candles.get(pair)
        if df is None or sig_time not in df.index:
            skips["signal_not_found"] += 1
            continue
        sig_idx = df.index.get_loc(sig_time)
        entry_idx = sig_idx + 1
        if entry_idx >= len(df):
            skips["insufficient_data"] += 1
            continue
        prepared.append((df.index[entry_idx], pair, sig_time, entry_idx))

    prepared.sort(key=lambda x: x[0])  # stable sort: ties keep the input's relative order

    trades: list[dict] = []
    active: list[tuple[str, pd.Timestamp]] = []  # (pair, exit_time) for currently open trades
    open_pairs: set[str] = set()

    for entry_time, pair, sig_time, entry_idx in prepared:
        # Free capacity from positions that have already closed by this entry time.
        still_active = []
        for p, exit_time in active:
            # Strictly before: a position exiting during bar t (TP/SL, exit_time == t) is still
            # open at t's open, so it cannot free its slot for an entry at t's open.
            if exit_time < entry_time:
                open_pairs.discard(p)
            else:
                still_active.append((p, exit_time))
        active = still_active

        if cfg.one_position_per_pair and pair in open_pairs:
            skips["pair_open"] += 1
            continue
        if len(active) >= cfg.max_concurrent:
            skips["max_concurrent"] += 1
            continue
        df = candles[pair]
        if (delisting != "none" and entry_idx + cfg.horizon - 1 >= len(df)
                and df.index[-1] >= sample_end):
            skips["censored"] += 1  # horizon runs past the end of the study, not a delisting
            continue

        trade = _simulate_trade(pair, df, entry_idx, sig_time, cfg, sell_fn, delisting)
        if trade is None:
            skips["insufficient_data"] += 1
            continue

        trades.append(trade)
        active.append((pair, trade["exit_time"]))
        open_pairs.add(pair)

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    metrics = compute_metrics(trades_df, candles, skips=skips)
    return trades_df, metrics


def _profit_factor(net_ret: pd.Series) -> float:
    gains = net_ret[net_ret > 0].sum()
    losses = -net_ret[net_ret < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else float("nan")
    return gains / losses


def _equity_curve(trades_df: pd.DataFrame) -> pd.Series:
    # Equal-weight, fully-reinvested equity curve: trades are compounded in the order they
    # close. This ignores the fact that positions can overlap (up to max_concurrent at once)
    # rather than modeling per-slot capital — a documented simplification for reporting.
    ordered = trades_df.sort_values("exit_time")
    equity = (1 + ordered["net_ret"]).cumprod()
    return equity


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    return drawdown.min()


def _exposure(trades_df: pd.DataFrame, candles: dict[str, pd.DataFrame]) -> float:
    if trades_df.empty or not candles:
        return 0.0
    intervals = sorted(zip(trades_df["entry_time"], trades_df["exit_time"]))
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        last_s, last_e = merged[-1]
        if s <= last_e:
            merged[-1] = (last_s, max(last_e, e))
        else:
            merged.append((s, e))
    covered = sum((e - s).total_seconds() for s, e in merged)
    total_start = min(df.index[0] for df in candles.values())
    total_end = max(df.index[-1] for df in candles.values())
    total = (total_end - total_start).total_seconds()
    return covered / total if total > 0 else 0.0


def _breakdown(trades_df: pd.DataFrame, key: pd.Series, name: str) -> pd.DataFrame:
    if trades_df.empty:
        return pd.DataFrame(columns=[name, "n_trades", "win_rate", "avg_net_ret",
                                      "median_net_ret", "profit_factor", "compounded_return"])
    rows = []
    for group_key, g in trades_df.groupby(key):
        equity = (1 + g.sort_values("exit_time")["net_ret"]).cumprod()
        rows.append({
            name: group_key,
            "n_trades": len(g),
            "win_rate": (g["net_ret"] > 0).mean(),
            "avg_net_ret": g["net_ret"].mean(),
            "median_net_ret": g["net_ret"].median(),
            "profit_factor": _profit_factor(g["net_ret"]),
            "compounded_return": equity.iloc[-1] - 1,
        })
    return pd.DataFrame(rows)


def compute_metrics(
    trades_df: pd.DataFrame,
    candles: Optional[dict[str, pd.DataFrame]] = None,
    skips: Optional[dict[str, int]] = None,
) -> dict:
    """Trade-level and portfolio-level metrics for a trades DataFrame from run_backtest."""
    candles = candles or {}
    n_trades = len(trades_df)
    if n_trades == 0:
        return {
            "n_trades": 0, "win_rate": np.nan, "avg_net_ret": np.nan, "median_net_ret": np.nan,
            "profit_factor": np.nan, "compounded_return": 0.0, "max_drawdown": 0.0,
            "sharpe": np.nan, "exposure": 0.0, "skips": skips or {},
            "per_pair": _breakdown(trades_df, trades_df.get("pair"), "pair"),
            "per_month": _breakdown(trades_df, trades_df.get("exit_time"), "month"),
        }

    equity = _equity_curve(trades_df)
    net = trades_df["net_ret"]
    std = net.std(ddof=1)
    # Per-trade Sharpe-like ratio: mean/std of trade returns. Not annualized — holding
    # periods vary bar-by-bar up to `horizon`, so there is no single scaling factor.
    sharpe = net.mean() / std if std and not np.isnan(std) and std > 0 else np.nan

    per_pair = _breakdown(trades_df, trades_df["pair"], "pair")
    month_key = trades_df["exit_time"].dt.tz_convert("UTC").dt.strftime("%Y-%m")
    per_month = _breakdown(trades_df, month_key, "month")

    return {
        "n_trades": n_trades,
        "win_rate": (net > 0).mean(),
        "avg_net_ret": net.mean(),
        "median_net_ret": net.median(),
        "profit_factor": _profit_factor(net),
        "compounded_return": equity.iloc[-1] - 1,
        "max_drawdown": _max_drawdown(equity),
        "sharpe": sharpe,
        "exposure": _exposure(trades_df, candles),
        "skips": skips or {},
        "per_pair": per_pair,
        "per_month": per_month,
    }
