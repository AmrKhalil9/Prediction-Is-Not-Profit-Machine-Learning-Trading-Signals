"""End-to-end LightGBM pipeline and go/no-go gate.

CLI:
    python -m cryptolab.models.gate --data data --out <dir>

Pipeline: load train -> train BUY+SELL models -> calibrate on val -> pick the BUY
threshold on val -> pick the SELL threshold on val via a small backtest sweep ->
touch test EXACTLY ONCE: generate test signals, backtest with and without the SELL
model, run the baselines on the same test period, decide PASS/FAIL, and write
<out>/GATE.md and <out>/gate.json.

Primary vs. secondary verdict: the paper defines the random-entry and
buy-and-hold baselines with "the same +3/-2/24h rules" -- i.e. plain TP/SL/timeout,
no learned exit. So the *primary* PASS/FAIL here is computed on the backtest
WITHOUT the SELL model, since that is the only variant using identical exit
mechanics to every baseline it's compared against (an apples-to-apples test of
whether the BUY model's entries alone beat random entries and buy-and-hold). The
WITH-SELL-model backtest -- the actual dry-run app's behaviour -- is reported
alongside as a secondary "does the SELL model help further" verdict, using the
same baselines, but never substituted for the primary decision.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from cryptolab import config
from cryptolab.backtest import BacktestConfig, OpenPosition, run_backtest
from cryptolab.baselines import buy_and_hold, ema_rsi_signals, random_entries
from cryptolab.features import FEATURE_COLUMNS
from cryptolab.models.data import (
    SplitTracker,
    discover_pairs,
    load_candles,
    load_feature_lookup,
    load_pooled_buy,
    load_pooled_sell,
)
from cryptolab.models.lgbm import (
    LGBMConfig,
    TrainedModel,
    feature_importance,
    predict_proba,
    train_buy_model,
    train_sell_model,
)
from cryptolab.models.threshold import pick_buy_threshold
from cryptolab.split import TEST_START


@dataclass(frozen=True)
class GateConfig:
    lgbm: LGBMConfig = field(default_factory=LGBMConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    min_val_buy_signals: int = 100
    min_test_trades: int = 100
    random_repeats: int = 100
    random_seed: int = 0
    percentile_required: float = 95.0
    sell_thresholds: tuple = (0.3, 0.4, 0.5, 0.6, 0.7)
    min_val_trades_for_sell_threshold: int = 20


# --------------------------------------------------------------------------- #
# SELL-model backtest hook
# --------------------------------------------------------------------------- #


def make_sell_fn(
    sell_model: TrainedModel,
    feature_lookup: dict[str, pd.DataFrame],
    candles: dict[str, pd.DataFrame],
    threshold: float,
):
    """Build a cryptolab.backtest SellFn: exit when the SELL model's calibrated
    P(EXIT) at the current bar is >= threshold. Features are the same 34 market
    features looked up at the bar's own timestamp (never a look-ahead: this is
    exactly what a live position-management loop would compute) plus the SELL
    model's position-state inputs (hours held, unrealised P&L, distance to TP/SL)
    derived from the OpenPosition the backtest engine passes in."""

    def sell_fn(pair: str, time: pd.Timestamp, position: OpenPosition) -> bool:
        feats = feature_lookup.get(pair)
        cndl = candles.get(pair)
        if feats is None or cndl is None or time not in feats.index or time not in cndl.index:
            return False
        row = feats.loc[time]
        close_now = float(cndl.loc[time, "close"])
        entry_px = position.entry_px
        tp_price = entry_px * (1 + config.TP_PCT)
        sl_price = entry_px * (1 + config.SL_PCT)
        hours_held = int(round((time - position.entry_time) / pd.Timedelta(hours=1)))

        data = {c: row[c] for c in FEATURE_COLUMNS}
        data.update(
            hours_held=hours_held,
            unrealized_pnl_pct=(close_now - entry_px) / entry_px,
            dist_to_tp_pct=(tp_price - close_now) / close_now,
            dist_to_sl_pct=(close_now - sl_price) / close_now,
            pair=pair,
        )
        prob = predict_proba(sell_model, pd.DataFrame([data]))[0]
        return bool(prob >= threshold)

    return sell_fn


def _signals_from_probs(df: pd.DataFrame, probs: np.ndarray, threshold: float) -> pd.DataFrame:
    mask = probs >= threshold
    return pd.DataFrame(
        {
            "pair": df.loc[mask, "pair"].to_numpy(),
            "time": df.loc[mask, "ts"].to_numpy(),
            "prob": np.asarray(probs)[mask],
        }
    ).reset_index(drop=True)


def _pick_sell_threshold(
    candles: dict[str, pd.DataFrame],
    val_signals: pd.DataFrame,
    sell_model: TrainedModel,
    feature_lookup: dict[str, pd.DataFrame],
    cfg: GateConfig,
) -> tuple[float, pd.DataFrame]:
    """Sweep cfg.sell_thresholds on val ONLY: val BUY signals are, by construction
    of split.py's purge (PURGE_HOURS == HORIZON_BARS), guaranteed to resolve their
    full trade window before TEST_START -- checked below rather than assumed."""
    rows = []
    for t in cfg.sell_thresholds:
        sell_fn = make_sell_fn(sell_model, feature_lookup, candles, t)
        trades, metrics = run_backtest(candles, val_signals, cfg=cfg.backtest, sell_fn=sell_fn)
        if not trades.empty and (trades["exit_time"] >= TEST_START).any():
            raise AssertionError(
                "val-period SELL-threshold sweep produced a trade resolving inside "
                "the test period -- the split purge is not doing its job"
            )
        rows.append({"threshold": t, "n_trades": metrics["n_trades"], "avg_net_ret": metrics["avg_net_ret"]})
    table = pd.DataFrame(rows)
    eligible = table[table["n_trades"] >= cfg.min_val_trades_for_sell_threshold]
    if eligible.empty:
        eligible = table
    best = eligible.loc[eligible["avg_net_ret"].idxmax()]
    return float(best["threshold"]), table


# --------------------------------------------------------------------------- #
# Risk-adjusted (return / max-drawdown) helpers
# --------------------------------------------------------------------------- #


def additive_equity_curve(net_returns: pd.Series) -> pd.Series:
    """Cumulative SUM (not compounded) of per-trade net returns, ordered by exit
    time. backtest.compute_metrics' compounded_return multiplies consecutive trade
    returns as though each used 100% of capital, which overstates returns once
    trades overlap (see its docstring). Summing instead assumes a small, roughly
    constant capital fraction per trade -- the conservative choice used here."""
    return net_returns.cumsum()


def max_drawdown_additive(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    return float((equity - running_max).min())


def risk_adjusted_ratio(total_return: float, max_dd: float) -> float:
    """total_return / abs(max_dd); max_dd is <= 0 (or exactly 0 -> no drawdown)."""
    if max_dd == 0:
        return float("inf") if total_return > 0 else float("nan")
    return total_return / abs(max_dd)


def model_risk_adjusted(trades: pd.DataFrame) -> tuple[float, float, float]:
    if trades.empty:
        return 0.0, 0.0, float("nan")
    ordered = trades.sort_values("exit_time")["net_ret"]
    total_return = float(ordered.sum())
    max_dd = max_drawdown_additive(additive_equity_curve(ordered))
    return total_return, max_dd, risk_adjusted_ratio(total_return, max_dd)


def buy_and_hold_portfolio_curve(test_candles: dict[str, pd.DataFrame]) -> pd.Series:
    """Equal-weight portfolio equity curve over the test period: each pair's close
    is normalised to 1.0 at its own first test-period bar, then averaged
    bar-by-bar across pairs that have a bar at that timestamp."""
    series = [df["close"] / df["close"].iloc[0] for df in test_candles.values() if len(df) >= 2]
    if not series:
        return pd.Series(dtype=float)
    return pd.concat(series, axis=1).mean(axis=1).sort_index()


def buy_and_hold_risk_adjusted(test_candles: dict[str, pd.DataFrame]) -> tuple[float, float, float]:
    curve = buy_and_hold_portfolio_curve(test_candles)
    if curve.empty:
        return float("nan"), float("nan"), float("nan")
    total_return = float(curve.iloc[-1] / curve.iloc[0] - 1.0)
    max_dd = float((curve / curve.cummax() - 1.0).min())
    return total_return, max_dd, risk_adjusted_ratio(total_return, max_dd)


def percentile_vs_random(model_avg_net_ret: float, random_runs: pd.DataFrame) -> float:
    """% of random-entry repeats the model's avg net return per trade beats (0-100)."""
    if random_runs is None or random_runs.empty or model_avg_net_ret is None or np.isnan(model_avg_net_ret):
        return float("nan")
    return float((random_runs["avg_net_ret"] < model_avg_net_ret).mean() * 100.0)


# --------------------------------------------------------------------------- #
# Verdict -- one small, tested function
# --------------------------------------------------------------------------- #


@dataclass
class Verdict:
    passed: bool
    checks: dict
    reasons: list


def decide_verdict(
    n_trades: int,
    avg_net_ret: float,
    percentile: float,
    model_rar: float,
    bnh_rar: float,
    min_trades: int = 100,
    percentile_required: float = 95.0,
) -> Verdict:
    """PASS requires all four: >= min_trades test trades; avg net return per trade
    > 0; at or above `percentile_required` of the random-entry distribution; and a
    strictly better return/max-drawdown ratio than buy-and-hold. Any NaN/None
    input fails its check rather than raising (an unmeasurable criterion is not a
    passed one)."""
    checks = {}
    reasons = []

    checks["min_trades"] = n_trades >= min_trades
    if not checks["min_trades"]:
        reasons.append(f"only {n_trades} test trades, need >= {min_trades}")

    ok_return = avg_net_ret is not None and not (isinstance(avg_net_ret, float) and np.isnan(avg_net_ret)) and avg_net_ret > 0
    checks["positive_net_return"] = bool(ok_return)
    if not checks["positive_net_return"]:
        reasons.append(f"avg net return per trade ({avg_net_ret}) is not > 0")

    ok_pct = percentile is not None and not (isinstance(percentile, float) and np.isnan(percentile)) and percentile >= percentile_required
    checks["beats_random"] = bool(ok_pct)
    if not checks["beats_random"]:
        reasons.append(f"only the {percentile} percentile of random entries, need >= {percentile_required}")

    ok_rar = (
        model_rar is not None and bnh_rar is not None
        and not (isinstance(model_rar, float) and np.isnan(model_rar))
        and not (isinstance(bnh_rar, float) and np.isnan(bnh_rar))
        and model_rar > bnh_rar
    )
    checks["beats_buy_and_hold_risk_adjusted"] = bool(ok_rar)
    if not checks["beats_buy_and_hold_risk_adjusted"]:
        reasons.append(f"return/max-drawdown ({model_rar}) does not beat buy-and-hold's ({bnh_rar})")

    return Verdict(passed=all(checks.values()), checks=checks, reasons=reasons)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _metrics_for_json(metrics: dict) -> dict:
    out = {k: v for k, v in metrics.items() if k not in ("per_pair", "per_month")}
    for key in ("per_pair", "per_month"):
        df = metrics.get(key)
        out[key] = df.to_dict(orient="records") if isinstance(df, pd.DataFrame) and not df.empty else []
    return out


def _sanitize(obj):
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, pd.Timedelta):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)!r}")


def _md_table(rows: list[dict], columns: Optional[list[str]] = None) -> str:
    if not rows:
        return "_(none)_\n"
    columns = columns or list(rows[0].keys())
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if np.isnan(v):
            return "n/a"
        return f"{v:.5f}"
    return str(v)


def _render_markdown(report: dict) -> str:
    verdict = report["test"]["without_sell_model"]["verdict"]
    verdict_ws = report["test"]["with_sell_model"]["verdict"]
    m = report["test"]["without_sell_model"]["metrics"]
    m_ws = report["test"]["with_sell_model"]["metrics"]
    bnh = report["test"]["buy_and_hold"]
    rnd = report["test"]["random_entries"]
    ema = report["test"]["ema_rsi_rule"]

    lines = []
    lines.append("# LightGBM BUY/SELL gate report\n")
    lines.append(f"Pairs: {', '.join(report['pairs'])}\n")
    lines.append(
        f"Rows -- train BUY {report['n_train_buy_rows']}, val BUY {report['n_val_buy_rows']}, "
        f"test BUY {report['n_test_buy_rows']}; train SELL {report['n_train_sell_rows']}, "
        f"val SELL {report['n_val_sell_rows']}.\n"
    )

    lines.append("## Calibration (val)\n")
    lines.append(
        f"- BUY model: ECE before={report['buy_model']['ece_before']:.4f}, "
        f"after={report['buy_model']['ece_after']:.4f} "
        f"(best iteration {report['buy_model']['best_iteration']}, "
        f"scale_pos_weight={report['buy_model']['scale_pos_weight']:.3f})\n"
        f"- SELL model: ECE before={report['sell_model']['ece_before']:.4f}, "
        f"after={report['sell_model']['ece_after']:.4f} "
        f"(best iteration {report['sell_model']['best_iteration']}, "
        f"scale_pos_weight={report['sell_model']['scale_pos_weight']:.3f})\n"
    )

    bt = report["buy_threshold"]
    lines.append("## Thresholds (chosen on val only)\n")
    lines.append(
        f"- BUY threshold = {bt['threshold']:.3f}: {bt['n_val_signals']} val signals, "
        f"win rate {bt['val_win_rate']:.3%}, expected net return/trade "
        f"{bt['val_expected_net_return']:.4%} after costs.\n"
        f"- SELL threshold = {report['sell_threshold']['threshold']:.3f} "
        f"(swept on val backtest, see gate.json `sell_threshold.sweep`).\n"
    )

    lines.append("## Test period (touched once)\n")
    lines.append("### Per-trade metrics vs. baselines\n")
    rows = [
        {"strategy": "model (no SELL model, TP/SL/timeout)", "n_trades": m["n_trades"],
         "win_rate": m["win_rate"], "avg_net_ret": m["avg_net_ret"], "profit_factor": m["profit_factor"]},
        {"strategy": "model + SELL model exits", "n_trades": m_ws["n_trades"],
         "win_rate": m_ws["win_rate"], "avg_net_ret": m_ws["avg_net_ret"], "profit_factor": m_ws["profit_factor"]},
        {"strategy": "buy-and-hold", "n_trades": len(bnh["per_pair"]), "win_rate": None,
         "avg_net_ret": bnh["avg_net_ret"], "profit_factor": None},
        {"strategy": "random entries (mean of repeats)", "n_trades": rnd["mean"].get("n_trades"),
         "win_rate": rnd["mean"].get("win_rate"), "avg_net_ret": rnd["mean"].get("avg_net_ret"),
         "profit_factor": rnd["mean"].get("profit_factor")},
        {"strategy": "EMA50>EMA200 & RSI<35 rule", "n_trades": ema["n_trades"],
         "win_rate": ema["win_rate"], "avg_net_ret": ema["avg_net_ret"], "profit_factor": ema["profit_factor"]},
    ]
    lines.append(_md_table(rows, ["strategy", "n_trades", "win_rate", "avg_net_ret", "profit_factor"]))

    lines.append("### Percentile vs. the random-entry distribution\n")
    lines.append(
        f"- Model (no SELL model) avg net return/trade sits at the "
        f"{_fmt(report['test']['without_sell_model']['percentile_vs_random'])}th percentile of "
        f"{len(rnd.get('mean', {}) ) and report.get('random_repeats', '?')} random-entry repeats "
        f"(p05={_fmt(rnd['p05'].get('avg_net_ret'))}, p95={_fmt(rnd['p95'].get('avg_net_ret'))}).\n"
        f"- Model + SELL model sits at the "
        f"{_fmt(report['test']['with_sell_model']['percentile_vs_random'])}th percentile.\n"
    )

    lines.append("### Risk-adjusted (return / max-drawdown)\n")
    lines.append(
        "Formula: `total_return / abs(max_drawdown)`. Model side uses the additive "
        "(cumulative-sum, not compounded) equity curve over per-trade net returns -- "
        "backtest.compute_metrics' compounded_return assumes each trade uses 100% of "
        "capital, which overstates returns once trades overlap, so it is not used for "
        "this ratio (see cryptolab/models/gate.py:model_risk_adjusted). Buy-and-hold "
        "uses an equal-weight portfolio price curve over the test period.\n"
    )
    ra = report["test"]["without_sell_model"]["risk_adjusted"]
    ra_ws = report["test"]["with_sell_model"]["risk_adjusted"]
    ra_bnh = bnh["risk_adjusted"]
    lines.append(
        _md_table(
            [
                {"strategy": "model (no SELL model)", "total_return": ra["total_return"],
                 "max_drawdown": ra["max_drawdown"], "ratio": ra["ratio"]},
                {"strategy": "model + SELL model", "total_return": ra_ws["total_return"],
                 "max_drawdown": ra_ws["max_drawdown"], "ratio": ra_ws["ratio"]},
                {"strategy": "buy-and-hold", "total_return": ra_bnh["total_return"],
                 "max_drawdown": ra_bnh["max_drawdown"], "ratio": ra_bnh["ratio"]},
            ],
            ["strategy", "total_return", "max_drawdown", "ratio"],
        )
    )

    lines.append("### Per-pair (model, no SELL model)\n")
    lines.append(_md_table(m["per_pair"]))
    lines.append("### Per-month (model, no SELL model)\n")
    lines.append(_md_table(m["per_month"]))

    lines.append("### Feature importance (gain)\n")
    lines.append("BUY model, top 15:\n")
    lines.append(_md_table(report["feature_importance_buy"][:15]))
    lines.append("SELL model, top 15:\n")
    lines.append(_md_table(report["feature_importance_sell"][:15]))

    lines.append("## Verdict\n")
    lines.append(f"**Primary (no SELL model, apples-to-apples with the baselines): "
                 f"{'PASS' if verdict['passed'] else 'FAIL'}**\n")
    for k, v in verdict["checks"].items():
        lines.append(f"- {'✓' if v else '✗'} {k}")
    if verdict["reasons"]:
        lines.append("\nReasons for any unmet check:")
        for r in verdict["reasons"]:
            lines.append(f"- {r}")
    lines.append(
        f"\n**Secondary (model + SELL model, the actual dry-run app's behaviour): "
        f"{'PASS' if verdict_ws['passed'] else 'FAIL'}**\n"
    )
    for k, v in verdict_ws["checks"].items():
        lines.append(f"- {'✓' if v else '✗'} {k}")

    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def run_gate(
    data_root: Path,
    out_dir: Path,
    pairs: Optional[list] = None,
    cfg: GateConfig = GateConfig(),
) -> dict:
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if pairs is None:
        pairs = discover_pairs(data_root)
    if not pairs:
        raise ValueError(f"no pairs found under {data_root}")

    tracker = SplitTracker()

    # --- train on train, calibrate + early-stop on val -----------------------
    train_buy_df = load_pooled_buy(data_root, pairs, ["train"], tracker)
    val_buy_df = load_pooled_buy(data_root, pairs, ["val"], tracker)
    buy_model = train_buy_model(train_buy_df, val_buy_df, cfg.lgbm)

    train_sell_df = load_pooled_sell(data_root, pairs, ["train"], tracker)
    val_sell_df = load_pooled_sell(data_root, pairs, ["val"], tracker)
    sell_model = train_sell_model(train_sell_df, val_sell_df, cfg.lgbm)

    # --- thresholds on val only ------------------------------------------------
    val_buy_probs = predict_proba(buy_model, val_buy_df)
    val_wins = (val_buy_df["buy_label"] == "WIN").to_numpy()
    buy_thr = pick_buy_threshold(val_buy_probs, val_wins, min_signals=cfg.min_val_buy_signals)

    candles = load_candles(data_root, pairs)
    feature_lookup = load_feature_lookup(data_root, pairs)

    val_signals = _signals_from_probs(val_buy_df, val_buy_probs, buy_thr.threshold)
    sell_threshold, sell_threshold_table = _pick_sell_threshold(
        candles, val_signals, sell_model, feature_lookup, cfg
    )

    # --- touch test EXACTLY ONCE, from here on --------------------------------
    test_buy_df = load_pooled_buy(data_root, pairs, ["test"], tracker)
    if "test" not in tracker.accessed:
        raise AssertionError("internal error: test split access was not recorded")

    test_buy_probs = predict_proba(buy_model, test_buy_df)
    test_signals = _signals_from_probs(test_buy_df, test_buy_probs, buy_thr.threshold)

    sell_fn = make_sell_fn(sell_model, feature_lookup, candles, sell_threshold)
    trades_with_sell, metrics_with_sell = run_backtest(candles, test_signals, cfg=cfg.backtest, sell_fn=sell_fn)
    trades_no_sell, metrics_no_sell = run_backtest(candles, test_signals, cfg=cfg.backtest, sell_fn=None)

    test_candles = {p: df.loc[df.index >= TEST_START] for p, df in candles.items()}
    bnh_per_pair, bnh_avg_ret = buy_and_hold(test_candles, cfg=cfg.backtest)

    random_result = random_entries(
        candles, test_signals, cfg=cfg.backtest, n_repeats=cfg.random_repeats, seed=cfg.random_seed, sell_fn=None
    )

    ema_signals_full = ema_rsi_signals(candles)
    ema_test_signals = ema_signals_full[ema_signals_full["time"] >= TEST_START].reset_index(drop=True)
    _, ema_metrics = run_backtest(candles, ema_test_signals, cfg=cfg.backtest, sell_fn=None)

    # --- gate decision ----------------------------------------------------------
    model_total_return, model_max_dd, model_rar = model_risk_adjusted(trades_no_sell)
    bnh_total_return, bnh_max_dd, bnh_rar = buy_and_hold_risk_adjusted(test_candles)
    pct = percentile_vs_random(metrics_no_sell["avg_net_ret"], random_result["runs"])
    verdict = decide_verdict(
        n_trades=metrics_no_sell["n_trades"],
        avg_net_ret=metrics_no_sell["avg_net_ret"],
        percentile=pct,
        model_rar=model_rar,
        bnh_rar=bnh_rar,
        min_trades=cfg.min_test_trades,
        percentile_required=cfg.percentile_required,
    )

    model_total_return_ws, model_max_dd_ws, model_rar_ws = model_risk_adjusted(trades_with_sell)
    pct_ws = percentile_vs_random(metrics_with_sell["avg_net_ret"], random_result["runs"])
    verdict_ws = decide_verdict(
        n_trades=metrics_with_sell["n_trades"],
        avg_net_ret=metrics_with_sell["avg_net_ret"],
        percentile=pct_ws,
        model_rar=model_rar_ws,
        bnh_rar=bnh_rar,
        min_trades=cfg.min_test_trades,
        percentile_required=cfg.percentile_required,
    )

    report = {
        "pairs": pairs,
        "random_repeats": cfg.random_repeats,
        "n_train_buy_rows": len(train_buy_df),
        "n_val_buy_rows": len(val_buy_df),
        "n_test_buy_rows": len(test_buy_df),
        "n_train_sell_rows": len(train_sell_df),
        "n_val_sell_rows": len(val_sell_df),
        "buy_model": {
            "ece_before": buy_model.ece_before, "ece_after": buy_model.ece_after,
            "best_iteration": buy_model.best_iteration, "scale_pos_weight": buy_model.scale_pos_weight,
        },
        "sell_model": {
            "ece_before": sell_model.ece_before, "ece_after": sell_model.ece_after,
            "best_iteration": sell_model.best_iteration, "scale_pos_weight": sell_model.scale_pos_weight,
        },
        "buy_threshold": {
            "threshold": buy_thr.threshold, "n_val_signals": buy_thr.n_signals,
            "val_win_rate": buy_thr.win_rate, "val_expected_net_return": buy_thr.expected_net_return,
            "curve": buy_thr.curve.to_dict(orient="records"),
        },
        "sell_threshold": {"threshold": sell_threshold, "sweep": sell_threshold_table.to_dict(orient="records")},
        "test": {
            "without_sell_model": {
                "metrics": _metrics_for_json(metrics_no_sell),
                "risk_adjusted": {"total_return": model_total_return, "max_drawdown": model_max_dd, "ratio": model_rar},
                "percentile_vs_random": pct,
                "verdict": {"passed": verdict.passed, "checks": verdict.checks, "reasons": verdict.reasons},
            },
            "with_sell_model": {
                "metrics": _metrics_for_json(metrics_with_sell),
                "risk_adjusted": {"total_return": model_total_return_ws, "max_drawdown": model_max_dd_ws, "ratio": model_rar_ws},
                "percentile_vs_random": pct_ws,
                "verdict": {"passed": verdict_ws.passed, "checks": verdict_ws.checks, "reasons": verdict_ws.reasons},
            },
            "buy_and_hold": {
                "avg_net_ret": bnh_avg_ret,
                "per_pair": bnh_per_pair.to_dict(orient="records") if not bnh_per_pair.empty else [],
                "risk_adjusted": {"total_return": bnh_total_return, "max_drawdown": bnh_max_dd, "ratio": bnh_rar},
            },
            "random_entries": {"mean": random_result["mean"], "p05": random_result["p05"], "p95": random_result["p95"]},
            "ema_rsi_rule": _metrics_for_json(ema_metrics),
        },
        "feature_importance_buy": feature_importance(buy_model).to_dict(orient="records"),
        "feature_importance_sell": feature_importance(sell_model).to_dict(orient="records"),
        "splits_accessed_before_test": sorted(tracker.accessed - {"test"}),
        "PASS": verdict.passed,
    }

    (out_dir / "gate.json").write_text(json.dumps(_sanitize(report), indent=2, default=_json_default))
    (out_dir / "GATE.md").write_text(_render_markdown(report))
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run the LightGBM BUY/SELL pipeline and go/no-go gate.")
    parser.add_argument("--data", default="data", help="data root (default: data)")
    parser.add_argument("--out", required=True, help="output directory for GATE.md and gate.json")
    parser.add_argument("--pairs", default=None, help="comma-separated pair list (default: auto-discover)")
    args = parser.parse_args(argv)

    pairs = args.pairs.split(",") if args.pairs else None
    report = run_gate(Path(args.data), Path(args.out), pairs=pairs)
    print(f"PASS={report['PASS']} -- wrote {args.out}/GATE.md and gate.json")


if __name__ == "__main__":
    main()
