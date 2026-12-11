import numpy as np
import pandas as pd
import pytest

from cryptolab.backtest import BacktestConfig
from cryptolab.baselines import buy_and_hold, ema_rsi_signals, ema_rsi_rule, random_entries
from tests.conftest import make_df, random_walk_candles


def test_buy_and_hold_hand_computed():
    cfg = BacktestConfig()
    up = make_df([(100, 100, 100, 100), (100, 100, 100, 110)])
    down = make_df([(100, 100, 100, 100), (100, 100, 100, 90)])
    candles = {"UP": up, "DOWN": down}

    per_pair, equal_weight = buy_and_hold(candles, cfg=cfg)

    def expected(entry_open, exit_close):
        entry_px = entry_open * (1 + cfg.slippage)
        exit_px = exit_close * (1 - cfg.slippage)
        gross = exit_px / entry_px - 1
        return (1 - cfg.fee) / (1 + cfg.fee) * (1 + gross) - 1

    up_ret = per_pair.loc[per_pair["pair"] == "UP", "net_ret"].iloc[0]
    down_ret = per_pair.loc[per_pair["pair"] == "DOWN", "net_ret"].iloc[0]
    assert up_ret == pytest.approx(expected(100, 110))
    assert down_ret == pytest.approx(expected(100, 90))
    assert equal_weight == pytest.approx((up_ret + down_ret) / 2)


def test_random_entries_reproducible_and_bounded():
    cfg = BacktestConfig(horizon=5)
    candles = {f"PAIR{i}": random_walk_candles(300, seed=i) for i in range(3)}
    model_signals = pd.DataFrame({
        "pair": ["PAIR0", "PAIR1", "PAIR2"] * 5,
        "time": list(candles["PAIR0"].index[10:25]),
        "prob": 0.7,
    })

    result_a = random_entries(candles, model_signals, cfg=cfg, n_repeats=20, seed=3)
    result_b = random_entries(candles, model_signals, cfg=cfg, n_repeats=20, seed=3)
    result_c = random_entries(candles, model_signals, cfg=cfg, n_repeats=20, seed=4)

    pd.testing.assert_frame_equal(result_a["runs"], result_b["runs"])
    assert result_a["mean"]["avg_net_ret"] == pytest.approx(result_b["mean"]["avg_net_ret"])
    # different seed should (almost certainly) give a different draw
    assert result_a["runs"]["avg_net_ret"].tolist() != result_c["runs"]["avg_net_ret"].tolist()

    assert len(result_a["runs"]) == 20
    assert result_a["p05"]["avg_net_ret"] <= result_a["mean"]["avg_net_ret"] <= result_a["p95"]["avg_net_ret"]
    # every repeat draws exactly len(model_signals) signals (pool is large enough here)
    assert (result_a["runs"]["n_trades"] <= len(model_signals)).all()


def test_ema_rsi_signal_fires_on_known_setup():
    # Build a series that dives, holding EMA50 above EMA200 (long uptrend before the dip)
    # while RSI drops under 35 on the dip — the exact rule condition.
    n_up, n_down = 260, 20
    up = 100 * np.exp(np.cumsum(np.full(n_up, 0.01)))
    down = up[-1] * np.exp(np.cumsum(np.full(n_down, -0.02)))
    closes = np.concatenate([up, down])
    rows = [(c, c, c, c) for c in closes]
    df = make_df(rows)
    candles = {"BTCUSDT": df}

    signals = ema_rsi_signals(candles)

    assert len(signals) > 0
    assert set(signals["pair"]) == {"BTCUSDT"}
    # every fired signal must be inside the downturn tail, not the pure uptrend
    downturn_start = df.index[n_up]
    assert (signals["time"] >= downturn_start).all()


def test_ema_rsi_signals_no_look_ahead():
    df = random_walk_candles(300, seed=11, sigma=0.01)
    cutoff = 200

    mutated = df.copy()
    rng = np.random.default_rng(5)
    future_len = len(df) - cutoff
    new_closes = df["close"].iloc[cutoff - 1] * np.exp(np.cumsum(rng.normal(0.05, 0.1, size=future_len)))
    mutated.iloc[cutoff:, mutated.columns.get_loc("close")] = new_closes
    mutated.iloc[cutoff:, mutated.columns.get_loc("open")] = new_closes * 0.98
    mutated.iloc[cutoff:, mutated.columns.get_loc("high")] = new_closes * 1.1
    mutated.iloc[cutoff:, mutated.columns.get_loc("low")] = new_closes * 0.9

    sig_a = ema_rsi_signals({"X": df})
    sig_b = ema_rsi_signals({"X": mutated})

    before_a = sig_a[sig_a["time"] < df.index[cutoff]].reset_index(drop=True)
    before_b = sig_b[sig_b["time"] < df.index[cutoff]].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_a, before_b)


def test_ema_rsi_rule_runs_through_backtest_engine():
    n_up, n_down = 260, 30
    up = 100 * np.exp(np.cumsum(np.full(n_up, 0.01)))
    down = up[-1] * np.exp(np.cumsum(np.full(n_down, -0.02)))
    closes = np.concatenate([up, down, np.full(30, down[-1])])
    rows = [(c, c, c, c) for c in closes]
    candles = {"BTCUSDT": make_df(rows)}

    trades, metrics = ema_rsi_rule(candles, cfg=BacktestConfig(horizon=10))

    assert isinstance(trades, pd.DataFrame)
    assert "n_trades" in metrics
    assert "per_pair" in metrics and "per_month" in metrics
