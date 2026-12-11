import numpy as np
import pandas as pd
import pytest

from cryptolab.backtest import BacktestConfig, OpenPosition, run_backtest
from tests.conftest import flat_candles, make_df, make_signal, random_walk_candles


def _pad_flat(rows, total_len, price=100.0):
    rows = list(rows)
    while len(rows) < total_len:
        rows.append((price, price, price, price))
    return rows


def test_tp_first():
    cfg = BacktestConfig()
    rows = [
        (100, 100, 100, 100),   # bar0: signal fires at this bar's close
        (100, 101, 99.5, 100),  # bar1: entry bar, no barrier touch
        (100, 105, 99.0, 100),  # bar2: TP touched (>= 103.0515), SL not touched
    ]
    rows = _pad_flat(rows, cfg.horizon + 2)
    candles = {"BTCUSDT": make_df(rows)}
    idx = candles["BTCUSDT"].index
    sig = make_signal("BTCUSDT", idx[0])

    trades, metrics = run_backtest(candles, sig, cfg=cfg)

    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["exit_reason"] == "tp"
    assert t["exit_time"] == idx[2]
    assert t["bars_held"] == 2
    entry_px = 100 * (1 + cfg.slippage)
    tp_level = entry_px * (1 + cfg.tp)
    expected_exit = tp_level * (1 - cfg.slippage)
    assert t["exit_px"] == pytest.approx(expected_exit)
    assert t["net_ret"] > 0


def test_sl_first():
    cfg = BacktestConfig()
    rows = [
        (100, 100, 100, 100),
        (100, 101, 99.5, 100),
        (100, 101, 96.0, 100),  # SL touched (<= 98.049), TP not touched
    ]
    rows = _pad_flat(rows, cfg.horizon + 2)
    candles = {"BTCUSDT": make_df(rows)}
    idx = candles["BTCUSDT"].index
    sig = make_signal("BTCUSDT", idx[0])

    trades, metrics = run_backtest(candles, sig, cfg=cfg)

    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["exit_reason"] == "sl"
    assert t["exit_time"] == idx[2]
    entry_px = 100 * (1 + cfg.slippage)
    sl_level = entry_px * (1 - cfg.sl)
    expected_exit = sl_level * (1 - cfg.slippage)
    assert t["exit_px"] == pytest.approx(expected_exit)
    assert t["net_ret"] < 0


def test_both_touched_in_one_bar_counts_as_sl():
    cfg = BacktestConfig()
    rows = [
        (100, 100, 100, 100),
        (100, 101, 99.5, 100),
        (100, 110, 90.0, 100),  # both TP and SL touched in the same bar
    ]
    rows = _pad_flat(rows, cfg.horizon + 2)
    candles = {"BTCUSDT": make_df(rows)}
    idx = candles["BTCUSDT"].index
    sig = make_signal("BTCUSDT", idx[0])

    trades, _ = run_backtest(candles, sig, cfg=cfg)

    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "sl"


def test_timeout():
    cfg = BacktestConfig(horizon=5)
    rows = [(100, 100, 100, 100)] * (cfg.horizon + 2)  # dead flat: never touches a barrier
    candles = {"BTCUSDT": make_df(rows)}
    idx = candles["BTCUSDT"].index
    sig = make_signal("BTCUSDT", idx[0])

    trades, _ = run_backtest(candles, sig, cfg=cfg)

    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["exit_reason"] == "timeout"
    entry_idx = 1
    last_idx = entry_idx + cfg.horizon - 1
    assert t["exit_time"] == idx[last_idx]
    assert t["bars_held"] == cfg.horizon
    expected_exit = 100 * (1 - cfg.slippage)
    assert t["exit_px"] == pytest.approx(expected_exit)


def test_sell_fn_exit():
    cfg = BacktestConfig(horizon=10)
    rows = [(100, 100.5, 99.5, 100)] * (cfg.horizon + 2)  # small range, never hits 2%/3% barriers
    candles = {"BTCUSDT": make_df(rows)}
    idx = candles["BTCUSDT"].index
    sig = make_signal("BTCUSDT", idx[0])
    entry_idx = 1
    exit_signal_bar = idx[entry_idx + 2]

    seen = []

    def sell_fn(pair, time, position: OpenPosition):
        seen.append(time)
        assert isinstance(position, OpenPosition)
        return time == exit_signal_bar

    trades, _ = run_backtest(candles, sig, cfg=cfg, sell_fn=sell_fn)

    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["exit_reason"] == "sell_fn"
    assert t["exit_time"] == idx[entry_idx + 3]
    assert t["bars_held"] == 3
    expected_exit = 100 * (1 - cfg.slippage)
    assert t["exit_px"] == pytest.approx(expected_exit)
    # sell_fn must never be asked about a bar after the one that triggered the exit
    assert max(seen) == exit_signal_bar


def test_fee_and_slippage_hand_computed():
    cfg = BacktestConfig(tp=0.03, sl=0.02, horizon=3, fee=0.001, slippage=0.0005)
    rows = [
        (100, 100, 100, 100),
        (100, 100, 100, 100),   # entry bar: open=100
        (100, 105, 99.5, 100),  # TP touched
        (100, 100, 100, 100),
    ]
    candles = {"BTCUSDT": make_df(rows)}
    idx = candles["BTCUSDT"].index
    sig = make_signal("BTCUSDT", idx[0])

    trades, _ = run_backtest(candles, sig, cfg=cfg)
    t = trades.iloc[0]

    entry_px = 100 * 1.0005
    tp_level = entry_px * 1.03
    exit_px = tp_level * (1 - 0.0005)
    gross_ret = exit_px / entry_px - 1
    net_ret = (1 - 0.001) / (1 + 0.001) * (1 + gross_ret) - 1

    assert t["entry_px"] == pytest.approx(entry_px)
    assert t["exit_px"] == pytest.approx(exit_px)
    assert t["gross_ret"] == pytest.approx(gross_ret)
    assert t["net_ret"] == pytest.approx(net_ret)
    # sanity: fee+slippage strictly reduce the trade below its gross return
    assert t["net_ret"] < t["gross_ret"]


def test_skip_pair_already_open():
    cfg = BacktestConfig(horizon=20, max_concurrent=10)
    rows = [(100, 100, 100, 100)] * (cfg.horizon + 5)
    candles = {"BTCUSDT": make_df(rows)}
    idx = candles["BTCUSDT"].index
    # Two signals on the same pair; the first trade is still open when the second fires.
    sig = pd.DataFrame({"pair": ["BTCUSDT", "BTCUSDT"], "time": [idx[0], idx[2]], "prob": [0.9, 0.9]})

    trades, metrics = run_backtest(candles, sig, cfg=cfg)

    assert len(trades) == 1
    assert metrics["skips"]["pair_open"] == 1


def test_skip_max_concurrent():
    cfg = BacktestConfig(horizon=20, max_concurrent=2, one_position_per_pair=True)
    rows = [(100, 100, 100, 100)] * (cfg.horizon + 5)
    candles = {p: make_df(rows) for p in ["A", "B", "C"]}
    idx = candles["A"].index
    sig = pd.DataFrame({
        "pair": ["A", "B", "C"],
        "time": [idx[0], idx[0], idx[0]],
        "prob": [0.9, 0.9, 0.9],
    })

    trades, metrics = run_backtest(candles, sig, cfg=cfg)

    assert len(trades) == 2
    assert metrics["skips"]["max_concurrent"] == 1


def test_sanity_random_entries_zero_drift():
    """A zero-drift random walk is (approximately) a fair martingale. Because the
    horizon bounds the stopping time, the optional stopping theorem says the expected
    gross return of a barrier-stopped trade is ~0 before slippage, so the only expected
    edge left is the round-trip trading cost. Tolerance is a few standard errors of the
    sample mean, generous enough to absorb the extra variance from intrabar wick noise
    that a pure close-to-close martingale argument doesn't cover exactly.
    """
    # max_concurrent/one_position_per_pair are disabled here: this sanity check is about
    # the TP/SL/timeout/cost mechanics on accepted trades, not the concurrency bookkeeping
    # (which has its own dedicated tests), so every random signal should get taken.
    cfg = BacktestConfig(max_concurrent=10_000, one_position_per_pair=False)
    n_pairs = 10
    n_bars = 2500
    candles = {
        f"PAIR{i}": random_walk_candles(n_bars, seed=1000 + i) for i in range(n_pairs)
    }
    rng = np.random.default_rng(42)
    signals = []
    for pair, df in candles.items():
        usable = df.index[: -(cfg.horizon + 1)]
        chosen = rng.choice(usable, size=400, replace=False)
        signals.extend({"pair": pair, "time": t, "prob": 0.5} for t in chosen)
    sig_df = pd.DataFrame(signals)

    trades, metrics = run_backtest(candles, sig_df, cfg=cfg)
    assert metrics["n_trades"] == 4000  # enough trades that the sample mean is stable

    expected_net = (1 - cfg.fee) / (1 + cfg.fee) * (1 - cfg.slippage) - 1
    se = trades["net_ret"].std(ddof=1) / np.sqrt(len(trades))
    tolerance = 6 * se
    assert abs(metrics["avg_net_ret"] - expected_net) < tolerance


def test_sanity_perfect_foresight_oracle_is_strongly_positive():
    cfg = BacktestConfig(horizon=5, max_concurrent=20)
    candles = {}
    signals = []
    for i in range(20):
        pair = f"PAIR{i}"
        rows = [
            (100, 100, 100, 100),
            (100, 100, 100, 100),  # entry bar
            (100, 110, 99.9, 100),  # immediate, guaranteed TP hit
        ]
        rows = _pad_flat(rows, cfg.horizon + 2)
        df = make_df(rows)
        candles[pair] = df
        signals.append({"pair": pair, "time": df.index[0], "prob": 0.99})

    trades, metrics = run_backtest(candles, pd.DataFrame(signals), cfg=cfg)

    assert metrics["n_trades"] == 20
    assert metrics["win_rate"] == 1.0
    assert metrics["avg_net_ret"] > 0.02


def test_no_look_ahead():
    """Mutating candle data strictly after a decision point must not change any trade
    whose entire window (entry through exit) resolves at or before that point."""
    cfg = BacktestConfig(horizon=10, max_concurrent=1000, one_position_per_pair=False)
    n_bars = 80
    base = random_walk_candles(n_bars, seed=7)
    cutoff_idx = 40

    mutated = base.copy()
    rng = np.random.default_rng(99)
    # Completely different future price path after the cutoff bar.
    future_len = n_bars - cutoff_idx
    new_closes = 100.0 * np.exp(np.cumsum(rng.normal(0.02, 0.05, size=future_len)))
    mutated.iloc[cutoff_idx:, mutated.columns.get_loc("open")] = new_closes * 0.99
    mutated.iloc[cutoff_idx:, mutated.columns.get_loc("close")] = new_closes
    mutated.iloc[cutoff_idx:, mutated.columns.get_loc("high")] = new_closes * 1.05
    mutated.iloc[cutoff_idx:, mutated.columns.get_loc("low")] = new_closes * 0.90

    assert base.iloc[:cutoff_idx].equals(mutated.iloc[:cutoff_idx])
    assert not base.iloc[cutoff_idx:].equals(mutated.iloc[cutoff_idx:])

    idx = base.index
    # Signals whose full horizon window resolves before the cutoff, and some that don't.
    sig_times = [idx[i] for i in range(0, cutoff_idx - cfg.horizon - 2, 3)]
    sig = pd.DataFrame({"pair": ["X"] * len(sig_times), "time": sig_times, "prob": 0.9})

    trades_a, _ = run_backtest({"X": base}, sig, cfg=cfg)
    trades_b, _ = run_backtest({"X": mutated}, sig, cfg=cfg)

    resolved_a = trades_a[trades_a["exit_time"] <= idx[cutoff_idx]]
    resolved_b = trades_b[trades_b["exit_time"] <= idx[cutoff_idx]]
    assert len(resolved_a) > 0
    pd.testing.assert_frame_equal(
        resolved_a.reset_index(drop=True), resolved_b.reset_index(drop=True)
    )


def test_gap_below_stop_fills_at_the_open_not_the_barrier():
    """A bar that opens below the stop never traded at the stop price."""
    idx = pd.date_range("2025-01-01", periods=30, freq="h", tz="UTC")
    o = [100.0] * 30; h = [100.5] * 30; lo = [99.5] * 30; c = [100.0] * 30
    o[3], h[3], lo[3], c[3] = 95.0, 95.5, 94.0, 95.0   # gap down through the 2% stop (98)
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx)
    sig = pd.DataFrame({"pair": ["X"], "time": [idx[0]], "prob": [0.9]})
    trades, _ = run_backtest({"X": df}, sig, BacktestConfig(slippage=0.0, fee=0.0))
    t = trades.iloc[0]
    assert t.exit_reason == "sl"
    assert t.exit_px == pytest.approx(95.0)
    assert t.net_ret == pytest.approx(-0.05)


def _ends_after(closes):
    """Bars open at 100 and close at `closes`, with +/-0.1 wicks: no barrier is touched at tp=sl=50%."""
    return make_df([(100.0, c + 0.1, c - 0.1, c) for c in closes])


def test_delisted_pair_liquidates_at_last_close():
    candles = {"X": _ends_after([100, 100, 101, 102, 103, 104])}  # data ends after bar 5
    sig = make_signal("X", candles["X"].index[0])                  # entry on bar 1, horizon 24 cannot finish
    cfg = BacktestConfig(tp=0.5, sl=0.5, horizon=24, fee=0.001, slippage=0.0005)
    # The study runs 24h past X's data, so X's end is a delisting rather than the administrative end.
    study_end = candles["X"].index[-1] + pd.Timedelta(hours=24)
    trades, metrics = run_backtest(candles, sig, cfg, delisting="liquidate", sample_end=study_end)
    assert len(trades) == 1
    t = trades.iloc[0]
    entry_px = 100 * (1 + cfg.slippage)
    exit_px = 104 * (1 - cfg.slippage)  # last close, slippage against us, as for a timeout exit
    gross = exit_px / entry_px - 1
    net = (1 - cfg.fee) / (1 + cfg.fee) * (1 + gross) - 1
    assert t.exit_reason == "delisted"
    assert t.exit_time == candles["X"].index[5] and t.bars_held == 5
    assert t.exit_px == pytest.approx(exit_px)
    assert t.gross_ret == pytest.approx(gross) and t.net_ret == pytest.approx(net)
    assert metrics["skips"]["censored"] == 0


def test_default_policy_is_unchanged_and_skips_short_horizons():
    candles = {"X": _ends_after([100, 100, 101, 102, 103, 104])}
    sig = make_signal("X", candles["X"].index[0])
    cfg = BacktestConfig(tp=0.5, sl=0.5)
    default, metrics = run_backtest(candles, sig, cfg)
    explicit, _ = run_backtest(candles, sig, cfg, delisting="none")
    assert default.empty
    assert metrics["skips"] == {"signal_not_found": 0, "insufficient_data": 1, "pair_open": 0, "max_concurrent": 0}
    pd.testing.assert_frame_equal(default, explicit)
    rw = {"A": random_walk_candles(300, seed=5), "B": random_walk_candles(300, seed=6)}
    signals = pd.DataFrame({"pair": ["A", "A", "B", "B"],
                            "time": [rw["A"].index[i] for i in (3, 50)] + [rw["B"].index[i] for i in (10, 200)]})
    cfg = BacktestConfig()
    a, ma = run_backtest(rw, signals, cfg)
    b, mb = run_backtest(rw, signals, cfg, delisting="none")
    pd.testing.assert_frame_equal(a, b)
    assert ma["skips"] == mb["skips"] and ma["n_trades"] == mb["n_trades"] and len(a) >= 1


def test_liquidate_censors_only_at_study_end():
    short = _ends_after([100] * 6)    # pair X is delisted after 6 bars
    study = _ends_after([100] * 30)   # pair Y runs to the study end
    candles = {"X": short, "Y": study}
    signals = pd.DataFrame({"pair": ["X", "Y"], "time": [short.index[0], study.index[26]]})
    cfg = BacktestConfig(tp=0.5, sl=0.5)
    trades, metrics = run_backtest(candles, signals, cfg, delisting="liquidate")
    # X: horizon runs past its own data end, so it is a delisting and is liquidated, not censored.
    assert list(trades.pair) == ["X"] and trades.exit_reason.tolist() == ["delisted"]
    # Y: horizon runs past the study end while Y is still listed, so the entry is censored.
    assert metrics["skips"]["censored"] == 1 and metrics["skips"]["insufficient_data"] == 0
