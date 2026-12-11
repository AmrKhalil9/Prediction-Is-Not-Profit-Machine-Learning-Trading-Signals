"""Synthetic fold, input-hygiene, execution and resume checks."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from cryptolab.backtest import BacktestConfig, run_backtest
from cryptolab.models.data import BUY_FEATURE_COLUMNS, assert_features_clean, load_candles
from cryptolab.research.baselines import _draw_indices, matched_random, momentum_signals
from cryptolab.research.walkforward import (
    Barrier, _period, choose_threshold, label_window_ends, model_inputs, month_folds, run_fold, split_rows,
)
from tests.conftest import flat_candles


def test_month_folds_and_actual_label_windows():
    folds = month_folds('2024-01', '2024-03')
    for a, b in zip(folds, folds[1:]):
        assert a.test_end == b.test_start
    fold = folds[0]
    assert fold.train_end == fold.val_start - pd.Timedelta(hours=48)
    assert fold.val_end == fold.test_start - pd.Timedelta(hours=48)
    assert fold.val_start == pd.Timestamp('2023-10-01', tz='UTC')
    candles = flat_candles(24 * 150, start='2023-09-01')
    # A missing week: 24 bars must not be treated as 24 wall-clock hours.
    candles = candles.drop(candles.loc['2023-09-27':'2023-10-04'].index)
    rows = pd.DataFrame({'pair': 'A', 'ts': candles.index})
    train, val = split_rows(rows, {'A': candles}, fold)
    assert len(train) and len(val)
    assert label_window_ends(train, {'A': candles}).max() <= fold.train_end
    assert label_window_ends(val, {'A': candles}).max() <= fold.val_end
    assert train.ts.max() < val.ts.min() < fold.test_start
    assert not train.index.intersection(val.index).size
    assert (train.ts < pd.Timestamp('2023-09-27', tz='UTC') - pd.Timedelta(hours=23)).all()


def test_planted_future_label_cannot_be_selected():
    rows = pd.DataFrame({c: [0., 1., 0.] for c in BUY_FEATURE_COLUMNS if c != 'pair'})
    rows['pair'] = 'A'
    rows['buy_label'] = ['WIN', 'LOSS', 'WIN']
    rows['future_label_feature'] = [1., 0., 1.]
    original = model_inputs(rows)
    rows['future_label_feature'] = [100., -100., 100.]
    rows['buy_label'] = ['LOSS', 'WIN', 'LOSS']
    pd.testing.assert_frame_equal(original, model_inputs(rows))
    assert 'future_label_feature' not in original
    with pytest.raises(AssertionError):
        assert_features_clean([*BUY_FEATURE_COLUMNS, 'buy_label'])


def test_momentum_future_perturbation():
    candles = flat_candles(100)
    candles['close'] = np.arange(100) + 100.
    cutoff = candles.index[60]
    first = momentum_signals({'A': candles.iloc[:60]}, candles.index[0], cutoff)
    candles.loc[cutoff:, 'close'] = 1e8
    second = momentum_signals({'A': candles}, candles.index[0], cutoff)
    pd.testing.assert_frame_equal(first, second)


def test_validation_trade_count_and_cost_objective():
    candles = {'A': flat_candles(100)}
    val = pd.DataFrame({'pair': 'A', 'ts': candles['A'].index})
    probs = np.full(100, .75)
    cfg = BacktestConfig()
    threshold, records = choose_threshold(candles, val, probs, cfg)
    assert threshold is None and records[0]['n_trades'] < 30
    threshold, records = choose_threshold(candles, val, probs, cfg, min_trades=2)
    assert threshold == .75 and records[0]['mean_net'] < 0


def test_matched_random_counts_and_determinism():
    candles = {'A': flat_candles(120), 'B': flat_candles(120)}
    signals = pd.DataFrame({'pair': ['A', 'A', 'B'],
                            'time': [candles['A'].index[i] for i in (1, 40, 20)]})
    cfg = replace(BacktestConfig(), max_concurrent=2)
    trades, _ = run_backtest(candles, signals, cfg)
    a = matched_random(candles, trades, cfg, n_repeats=4, seed=7)
    b = matched_random(candles, trades, cfg, n_repeats=4, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert (a.n_trades == len(trades)).all()
    assert all(json.loads(s) == {'A': 2, 'B': 1} for s in a.pair_counts)
    assert a.mean_gross_ret.to_numpy() == pytest.approx(trades.gross_ret.mean())
    assert a.acceptance_rate.isna().all()


def test_draws_have_exact_counts_without_replacement():
    draws = _draw_indices(31, 8, 1000, np.random.default_rng(19))
    assert draws.shape == (1000, 8)
    assert np.all(np.diff(np.sort(draws, axis=1), axis=1) > 0)
    assert draws.min() >= 0 and draws.max() < 31
    np.testing.assert_array_equal(draws, _draw_indices(31, 8, 1000, np.random.default_rng(19)))
    assert not np.array_equal(draws[0], draws[1])
    with pytest.raises(ValueError, match='no larger'):
        _draw_indices(3, 4, 10, np.random.default_rng(0))


def test_random_mean_within_three_standard_errors(monkeypatch):
    from cryptolab.research import baselines
    pools = {'A': np.linspace(-.02, .04, 40), 'B': np.linspace(-.01, .05, 50)}
    counts = {'A': 12, 'B': 18}
    calls = []
    sampled_counts = []

    def fake_backtest(candles, signals, cfg, **policy):
        pair = next(iter(candles))
        calls.append(pair)
        assert cfg.fee == 0 and not cfg.one_position_per_pair
        assert cfg.max_concurrent > len(candles[pair])
        return pd.DataFrame({'signal_time': candles[pair].index[:len(pools[pair])],
                             'gross_ret': pools[pair]}), {}

    def checked_draw(pool_size, count, n_repeats, rng):
        selected = _draw_indices(pool_size, count, n_repeats, rng)
        assert selected.shape == (n_repeats, count)
        assert np.all(np.diff(np.sort(selected, axis=1), axis=1) > 0)
        sampled_counts.append(count)
        return selected

    monkeypatch.setattr(baselines, 'run_backtest', fake_backtest)
    monkeypatch.setattr(baselines, '_draw_indices', checked_draw)
    trades = pd.DataFrame({'pair': ['A'] * counts['A'] + ['B'] * counts['B']})
    result = matched_random({'A': flat_candles(100), 'B': flat_candles(100)}, trades,
                            BacktestConfig(max_concurrent=1), n_repeats=1000, seed=23)
    assert calls == ['A', 'B'] and sampled_counts == [12, 18]
    assert all(json.loads(s) == counts for s in result.pair_counts)
    assert (result.n_trades == 30).all()
    expected = sum(counts[p] * v.mean() for p, v in pools.items()) / len(trades)
    # Finite-population variance of each pair's sample SUM, then weighted mean.
    variance = sum(counts[p] * (1 - counts[p] / len(v)) * v.var(ddof=1)
                   for p, v in pools.items()) / len(trades)**2
    se = np.sqrt(variance / len(result))
    assert abs(result.mean_gross_ret.mean() - expected) <= 3 * se


def _dataset(root):
    (root / 'features').mkdir()
    (root / 'parquet').mkdir()
    blocks = [flat_candles(100, start=s) for s in ('2023-09-01', '2023-10-01', '2024-01-01')]
    raw = pd.concat(blocks)
    raw.rename_axis('ts').reset_index().to_parquet(root / 'parquet/A.parquet')
    rng = np.random.default_rng(1)
    features = pd.DataFrame({c: rng.normal(size=len(raw)) for c in BUY_FEATURE_COLUMNS if c != 'pair'})
    features['ts'] = raw.index
    features['buy_label'] = np.where(np.arange(len(raw)) % 2, 'WIN', 'LOSS')
    features.loc[200:, 'buy_label'] = None  # inference must not require test labels
    features['split'] = ['train'] * 100 + ['val'] * 100 + ['test'] * 100
    features.to_parquet(root / 'features/A.parquet')


@pytest.mark.filterwarnings('error::FutureWarning')
def test_logreg_fold_outputs_and_resume(tmp_path):
    _dataset(tmp_path)
    fold = month_folds('2024-01', '2024-01')[0]
    kwargs = dict(data_root=tmp_path, out=tmp_path / 'out', n_repeats=2,
                  min_val_trades=1, thresholds=(0.,))
    first = run_fold(fold, 'logreg', **kwargs)
    assert first['status'] == 'ok' and first['n_trades'] > 0
    destination = tmp_path / 'out/2024-01/logreg'
    trades = pd.read_parquet(destination / 'trades.parquet')
    assert trades.probability.notna().all()
    assert (trades.entry_time > trades.signal_time).all()
    assert (trades.exit_time < fold.test_end).all()
    predictions = pd.read_parquet(destination / 'test_preds.parquet')
    validation = pd.read_parquet(destination / 'val_preds.parquet')
    assert len(predictions) == 100 and len(validation) == first['n_val']
    assert predictions.label.isna().all()  # do not turn missing labels into LOSS
    assert predictions.probability.dtype == np.dtype('float32')
    scored = trades.merge(predictions, left_on=['pair', 'signal_time'], right_on=['pair', 'time'])
    np.testing.assert_array_equal(scored.probability_x.astype('float32'), scored.probability_y)
    assert 'mid_ret' in trades
    # Reconstruct the legacy execution directly: new files/columns must not alter it.
    candles = _period(load_candles(tmp_path, ['A']), fold.test_start, fold.test_end, exit_tail_hours=24)
    expected, _ = run_backtest(candles, predictions[['pair', 'time']], BacktestConfig())
    pd.testing.assert_frame_equal(trades[expected.columns], expected, check_exact=True)
    assert run_fold(fold, 'logreg', **kwargs)['resumed']
    with pytest.raises(ValueError, match='parameters changed'):
        run_fold(fold, 'logreg', **{**kwargs, 'n_repeats': 3})
    with pytest.raises(ValueError, match='parameters changed'):
        run_fold(fold, 'logreg', **kwargs, barrier=Barrier(.015, -.01, 6))
    # A marker-less partial output is rerun, not silently trusted.
    (destination / 'complete.json').unlink()
    assert 'resumed' not in run_fold(fold, 'logreg', **kwargs)


def test_no_qualifying_threshold_is_recorded(tmp_path):
    _dataset(tmp_path)
    result = run_fold(month_folds('2024-01', '2024-01')[0], 'logreg',
                      data_root=tmp_path, out=tmp_path / 'out', n_repeats=2, thresholds=(1.,))
    assert result['status'] == 'no_qualifying_threshold'
    assert result['n_trades'] == 0 and result['threshold'] is None
    trades = pd.read_parquet(tmp_path / 'out/2024-01/logreg/trades.parquet')
    assert trades.empty and 'probability' in trades
    assert len(pd.read_parquet(tmp_path / 'out/2024-01/logreg/test_preds.parquet')) == 100


def test_nondefault_fold_fits_recomputed_labels(tmp_path, monkeypatch):
    from cryptolab.labels import compute_buy_labels
    from cryptolab.research import walkforward
    _dataset(tmp_path)
    raw_path = tmp_path / 'parquet/A.parquet'
    raw = pd.read_parquet(raw_path)
    raw.loc[np.arange(len(raw)) % 12 == 2, 'high'] = 106.
    raw.loc[np.arange(len(raw)) % 12 == 8, 'low'] = 94.
    raw.to_parquet(raw_path, index=False)
    barrier = Barrier(.015, -.01, 6)
    expected = compute_buy_labels(raw.set_index('ts'), cfg=barrier.label_config())
    seen = []

    def fake_fit(train, val, model, seed):
        for frame in (train, val):
            np.testing.assert_array_equal(frame.buy_label, expected.reindex(frame.ts))
        seen.append(True)
        return lambda frame: np.full(len(frame), .8), np.full(len(val), .8), 0.

    monkeypatch.setattr(walkforward, '_fit', fake_fit)
    result = run_fold(month_folds('2024-01', '2024-01')[0], 'logreg', data_root=tmp_path,
                      out=tmp_path / 'variant', n_repeats=2, min_val_trades=1,
                      thresholds=(0.,), barrier=barrier)
    assert seen and result['spec']['barrier']['horizon_bars'] == 6
    predictions = pd.read_parquet(tmp_path / 'variant/2024-01/logreg/test_preds.parquet')
    expected_test = expected.reindex(predictions.time).map({'WIN': 1., 'LOSS': 0.})
    np.testing.assert_allclose(predictions.label, expected_test, equal_nan=True)
    assert predictions.label.notna().sum() == 94  # old stored labels were all missing
    trades = pd.read_parquet(tmp_path / 'variant/2024-01/logreg/trades.parquet')
    assert (trades.bars_held <= 6).all()


def test_period_keeps_pairs_with_one_in_month_bar_under_liquidation():
    candles = {'A': flat_candles(6, start='2024-01-31T21:00:00Z')}  # 3 bars in January, 3 in February
    start, end = pd.Timestamp('2024-01-01', tz='UTC'), pd.Timestamp('2024-02-01', tz='UTC')
    assert _period(candles, start, end) == {}
    kept = _period(candles, start, end, exit_tail_hours=24, delisting='liquidate')
    assert list(kept) == ['A'] and len(kept['A']) == 6


def test_buy_and_hold_uses_only_in_month_bars(tmp_path):
    raw = flat_candles(24 * 80, start='2023-12-01')  # January plus a long tail of later bars
    raw['open'] = raw['close'] = 100 + np.arange(len(raw)) * 0.01
    (tmp_path / 'parquet').mkdir()
    (tmp_path / 'features').mkdir()
    raw.rename_axis('ts').reset_index().to_parquet(tmp_path / 'parquet/A.parquet')
    rng = np.random.default_rng(1)
    features = pd.DataFrame({c: rng.normal(size=len(raw)) for c in BUY_FEATURE_COLUMNS if c != 'pair'})
    features['ts'] = raw.index
    features['buy_label'] = np.where(np.arange(len(raw)) % 2, 'WIN', 'LOSS')
    features['split'] = 'train'  # no validation rows: the fold is scored without a model, but still exits
    features.to_parquet(tmp_path / 'features/A.parquet')
    fold = month_folds('2024-01', '2024-01')[0]
    result = run_fold(fold, 'logreg', data_root=tmp_path, out=tmp_path / 'out', n_repeats=2,
                      min_val_trades=1, thresholds=(0.,))
    hold = pd.read_parquet(tmp_path / 'out/2024-01/logreg/buy_hold.parquet')
    assert len(hold) == 1
    assert hold.entry_time.iloc[0] == fold.test_start
    assert hold.exit_time.iloc[0] == fold.test_end - pd.Timedelta(hours=1)  # no exit tail for buy-and-hold
    assert result['n_delisted_exits'] == 0 and result['n_censored_entries'] == 0
