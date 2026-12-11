"""Barrier variants, prediction artifacts and exact reversal of fill slippage."""
import numpy as np
import pandas as pd
import pytest

from cryptolab.backtest import BacktestConfig, run_backtest
from cryptolab.labels import compute_buy_labels
from cryptolab.research.baselines import matched_random, mid_from_gross, mid_returns
from cryptolab.research.protocol import Barrier, prediction_frame, relabel_lookup
from cryptolab.research.walkforward import (
    _period, label_window_ends, month_folds, split_rows,
)
from tests.conftest import flat_candles, random_walk_candles

VARIANTS = [Barrier(.015, -.01, 6), Barrier(), Barrier(.06, -.04, 96), Barrier(.15, -.10, 480)]


@pytest.mark.parametrize('kind', ['tp', 'sl', 'gap_sl', 'timeout'])
def test_mid_return_reverses_each_fill_type(kind):
    candles = flat_candles(5)
    cfg = BacktestConfig(horizon=3, slippage=.0005)
    entry = 100 * (1 + cfg.slippage)
    if kind == 'tp':
        candles.iloc[1, candles.columns.get_loc('high')] = 110.
        expected_exit = entry * (1 + cfg.tp)
    elif kind == 'sl':
        candles.iloc[1, candles.columns.get_loc('low')] = 90.
        expected_exit = entry * (1 - cfg.sl)
    elif kind == 'gap_sl':
        candles.iloc[2, candles.columns.get_indexer(['open', 'high', 'low', 'close'])] = [90., 91., 89., 90.]
        expected_exit = 90.
    else:
        candles.iloc[3, candles.columns.get_loc('close')] = 101.
        candles.iloc[3, candles.columns.get_loc('high')] = 101.
        expected_exit = 101.
    trades, _ = run_backtest({'A': candles}, pd.DataFrame({'pair': ['A'], 'time': [candles.index[0]]}), cfg)
    assert len(trades) == 1
    assert trades.exit_reason.iloc[0] == ('sl' if kind == 'gap_sl' else kind)
    expected = expected_exit / 100 - 1
    assert mid_returns(trades, cfg.slippage).iloc[0] == pytest.approx(expected, abs=1e-14)
    assert mid_from_gross(trades.gross_ret, cfg.slippage).iloc[0] == pytest.approx(expected, abs=1e-14)
    # This is fill reversal; TP remains anchored to the slipped entry price.
    if kind == 'tp':
        assert expected > cfg.tp


def _brute_labels(candles, barrier):
    labels = []
    for i in range(len(candles)):
        if i + barrier.horizon_bars >= len(candles):
            labels.append(np.nan)
            continue
        entry = candles.open.iloc[i + 1]
        label = 'LOSS'
        for j in range(i + 1, i + barrier.horizon_bars + 1):
            if candles.low.iloc[j] <= entry * (1 + barrier.sl):
                break
            if candles.high.iloc[j] >= entry * (1 + barrier.tp):
                label = 'WIN'
                break
        labels.append(label)
    return pd.Series(labels, index=candles.index, name='buy_label')


@pytest.mark.parametrize('barrier', VARIANTS)
def test_barrier_labels_match_independent_reference(barrier):
    candles = random_walk_candles(550, seed=31, sigma=.01)
    expected = _brute_labels(candles, barrier)
    actual = compute_buy_labels(candles, cfg=barrier.label_config())
    pd.testing.assert_series_equal(actual, expected)
    # Research relabeling replaces even old missing labels; timestamp alignment matters.
    rows = pd.DataFrame({'ts': candles.index, 'buy_label': np.nan, 'pair': 'A',
                         'label_mid_ret': 999.}, index=candles.index).iloc[::-1]
    relabeled = relabel_lookup({'A': rows}, {'A': candles}, barrier)['A']
    pd.testing.assert_series_equal(relabeled.buy_label, expected.iloc[::-1])
    assert 'label_mid_ret' not in relabeled


def test_default_labels_are_byte_identical_to_stored_toy_labels(tmp_path):
    candles = flat_candles(30)
    candles.iloc[1, candles.columns.get_loc('high')] = 104.
    candles.iloc[3, candles.columns.get_loc('low')] = 97.
    # Frozen expected legacy labels, including the exact missing tail.
    stored = pd.Series(['WIN'] + ['LOSS'] * 5 + [None] * 24, name='buy_label', index=candles.index)
    path = tmp_path / 'labels.parquet'
    stored.to_frame().to_parquet(path)
    expected = pd.read_parquet(path).buy_label
    legacy = compute_buy_labels(candles)
    explicit = compute_buy_labels(candles, cfg=Barrier().label_config())
    encode = lambda values: values.fillna('NA').to_numpy(dtype='S4').tobytes()
    assert encode(legacy) == encode(expected) == encode(explicit)
    pd.testing.assert_series_equal(legacy, explicit, check_exact=True)


@pytest.mark.parametrize('barrier', VARIANTS)
def test_purge_label_windows_and_exit_tail_scale(barrier):
    fold = month_folds('2024-01', '2024-01', barrier=barrier)[0]
    purge = pd.Timedelta(hours=max(48, barrier.horizon_bars))
    assert fold.val_start - fold.train_end == purge
    assert fold.test_start - fold.val_end == purge
    candles = flat_candles(24 * 210, start='2023-08-01')
    rows = pd.DataFrame({'pair': 'A', 'ts': candles.index})
    # Passing a legacy fold must also widen the purge for long horizons.
    train, val = split_rows(rows, {'A': candles}, month_folds('2024-01', '2024-01')[0], barrier=barrier)
    assert label_window_ends(train, {'A': candles}, barrier=barrier).max() <= fold.train_end
    assert label_window_ends(val, {'A': candles}, barrier=barrier).max() <= fold.val_end
    sliced = _period({'A': candles}, fold.test_start, fold.test_end,
                     exit_tail_hours=barrier.horizon_bars, barrier=barrier)['A']
    assert sliced.index[-1] == fold.test_end + pd.Timedelta(hours=barrier.horizon_bars - 1)
    signal = fold.test_end - pd.Timedelta(hours=1)
    cfg = BacktestConfig(tp=barrier.tp, sl=abs(barrier.sl), horizon=barrier.horizon_bars)
    trades, _ = run_backtest({'A': sliced}, pd.DataFrame({'pair': ['A'], 'time': [signal]}), cfg)
    assert len(trades) == 1 and trades.bars_held.iloc[0] == barrier.horizon_bars
    assert trades.exit_time.iloc[0] == sliced.index[-1]


def test_predictions_preserve_all_scores_missing_labels_and_optional_outcome():
    rows = pd.DataFrame({'pair': ['A'] * 3, 'ts': pd.date_range('2024-01-01', periods=3, tz='UTC'),
                         'buy_label': ['WIN', 'LOSS', None], 'label_mid_ret': [.03, -.02, np.nan]})
    scores = np.array([.123456789, .8, .2])
    preds = prediction_frame(rows, scores)
    np.testing.assert_array_equal(preds.probability, scores.astype('float32'))
    assert preds.label.tolist()[:2] == [1., 0.] and pd.isna(preds.label.iloc[2])
    for col in ('probability', 'label', 'label_mid_ret'):
        assert preds[col].dtype == np.dtype('float32')
    assert 'label_mid_ret' not in prediction_frame(rows.drop(columns='label_mid_ret'), scores)


def test_random_mid_return_uses_same_draws_and_undoes_flat_price_slippage():
    candles = {'A': flat_candles(100)}
    trades = pd.DataFrame({'pair': ['A'] * 3})
    result = matched_random(candles, trades, BacktestConfig(), n_repeats=5, seed=7)
    np.testing.assert_allclose(result.mean_mid_ret, 0., atol=1e-14)
    np.testing.assert_allclose(result.mean_mid_ret,
                               mid_from_gross(result.mean_gross_ret, .0005), atol=1e-14)


@pytest.mark.parametrize('values', [(0, -.02, 24), (.03, .02, 24), (.03, -.02, 0)])
def test_invalid_barrier_rejected(values):
    with pytest.raises(ValueError):
        Barrier(*values)


def test_cli_passes_barrier_and_scaled_purge_to_jobs(monkeypatch):
    from cryptolab.research import walkforward
    jobs = []

    class Executor:
        def __init__(self, max_workers):
            assert max_workers == 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, tasks):
            jobs.extend(tasks)
            return []

    monkeypatch.setattr(walkforward, 'ProcessPoolExecutor', Executor)
    monkeypatch.setattr('sys.argv', ['walkforward', '--models', 'logreg', '--workers', '1',
                                   '--first-test', '2024-01', '--last-test', '2024-01',
                                   '--tp', '.06', '--sl', '-.04', '--horizon', '96'])
    walkforward.main()
    assert len(jobs) == 1 and jobs[0][-1] == Barrier(.06, -.04, 96)
    assert jobs[0][0].test_start - jobs[0][0].val_end == pd.Timedelta(hours=96)
