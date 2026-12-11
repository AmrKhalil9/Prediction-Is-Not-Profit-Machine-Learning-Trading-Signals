"""Continuous execution across monthly folds (B1), the shared delisting policy (item 2) and the
volatility-matched random benchmark (item 3). Synthetic data only."""
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest

from cryptolab.backtest import BacktestConfig, TRADE_COLUMNS, run_backtest
from cryptolab.research.baselines import build_pools, matched_random, volmatched_random
from cryptolab.research.continuous import book_violations, build_continuous
from cryptolab.research.protocol import Barrier
from cryptolab.research.walkforward import _period, month_folds
from tests.conftest import flat_candles

PAIRS = [f'P{i}' for i in range(11)]


def _fold_dir(root, month, signals, candles, fold, barrier, data_root, delisting='liquidate'):
    directory = root / month / 'm'
    directory.mkdir(parents=True)
    spec = {'fold': {k: str(v) for k, v in asdict(fold).items()}, 'barrier': asdict(barrier), 'seed': 5,
            'n_repeats': 6, 'data_root': str(data_root), 'delisting': delisting}
    (directory / 'complete.json').write_text(json.dumps({'fingerprint': month, 'spec': spec, 'threshold': .5}))
    sig = pd.DataFrame(signals, columns=['pair', 'time']).assign(probability=.9)
    sig['time'] = pd.to_datetime(sig['time'], utc=True)
    sig.to_parquet(directory / 'signals.parquet', index=False)
    # The independent monthly book exactly as run_fold builds it: empty state, tail of `horizon` hours.
    cfg = BacktestConfig(tp=barrier.tp, sl=abs(barrier.sl), horizon=barrier.horizon_bars, fee=.001, slippage=.0005)
    window = _period(candles, fold.test_start, fold.test_end, exit_tail_hours=barrier.horizon_bars,
                     barrier=barrier, delisting='liquidate')
    trades, _ = run_backtest(window, sig[['pair', 'time']], cfg, delisting='liquidate',
                             sample_end=max(d.index[-1] for d in candles.values()))
    trades.to_parquet(directory / 'trades.parquet', index=False)
    for name in ('momentum', 'ema_rsi'):
        pd.DataFrame(columns=TRADE_COLUMNS).to_parquet(directory / f'{name}.parquet', index=False)
    return trades


def _setup(tmp_path):
    data = tmp_path / 'data'
    (data / 'parquet').mkdir(parents=True)
    (data / 'features').mkdir()
    candles = {p: flat_candles(24 * 70, start='2024-01-01T00:00:00Z') for p in PAIRS}
    rng = np.random.default_rng(0)
    for p, df in candles.items():
        df.rename_axis('ts').reset_index().to_parquet(data / 'parquet' / f'{p}.parquet')
        pd.DataFrame({'ts': df.index, 'atr_pct': rng.uniform(.001, .02, len(df))}).to_parquet(
            data / 'features' / f'{p}.parquet')
    barrier = Barrier(.03, -.02, 24)
    jan, feb = month_folds('2024-01', '2024-02', barrier=barrier)
    root = tmp_path / 'wf_h24'
    # January: ten pairs enter 2024-01-31 13:00 and (flat prices, no barrier) stay open until 2024-02-01 12:00.
    jan_sig = [(p, '2024-01-31T12:00:00Z') for p in PAIRS[:10]]
    # February: P0 again (same pair still open) and P10 (ten slots full) right after the month starts, then P10
    # again after the January positions exit.
    feb_sig = [('P0', '2024-02-01T02:00:00Z'), ('P10', '2024-02-01T02:00:00Z'), ('P10', '2024-02-01T14:00:00Z')]
    _fold_dir(root, '2024-01', jan_sig, candles, jan, barrier, data)
    _fold_dir(root, '2024-02', feb_sig, candles, feb, barrier, data)

    return root


def test_position_open_across_month_end_blocks_pair_and_counts_toward_capacity(tmp_path):
    root = _setup(tmp_path)
    summary = build_continuous(root, 'm')
    compare = summary['vs_independent_months']
    assert compare['n_independent'] == 12 and compare['n_continuous'] == 11
    assert compare['n_dropped'] == 2 and compare['n_added'] == 1          # P0@02 and P10@02 dropped, P10@14 gained
    assert compare['independent_book_violations']['same_pair_overlaps'] == 1
    assert compare['independent_book_violations']['entries_over_capacity'] == 2
    assert compare['continuous_book_violations'] == {'n_trades': 11, 'same_pair_overlaps': 0,
                                                     'entries_over_capacity': 0, 'max_concurrent': 10}
    assert summary['execution']['pair_open'] == 1 and summary['execution']['max_concurrent'] == 1

    out = root / 'continuous' / 'm'
    trades = pd.read_parquet(out / 'trades.parquet')
    feb_trades = trades[trades.fold == '2024-02']
    assert list(feb_trades.pair) == ['P10'] and feb_trades.signal_time.iloc[0] == pd.Timestamp('2024-02-01T14:00:00Z')
    assert set(trades.columns) >= {'mid_ret', 'fold', 'model', 'net_ret_fee_0.00100'}
    for name in ('random', 'random_volmatched'):
        frame = pd.read_parquet(out / f'{name}.parquet')
        assert frame.groupby('fold').n_trades.first().to_dict() == {'2024-01': 10, '2024-02': 1}
        assert len(frame) == 12                                           # 6 repeats x 2 folds
    assert build_continuous(root, 'm') == summary                          # resume: same fingerprint, no rebuild


def test_book_violations_counts_overlap_and_capacity():
    t = pd.Timestamp('2024-01-01', tz='UTC')
    rows = [('A', t, t + pd.Timedelta(hours=5)), ('A', t + pd.Timedelta(hours=2), t + pd.Timedelta(hours=9)),
            ('B', t + pd.Timedelta(hours=3), t + pd.Timedelta(hours=4)),
            ('C', t + pd.Timedelta(hours=6), t + pd.Timedelta(hours=7))]
    trades = pd.DataFrame(rows, columns=['pair', 'entry_time', 'exit_time'])
    assert book_violations(trades, capacity=2) == {'n_trades': 4, 'same_pair_overlaps': 1,
                                                   'entries_over_capacity': 1, 'max_concurrent': 3}
    assert book_violations(trades.iloc[:0])['n_trades'] == 0


def test_random_pools_and_matched_random_pass_the_delisting_policy(monkeypatch):
    from cryptolab.research import baselines
    seen = []
    real = baselines.run_backtest

    def spy(candles, signals, cfg, **kwargs):
        seen.append(kwargs)
        return real(candles, signals, cfg, **kwargs)

    monkeypatch.setattr(baselines, 'run_backtest', spy)
    short = flat_candles(30)                                              # delisted pair: data ends early
    full = flat_candles(120)
    candles = {'A': short, 'B': full}
    trades = pd.DataFrame({'pair': ['A', 'A', 'B']})
    cfg = BacktestConfig(horizon=24)
    end = full.index[-1]
    result = matched_random(candles, trades, cfg, n_repeats=3, seed=1, delisting='liquidate', sample_end=end)
    assert seen and all(k == {'delisting': 'liquidate', 'sample_end': end} for k in seen)
    assert (result.n_trades == 3).all()
    # Without the explicit end, the policy still defaults to the global end of the supplied candles.
    seen.clear()
    matched_random(candles, trades, cfg, n_repeats=2, seed=1, delisting='liquidate')
    assert all(k['delisting'] == 'liquidate' and k['sample_end'] == end for k in seen)
    # Liquidation keeps the short pair's late signals (exit 'delisted'); legacy 'none' needs the full horizon.
    liquid = build_pools(candles, cfg, ['A'], delisting='liquidate', sample_end=end)['A']
    legacy = build_pools(candles, cfg, ['A'])['A']
    assert len(liquid) == len(short) - 1 and len(legacy) == len(short) - cfg.horizon


def test_fit_review_choose_threshold_gets_the_policy(monkeypatch):
    from types import SimpleNamespace
    from cryptolab.models import lgbm
    from cryptolab.research import walkforward
    from cryptolab.research.review_models import fit_review
    calls = []
    monkeypatch.setattr(lgbm, 'train_buy_model', lambda train, val, config: SimpleNamespace(
        booster=SimpleNamespace(predict=lambda x, num_iteration=None: np.linspace(.1, .9, len(x))),
        feature_cols=[], categorical_cols=[], pair_categories=None, best_iteration=1))
    monkeypatch.setattr(lgbm, '_encode', lambda df, *a: df)

    def fake_choose(candles, val, probs, cfg, **kwargs):
        calls.append(kwargs)
        return None, [{'n_trades': 0, 'mean_net': None}]

    monkeypatch.setattr(walkforward, 'choose_threshold', fake_choose)
    val = pd.DataFrame({'pair': 'A', 'buy_label': ['WIN', 'LOSS'] * 5})
    end = pd.Timestamp('2024-09-24', tz='UTC')
    fit_review(val, val, 'lgbm_search', 1, candles={}, cfg=BacktestConfig(), min_trades=1, thresholds=None,
               lookup=None, delisting='liquidate', sample_end=end)
    assert len(calls) == 30 and all(c['delisting'] == 'liquidate' and c['sample_end'] == end for c in calls)


def test_ema_rsi_backfill_and_skip_replay_use_the_recorded_policy(tmp_path, monkeypatch):
    import cryptolab.backtest as backtest
    from cryptolab.research import review_ema_rsi
    from cryptolab.research.report_review import skip_diagnostics
    seen = []

    def spy(candles, signals, cfg, *a, **kwargs):
        seen.append(kwargs)
        return pd.DataFrame(columns=TRADE_COLUMNS), {'skips': {}}

    monkeypatch.setattr(backtest, 'run_backtest', spy)
    candles = flat_candles(24 * 70, start='2024-01-01T00:00:00Z')
    (tmp_path / 'parquet').mkdir()
    (tmp_path / 'features').mkdir()
    candles.rename_axis('ts').reset_index().to_parquet(tmp_path / 'parquet/A.parquet')
    pd.DataFrame({'ts': candles.index}).to_parquet(tmp_path / 'features/A.parquet')
    barrier = Barrier(.03, -.02, 24)
    fold = month_folds('2024-02', '2024-02', barrier=barrier)[0]
    directory = tmp_path / 'wf_h24' / '2024-02' / 'm'
    directory.mkdir(parents=True)
    spec = {'fold': {k: str(v) for k, v in asdict(fold).items()}, 'barrier': asdict(barrier),
            'data_root': str(tmp_path), 'delisting': 'liquidate'}
    (directory / 'complete.json').write_text(json.dumps({'spec': spec}))
    review_ema_rsi.backfill(tmp_path)
    end = candles.index[-1]
    assert seen == [{'delisting': 'liquidate', 'sample_end': end}]
    # Older folds (no recorded policy) keep the legacy full-horizon rule.
    spec.pop('delisting')
    (directory / 'complete.json').write_text(json.dumps({'spec': spec}))
    seen.clear()
    (directory / 'ema_rsi.parquet').unlink()
    review_ema_rsi.backfill(tmp_path)
    assert seen[0]['delisting'] == 'none'
    # Skip-count replay: same policy as the fold that produced the trades.
    monkeypatch.setattr('cryptolab.models.data.load_candles', lambda root, pairs: {'A': candles})
    spec['delisting'] = 'liquidate'
    preds = pd.DataFrame({'pair': 'A', 'time': candles.index[800:810], 'probability': .9})
    run = {'manifests': {'2024-02': {'spec': spec, 'threshold': .5}},
           'parts': {'test_preds': {'2024-02': preds}, 'trades': {'2024-02': pd.DataFrame(
               columns=['pair', 'signal_time'])}}}
    seen.clear()
    skip_diagnostics(run, tmp_path, 24, 'm')
    assert seen == [{'delisting': 'liquidate', 'sample_end': end}]


def test_volmatched_random_draws_only_from_the_executed_decile_mix():
    times = pd.date_range('2024-01-01', periods=100, freq='h', tz='UTC')
    value = np.linspace(0, 1, 100)
    pools = {'A': pd.DataFrame({'signal_time': times, 'gross_ret': value}),
             'B': pd.DataFrame({'signal_time': times, 'gross_ret': value + 10})}   # B is distinguishable by level
    atr = {'A': pd.Series(value, index=times), 'B': pd.Series(value, index=times)}
    cfg = BacktestConfig()
    top = [times[i] for i in np.flatnonzero(value >= .95)]                      # decile 9 of the pooled bars
    four = pd.DataFrame({'pair': 'A', 'signal_time': (top * 4)[:4]})
    result = volmatched_random(four, pools, atr, cfg, n_repeats=200, seed=3)
    assert (result.n_trades == 4).all() and (result.n_shortfall == 0).all()
    assert json.loads(result.decile_counts.iloc[0]) == {'9': 4} and json.loads(result.pair_counts.iloc[0]) == {'A': 4}
    assert result.mean_gross_ret.min() >= .89 and result.mean_gross_ret.max() <= 1.0    # same pair, top decile only
    plain = matched_random({'A': flat_candles(100)}, four, cfg, n_repeats=50, seed=3, pools={'A': pools['A']})
    assert plain.mean_gross_ret.mean() < .7                                      # unmatched draws span all volatility
    # More top-decile entries than pair A has bars in that decile: the shortfall comes from pair B, same decile.
    many = pd.DataFrame({'pair': 'A', 'signal_time': (top * 3)[:12]})
    spill = volmatched_random(many, pools, atr, cfg, n_repeats=100, seed=3)
    assert (spill.n_shortfall == 2).all() and (spill.mean_gross_ret > 1.5).all()
    pd.testing.assert_frame_equal(spill, volmatched_random(many, pools, atr, cfg, n_repeats=100, seed=3))
    # Entries without a finite ATR are dropped and counted, never matched arbitrarily.
    missing = pd.DataFrame({'pair': ['A', 'A'], 'signal_time': [top[0], pd.Timestamp('2030-01-01', tz='UTC')]})
    partial = volmatched_random(missing, pools, atr, cfg, n_repeats=5, seed=3)
    assert (partial.n_trades == 1).all() and (partial.n_missing_atr == 1).all()


def test_report_loader_prefers_the_continuous_book_and_falls_back_with_an_issue(tmp_path):
    from cryptolab.research.report_data import load_book
    root = _setup(tmp_path)
    run = {'parts': {'trades': {}, 'random': {}}}
    assert load_book(root, 'm', ['2024-01', '2024-02'], run)['mode'] == 'monthly_independent'   # not built yet
    build_continuous(root, 'm')
    book = load_book(root, 'm', ['2024-01', '2024-02'], run)
    assert book['mode'] == 'continuous' and len(book['trades']) == 11 and len(book['random_volmatched']) == 12
    assert book['summary']['vs_independent_months']['n_dropped'] == 2
    stale = load_book(root, 'm', ['2024-01', '2024-02', '2024-03'], run)       # book covers other months: ignored
    assert stale['mode'] == 'monthly_independent' and stale['issues']
    assert load_book(None, 'm', [], run)['mode'] == 'monthly_independent'


def test_run_fold_saves_signals_and_the_report_job_uses_the_continuous_book(tmp_path, monkeypatch):
    from cryptolab.research import report
    from cryptolab.research.walkforward import run_fold
    from tests.research.test_walkforward import _dataset
    _dataset(tmp_path)
    root = tmp_path / 'research' / 'wf_h24'
    fold = month_folds('2024-01', '2024-01')[0]
    first = run_fold(fold, 'logreg', data_root=tmp_path, out=root, n_repeats=5, min_val_trades=1, thresholds=(0.,))
    signals = pd.read_parquet(root / '2024-01/logreg/signals.parquet')
    assert len(signals) == first['n_signals'] > 0 and list(signals.columns) == ['pair', 'time', 'probability']
    summary = build_continuous(root, 'logreg')
    assert summary['signal_source'] == ['signals.parquet']
    assert summary['vs_independent_months']['n_dropped'] == 0       # one month: nothing carried, nothing changes
    monkeypatch.setattr('cryptolab.research.review_analysis.analyze_review', lambda *a, **k: {})
    job = (tmp_path / 'research', tmp_path, 24, 'logreg', ['2024-01'], 20, 1, None)
    out = report.analyze_job(job)['summary']
    assert out['execution_mode'] == 'continuous' and out['continuity']['n_signals'] == len(signals)
    assert out['trading']['n_trades'] == summary['vs_independent_months']['n_continuous']
    assert out['monthly_book']['trading']['n_trades'] == summary['vs_independent_months']['n_independent']
    assert out['skill_vol']['gross']['status'] in ('ok', 'no_trades') and out['random_vol']['status'] != 'unavailable'
    inference = out['skill']['gross'].get('inference', {})
    assert inference.get('status', 'unavailable') in ('ok', 'unavailable')
