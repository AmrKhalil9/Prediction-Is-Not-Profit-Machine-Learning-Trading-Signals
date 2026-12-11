"""Reference-compatible inference and auditable execution diagnostics (review fixes)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from cryptolab.research.report_metrics import daily_returns, sharpe_metrics, unavailable


def daily_skill(trades, random, kind, calendar):
    """Benchmark loss minus model loss: model gain minus fold random expectation.

    Match docs/reference_f1_stats.py exactly: sum per trade on ENTRY day,
    then zero-fill the fixed study calendar. Never average monthly means.
    """
    if trades.empty:
        return pd.Series(0., index=calendar)
    column = kind + '_ret'
    if column not in trades or 'mean_' + column not in random:
        return pd.Series(np.nan, index=calendar)
    expected = trades.fold.map(random.groupby('fold')['mean_' + column].mean())
    if expected.isna().any():
        return pd.Series(np.nan, index=calendar)
    return daily_returns(trades.assign(excess=trades[column] - expected), 'excess', calendar)


def skill_benchmark(trades, random, kind, calendar):
    """Random-benchmark sampling structure for `daily_skill` (S1), or None when it is unavailable.

    counts: trades per UTC entry day and fold; expected: per-fold mean of the random repeat means (the fixed
    value daily_skill subtracts); repeats: repeat x fold matrix of those means. A bootstrap draw that redraws
    one repeat per fold shifts the daily series by -counts @ (repeat - expected).
    """
    column = kind + '_ret'
    if trades.empty or column not in trades or 'mean_' + column not in random:
        return None
    repeats = random.pivot(index='repeat', columns='fold', values='mean_' + column)
    folds = sorted(trades.fold.unique())
    if any(f not in repeats or repeats[f].isna().all() for f in folds):
        return None
    repeats = repeats[folds].apply(lambda c: c.fillna(c.mean()))
    day = pd.to_datetime(trades.entry_time, utc=True).dt.floor('D')
    counts = pd.crosstab(day, trades.fold).reindex(index=calendar, columns=folds, fill_value=0).astype(float)
    return {'counts': counts, 'expected': repeats.mean(), 'repeats': repeats}


def protocol_trials(frame, models=2, horizons=4, extra_trials=0, rules=1):
    """Protocol estimator: declared search count; variance of computed daily SRs.

    Generalizes the reference's 2*10*5+5 to four horizons (420 trials with momentum
    only). Each rule baseline (momentum, EMA/RSI) contributes five fees per horizon;
    buy-and-hold is descriptive.
    This is an estimator from selected paths, not the unseen threshold SRs.
    """
    aligned = frame.dropna()
    n = models * 10 * 5 * horizons + rules * 5 * horizons + extra_trials
    if aligned.shape[1] < 2 or len(aligned) < 3:
        return {'status': 'unavailable', 'n_trials': n, 'sr_variance': None}
    srs = aligned.mean() / np.maximum(aligned.std(ddof=1), 1e-12)
    return {'status': 'protocol_estimator', 'n_trials': n,
            'sr_variance': float(srs.var(ddof=1)), 'n_computed_columns': len(srs),
            'daily_sharpes': {k: float(v) for k, v in srs.items()},
            'definition': 'models*10 thresholds*5 fees*4 horizons + rules (momentum, EMA/RSI)*5 fees*4 horizons; '
                          'sample variance of computed strategy/fee/horizon daily SRs',
            'extra_trials': extra_trials}


def finalize_sharpes(result, cash):
    """Apply one across-horizon variance and trial count to every reference strategy."""
    context = result['trial_accounting']
    if context['sr_variance'] is None:
        return
    for horizon, group in result['horizons'].items():
        for name, row in {**group['models'], **group['baselines']}.items():
            key = f'{horizon}.{name}.net10'
            if key in cash:
                row['sharpe10'] = sharpe_metrics(cash[key], context)


def execution_ids(frame):
    """Compare actual signal identities, not merely aggregate trade counts."""
    if frame.empty:
        return []
    return sorted(zip(frame.pair.astype(str), pd.to_datetime(frame.signal_time, utc=True).astype(str)))


def skip_diagnostics(run, data_root, horizon, model):
    """Use saved counts or replay rounded stored scores; explicitly verify trade identity."""
    from cryptolab.backtest import BacktestConfig, run_backtest
    from cryptolab.models.data import load_candles
    from cryptolab.research.protocol import Barrier
    from cryptolab.research.walkforward import _period
    monthly, totals = {}, Counter()
    candles = None
    for month, meta in run['manifests'].items():
        if 'execution' in meta:
            record = {'status': 'recorded', 'skipped': meta['execution'],
                      'n_signals': meta.get('n_signals')}
        else:
            preds = run['parts']['test_preds'].get(month)
            actual = run['parts']['trades'].get(month)
            if preds is None or actual is None:
                monthly[month] = unavailable('predictions/trades missing for replay')
                continue
            threshold = meta.get('threshold')
            signals = (preds.loc[preds.probability >= threshold, ['pair', 'time']]
                       if threshold is not None else preds.iloc[:0][['pair', 'time']])
            if candles is None:
                pairs = sorted(set(p for d in run['parts']['test_preds'].values() for p in d.pair))
                candles = load_candles(data_root, pairs)
            barrier = Barrier(**meta['spec']['barrier'])
            start = pd.Timestamp(month, tz='UTC')
            stop = start + pd.offsets.MonthBegin()
            # Replay under the fold's own recorded execution policy (older folds: 'none').
            policy = meta['spec'].get('delisting', 'none')
            sample_end = max(frame.index[-1] for frame in candles.values() if len(frame))
            bars = _period(candles, start, stop, horizon, barrier=barrier, delisting=policy)
            cfg = BacktestConfig(tp=barrier.tp, sl=abs(barrier.sl), horizon=horizon)
            replay, metrics = run_backtest(bars, signals, cfg, delisting=policy, sample_end=sample_end)
            verified = execution_ids(replay) == execution_ids(actual)
            record = {'status': 'replay_trade_identity_verified' if verified else 'rounded_scores_replay_mismatch',
                      'n_signals': len(signals), 'n_replayed': len(replay), 'n_original': len(actual),
                      'skipped': metrics['skips'] if verified else None,
                      'note': 'Stored float32 scores cannot certify every original threshold decision.'}
        monthly[month] = record
        if record.get('skipped') is not None:
            totals.update(record['skipped'])
    verified = all(v.get('skipped') is not None for v in monthly.values())
    return {'status': 'verified' if verified and monthly else 'partial', 'monthly': monthly,
            'skipped': dict(totals), 'model': model,
            'interpretation': 'Counts alone do not prove saturation. Pair-open and capacity rejections '
                              'are reported only for recorded or identity-matching replay folds.'}


def reference_parity(result, stats_path, horizon='h24', tol=1e-9):
    """Numerically compare the report's h24 SPA p-values with the reference script's saved output.

    The reference (docs/reference_f1_stats.py) ran on the superseded wf_1h folder, which has the
    primary 24 h barrier; identical seeds and bootstrap settings must give identical p-values.
    """
    from pathlib import Path
    import json
    path = Path(stats_path)
    if not path.exists():
        return unavailable('reference output wf_1h_stats.json missing')
    stats = json.loads(path.read_text())
    group = result['horizons'].get(horizon, {}).get('inference', {})
    pairs = {'profit_vs_cash': (stats.get('profit_vs_cash', {}).get('spa'), group.get('cash', {}).get('spa')),
             # the reference conditions on the fixed random mean: compare with our `conditional` result
             'skill_vs_random': (stats.get('skill_vs_random', {}).get('spa'),
                                 (group.get('random_gross', {}).get('conditional') or
                                  group.get('random_gross', {})).get('spa'))}
    checks = {}
    for name, (ref, ours) in pairs.items():
        if not ref or not ours:
            checks[name] = unavailable('missing SPA values')
            continue
        diff = max(abs(ref[k] - ours[k]) for k in ('consistent', 'lower', 'upper'))
        checks[name] = {'status': 'ok' if diff <= tol else 'mismatch', 'max_abs_diff': diff,
                        'reference': ref, 'report': ours}
    ok = all(c.get('status') == 'ok' for c in checks.values())
    return {'status': 'numerically_verified' if ok else 'not_verified', 'horizon': horizon,
            'reference_output': str(path), 'checks': checks}
