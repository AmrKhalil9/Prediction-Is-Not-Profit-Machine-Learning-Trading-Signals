"""Offline post-review analysis of saved predictions; separate from primary metrics."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

from cryptolab.backtest import BacktestConfig
from cryptolab.models.data import load_candles, load_feature_lookup
from cryptolab.research.report_metrics import daily_returns, unavailable
from cryptolab.research.review_execution import (candidate_trades, constrained_trades,
                                                 portfolio, resolve_ambiguity)
from cryptolab.research.review_metrics import btc_regression, rank_ic, reliability
from cryptolab.research.baselines import net_from_gross
from cryptolab.research.stats import fee_column


def analyze_review(run, data_root, calendar):
    """Predictions are rounded on disk; replay sensitivity is explicitly identified."""
    from cryptolab.research.report_data import concat
    from cryptolab.research.protocol import Barrier
    from cryptolab.research.walkforward import _period
    preds = concat(run['parts']['test_preds'])
    trades = concat(run['parts']['trades'])
    result = {'label': 'post-review robustness', 'reliability': reliability(preds) if len(preds) else unavailable('no predictions'),
              'rank_ic': rank_ic(preds), 'portfolio': {}, 'slippage': {}}
    if trades.empty or preds.empty:
        result['status'] = 'no_trades_or_predictions'
        return result
    pairs = sorted(set(preds.pair))
    candles = load_candles(data_root, pairs)
    sample_end = max(frame.index[-1] for frame in candles.values() if len(frame))
    lookup = load_feature_lookup(data_root, pairs)
    fine = {p: load_candles(Path(data_root)/'5m', [p])[p] for p in pairs
            if (Path(data_root)/'5m/parquet'/f'{p}.parquet').exists()}
    candidates, slippage_parts, ambiguous = [], {1: [], 2: []}, {}
    calibrations = {}
    for month, meta in run['manifests'].items():
        pred = run['parts']['test_preds'].get(month)
        actual = run['parts']['trades'].get(month)
        if pred is None or actual is None:
            continue
        barrier = Barrier(**meta['spec']['barrier'])
        cfg = BacktestConfig(tp=barrier.tp, sl=abs(barrier.sl), horizon=barrier.horizon_bars)
        ambiguous[month] = resolve_ambiguity(actual, candles, fine, cfg)
        threshold = meta.get('threshold')
        signals = pred.loc[pred.probability >= threshold, ['pair', 'time']] if threshold is not None else pred.iloc[:0][['pair', 'time']]
        start = pd.Timestamp(month, tz='UTC')
        policy = dict(delisting=meta['spec'].get('delisting', 'none'), sample_end=sample_end)
        bars = _period(candles, start, start + pd.offsets.MonthBegin(), barrier.horizon_bars, barrier=barrier,
                       delisting=policy['delisting'])
        candidates.append(candidate_trades(bars, signals, cfg, **policy))
        val = run['parts']['val_preds'].get(month)
        if val is None or val.empty:
            calibrations[month] = unavailable('no validation rows for ATR calibration')
            continue
        def atr(frame):
            return np.array([lookup[p].at[t, 'atr_pct'] for p, t in zip(frame.pair, frame.time)], float)
        values = atr(val)
        values = values[np.isfinite(values) & (values > 0)]
        test_atr = atr(signals)
        if not len(values) or not np.isfinite(test_atr).all() or (test_atr < 0).any():
            calibrations[month] = unavailable('missing/invalid ATR')
            continue
        k = .0005/np.median(values)
        calibrations[month] = {'status': 'ok', 'k': float(k), 'validation_median_atr': float(np.median(values))}
        for multiplier in (1, 2):
            slips = k * multiplier * test_atr
            if (slips >= 1).any():
                calibrations[month] = unavailable('ATR implies slippage >=100%; no clipping')
                continue
            pool = candidate_trades(bars, signals, cfg, slips, **policy)
            slippage_parts[multiplier].append(constrained_trades(pool))
    result['ambiguity'] = ambiguous
    counts = ('n_trades', 'entry_both_hit', 'exit_both_hit', 'unresolved', 'outcomes_changed')
    total = {k: int(sum(v[k] for v in ambiguous.values())) for k in counts}
    n = total['n_trades']
    for key in ('mean_net10_before', 'mean_net10_after'):
        total[key] = (float(sum(v[key] * v['n_trades'] for v in ambiguous.values() if v['n_trades']) / n)
                      if n else None)
    result['ambiguity_total'] = total
    result['slippage_calibration'] = calibrations
    for multiplier, parts in slippage_parts.items():
        table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        result['slippage'][str(multiplier)] = {
            'status': 'ok' if len(parts) == len(run['manifests']) else 'partial',
            'n_trades': len(table), 'mean_net0': float(table.gross_ret.mean()) if len(table) else None,
            'mean_net10': float(net_from_gross(table.gross_ret, .001).mean()) if len(table) else None,
            'definition': 'k calibrated on validation ATR only; exits and capacity re-simulated, monthly reset'}
    pool = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame()
    if not pool.empty:
        # No monthly reset: identical signal duplicates (if any) must not double-invest.
        pool = pool.drop_duplicates(['pair', 'signal_time'])
        for slots in (5, 10, 20):
            for fee in (0., .001):
                result['portfolio'][f'N{slots}.net{fee*10000:g}'] = portfolio(pool, candles, calendar, slots, fee)
    btc_path = Path(data_root)/'parquet/BTCUSDT.parquet'
    if btc_path.exists():
        btc = pd.read_parquet(btc_path, columns=['ts', 'close'])
        closes = btc.set_index(pd.to_datetime(btc.ts, utc=True))['close'].resample('D').last()
        # A daily close is only observed if the 23:00 hourly bar is available.
        observed = set(pd.to_datetime(btc.ts, utc=True).loc[pd.to_datetime(btc.ts, utc=True).dt.hour == 23].dt.floor('D'))
        closes = closes.where(closes.index.isin(observed))
        returns = closes.pct_change(fill_method=None)
        result['btc_regression'] = btc_regression(daily_returns(trades, fee_column(.001), calendar), returns)
    else:
        result['btc_regression'] = unavailable('BTC candles missing')
    result['status'] = 'ok'
    result['signal_source'] = 'saved float32 predictions, same thresholds; consult primary execution replay verification'
    return result
