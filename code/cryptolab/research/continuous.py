"""Continuous (one-book) execution of walk-forward signals across the monthly folds (review item B1).

run_fold executes every test month with an empty book, so a position still in its exit tail at a month end
does not block the next month: the concatenated trades are not one executable book (<= 10 concurrent
positions, one per pair). This module takes the signals the folds already chose (fold-local thresholds,
saved as signals.parquet; older folds fall back to test_preds >= threshold) and replays ALL of them in
time order through ONE run_backtest state with the same cfg, costs and delisting policy. It also replays
the momentum and EMA/RSI rules the same way, and regenerates the count-matched random benchmark and the
volatility-matched random benchmark for the continuous trades (their per-pair / per-decile counts differ
from the independent-month books). Output, next to the per-fold folders:

    <root>/continuous/<model>/{trades,random,random_volmatched,momentum,ema_rsi}.parquet + summary.json

`fold` of every continuous trade is the UTC month of its signal (the fold that chose it).
Run:  python -m cryptolab.research.continuous --root <wf_h24 dir> --models lgbm,logreg
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import heapq
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from cryptolab.backtest import TRADE_COLUMNS, BacktestConfig, run_backtest
from cryptolab.models.data import discover_pairs, load_candles
from cryptolab.research.baselines import (build_pools, matched_random, mid_from_gross, mid_returns,
                                         momentum_signals, volmatched_random, with_costs)
from cryptolab.research.review_ema_rsi import ema_rsi_window

MONTH = re.compile(r'^\d{4}-\d{2}$')
OUTPUTS = ('trades', 'random', 'random_volmatched', 'momentum', 'ema_rsi')


def _read_signals(directory: Path, marker: dict) -> tuple[pd.DataFrame, str]:
    """Exact saved fold signals, else rounded stored test scores at the chosen threshold."""
    path = directory / 'signals.parquet'
    if path.exists():
        frame = pd.read_parquet(path)
        source = 'signals.parquet'
    else:
        threshold, preds = marker.get('threshold'), pd.read_parquet(directory / 'test_preds.parquet')
        keep = preds.probability >= threshold if threshold is not None else np.zeros(len(preds), bool)
        frame = preds.loc[keep, ['pair', 'time', 'probability']]
        source = 'test_preds_threshold_replay'
    frame = frame.assign(time=pd.to_datetime(frame['time'], utc=True), pair=frame['pair'].astype(str))
    return frame.reset_index(drop=True), source


def book_violations(trades: pd.DataFrame, capacity: int = 10) -> dict:
    """How far a set of trades is from one executable book (same occupancy rule as run_backtest).

    A trade occupies its pair/slot from entry_time through exit_time inclusive (a slot frees only strictly
    after the exit bar). Counts entries that would have been rejected in one continuous book.
    """
    if trades.empty:
        return {'n_trades': 0, 'same_pair_overlaps': 0, 'entries_over_capacity': 0, 'max_concurrent': 0}
    t = trades.sort_values('entry_time', kind='stable')
    heap, last_exit, overlaps, over, peak = [], {}, 0, 0, 0
    for pair, entry, exit_ in zip(t.pair, pd.to_datetime(t.entry_time, utc=True),
                                  pd.to_datetime(t.exit_time, utc=True)):
        while heap and heap[0] < entry:
            heapq.heappop(heap)
        overlaps += pair in last_exit and last_exit[pair] >= entry
        over += len(heap) >= capacity
        heapq.heappush(heap, exit_)
        last_exit[pair] = max(last_exit.get(pair, exit_), exit_)
        peak = max(peak, len(heap))
    return {'n_trades': len(t), 'same_pair_overlaps': int(overlaps), 'entries_over_capacity': int(over),
            'max_concurrent': int(peak)}


def compare_books(independent: pd.DataFrame, continuous: pd.DataFrame) -> dict:
    """Trades changed / dropped / added by carrying positions across month boundaries."""
    key = lambda f: set(zip(f.pair.astype(str), pd.to_datetime(f.signal_time, utc=True)))
    old, new = key(independent), key(continuous)
    both = old & new
    exits = lambda f: {k: (e, r) for k, e, r in zip(zip(f.pair.astype(str), pd.to_datetime(f.signal_time, utc=True)),
                                                    pd.to_datetime(f.exit_time, utc=True), f.exit_reason)}
    old_x, new_x = exits(independent), exits(continuous)
    changed = sum(old_x[k] != new_x[k] for k in both)
    return {'n_independent': len(independent), 'n_continuous': len(continuous), 'n_common': len(both),
            'n_dropped': len(old - new), 'n_added': len(new - old), 'n_changed_exit': int(changed),
            'share_dropped': len(old - new) / len(independent) if len(independent) else None,
            'independent_book_violations': book_violations(independent),
            'continuous_book_violations': book_violations(continuous)}


def _finish(trades: pd.DataFrame, name: str, slippage: float) -> pd.DataFrame:
    out = with_costs(trades)
    out['mid_ret'] = (mid_returns(out, slippage) if 'entry_px' in out else
                      mid_from_gross(out.gross_ret, slippage))
    out['fold'] = pd.to_datetime(out.signal_time, utc=True).dt.strftime('%Y-%m')
    out['model'] = name
    if 'probability' not in out:
        out['probability'] = np.nan
    return out


def _load_atr(data_root: Path, pairs: list[str]) -> dict[str, pd.Series]:
    out = {}
    for pair in pairs:
        frame = pd.read_parquet(Path(data_root) / 'features' / f'{pair}.parquet', columns=['ts', 'atr_pct'])
        out[pair] = pd.Series(frame.atr_pct.to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(frame.ts, utc=True)))
    return out


def _independent(root: Path, model: str, months: list[str], name: str) -> pd.DataFrame:
    parts = [pd.read_parquet(root / m / model / f'{name}.parquet') for m in months]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TRADE_COLUMNS)


def build_continuous(root: Path, model: str, *, n_repeats: int | None = None, force: bool = False) -> dict:
    """Replay the saved signals of every complete fold of `model` as one book; write the artifacts."""
    root = Path(root)
    months = sorted(p.parent.parent.name for p in root.glob(f'*/{model}/complete.json') if MONTH.match(p.parent.parent.name))
    if not months:
        raise ValueError(f'no complete folds for {model} under {root}')
    markers = {m: json.loads((root / m / model / 'complete.json').read_text()) for m in months}
    spec = markers[months[0]]['spec']
    for m, marker in markers.items():
        if marker['spec']['barrier'] != spec['barrier'] or marker['spec'].get('delisting') != spec.get('delisting'):
            raise ValueError(f'fold {m} has a different barrier/delisting policy')
    out = root / 'continuous' / model
    fingerprint = hashlib.sha256(json.dumps(
        {'folds': {m: k['fingerprint'] for m, k in markers.items()}, 'n_repeats': n_repeats or spec['n_repeats'],
         'schema': 1}, sort_keys=True).encode()).hexdigest()
    summary_path = out / 'summary.json'
    if summary_path.exists() and not force and json.loads(summary_path.read_text()).get('fingerprint') == fingerprint:
        return json.loads(summary_path.read_text())
    barrier = spec['barrier']
    cfg = BacktestConfig(tp=barrier['tp'], sl=abs(barrier['sl']), horizon=barrier['horizon_bars'],
                         fee=.001, slippage=.0005)
    policy_name = spec.get('delisting', 'none')
    data_root = Path(spec['data_root'])
    pairs = discover_pairs(data_root)
    candles = load_candles(data_root, pairs)
    policy = dict(delisting=policy_name, sample_end=max(d.index[-1] for d in candles.values() if len(d)))
    sources, parts = set(), []
    for m in months:
        sig, source = _read_signals(root / m / model, markers[m])
        sources.add(source)
        parts.append(sig)
    signals = pd.concat(parts, ignore_index=True)
    first = pd.Timestamp(markers[months[0]]['spec']['fold']['test_start'])
    last = pd.Timestamp(markers[months[-1]]['spec']['fold']['test_end'])
    trades, execution = run_backtest(candles, signals[['pair', 'time']], cfg, **policy)
    trades = trades.merge(signals.rename(columns={'time': 'signal_time'}), on=['pair', 'signal_time'], how='left')
    momentum, _ = run_backtest(candles, momentum_signals(candles, first, last), cfg, **policy)
    ema_rsi, _ = run_backtest(candles, ema_rsi_window(candles, first, last), cfg, **policy)
    book = {'trades': _finish(trades, model, cfg.slippage), 'momentum': _finish(momentum, 'momentum', cfg.slippage),
            'ema_rsi': _finish(ema_rsi, 'ema_rsi', cfg.slippage)}
    pools = build_pools(candles, cfg, window=(first, last), **policy)
    atr = _load_atr(data_root, pairs)
    repeats, seed = n_repeats or spec['n_repeats'], spec['seed']
    random, vol = [], []
    for m in months:
        fold = markers[m]['spec']['fold']
        window = (pd.Timestamp(fold['test_start']), pd.Timestamp(fold['test_end']))
        fold_seed = markers[m]['spec']['seed']
        sliced = {p: f.loc[(f.signal_time >= window[0]) & (f.signal_time < window[1])] for p, f in pools.items()}
        mine = book['trades'].loc[book['trades'].fold == m]
        drawn = ((random, matched_random(candles, mine, cfg, n_repeats=repeats, seed=fold_seed, pools=sliced)),
                 (vol, volmatched_random(mine, sliced, atr, cfg, n_repeats=repeats, seed=fold_seed + 7919)))
        for frames, frame in drawn:
            frame['fold'], frame['model'] = m, model
            frames.append(frame)
    book['random'], book['random_volmatched'] = pd.concat(random, ignore_index=True), pd.concat(vol, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        book[name].to_parquet(out / f'{name}.parquet', index=False)
    independent = _independent(root, model, months, 'trades')
    summary = {'fingerprint': fingerprint, 'model': model, 'months': months, 'policy': policy_name,
               'signal_source': sorted(sources), 'n_signals': len(signals), 'execution': execution['skips'],
               'n_repeats': repeats, 'cfg': {'tp': cfg.tp, 'sl': cfg.sl, 'horizon': cfg.horizon,
                                             'max_concurrent': cfg.max_concurrent},
               'vs_independent_months': compare_books(independent, book['trades']),
               'momentum_vs_independent': compare_books(_independent(root, model, months, 'momentum'), book['momentum']),
               'ema_rsi_vs_independent': compare_books(_independent(root, model, months, 'ema_rsi'), book['ema_rsi']),
               'definition': 'all test-month signals replayed in entry-time order through one backtest state; '
                             'fold = signal month; random benchmarks regenerated for the continuous trades'}
    summary_path.with_suffix('.tmp').write_text(json.dumps(summary, indent=2, allow_nan=False, default=str))
    summary_path.with_suffix('.tmp').replace(summary_path)
    return summary


def _job(args: tuple) -> str:
    root, model, repeats, force = args
    summary = build_continuous(root, model, n_repeats=repeats, force=force)
    v = summary['vs_independent_months']
    return (f"{root} {model}: continuous {v['n_continuous']} vs independent {v['n_independent']} "
            f"(dropped {v['n_dropped']}, added {v['n_added']}, changed exit {v['n_changed_exit']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, nargs='+', required=True, help='wf_h* folder(s) holding <month>/<model>')
    parser.add_argument('--models', default='lgbm,logreg')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--n-repeats', type=int)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('workers must be 1..8')
    jobs = [(r, m, args.n_repeats, args.force) for r in args.root for m in args.models.split(',')]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for line in executor.map(_job, jobs):
            print(line, flush=True)


if __name__ == '__main__':
    main()
