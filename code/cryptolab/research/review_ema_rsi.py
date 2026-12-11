"""EMA/RSI rule baseline (protocol §4 model list) for the monthly walk-forward folds.

The rule is cryptolab.baselines.ema_rsi_signals (EMA50 > EMA200 and Wilder RSI-14 < 35,
both causal), computed on each pair's full candle history and restricted to signals in
the test month; execution, barrier, costs and the exit tail are the fold's own, exactly
as for momentum. New runs write ema_rsi.parquet from run_fold; `backfill` adds it to
fold folders that were completed before this baseline existed, without refitting
anything and without touching complete.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cryptolab.baselines import ema_rsi_signals

FILE = 'ema_rsi.parquet'


def ema_rsi_window(candles: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp,
                   signals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rule signals with start <= time < end; `signals` may be precomputed on the same candles."""
    signals = ema_rsi_signals(candles) if signals is None else signals
    keep = (signals.time >= start) & (signals.time < end)
    return signals.loc[keep, ['pair', 'time']].reset_index(drop=True)


def backfill(root: Path, *, overwrite: bool = False) -> dict:
    """Write ema_rsi.parquet into every completed fold folder under root/**/wf_h*/<month>/<model>."""
    from cryptolab.backtest import BacktestConfig, run_backtest
    from cryptolab.models.data import discover_pairs, load_candles
    from cryptolab.research.protocol import Barrier
    from cryptolab.research.walkforward import _period, _write_trades, Fold
    cache, counts = {}, {'written': 0, 'kept': 0}
    for marker in sorted(Path(root).glob('**/wf_h*/*/*/complete.json')):
        destination = marker.parent
        if (destination / FILE).exists() and not overwrite:
            counts['kept'] += 1
            continue
        spec = json.loads(marker.read_text())['spec']
        data_root = Path(spec['data_root'])
        if data_root not in cache:
            candles = load_candles(data_root, discover_pairs(data_root))
            cache[data_root] = (candles, ema_rsi_signals(candles))
        candles, signals = cache[data_root]
        fold = Fold(**{k: pd.Timestamp(v) for k, v in spec['fold'].items()})
        barrier = Barrier(**spec['barrier'])
        cfg = BacktestConfig(tp=barrier.tp, sl=abs(barrier.sl), horizon=barrier.horizon_bars,
                             fee=.001, slippage=.0005)
        # Same execution policy as the fold that produced the other strategies (older folds: 'none').
        policy = spec.get('delisting', 'none')
        sample_end = max(frame.index[-1] for frame in candles.values() if len(frame))
        test_candles = _period(candles, fold.test_start, fold.test_end,
                               exit_tail_hours=barrier.horizon_bars, barrier=barrier, delisting=policy)
        trades, _ = run_backtest(test_candles, ema_rsi_window(candles, fold.test_start, fold.test_end, signals), cfg,
                                 delisting=policy, sample_end=sample_end)
        _write_trades(trades, fold, 'ema_rsi', destination / FILE, slippage=cfg.slippage)
        counts['written'] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results_run'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    print(backfill(args.root, overwrite=args.overwrite))


if __name__ == '__main__':
    main()
