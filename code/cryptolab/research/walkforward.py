"""Offline expanding monthly experiments. Run offline on CPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from cryptolab import config
from cryptolab.backtest import BacktestConfig, run_backtest
from cryptolab.baselines import buy_and_hold
from cryptolab.models.data import (BUY_FEATURE_COLUMNS, assert_features_clean, discover_pairs,
                                   load_candles, load_feature_lookup, load_pooled_buy)
from cryptolab.research.baselines import (FEE_GRID, matched_random, mid_from_gross,
                                         mid_returns, momentum_signals, with_costs)
from cryptolab.research.protocol import Barrier, prediction_frame, relabel_lookup
from cryptolab.research.review_ema_rsi import ema_rsi_window


@dataclass(frozen=True)
class Fold:
    """UTC half-open segments; *_end are exclusive signal boundaries."""
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    @property
    def name(self) -> str:
        return self.test_start.strftime('%Y-%m')




# Candidate signal rates for threshold selection (fraction of validation rows that fire), identical for all models.
SIGNAL_RATES = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)

def _inf_to_nan(x):
    """Map +/-inf to NaN so the median imputer handles them (picklable for process pools)."""
    x = np.asarray(x, dtype=float).copy()
    x[~np.isfinite(x)] = np.nan
    return x

def month_folds(first_test: str = '2024-01', last_test: str = '2026-09',
                val_months: int = 3, purge_hours: int = 48, *,
                barrier: Barrier = Barrier()) -> list[Fold]:
    """Expanding training; validation is immediately before each calendar test month."""
    if val_months < 1 or purge_hours < config.PURGE_HOURS:
        raise ValueError('positive val_months and at least the configured purge required')
    first, last = pd.Period(first_test, freq='M'), pd.Period(last_test, freq='M')
    if first > last:
        raise ValueError('first_test must precede last_test')
    folds = []
    for month in pd.period_range(first, last, freq='M'):
        test = month.start_time.tz_localize('UTC')
        val = (month - val_months).start_time.tz_localize('UTC')
        purge = pd.Timedelta(hours=max(purge_hours, barrier.horizon_bars))
        folds.append(Fold(val - purge, val, test - purge, test,
                          (month + 1).start_time.tz_localize('UTC')))
    return folds


def label_window_ends(rows: pd.DataFrame, candles: dict[str, pd.DataFrame], *,
                      barrier: Barrier = Barrier()
                      ) -> pd.Series:
    """Actual horizon-th future candle close, respecting missing hourly candles."""
    ends = pd.Series(pd.NaT, index=rows.index, dtype='datetime64[ns, UTC]')
    for pair, part in rows.groupby('pair'):
        idx = candles[pair].index
        positions = idx.get_indexer(pd.DatetimeIndex(part.ts))
        target = positions + barrier.horizon_bars
        ok = (positions >= 0) & (target < len(idx))
        ends.loc[part.index[ok]] = idx[target[ok]] + pd.Timedelta(hours=1)
    return ends


def _with_purge(fold: Fold, barrier: Barrier) -> Fold:
    """Widen an externally supplied fold's purge when its horizon requires it."""
    purge = pd.Timedelta(hours=max(config.PURGE_HOURS, barrier.horizon_bars))
    return replace(fold, train_end=min(fold.train_end, fold.val_start - purge),
                   val_end=min(fold.val_end, fold.test_start - purge))


def split_rows(rows: pd.DataFrame, candles: dict[str, pd.DataFrame], fold: Fold, *,
               barrier: Barrier = Barrier()
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Purge entire label windows, including their final candle's close."""
    fold = _with_purge(fold, barrier)
    end = label_window_ends(rows, candles, barrier=barrier)
    ts = pd.to_datetime(rows.ts, utc=True)
    train = rows.loc[(ts < fold.train_end) & (end <= fold.train_end)]
    val = rows.loc[(ts >= fold.val_start) & (ts < fold.val_end) & (end <= fold.val_end)]
    return train.copy(), val.copy()


def load_rows(data_root: Path, pairs: list[str], candles: dict[str, pd.DataFrame],
              barrier: Barrier) -> tuple[pd.DataFrame, dict | None]:
    """Labelled rows for fitting; non-default barriers relabel through labels.py (lookup returned)."""
    lookup = None
    if barrier == Barrier():
        rows = load_pooled_buy(data_root, pairs, ['train', 'val', 'test'])
    else:
        lookup = relabel_lookup(load_feature_lookup(data_root, pairs), candles, barrier)
        rows = pd.concat(lookup.values(), ignore_index=True)
        rows = rows.loc[rows['split'].isin(['train', 'val', 'test']) & rows.buy_label.notna()].copy()
    rows['ts'] = pd.to_datetime(rows.ts, utc=True)
    return rows, lookup


def model_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """Fixed audited allowlist: arbitrary supplied columns never become features."""
    assert_features_clean(BUY_FEATURE_COLUMNS)
    return rows.loc[:, BUY_FEATURE_COLUMNS].copy()


def _fit(train: pd.DataFrame, val: pd.DataFrame, model_name: str, seed: int):
    from cryptolab.models.lgbm import (LGBMConfig, expected_calibration_error,
                                       predict_proba, train_buy_model, _encode)
    if model_name == 'lgbm':
        model = train_buy_model(train, val, LGBMConfig(seed=seed))
        # Rank on the raw booster probability: isotonic calibration maps many scores to one value, which collapses
        # the fixed signal-rate threshold grid; the order (all that thresholding uses) is preserved by the raw score.
        predict = lambda df: model.booster.predict(
            _encode(df, model.feature_cols, model.categorical_cols, model.pair_categories), num_iteration=model.best_iteration)
    elif model_name == 'logreg':
        numeric = [c for c in BUY_FEATURE_COLUMNS if c != 'pair']
        transform = ColumnTransformer([
            ('numeric', make_pipeline(FunctionTransformer(_inf_to_nan),   # ratio features can be +/-inf; LightGBM copes, logreg cannot
                                      SimpleImputer(strategy='median', keep_empty_features=True),
                                      StandardScaler()), numeric),
            ('pair', OneHotEncoder(handle_unknown='ignore'), ['pair'])])
        model = make_pipeline(transform, LogisticRegression(
            l1_ratio=0, class_weight='balanced', max_iter=2000, random_state=seed))
        model.fit(model_inputs(train), (train.buy_label == 'WIN').astype(int))
        predict = lambda df: model.predict_proba(model_inputs(df))[:, 1]
    else:
        raise ValueError(f'unknown model {model_name}')
    probs = predict(val)
    return predict, probs, expected_calibration_error(probs, (val.buy_label == 'WIN').to_numpy())


def _signals(rows: pd.DataFrame, probs: np.ndarray, threshold: float) -> pd.DataFrame:
    return pd.DataFrame({'pair': rows.pair.to_numpy(), 'time': rows.ts.to_numpy(),
                         'probability': probs}).loc[probs >= threshold].reset_index(drop=True)


def choose_threshold(candles: dict[str, pd.DataFrame], val: pd.DataFrame,
                     probs: np.ndarray, cfg: BacktestConfig, *, min_trades: int = 30,
                     thresholds: tuple[float, ...] | None = None, delisting: str = 'none',
                     sample_end: pd.Timestamp | None = None) -> tuple[float | None, list[dict]]:
    """Maximize validation mean net per executed trade; deterministic low-threshold ties."""
    if min_trades < 1 or len(probs) != len(val) or not np.isfinite(probs).all():
        raise ValueError('positive min_trades and aligned finite probabilities required')
    if thresholds is None:   # one fixed grid for every model: fire on SIGNAL_RATES of validation rows
        thresholds = tuple(sorted({float(np.quantile(probs, 1 - r)) for r in SIGNAL_RATES}))
    else:
        thresholds = tuple(sorted(set(thresholds)))
    if not np.isfinite(thresholds).all() or any(t < 0 or t > 1 for t in thresholds):
        raise ValueError('thresholds must be finite probabilities')
    best, score, records = None, -np.inf, []
    for threshold in thresholds:
        trades, _ = run_backtest(candles, _signals(val, probs, threshold), cfg,
                                 delisting=delisting, sample_end=sample_end)
        mean = float(trades.net_ret.mean()) if len(trades) else None
        records.append({'threshold': float(threshold), 'n_trades': len(trades), 'mean_net': mean})
        if len(trades) >= min_trades and mean > score:
            best, score = float(threshold), mean
    return best, records


# Walk-forward execution policy: a pair stays in a segment with any bar in it; a pair whose data ends early is
# liquidated at its last close ('delisted'); entries whose horizon runs past the study end are censored.
DELISTING = 'liquidate'


def _period(candles: dict[str, pd.DataFrame], start: pd.Timestamp,
            end: pd.Timestamp, exit_tail_hours: int = 0, *,
            barrier: Barrier = Barrier(), delisting: str = 'none') -> dict[str, pd.DataFrame]:
    """Bars in [start, end), plus `exit_tail_hours` after `end` so trades entered near the end can still
    reach their normal exit (signals are restricted to [start, end) by the callers). A pair needs
    horizon+1 bars in [start, end) under delisting='none', and one bar under 'liquidate'."""
    stop = end + pd.Timedelta(hours=exit_tail_hours)
    minimum = barrier.horizon_bars + 1 if delisting == 'none' else 1
    return {p: d.loc[(d.index >= start) & (d.index < stop)] for p, d in candles.items()
            if ((d.index >= start) & (d.index < end)).sum() >= minimum}


def _write_trades(trades: pd.DataFrame, fold: Fold, model: str, path: Path, *,
                  slippage: float = .0005) -> None:
    trades = with_costs(trades)
    trades['mid_ret'] = (mid_returns(trades, slippage) if 'entry_px' in trades else
                         mid_from_gross(trades.gross_ret, slippage))
    trades['fold'], trades['model'] = fold.name, model
    if 'probability' not in trades:
        trades['probability'] = np.nan
    trades.to_parquet(path, index=False)


def run_fold(fold: Fold, model_name: str, *, data_root: Path = Path('data'),
             out: Path = Path('results_run/wf_1h'), seed: int = 42,
             n_repeats: int = 1000, min_val_trades: int = 30,
             thresholds: tuple[float, ...] | None = None,
             barrier: Barrier = Barrier(), universe: dict | None = None) -> dict:
    """Fit/choose on history, then score a month once; completion marker written last.

    Existing global purged rows remain excluded from fitting. Test features are
    not conditioned on label availability. Exit candles extend horizon_bars hours
    past the segment end. Buy-and-hold alone uses the month-only window. Resume rejects changed
    experiment parameters.
    """
    if model_name not in set(MODEL_OFFSETS):
        raise ValueError(model_name)
    fold = _with_purge(fold, barrier)
    pairs = discover_pairs(data_root)
    if not pairs:
        raise ValueError('no paired features/candles files')
    manifest = []
    for pair in pairs:
        for directory in ('features', 'parquet'):
            path = Path(data_root) / directory / f'{pair}.parquet'
            info = path.stat()
            manifest.append((str(path.relative_to(data_root)), info.st_size, info.st_mtime_ns))
    destination = Path(out) / fold.name / model_name
    spec = {'fold': {k: str(v) for k, v in asdict(fold).items()}, 'model': model_name,
            'seed': seed, 'n_repeats': n_repeats, 'min_val_trades': min_val_trades,
            'thresholds': thresholds, 'data_root': str(Path(data_root).resolve()),
            'fee_grid': FEE_GRID, 'schema': 4, 'input_manifest': manifest,
            'barrier': asdict(barrier), 'delisting': DELISTING, 'buy_hold_window': 'month'}
    if universe is not None:
        spec['universe'] = universe
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    marker = destination / 'complete.json'
    outputs = ['trades.parquet', 'random.parquet', 'momentum.parquet', 'buy_hold.parquet',
               'val_preds.parquet', 'test_preds.parquet', 'ema_rsi.parquet']
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['fingerprint'] != digest:
            raise ValueError('resume parameters changed; use a new output directory')
        if all((destination / f).exists() for f in outputs):
            return {**previous, 'resumed': True}
    candles = load_candles(data_root, pairs)
    for pair, frame in candles.items():
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError(f'invalid candle index: {pair}')
        if frame.index.tz is None:
            raise ValueError(f'naive candle timestamps: {pair}')
    sample_end = max(frame.index[-1] for frame in candles.values() if len(frame))  # administrative study end
    rows, lookup = load_rows(data_root, pairs, candles, barrier)
    if universe is not None:
        from cryptolab.research.review_universe import filter_universe
        rows = filter_universe(rows, universe)
    train, val = split_rows(rows, candles, fold, barrier=barrier)
    if model_name == 'gru':
        from cryptolab.research.review_gru import filter_sequences
        lookup = lookup if lookup is not None else load_feature_lookup(data_root, pairs)
        train, val = filter_sequences(train, lookup), filter_sequences(val, lookup)
    cfg = BacktestConfig(tp=barrier.tp, sl=abs(barrier.sl),
                         horizon=barrier.horizon_bars, fee=.001, slippage=.0005)
    test_candles = _period(candles, fold.test_start, fold.test_end, exit_tail_hours=barrier.horizon_bars,
                           barrier=barrier, delisting=DELISTING)
    month_candles = _period(candles, fold.test_start, fold.test_end, barrier=barrier, delisting=DELISTING)
    status, threshold, selection, ece = 'ok', None, [], None
    review_fit = None
    sig = pd.DataFrame(columns=['pair', 'time', 'probability'])
    val_preds, test_preds = prediction_frame(), prediction_frame()
    if train.empty or val.empty or train.buy_label.nunique() < 2:
        status = 'insufficient_training_or_validation'
    else:
        with threadpool_limits(limits=1):
            if model_name in {'lgbm', 'logreg'}:
                predict, val_probs, ece = _fit(train, val, model_name, seed)
            else:
                from cryptolab.research.review_models import fit_review
                predict, val_probs, ece, review_fit = fit_review(train, val, model_name, seed,
                    candles=_period(candles, fold.val_start, fold.val_end, barrier.horizon_bars, barrier=barrier,
                                    delisting=DELISTING),
                    cfg=cfg, min_trades=min_val_trades, thresholds=thresholds, lookup=lookup,
                    delisting=DELISTING, sample_end=sample_end)
            val_preds = prediction_frame(val, val_probs)
            val_candles = _period(candles, fold.val_start, fold.val_end,
                                  exit_tail_hours=barrier.horizon_bars, barrier=barrier, delisting=DELISTING)
            threshold, selection = choose_threshold(val_candles, val, val_probs, cfg,
                                                   min_trades=min_val_trades, thresholds=thresholds,
                                                   delisting=DELISTING, sample_end=sample_end)
            if threshold is None:
                status = 'no_qualifying_threshold'
            if lookup is None:
                lookup = load_feature_lookup(data_root, pairs)
            test_parts = [d.loc[(d.index >= fold.test_start) & (d.index < fold.test_end)]
                          for d in lookup.values()]
            test = pd.concat(test_parts, ignore_index=True)
            if universe is not None:
                test = filter_universe(test, universe)
            if model_name == 'gru':
                test = filter_sequences(test, lookup)
            if not test.empty:
                test_probs = predict(test)
                test_preds = prediction_frame(test, test_probs)
                if threshold is not None:
                    sig = _signals(test, test_probs, threshold)
    policy = dict(delisting=DELISTING, sample_end=sample_end)
    trades, execution = run_backtest(test_candles, sig, cfg, **policy)
    if status == 'ok' and not test_candles:
        status = 'no_test_candles'
    trades = trades.merge(sig.rename(columns={'time': 'signal_time'}),
                          on=['pair', 'signal_time'], how='left') if len(trades) else trades
    random = matched_random(test_candles, trades, cfg, n_repeats=n_repeats, seed=seed,
                            window=(fold.test_start, fold.test_end), **policy)
    random['fold'], random['model'] = fold.name, model_name
    momentum, _ = run_backtest(test_candles, momentum_signals(candles, fold.test_start,
                                                            fold.test_end), cfg, **policy)
    ema_rsi, _ = run_backtest(test_candles, ema_rsi_window(candles, fold.test_start, fold.test_end), cfg,
                              **policy)
    hold, _ = buy_and_hold(month_candles, cfg)
    if hold.empty:
        hold = pd.DataFrame(columns=['pair', 'entry_time', 'exit_time', 'net_ret'])
    hold['gross_ret'] = (1 + hold.net_ret) * (1 + cfg.fee) / (1 - cfg.fee) - 1
    hold['signal_time'], hold['exit_reason'] = pd.NaT, 'month_end'
    destination.mkdir(parents=True, exist_ok=True)
    _write_trades(trades, fold, model_name, destination / outputs[0], slippage=cfg.slippage)
    random.to_parquet(destination / outputs[1], index=False)
    _write_trades(momentum, fold, 'momentum', destination / outputs[2], slippage=cfg.slippage)
    _write_trades(hold, fold, 'buy_hold', destination / outputs[3], slippage=cfg.slippage)
    val_preds.to_parquet(destination / outputs[4], index=False)
    sig.to_parquet(destination / 'signals.parquet', index=False)   # exact fold signals for continuous replay
    test_preds.to_parquet(destination / outputs[5], index=False)
    _write_trades(ema_rsi, fold, 'ema_rsi', destination / outputs[6], slippage=cfg.slippage)
    result = {'fingerprint': digest, 'spec': spec, 'status': status, 'threshold': threshold,
              'execution': execution.get('skips', {}), 'n_signals': len(sig),
              'n_delisted_exits': int((trades.exit_reason == 'delisted').sum()),
              'n_censored_entries': int(execution.get('skips', {}).get('censored', 0)),
              'val_ece': ece, 'n_train': len(train), 'n_val': len(val), 'n_trades': len(trades),
              'selection': selection, 'random_sampler': 'independent_unconstrained_without_replacement'}
    if review_fit is not None:
        result['post_review_fit'] = review_fit
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(marker)
    return result


# Seed offsets; primary lgbm/logreg values are unchanged, post-review learners follow.
MODEL_OFFSETS = {'lgbm': 0, 'logreg': 1, 'lgbm_search': 2, 'catboost': 3, 'gru': 4}


def _job(args: tuple) -> str:
    fold, model, root, out, seed, universe, barrier = args
    result = run_fold(fold, model, data_root=root, out=out, seed=seed, barrier=barrier, universe=universe)
    return f'{fold.name} {model} {result["status"]} trades={result["n_trades"]} resumed={result.get("resumed", False)}'


def main() -> None:
    """Parallelize folds; each model fit is limited to one native thread."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('results_run/wf_1h'))
    parser.add_argument('--models', default='lgbm,logreg')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--first-test', default='2024-01')
    parser.add_argument('--last-test', default='2026-09')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tp', type=float, default=config.TP_PCT)
    parser.add_argument('--sl', type=float, default=config.SL_PCT)
    parser.add_argument('--purge-hours', type=int, default=48)
    parser.add_argument('--horizon', type=int, default=config.HORIZON_BARS)
    parser.add_argument('--universe', type=Path, help='post-review rolling-universe JSON (review_universe)')
    args = parser.parse_args()
    universe = None
    if args.universe is not None:
        universe = {'months': json.loads(args.universe.read_text())['months'], 'source': str(args.universe)}
    models = args.models.split(',')
    if args.workers < 1 or len(set(models)) != len(models) or set(models) - set(MODEL_OFFSETS):
        parser.error('workers must be positive and models unique among ' + ','.join(MODEL_OFFSETS))
    try:
        barrier = Barrier(args.tp, args.sl, args.horizon)
    except ValueError as error:
        parser.error(str(error))
    jobs = [(f, m, args.data_root, args.out,
             args.seed + 100 * (f.test_start.year * 12 + f.test_start.month) +
             MODEL_OFFSETS[m], universe, barrier)
            for f in month_folds(args.first_test, args.last_test, purge_hours=args.purge_hours, barrier=barrier) for m in models]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for line in executor.map(_job, jobs):
            print(line, flush=True)


if __name__ == '__main__':
    main()
