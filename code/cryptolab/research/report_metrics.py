"""Pure report calculations with explicit units and unavailable-data statuses."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.metrics import roc_auc_score

from cryptolab.research.baselines import FEE_GRID
from cryptolab.research.stats import (break_even_cost, deflated_sharpe, fee_column, politis_white_block,
                                     probabilistic_sharpe, reality_check, spa_test,
                                     stationary_bootstrap_indices)

EXIT_ORDER = ('tp', 'sl', 'timeout')   # canonical order; any other recorded reason is appended
TEN_BPS = .001                         # per-side fee for the 10 bps headline columns
RATE_TOL = 1e-6                        # float32 storage of val_preds vs float64 quantile thresholds


def unavailable(reason: str) -> dict:
    return {'status': 'unavailable', 'reason': reason}


def fee_key(fee: float) -> str:
    return f'net{fee * 10000:g}'


def prediction_metrics(frame: pd.DataFrame) -> dict:
    """All labeled scored rows, without trade/threshold filtering; equal-width ECE."""
    if frame.empty:
        return unavailable('no scored rows')
    x = frame[['label', 'probability']].dropna()
    if not len(x):
        return {**unavailable('no observed labels'), 'n_scored': len(frame), 'n_labeled': 0}
    y, p = x.label.to_numpy(float), x.probability.to_numpy(float)
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('invalid prediction labels or probabilities')
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(np.sum(bins == i) / len(p) * abs(p[bins == i].mean() - y[bins == i].mean())
              for i in range(10) if np.any(bins == i))
    return {'status': 'ok' if len(np.unique(y)) == 2 else 'single_class',
            'n_scored': len(frame), 'n_labeled': len(x),
            'auc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            'brier': float(np.mean((p - y)**2)), 'ece': float(ece)}


def prediction_summary(parts: dict[str, pd.DataFrame]) -> dict:
    if not parts:
        return unavailable('prediction files unavailable')
    monthly = {m: prediction_metrics(d) for m, d in sorted(parts.items())}
    aucs = [v['auc'] for v in monthly.values() if v.get('auc') is not None]
    return {'status': 'ok', 'pooled': prediction_metrics(pd.concat(parts.values(), ignore_index=True)),
            'monthly': monthly, 'month_auc_mean': float(np.mean(aucs)) if aucs else None,
            'month_auc_sd': float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
            'n_auc_months': len(aucs)}


def daily_returns(trades: pd.DataFrame, column: str, calendar: pd.DatetimeIndex) -> pd.Series:
    """Unit notional per trade, additive P&L attributed to UTC entry dates; idle days zero."""
    if trades.empty:
        return pd.Series(0., index=calendar)
    values = trades.groupby(pd.to_datetime(trades.entry_time, utc=True).dt.floor('D'))[column].sum()
    return values.reindex(calendar, fill_value=0.).astype(float)


def additive_drawdown(daily: np.ndarray) -> float:
    """Largest peak-to-trough additive loss in unit-stake P&L, initial zero included."""
    curve = np.r_[0., np.cumsum(np.asarray(daily, float))]
    return float(np.max(np.maximum.accumulate(curve) - curve))


def trading_metrics(trades: pd.DataFrame, calendar: pd.DatetimeIndex,
                    months: list[str]) -> dict:
    if trades.empty:
        return {'status': 'no_trades', 'n_trades': 0, 'months_observed': len(months)}
    out = {'status': 'ok', 'n_trades': len(trades), 'n_pairs': int(trades.pair.nunique()),
           'gross': {'mean': float(trades.gross_ret.mean())},
           'mid': {'mean': float(trades.mid_ret.mean())} if 'mid_ret' in trades else unavailable('mid_ret missing'),
           'turnover': {'round_trips': len(trades), 'one_way_unit_stakes': 2 * len(trades),
                        'round_trips_per_day': len(trades) / len(calendar),
                        'status': 'unit_stake_proxy_not_NAV_turnover'}, 'fees': {}}
    for fee in FEE_GRID:
        col = fee_column(fee)
        if col not in trades:
            out['fees'][fee_key(fee)] = unavailable(f'missing {col}')
            continue
        x = trades[col].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError(f'nonfinite trade returns in {col}')
        gains, losses = x[x > 0].sum(), -x[x < 0].sum()
        month_means = trades.groupby('fold')[col].mean().reindex(months)
        out['fees'][fee_key(fee)] = {
            'status': 'ok', 'mean': float(x.mean()), 'win_rate': float(np.mean(x > 0)),
            'profit_factor': float(gains / losses) if losses > 0 else None,
            'profit_factor_status': 'ok' if losses > 0 else 'no_losses',
            'max_drawdown': additive_drawdown(daily_returns(trades, col, calendar)),
            'months_positive': int((month_means > 0).sum()), 'months_observed': len(months),
            'monthly_mean': {m: float(v) if pd.notna(v) else None for m, v in month_means.items()}}
    return out


def _aligned_benchmarks(benchmark: dict | None, aligned: pd.DataFrame) -> list | None:
    """Per-column random-benchmark specs (see stats._loss_bootstrap) restricted to the aligned days."""
    if not benchmark:
        return None
    specs = []
    for column in aligned.columns:
        b = benchmark.get(column)
        specs.append(None if b is None else {
            'counts': b['counts'].reindex(aligned.index).fillna(0.).to_numpy(float),
            'expected': b['expected'].to_numpy(float), 'repeats': b['repeats'].to_numpy(float)})
    return specs if any(x is not None for x in specs) else None


def _tests(d: np.ndarray, n_boot: int, block_len: float, seed: int, benchmark: list | None) -> dict:
    return {'spa': spa_test(d, n_boot=n_boot, block_len=block_len, seed=seed, benchmark=benchmark),
            'rc': reality_check(d, n_boot=n_boot, block_len=block_len, seed=seed, benchmark=benchmark)}


def inference(frame: pd.DataFrame, n_boot: int, block_len: float, seed: int, *,
              benchmark: dict | None = None, auto_block: bool = False) -> dict:
    """Joint resampling across strategies; positive differences favor strategies.

    benchmark (S1): {column: {'counts': days x folds trade counts, 'expected': per-fold random mean,
    'repeats': repeats x folds means}} from report_review.skill_benchmark. When given, every bootstrap draw
    also redraws the random repeat per fold, so spa/rc propagate the benchmark's own sampling uncertainty;
    the fixed-benchmark result is kept as `conditional`.
    auto_block (S3): also run SPA/RC with the Politis-White (2004) / PPW (2009) stationary-bootstrap block
    length (mean over columns of the per-column automatic length), reported under `auto_block` next to the
    fixed `block_len`.
    """
    aligned = frame.dropna()
    if aligned.shape[0] < 3 or aligned.shape[1] == 0:
        return unavailable('fewer than three common periods or no candidates')
    d = aligned.to_numpy(float)
    specs = _aligned_benchmarks(benchmark, aligned)
    result = {'status': 'ok', 'n_periods': len(aligned), 'n_candidates': len(aligned.columns),
              'candidates': list(aligned.columns), 'block_len': block_len,
              'mean_daily_pnl': {str(k): float(v) for k, v in aligned.mean().items()},
              **_tests(d, n_boot, block_len, seed, specs)}
    if specs is not None:
        result['benchmark_uncertainty'] = 'propagated: random repeat redrawn per fold in every bootstrap draw'
        result['conditional'] = _tests(d, n_boot, block_len, seed, None)
    if auto_block:
        if len(aligned) < 8:
            result['auto_block'] = unavailable('fewer than eight common periods')
        else:
            per = {str(c): politis_white_block(aligned[c].to_numpy(float)) for c in aligned.columns}
            b = float(np.clip(np.mean([v['stationary'] for v in per.values()]), 1., max(1., len(aligned) / 3)))
            result['auto_block'] = {'status': 'ok', 'block_len': b, 'rule': 'Politis-White 2004, PPW 2009 correction; '
                                    'mean of per-column stationary-bootstrap lengths',
                                    'per_column': per if len(per) <= 5 else {
                                        'min': min(v['stationary'] for v in per.values()),
                                        'max': max(v['stationary'] for v in per.values())},
                                    **_tests(d, n_boot, b, seed, specs)}
    return result


def random_comparison(trades: pd.DataFrame, random: pd.DataFrame) -> dict:
    """Fold-specific, count-matched comparison; random row i remains repeat i."""
    result = {}
    for kind, column in [('gross', 'gross_ret'), ('mid', 'mid_ret')]:
        random_col = 'mean_' + column
        if column not in trades or random_col not in random:
            result[kind] = unavailable('required cost-free return column missing')
            continue
        monthly, weighted_excess, n_total = {}, 0., 0
        for month, t in trades.groupby('fold'):
            r = random.loc[random.fold == month, random_col].dropna().to_numpy(float)
            if not len(r):
                monthly[month] = unavailable('no matched random repeats')
                continue
            mean = float(t[column].mean())
            excess = mean - r.mean()
            pct = 100 * (np.mean(r < mean) + .5 * np.mean(r == mean))
            monthly[month] = {'status': 'ok', 'excess': float(excess), 'percentile': float(pct),
                              'n_trades': len(t), 'random_mean': float(r.mean())}
            weighted_excess += len(t) * excess
            n_total += len(t)
        result[kind] = {'status': 'ok' if n_total else 'no_trades',
                        'excess': float(weighted_excess / n_total) if n_total else None,
                        'n_compared_trades': n_total,
                        'folds_ge_p95': sum(v.get('percentile', -1) >= 95 for v in monthly.values()),
                        'monthly': monthly}
    return result


def random_summary(random: pd.DataFrame) -> dict:
    if random.empty:
        return unavailable('random repeats missing')
    counts = random.groupby('fold').n_trades.first()
    n = int(counts.sum())
    if n == 0:
        return {'status': 'no_trades', 'n_trades': 0}
    columns = ['mean_gross_ret', 'mean_mid_ret', *[fee_column(f) for f in FEE_GRID]]
    result = {'status': 'repeat_means_only', 'n_trades': n}
    for column in columns:
        if column in random:
            means = random.groupby('fold')[column].mean()
            result[column] = float((means * counts).sum() / n)
    result['unavailable_metrics'] = ['win_rate', 'profit_factor', 'daily_drawdown', 'day_block_ci',
                                     'prediction_skill', 'per_pair_and_regime_returns', 'daily_SPA_RC']
    result['exit_types'] = unavailable('random repeats store only per-repeat means; no per-trade exit reasons')
    g = result.get('mean_gross_ret')
    result['break_even'] = ({'cost': max(g / (2 + g), 0.), 'round_trip_cost': 2 * max(g / (2 + g), 0.),
                             'ci': None, 'status': 'no_day_block_ci'} if g is not None else unavailable('gross missing'))
    return result


def sharpe_metrics(daily: pd.Series, trial_ledger: dict | None) -> dict:
    """Reference estimator: daily SR, scipy population moments, declared family variance."""
    x = daily.to_numpy(float)
    if len(x) < 3 or np.std(x, ddof=1) == 0:
        return unavailable('insufficient nonconstant daily returns')
    sr = float(x.mean() / x.std(ddof=1))
    sk, ku = float(skew(x)), float(kurtosis(x, fisher=False))
    result = {'status': 'ok', 'sr': sr, 'n_obs': len(x), 'skew': sk, 'kurtosis': ku,
              'psr': probabilistic_sharpe(sr, len(x), sk, ku)}
    result['annual_sr'] = sr * np.sqrt(365)
    if trial_ledger is None:
        result['dsr'] = unavailable('family variance not yet computed')
    else:
        n, variance = trial_ledger['n_trials'], trial_ledger['sr_variance']
        result['dsr'] = {'status': 'protocol_estimator', 'n_trials': n,
                         'sr_variance': variance,
                         'value': deflated_sharpe(sr, n, variance, len(x), sk, ku)}
    return result


def curve_data(trades: pd.DataFrame, random: pd.DataFrame, months: list[str]) -> dict:
    """Exact cumulative fold-attributed P&L; random bands only at observed fold endpoints."""
    result = {'months': months, 'status': 'fold_attributed_not_daily_random_paths'}
    for fee in (0., .001):
        col, key = fee_column(fee), fee_key(fee)
        if col not in trades:
            result[key] = unavailable('trade fee column missing')
            continue
        sums = trades.groupby('fold')[col].sum().reindex(months, fill_value=0.)
        curve = {'model': sums.cumsum().tolist()}
        if not random.empty and col in random:
            table = random.assign(total=random[col].fillna(0) * random.n_trades).pivot(
                index='fold', columns='repeat', values='total').reindex(months)
            if table.isna().any().any():
                curve['random_status'] = 'incomplete_repeat_alignment'
            else:
                paths = table.cumsum().to_numpy()
                curve.update(random_p05=np.quantile(paths, .05, axis=1).tolist(),
                             random_p50=np.quantile(paths, .5, axis=1).tolist(),
                             random_p95=np.quantile(paths, .95, axis=1).tolist())
        result[key] = curve
    return result


def exit_breakdown(trades: pd.DataFrame) -> dict:
    """Counts, shares and conditional mean gross/net (10 bps per side) by recorded exit reason."""
    if trades.empty:
        return unavailable('no trades')
    reasons = trades.exit_reason.astype(str).to_numpy()
    gross = trades.gross_ret.to_numpy(float)
    net = trades[fee_column(TEN_BPS)].to_numpy(float)
    n = len(trades)
    out = {}
    for kind in list(EXIT_ORDER) + sorted(set(reasons) - set(EXIT_ORDER)):
        mask = reasons == kind
        k = int(mask.sum())
        out[kind] = {'count': k, 'share': k / n, 'status': 'ok' if k else 'no_trades',
                     'mean_gross': float(gross[mask].mean()) if k else None,
                     'mean_net10': float(net[mask].mean()) if k else None}
    return {'status': 'ok', 'n_trades': n, 'types': out}


def threshold_stability(manifests: dict, val_parts: dict, months: list[str]) -> dict:
    """Chosen signal rate per fold, matched to the fixed SIGNAL_RATES grid.

    The chosen threshold is an exact float64 quantile of the validation scores, so the grid rate
    is the r whose quantile(1 - r) of the saved validation scores equals it (tolerance RATE_TOL).
    Tied quantiles (duplicates removed from the grid) make a fold ambiguous, not silently assigned.
    realized_rate is the share of saved validation scores at or above the threshold.
    """
    from cryptolab.research.walkforward import SIGNAL_RATES   # lazy: walkforward is a heavy module
    per_fold, keys = {}, {}
    for month in months:
        meta = manifests.get(month)
        if meta is None:
            per_fold[month] = unavailable('fold manifest missing')
            continue
        threshold = meta.get('threshold')
        if threshold is None:
            per_fold[month] = {'status': 'no_qualifying_threshold'}
            continue
        if month not in val_parts or val_parts[month].empty:
            per_fold[month] = unavailable('validation scores missing')
            continue
        probs = val_parts[month].probability.to_numpy(float)
        matches = [r for r in SIGNAL_RATES
                   if abs(float(np.quantile(probs, 1 - r)) - float(threshold)) <= RATE_TOL]
        status = {1: 'ok', 0: 'unmatched'}.get(len(matches), 'ambiguous')
        per_fold[month] = {'status': status, 'threshold': float(threshold),
                           'rate': matches[0] if status == 'ok' else None, 'matched_rates': matches,
                           'realized_rate': float(np.mean(probs >= float(threshold) - RATE_TOL))}
        keys[month] = tuple(matches) if matches else None
    counts = {f'{r:g}': 0 for r in SIGNAL_RATES}
    for entry in per_fold.values():
        if entry.get('status') == 'ok':
            counts[f"{entry['rate']:g}"] += 1
    changes = pairs = 0
    for a, b in zip(months, months[1:]):   # consecutive months; pairs with a missing rate are skipped
        if keys.get(a) is None or keys.get(b) is None:
            continue
        pairs += 1
        changes += keys[a] != keys[b]
    def months_with(status: str) -> list[str]:
        return [m for m, e in per_fold.items() if e.get('status') == status]
    return {'status': 'ok', 'rate_grid': [float(r) for r in SIGNAL_RATES], 'per_fold': per_fold,
            'rate_counts': counts, 'folds_with_rate': sum(counts.values()),
            'ambiguous_months': months_with('ambiguous'), 'unmatched_months': months_with('unmatched'),
            'changes': changes, 'pairs_compared': pairs}


def auc_day_bootstrap(frame: pd.DataFrame, block_len: float = 10., n_boot: int = 1000,
                      seed: int = 0) -> dict:
    """Pooled labeled-row AUC with a UTC day-block stationary bootstrap (percentile 95% CI).

    Resamples whole test days with stationary blocks. p_auc_le_half is the one-sided share of
    bootstrap AUCs <= 0.5 (not a recentred test). Draws containing a single class are skipped.

    Checked (tests): on iid days the block bootstrap SD matches the iid day bootstrap (block_len=1) within
    ~15% for hundreds of days. With few days it is narrower by about sqrt(1 - 2 b / n_days): the circular
    stationary bootstrap's finite-sample bias for the variance of a mean (n_days=40, b=10 gives ~0.7x), not an
    indexing error; the study's ~1000 days give ~0.99.
    """
    if frame.empty:
        return unavailable('no scored test rows')
    x = frame.dropna(subset=['label', 'probability'])
    if x.empty or x.label.nunique() < 2:
        return unavailable('no labeled rows containing both classes')
    days = pd.to_datetime(x.time, utc=True).dt.floor('D')
    codes, uniques = pd.factorize(days, sort=True)
    y, p = x.label.to_numpy(float), x.probability.to_numpy(float)
    order = np.argsort(codes, kind='stable')
    starts = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniques)))]
    aucs = []
    for day_draw in stationary_bootstrap_indices(len(uniques), block_len, n_boot, seed):
        rows = np.concatenate([order[starts[d]:starts[d + 1]] for d in day_draw])
        if y[rows].min() == y[rows].max():
            continue
        aucs.append(roc_auc_score(y[rows], p[rows]))
    if not aucs:
        return unavailable('every bootstrap draw contained one class')
    aucs = np.asarray(aucs)
    lo, hi = np.quantile(aucs, [.025, .975])
    return {'status': 'ok', 'auc': float(roc_auc_score(y, p)), 'ci95': [float(lo), float(hi)],
            'p_auc_le_half': float(np.mean(aucs <= .5)), 'n_boot': int(n_boot), 'n_valid': len(aucs),
            'n_days': len(uniques), 'block_mean_days': float(block_len), 'seed': int(seed)}
