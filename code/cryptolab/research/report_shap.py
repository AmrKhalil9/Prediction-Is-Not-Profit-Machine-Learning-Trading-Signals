"""CPU-only, verified reconstruction for six-fold LightGBM attribution."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from cryptolab.models.data import load_candles, load_feature_lookup, load_pooled_buy
from cryptolab.models.lgbm import LGBMConfig, _encode, train_buy_model
from cryptolab.research.protocol import Barrier
from cryptolab.research.report_metrics import unavailable
from cryptolab.research.walkforward import Fold, split_rows


def shap_contributions(booster, x: pd.DataFrame, best_iteration: int) -> tuple[np.ndarray, str, str | None]:
    """Use TreeExplainer if usable, otherwise native LightGBM SHAP (excluding bias)."""
    method, fallback = 'shap.TreeExplainer', None
    try:
        import shap
        contributions = shap.TreeExplainer(booster).shap_values(x)
        if isinstance(contributions, list):
            contributions = contributions[-1]
        contributions = np.asarray(contributions)
        if contributions.ndim == 3:
            contributions = contributions[:, :, -1]
        if contributions.shape != x.shape or not np.isfinite(contributions).all():
            raise ValueError('invalid SHAP shape or nonfinite contributions')
    except Exception as exc:
        method, fallback = 'LightGBM pred_contrib', f'{type(exc).__name__}: {exc}'
        contributions = booster.predict(x, pred_contrib=True, num_iteration=best_iteration)
        if hasattr(contributions, 'toarray'):
            contributions = contributions.toarray()
        contributions = np.asarray(contributions)[:, :-1]
    if contributions.shape != x.shape or not np.isfinite(contributions).all():
        raise ValueError('invalid native SHAP contributions')
    return contributions, method, fallback


def attribution_summary(folds: dict[str, dict[str, float]]) -> dict:
    """Equal-fold mean absolute SHAP and ranks; no fabricated absent-fold scores."""
    if not folds:
        return unavailable('no verified fold attributions')
    table = pd.DataFrame(folds).T
    if table.isna().any().any():
        raise ValueError('feature sets differ across attribution folds')
    means = table.mean()
    ranks = table.rank(axis=1, ascending=False, method='average')
    top = means.sort_values(ascending=False).head(15).index
    stability = []
    for i in range(len(table)):
        for j in range(i):
            a, b = rankdata(table.iloc[i]), rankdata(table.iloc[j])
            if np.std(a) > 0 and np.std(b) > 0:
                stability.append(float(np.corrcoef(a, b)[0, 1]))
    return {'status': 'ok', 'n_folds': len(table),
            'rank_correlation_mean': float(np.mean(stability)) if stability else None,
            'top_features': [{'feature': f, 'mean_abs_shap': float(means[f]),
                              'fold_sd': float(table[f].std(ddof=1)) if len(table) > 1 else None,
                              'mean_rank': float(ranks[f].mean()),
                              'top15_fraction': float((ranks[f] <= 15).mean())} for f in top],
            'fold_values': folds, 'units': 'raw booster log-odds, equal-fold averaging'}


def run_shap(root: Path, data_root: Path, months: list[str], workers: int,
             sample_size: int = 512) -> dict:
    """Refit only requested six default-barrier folds, then verify saved probabilities."""
    selected = [months[i] for i in np.unique(np.linspace(0, len(months) - 1, min(6, len(months))).astype(int))]
    outcomes, values = {}, {}
    for month in selected:
        directory = root / 'wf_h24' / month / 'lgbm'
        try:
            marker = directory / 'complete.json'
            preds_path = directory / 'test_preds.parquet'
            if not marker.exists() or not preds_path.exists():
                outcomes[month] = unavailable('fold manifest or test predictions missing')
                continue
            metadata = json.loads(marker.read_text())
            spec = metadata['spec']
            if Barrier(**spec['barrier']) != Barrier():
                outcomes[month] = unavailable('not the default 24h barrier')
                continue
            manifest = spec.get('input_manifest', [])
            if not manifest:
                outcomes[month] = unavailable('input manifest missing; cannot verify refit data')
                continue
            changed = []
            for relative, size, mtime in manifest:
                path = data_root / relative
                if not path.exists() or path.stat().st_size != size or path.stat().st_mtime_ns != mtime:
                    changed.append(relative)
            if changed:
                outcomes[month] = unavailable('refit input metadata changed: ' + ', '.join(changed[:3]))
                continue
            pairs = sorted(Path(p).stem for p, _, _ in manifest if Path(p).parent.name == 'features')
            candles = load_candles(data_root, pairs)
            rows = load_pooled_buy(data_root, pairs, ['train', 'val', 'test'])
            fold = Fold(**{k: pd.Timestamp(v) for k, v in spec['fold'].items()})
            train, val = split_rows(rows, candles, fold)
            preds = pd.read_parquet(preds_path).sort_values(['pair', 'time']).reset_index(drop=True)
            if preds.empty:
                outcomes[month] = unavailable('no scored test rows')
                continue
            sample = preds.iloc[np.linspace(0, len(preds) - 1, min(sample_size, len(preds))).astype(int)]
            lookup = load_feature_lookup(data_root, pairs)
            features = pd.concat(lookup.values(), ignore_index=True)
            sample = sample.merge(features, left_on=['pair', 'time'], right_on=['pair', 'ts'],
                                  how='left', validate='one_to_one')
            if sample.ts.isna().any():
                raise ValueError('sample features missing')
            with threadpool_limits(limits=workers):
                model = train_buy_model(train, val, LGBMConfig(seed=spec['seed']))
                x = _encode(sample, model.feature_cols, model.categorical_cols, model.pair_categories)
                actual = model.booster.predict(x, num_iteration=model.best_iteration)
                error = float(np.max(np.abs(actual - sample.probability.to_numpy())))
                if not np.allclose(actual, sample.probability, atol=1e-7, rtol=1e-6):
                    outcomes[month] = {**unavailable('refit does not reproduce saved scores'), 'max_error': error}
                    continue
                contributions, method, fallback = shap_contributions(model.booster, x, model.best_iteration)
                means = np.abs(contributions).mean(axis=0)
            values[month] = dict(zip(model.feature_cols, map(float, means)))
            outcomes[month] = {'status': 'ok', 'method': method, 'fallback_reason': fallback,
                                'n_rows': len(sample), 'max_prediction_error': error}
        except Exception as exc:
            outcomes[month] = unavailable(f'{type(exc).__name__}: {exc}')
    summary = attribution_summary(values)
    summary.update(selected_folds=selected, outcomes=outcomes,
                   folds_used=sorted(values), rows_per_fold={m: outcomes[m]['n_rows'] for m in sorted(values)},
                   reconstruction='CPU refits verified on evenly spaced saved test rows; no original boosters saved')
    if len(values) != len(selected):
        summary['status'] = 'partial' if values else 'unavailable'
    return summary
