"""Post-review walk-forward variants (items c, f, h) summarized into post_review/runs.json.

The runs themselves are produced by post_review/run_variants.sh (walkforward CLI);
this module only reads their saved artifacts, exactly like the primary report.
Primary results are never changed: variants are labelled post-review robustness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cryptolab.research.baselines import FEE_GRID
from cryptolab.research.report_data import load_book, read_run
from cryptolab.research.report_metrics import (daily_returns, fee_key, inference, prediction_summary,
                                               random_comparison, sharpe_metrics, trading_metrics, unavailable)
from cryptolab.research.report_review import daily_skill, skill_benchmark
from cryptolab.research.stats import fee_column

# name -> (models, item, description, extra trials beyond the primary count in results.json)
VARIANTS = {
    'symmetric': (('lgbm', 'logreg'), 'c', 'symmetric barrier +2.5% / -2.5% / 24 h', 2 * 10 * 5),
    'purge7d': (('lgbm', 'logreg'), 'h', 'primary 24 h barrier with a 168 h (7-day) purge', 2 * 10 * 5),
    'lgbm_search': (('lgbm_search',), 'f', '30 random LightGBM configurations chosen on validation only',
                    30 * 10 * 5),
    'catboost': (('catboost',), 'e', 'CatBoost, same threshold protocol', 10 * 5),
    'gru': (('gru',), 'e', 'GRU over the last 48 hourly feature vectors', 10 * 5),
    'rolling': (('lgbm', 'logreg'), 'b', 'point-in-time monthly top-30 universe by trailing 30-day quote volume',
                2 * 10 * 5),
}


def summarize_model(run, calendar, months, n_boot, seed, base=None, model=None):
    """base: the variant's wf_h24 folder; its continuous book (research.continuous) is the primary one when present."""
    book = load_book(base, model, months, run)
    trades, random = book['trades'], book['random']
    out = {'status': run['status'], 'issues': (run['issues'] + book['issues'])[:10], 'execution_mode': book['mode'],
           'trading': trading_metrics(trades, calendar, months),
           'prediction': prediction_summary(run['parts']['test_preds']),
           'skill': random_comparison(trades, random),
           'skill_vol': random_comparison(trades, book['random_volmatched'])}
    out['prediction'].pop('monthly', None)
    cash = {fee_key(f): daily_returns(trades, fee_column(f), calendar) for f in FEE_GRID}
    skill, bench = None, None
    if run['status'] == 'complete':
        skill = daily_skill(trades, random, 'gross', calendar)
        bench = skill_benchmark(trades, random, 'gross', calendar)
        out['skill']['gross']['inference'] = inference(pd.DataFrame({'model': skill}), n_boot, 10, seed,
                                                       benchmark={'model': bench} if bench else None, auto_block=True)
        if len(book['random_volmatched']):
            vol = daily_skill(trades, book['random_volmatched'], 'gross', calendar)
            vbench = skill_benchmark(trades, book['random_volmatched'], 'gross', calendar)
            out['skill_vol']['gross']['inference'] = inference(pd.DataFrame({'model': vol}), n_boot, 10, seed,
                                                               benchmark={'model': vbench} if vbench else None,
                                                               auto_block=True)
        out['cash_inference'] = inference(pd.DataFrame(cash), n_boot, 10, seed, auto_block=True)
    fits = [m.get('post_review_fit', {}) for m in run['manifests'].values()]
    chosen = [c for f in fits for c in f.get('configs', [])]
    if chosen:
        out['search'] = {'n_folds': len(fits), 'n_config_fits': len(chosen)}
    return out, cash, skill, bench


def skill_family(root: Path, months: list[str], calendar, variant_skills: dict, n_boot: int, seed: int,
                 variant_bench: dict | None = None) -> dict:
    """One SPA/RC family over every 24 h learner's daily gross skill (primary lgbm/logreg + each variant model).

    Single-model skill p-values ignore that several learners and designs were tried; this family does not.
    """
    columns, bench = {}, dict(variant_bench or {})
    for model in ('lgbm', 'logreg'):
        run = read_run(root, 24, model, months)
        if run['status'] == 'complete':
            book = load_book(root / 'wf_h24', model, months, run)
            columns[f'primary.{model}'] = daily_skill(book['trades'], book['random'], 'gross', calendar)
            found = skill_benchmark(book['trades'], book['random'], 'gross', calendar)
            if found:
                bench[f'primary.{model}'] = found
    columns.update(variant_skills)
    if len(columns) < 2:
        return unavailable('fewer than two complete 24 h learners')
    out = inference(pd.DataFrame(columns), n_boot, 10, seed, benchmark=bench or None, auto_block=True)
    out['definition'] = ('daily gross skill (trade gross return minus fold random mean, summed by entry day) of every '
                         'complete 24 h learner: primary lgbm/logreg and all post-review variant models; SPA/RC vs zero')
    return out


def summarize(root: Path, months: list[str], n_boot: int = 2000, seed: int = 7,
              primary: dict | None = None) -> dict:
    """primary: results.json trial_accounting (daily SRs of the 60 primary columns)."""
    end = (pd.Period(months[-1], freq='M') + 1).start_time.tz_localize('UTC') - pd.Timedelta(days=1)
    calendar = pd.date_range(pd.Timestamp(months[0], tz='UTC'), end.floor('D'), freq='D')
    result = {'label': 'post-review robustness', 'variants': {}, 'additional_trials': 0}
    columns, skills, benches = {}, {}, {}
    for name, (models, item, description, extra) in VARIANTS.items():
        base = root / 'post_review' / name
        if not (base / 'wf_h24').exists():
            result['variants'][name] = {**unavailable('not run'), 'item': item, 'description': description}
            continue
        entry = {'item': item, 'description': description, 'models': {}, 'trials': extra}
        for i, model in enumerate(models):
            run = read_run(base, 24, model, months)
            summary, cash, skill, bench = summarize_model(run, calendar, months, n_boot, seed + i,
                                                          base=base / 'wf_h24', model=model)
            if bench is not None:
                benches[f'{name}.{model}'] = bench
            entry['models'][model] = summary
            if skill is not None:
                skills[f'{name}.{model}'] = skill
            columns.update({f'{name}.{model}.{k}': v for k, v in cash.items()})
        entry['status'] = ('complete' if all(m['status'] == 'complete' for m in entry['models'].values())
                           else 'incomplete')
        result['variants'][name] = entry
        result['additional_trials'] += extra
    ratios = [x.mean() / max(x.std(ddof=1), 1e-12) for x in columns.values()]
    if primary and primary.get('daily_sharpes'):
        ratios += list(primary['daily_sharpes'].values())
    n_trials = (primary or {}).get('n_trials', 420) + result['additional_trials']
    if len(ratios) > 1:
        context = {'n_trials': n_trials, 'sr_variance': float(np.var(ratios, ddof=1))}
        for key, series in columns.items():
            name, model, fee = key.split('.', 2)
            if fee == 'net10':
                result['variants'][name]['models'][model]['sharpe10'] = sharpe_metrics(series, context)
        result['dsr_context'] = {**context, 'n_columns': len(ratios),
                                 'definition': 'primary trials + variant models x 10 thresholds x 5 fees '
                                               '(x 30 configs for the search); variance over primary and variant daily SRs'}
    result['skill_family_h24'] = skill_family(root, months, calendar, skills, n_boot, seed + 100, benches)
    ran = [v for v in result['variants'].values() if v.get('status') != 'unavailable']
    result['status'] = 'complete' if ran and all(v['status'] == 'complete' for v in ran) else 'partial'
    result['not_run'] = sorted(k for k, v in result['variants'].items() if v.get('status') == 'unavailable')
    return result


def feature_acf_table(data_root: Path, cutoff: str = '2024-01-01') -> dict:
    """Item h: training-period feature ACF decay (lags in hours), all pairs."""
    from cryptolab.models.data import discover_pairs, load_feature_lookup
    from cryptolab.research.review_metrics import feature_acf
    lookup = load_feature_lookup(data_root, discover_pairs(data_root))
    return feature_acf(lookup, pd.Timestamp(cutoff, tz='UTC'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results_run'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--first-month', default='2024-01')
    parser.add_argument('--last-month', default='2026-09')
    args = parser.parse_args()
    months = [str(m) for m in pd.period_range(args.first_month, args.last_month, freq='M')]
    report = args.root / 'report' / 'results.json'
    primary = json.loads(report.read_text()).get('trial_accounting') if report.exists() else None
    result = summarize(args.root, months, args.n_boot, primary=primary)
    result['feature_acf'] = feature_acf_table(args.data_root)
    from cryptolab.research.report import clean_json
    path = args.root / 'post_review' / 'runs.json'
    path.write_text(json.dumps(clean_json(result), indent=2, allow_nan=False, sort_keys=True) + '\n')
    print(f'wrote {path}: status {result["status"]}, not run: {result["not_run"]}')


if __name__ == '__main__':
    main()
