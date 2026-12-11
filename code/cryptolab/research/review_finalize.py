"""Finalize post-review families after all workers complete."""
import json
import numpy as np
import pandas as pd
from cryptolab.research.report_metrics import sharpe_metrics


def finalize_review(result, root):
    """Keep primary estimator unchanged; post-review trials are separately enumerated."""
    variants_path = root / 'post_review' / 'runs.json'
    variants = json.loads(variants_path.read_text()) if variants_path.exists() else {
        'status': 'not_run', 'command': 'python -m cryptolab.research.review_runs'}
    portfolios = []
    for group in result['horizons'].values():
        for row in group['models'].values():
            portfolios.extend(row.get('post_review', {}).get('portfolio', {}).values())
    series = []
    for item in portfolios:
        nav = pd.Series(item['daily_nav'], dtype=float)
        nav.index = pd.to_datetime(nav.index, utc=True)
        series.append(nav.div(nav.shift(1).fillna(1.))-1)
    trials = result['trial_accounting']['n_trials'] + variants.get('additional_trials', 0) + len(series)
    ratios = [x.mean()/max(x.std(ddof=1), 1e-12) for x in series]
    variance = float(np.var(ratios, ddof=1)) if len(ratios) > 1 else None
    if variance is not None:
        context = {'n_trials': trials, 'sr_variance': variance}
        for item, returns in zip(portfolios, series):
            item['sharpe'] = sharpe_metrics(returns, context)
    result['post_review'] = {'label': 'post-review robustness; primary estimates retained',
        'runs': variants, 'portfolio_trial_count': trials, 'portfolio_sr_variance': variance,
        'portfolio_definition': 'cash-funded equity/N; hourly mark-to-market, daily NAV, no monthly reset; '
                                'DSR variance across all computed portfolio variants',
        'pending_runs': variants.get('status') != 'complete'}
