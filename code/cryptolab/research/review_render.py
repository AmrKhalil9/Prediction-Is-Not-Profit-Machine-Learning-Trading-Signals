"""Additional-analysis T8/T9 and reliability F6, from results.json only."""
from pathlib import Path


def review_tables(results, directory: Path):
    from cryptolab.research.report_tables import number, table
    beta, ic, execution, portfolio = [], [], [], []
    for h, group in results.get('horizons', {}).items():
        for model, row in group.get('models', {}).items():
            review = row.get('post_review', {})
            r = review.get('btc_regression', {})
            beta.append([h, model, number(r.get('alpha_daily')), number(r.get('beta')),
                         number(r.get('alpha_p')), number(r.get('beta_p')), number(r.get('n_days'))])
            rank = review.get('rank_ic', {})
            for month, r in rank.get('monthly', {}).items():
                ic.append([h, model, month, rank.get('outcome'), number(r.get('mean')),
                           number(r.get('sd')), number(r.get('n_times'))])
            e = row.get('execution', {})
            execution.append([h, model, e.get('status'), number(e.get('skipped', {}).get('pair_open')),
                              number(e.get('skipped', {}).get('max_concurrent'))])
            for key, p in review.get('portfolio', {}).items():
                s = p.get('sharpe', {})
                portfolio.append([h, model, key, number(p.get('cagr'), 100), number(s.get('annual_sr')),
                                  number(p.get('max_drawdown'), 100), number(s.get('dsr', {}).get('value'))])
    table(directory/'T8.tex', ['Horizon', 'Model', 'Daily alpha', 'BTC beta', 'Alpha p', 'Beta p', 'Days'], beta,
          'Additional analysis: unit-stake P&L regression; Newey-West 10-lag errors. Not capital-normalized returns.')
    table(directory/'T9.tex', ['Horizon', 'Model', 'Month', 'Outcome', 'Rank IC', 'SD', 'Times'], ic,
          'Additional analysis: timestamp cross-sectional Spearman correlations, equal-time monthly mean.')
    table(directory/'execution.tex', ['Horizon', 'Model', 'Status', 'Pair open', 'Capacity'], execution,
          'Old runs replay float32 scores. Counts are reported only when executed signal identities match.')
    runs = results.get('post_review', {}).get('runs', {})
    variants, family = [], runs.get('skill_family_h24', {})
    for name, entry in runs.get('variants', {}).items():
        for model, m in entry.get('models', {}).items():
            t, sk = m.get('trading', {}), m.get('skill', {}).get('gross', {})
            variants.append([f"{entry.get('item')}: {name}", model, number(t.get('n_trades')),
                             number(m.get('prediction', {}).get('pooled', {}).get('auc')),
                             number(t.get('gross', {}).get('mean'), 100),
                             number(t.get('fees', {}).get('net10', {}).get('mean'), 100),
                             number(sk.get('excess'), 100),
                             number(sk.get('inference', {}).get('spa', {}).get('consistent')),
                             number(m.get('cash_inference', {}).get('spa', {}).get('consistent')),
                             number(m.get('sharpe10', {}).get('dsr', {}).get('value'))])
    table(directory/'T10.tex', ['Variant', 'Model', 'Trades', 'AUC', 'Gross (%)', 'Net10 (%)', 'Excess (%)',
                                'Skill SPA p', 'Cash SPA p', 'DSR'], variants,
          'Additional walk-forward variants at 24 h. Skill SPA p is per model; over all '
          + number(family.get('n_candidates')) + ' complete 24 h learners (primary and variants) the skill family has SPA p '
          + number(family.get('spa', {}).get('consistent')) + ' (Reality Check ' + number(family.get('rc'))
          + '). Not run: ' + (', '.join(runs.get('not_run', [])) or 'none') + '.')
    acf = runs.get('feature_acf', {})
    lags = acf.get('lags_hours', [])
    rows = [[feature] + [number(v.get(str(lag))) for lag in lags] for feature, v in acf.get('features', {}).items()]
    table(directory/'T11.tex', ['Feature'] + [f'Lag {lag} h' for lag in lags], rows,
          'Additional analysis: training-period (before the first test month) feature autocorrelation, mean over pairs.')
    table(directory/'portfolio.tex', ['Horizon', 'Model', 'Variant', 'CAGR (%)', 'Annual SR', 'MDD (%)', 'DSR'], portfolio,
          'Additional analysis: cash-funded compounded mark-to-market NAV; equity/N stake, no borrowing.')


def reliability_figure(results, directory):
    import matplotlib.pyplot as plt
    from cryptolab.research.report_figs import PALETTE, _save, _style
    groups = list(results.get('horizons', {}).items())
    fig, axes = plt.subplots(max(1, len(groups)), 1, figsize=(5, 3*max(1, len(groups))), squeeze=False)
    for ax, (h, group) in zip(axes.flat, groups):
        _style(ax)
        ax.plot([0, 1], [0, 1], ':', color='#555555')
        for i, (name, row) in enumerate(group.get('models', {}).items()):
            bins = row.get('post_review', {}).get('reliability', {}).get('bins', [])
            if bins:
                ax.plot([b['probability'] for b in bins], [b['observed'] for b in bins],
                        'o-', color=PALETTE[i % 4], label=f'{h} {name}')
        ax.set(xlabel='Mean predicted probability', ylabel='Observed WIN frequency', xlim=(0, 1), ylim=(0, 1))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    _save(fig, directory/'F6.pdf')
