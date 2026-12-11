"""Five publication PDF figures drawn exclusively from results.json values."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#dddddd', linewidth=.5)
    ax.set_axisbelow(True)


def _missing(ax, reason='Unavailable; see results.json status'):
    ax.text(.5, .5, reason, ha='center', va='center', transform=ax.transAxes, wrap=True, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def _monthly_axis(ax, months):
    ticks = np.unique(np.linspace(0, max(len(months) - 1, 0), min(6, len(months))).astype(int))
    ax.set_xticks(ticks, [months[i] for i in ticks], rotation=35, ha='right', fontsize=8)


def write_figures(results: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.prop_cycle': plt.cycler(color=PALETTE)})
    horizons = list(results.get('horizons', {}))
    shown = horizons or ['unavailable']
    months = results.get('settings', {}).get('months', [])
    fig, axes = plt.subplots(len(shown), 1, figsize=(6.4, 2.6 * len(shown)), squeeze=False)
    for ax, h in zip(axes.flat, shown):
        _style(ax)
        models = results.get('horizons', {}).get(h, {}).get('models', {})
        plotted = False
        for i, (model, data) in enumerate(models.items()):
            points = [(float(k.removeprefix('net')), v.get('mean'))
                      for k, v in data.get('trading', {}).get('fees', {}).items() if v.get('mean') is not None]
            if not points:
                continue
            points.sort()
            x, y = zip(*points)
            color = PALETTE[i % 4]
            ax.plot(x, np.array(y) * 100, 'o-', color=color, label=f'{h} {model}')
            c = data.get('break_even', {}).get('cost')
            if c is not None:
                ax.axvline(c * 10000, color=color, linestyle=':', linewidth=1,
                           label=f'{model} break-even')
            plotted = True
        ax.axhline(0, color='#555555', linewidth=.7)
        ax.set(xlabel='Fee per side (bps)', ylabel='Mean net per trade (%)')
        if plotted:
            ax.legend(fontsize=8, ncol=2)
        else:
            _missing(ax)
    _save(fig, directory / 'F1.pdf')

    labels, heat = [], []
    for h in horizons:
        for model, data in results['horizons'][h].get('models', {}).items():
            for kind in ('gross', 'mid'):
                monthly = data.get('skill', {}).get(kind, {}).get('monthly', {})
                labels.append(f'{h} {model} {kind}')
                heat.append([monthly.get(m, {}).get('percentile', np.nan) for m in months])
    fig, ax = plt.subplots(figsize=(11, max(3., len(labels) * .3)))
    if heat and months:
        cmap = LinearSegmentedColormap.from_list('f1_percentile', [PALETTE[0], '#ffffff', PALETTE[1]])
        cmap.set_bad('#dddddd')
        array = np.array([[np.nan if v is None else v for v in row] for row in heat], dtype=float)
        mesh = ax.imshow(np.ma.masked_invalid(array), aspect='auto', vmin=0, vmax=100, cmap=cmap)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        _monthly_axis(ax, months)
        ax.set_xlabel('Test month (gray = unavailable)')
        fig.colorbar(mesh, ax=ax, label='Percentile vs matched random')
    else:
        _missing(ax)
    _save(fig, directory / 'F2.pdf')

    fig, axes = plt.subplots(len(shown), 2, figsize=(11, len(shown) * 2.8), squeeze=False)
    for row, h in enumerate(shown):
        for column, model in enumerate(('lgbm', 'logreg')):
            ax = axes[row, column]
            _style(ax)
            curves = results.get('horizons', {}).get(h, {}).get('models', {}).get(model, {}).get('curves', {})
            dates = curves.get('months', [])
            plotted = False
            for j, key in enumerate(('net0', 'net10')):
                series = curves.get(key, {})
                if not series.get('model'):
                    continue
                x = np.arange(len(dates))
                ax.plot(x, series['model'], color=PALETTE[j], label=f'{model} {key[3:]} bps')
                if 'random_p05' in series:
                    ax.fill_between(x, series['random_p05'], series['random_p95'],
                                    color=PALETTE[j + 2], alpha=.2)
                    ax.plot(x, series['random_p50'], color=PALETTE[j + 2], linestyle='--',
                            label=f'random {key[3:]} bps (5–95%)')
                plotted = True
            ax.set_ylabel(f'{h} {model}\nCumulative unit-stake P&L')
            if plotted:
                _monthly_axis(ax, dates)
                ax.legend(fontsize=6)
                ax.set_xlabel('Signal-fold month (tails attributed to their fold)')
            else:
                _missing(ax)
    _save(fig, directory / 'F3.pdf')

    fig, axes = plt.subplots(len(shown), 1, figsize=(8, len(shown) * 2.4), squeeze=False)
    for ax, h in zip(axes.flat, shown):
        _style(ax)
        plotted = False
        for i, (model, data) in enumerate(results.get('horizons', {}).get(h, {}).get('models', {}).items()):
            monthly = data.get('prediction', {}).get('test', {}).get('monthly', {})
            aucs = [monthly.get(m, {}).get('auc') for m in months]
            if any(v is not None for v in aucs):
                ax.plot(range(len(months)), [np.nan if v is None else v for v in aucs],
                        color=PALETTE[i % 4], marker='.', label=f'{h} {model}')
                plotted = True
        ax.axhline(.5, color='#555555', linestyle=':', linewidth=.8)
        ax.set_ylabel('Test AUC (all labeled rows)')
        if plotted:
            _monthly_axis(ax, months)
            ax.legend(fontsize=8)
        else:
            _missing(ax)
    _save(fig, directory / 'F4.pdf')

    features = results.get('shap', {}).get('top_features', [])
    fig, ax = plt.subplots(figsize=(7, max(3., len(features) * .3)))
    _style(ax)
    if features:
        features = features[::-1]
        vals = [d['mean_abs_shap'] for d in features]
        errors = [np.nan if d.get('fold_sd') is None else d['fold_sd'] for d in features]
        ax.barh(range(len(features)), vals, xerr=errors, color=PALETTE[0],
                error_kw={'ecolor': '#555555', 'elinewidth': .7, 'capsize': 2})
        ax.set_yticks(range(len(features)), [d['feature'] for d in features], fontsize=8)
        ax.set_xlabel('24h LightGBM mean |SHAP| (log-odds); error bars = fold SD')
    else:
        _missing(ax, results.get('shap', {}).get('reason', 'No verified SHAP folds; see results.json status'))
    _save(fig, directory / 'F5.pdf')

    from cryptolab.research.review_render import reliability_figure
    reliability_figure(results, directory)
