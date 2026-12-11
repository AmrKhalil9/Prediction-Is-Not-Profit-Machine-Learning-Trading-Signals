"""LaTeX numbers and booktabs tables, exclusively from the saved results dictionary."""
from __future__ import annotations

from decimal import Decimal
import math
from pathlib import Path
import re


def number(value, scale: float = 1.) -> str:
    """Three significant digits, exact integer counts, no scientific-notation TeX traps."""
    if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
        return '--'
    if isinstance(value, int) and scale == 1:
        return str(value)
    x = float(value) * scale
    if x != 0 and abs(x) < 1e-6:
        return format(x, '.2e')   # e.g. DSR 1.22e-141; a plain decimal would print 140 zeros
    text = format(x, '.3g')
    return format(Decimal(text), 'f') if 'e' in text.lower() else text


def macro_number(value, scale: float = 1.) -> str:
    """Macro text: like number(), but nonzero magnitudes below 1e-3 use TeX scientific notation."""
    x = float(value) * scale if not isinstance(value, bool) else math.nan
    if math.isfinite(x) and x != 0 and abs(x) < 1e-3 and not (isinstance(value, int) and scale == 1):
        mantissa, exponent = format(x, '.2e').split('e')
        return rf'\ensuremath{{{mantissa}\times10^{{{int(exponent)}}}}}'
    return number(value, scale)


def escape(text: object) -> str:
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
                    '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
                    '^': r'\textasciicircum{}'}
    return ''.join(replacements.get(c, c) for c in str(text))


def macro_scale(path: str) -> float:
    """Returns/fees/probability gaps in percent units; AUC, Brier, SR and P&L stay raw."""
    leaf = path.split('.')[-1]
    if leaf in {'win_rate', 'excess', 'random_mean', 'gross_mean', 'mid_mean', 'net10_mean',
                'mean_gross_ret', 'mean_mid_ret', 'ece', 'top15_fraction', 'mean_net0', 'mean_net10',
                'mean_net10_before', 'mean_net10_after', 'share', 'mean_gross', 'mean_net10'}:
        return 100.
    if '.break_even.' in path and (leaf in {'cost', 'round_trip_cost'} or '.ci.' in path or '.round_trip_ci.' in path):
        return 100.
    if 'fees_per_side.' in path or '.regime_cutoffs.' in path:
        return 100.
    if leaf.startswith('net_ret_fee_'):
        return 100.
    if leaf == 'mean' and re.search(r'\.(net[\d.]+|gross|mid)\.mean$', path):
        return 100.
    if '.monthly_mean.' in path:
        return 100.
    if '.portfolio.' in path and leaf in {'cagr', 'max_drawdown'}:
        return 100.
    return 1.


def macro_key(path: str) -> str:
    key = path.removeprefix('horizons.')
    for part in ('.models.', '.baselines.', '.trading.fees.', '.trading.'):
        key = key.replace(part, '.')
    return re.sub(r'[^A-Za-z0-9_.-]', '_', key)


def numeric_macros(results: dict) -> dict[str, str]:
    """One csname-safe key per numeric leaf, including numeric list entries."""
    output = {}

    def visit(value, path):
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], f'{path}.{key}' if path else key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f'{path}.{index}')
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            key = macro_key(path)
            if key in output:
                raise ValueError(f'macro key collision: {key}')
            output[key] = macro_number(value, macro_scale(path))

    visit(results, '')
    return output


def write_macros(results: dict, path: Path) -> None:
    lines = ['% Generated only from results.json. Return/fee fractions are in percent units.']
    for key, value in sorted(numeric_macros(results).items()):
        lines.append(r'\expandafter\def\csname r@' + key + r'\endcsname{' + value + '}')
    path.write_text('\n'.join(lines) + '\n')


def table(path: Path, headings: list[str], rows: list[list], note: str = '') -> None:
    """Longtable permits sample/fee/robustness tables to paginate in the paper."""
    lines = ['% Generated only from results.json; requires booktabs and longtable.',
             r'\begin{longtable}{' + 'l' + 'r' * (len(headings) - 1) + '}', r'\toprule',
             ' & '.join(escape(h) for h in headings) + r' \\', r'\midrule', r'\endhead']
    for row in rows:
        if len(row) != len(headings):
            raise ValueError('table row width mismatch')
        lines.append(' & '.join(escape(v) for v in row) + r' \\')
    if not rows:
        lines.append(r'\multicolumn{' + str(len(headings)) + r'}{l}{Unavailable: see results.json status.} \\')
    lines.extend([r'\bottomrule', r'\end{longtable}'])
    if note:
        lines.append(r'{\footnotesize ' + escape(note) + '}')
    path.write_text('\n'.join(lines) + '\n')


def strategies(results: dict):
    for horizon, group in results.get('horizons', {}).items():
        for model, data in group.get('models', {}).items():
            yield horizon, model, data
        for name, data in group.get('baselines', {}).items():
            yield horizon, name, data


def exit_order(types: dict) -> list[str]:
    """Canonical tp, sl, timeout first; any other recorded exit reason follows alphabetically."""
    canonical = ('tp', 'sl', 'timeout')
    return [k for k in canonical if k in types] + sorted(set(types) - set(canonical))


def shap_scope(shap: dict) -> str:
    """'6 folds x 512 rows' from the verified folds actually used, never from requested folds."""
    rows = shap.get('rows_per_fold', {})
    if not rows:
        return 'no verified folds'
    counts = sorted(set(rows.values()))
    text = (f'{len(rows)} folds x {counts[0]} rows' if len(counts) == 1
            else f'{len(rows)} folds, {counts[0]}-{counts[-1]} rows each')
    return f"{text} ({', '.join(shap.get('folds_used', []))})"


def write_tables(results: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    sample = results.get('sample', {})
    rows.append(['Raw 1h sample', number(sample.get('n_pairs')), number(sample.get('n_bars')), '--', '--'])
    for h, m, d in strategies(results):
        p = d.get('prediction', {}).get('test', {}).get('pooled', {})
        if 'prediction' in d:
            rows.append([f'{h} {m}', number(d.get('trading', {}).get('n_pairs')),
                         number(p.get('n_scored')), number(p.get('n_labeled')),
                         number(d.get('trading', {}).get('n_trades'))])
    table(directory / 'T1.tex', ['Sample', 'Pairs traded', 'Bars / scored rows', 'Labeled', 'Trades'], rows,
          'Raw rows are not pooled prediction rows; horizons reuse the same 1h decision grid.')
    rows = []
    for h, m, d in strategies(results):
        if 'prediction' not in d:
            continue
        pred = d['prediction']['test']
        p = pred.get('pooled', {})
        v = d['prediction']['val'].get('pooled', {})
        skill = d.get('skill', {}).get('gross', {})
        vol = d.get('skill_vol', {}).get('gross', {})
        rows.append([f'{h} {m}', number(p.get('auc')), number(pred.get('month_auc_mean')),
                     number(pred.get('month_auc_sd')), number(p.get('brier')), number(p.get('ece'), 100),
                     number(v.get('auc')), number(skill.get('excess'), 100), number(skill.get('folds_ge_p95')),
                     number(vol.get('excess'), 100), number(vol.get('folds_ge_p95'))])
    table(directory / 'T2.tex', ['Model', 'AUC pooled', 'AUC month mean', 'SD', 'Brier', 'ECE (%)',
                               'Val AUC', 'Gross excess (%)', 'Folds >=p95',
                               'Vol-matched excess (%)', 'Vol folds >=p95'], rows,
          'AUC uses every labeled scored row, not just executed trades. Validation windows overlap. Excess is vs the '
          'count-matched random benchmark and vs the ATR-decile-matched (volatility-matched) random benchmark.')
    rows = []
    for h, m, d in strategies(results):
        trading = d.get('trading', {})
        if m.startswith('random_'):
            for fee in results.get('settings', {}).get('fees_per_side', []):
                col = f'net_ret_fee_{fee:.5f}'
                rows.append([f'{h} {m}', number(fee, 10000), number(d.get('n_trades')),
                             number(d.get(col), 100), '--', '--', '--'])
        else:
            for key, data in trading.get('fees', {}).items():
                rows.append([f'{h} {m}', key.removeprefix('net'), number(trading.get('n_trades')),
                             number(data.get('mean'), 100), number(data.get('win_rate'), 100),
                             number(data.get('profit_factor')), number(data.get('max_drawdown'))])
    table(directory / 'T3.tex', ['Strategy', 'Fee (bps/side)', 'Trades', 'Mean net (%)', 'Win (%)',
                               'PF', 'Additive MDD'], rows,
          'Drawdown is in unit-stake P&L, not NAV percent. Random repeat means cannot identify PF or daily MDD.')
    rows = []
    for h, m, d in strategies(results):
        b, s = d.get('break_even', {}), d.get('sharpe10', {})
        ci = b.get('ci') or [None, None]
        rows.append([f'{h} {m}', number(b.get('cost'), 10000), number(ci[0], 10000),
                     number(ci[1], 10000), number(s.get('sr')), number(s.get('psr')),
                     number(s.get('dsr', {}).get('value')), b.get('status', d.get('status', 'unavailable'))])
    table(directory / 'T4.tex', ['Strategy', 'c* (bps/side)', 'CI low', 'CI high', 'Daily SR', 'PSR', 'DSR', 'Status'], rows,
          'Break-even is absolute profitability after slippage. DSR uses the reference protocol estimator: declared trials and computed daily SR variance.')
    rows = []
    for h, group in results.get('horizons', {}).items():
        for name, data in group.get('inference', {}).items():
            spa = data.get('spa', {})
            rows.append([f'{h} {name}', number(data.get('n_periods')), number(data.get('n_candidates')),
                         number(spa.get('consistent')), number(spa.get('lower')), number(spa.get('upper')),
                         number(data.get('rc')), data.get('status', 'unavailable')])
    data = results.get('cash_all_horizons', {})
    spa = data.get('spa', {})
    rows.append(['All horizons cash', number(data.get('n_periods')), number(data.get('n_candidates')),
                 number(spa.get('consistent')), number(spa.get('lower')), number(spa.get('upper')),
                 number(data.get('rc')), data.get('status', 'unavailable')])
    table(directory / 'T5.tex', ['Family', 'Periods', 'Candidates', 'SPA consistent', 'Lower', 'Upper', 'RC', 'Status'], rows,
          'Cash tests: daily selected-threshold strategies. Random tests: daily summed excess on entry dates. Full threshold family is unavailable.')
    rows = []
    for h, m, d in strategies(results):
        robustness = d.get('robustness', {})
        groups = {}
        for dimension in ('regime', 'liquidity', 'delisted'):
            for name, data in robustness.get(dimension, {}).items():
                if isinstance(data, dict) and 'n_trades' in data:
                    groups[f'{dimension}: {name}'] = data
        for label in ('top_pairs', 'bottom_pairs'):
            for pair in robustness.get(label, [])[:3]:
                groups[f'{label}: {pair}'] = robustness['per_pair'][pair]
        for name, data in groups.items():
            rows.append([f'{h} {m}', name, number(data.get('n_trades')), number(data.get('gross_mean'), 100),
                         number(data.get('mid_mean'), 100), number(data.get('net10_mean'), 100)])
    table(directory / 'T6.tex', ['Strategy', 'Subset', 'Trades', 'Gross (%)', 'Mid (%)', 'Net10 (%)'], rows,
          'Descriptive BTC terciles and frozen Oct-2022 liquidity terciles. All pair results are in results.json.')
    shap = results.get('shap', {})
    rows = [[d['feature'], number(d.get('mean_abs_shap')), number(d.get('fold_sd')),
             number(d.get('mean_rank')), number(d.get('top15_fraction'), 100)]
            for d in shap.get('top_features', [])]
    table(directory / 'T7.tex', ['Feature', 'Mean |SHAP|', 'Fold SD', 'Mean rank', 'Top-15 folds (%)'], rows,
          f"24h LightGBM, raw log-odds; SHAP on {shap_scope(shap)}; "
          f"attribution status: {shap.get('status', 'unavailable')}. " + shap.get('reason', ''))
    rows = []
    for h, group in results.get('horizons', {}).items():
        for model, d in group.get('models', {}).items():
            exits = d.get('exit_types', {})
            types = exits.get('types', {})
            for kind in exit_order(types):
                e = types[kind]
                rows.append([f'{h} {model}', kind, number(e.get('count')), number(e.get('share'), 100),
                             number(e.get('mean_gross'), 100), number(e.get('mean_net10'), 100)])
            if not types:
                rows.append([f'{h} {model}', exits.get('status', 'unavailable'), '--', '--', '--', '--'])
            random = group.get('baselines', {}).get('random_' + model, {})
            if random.get('n_trades') is not None:
                rows.append([f'{h} random_{model}', 'all (repeat means)', number(random.get('n_trades')), '--',
                             number(random.get('mean_gross_ret'), 100),
                             number(random.get(f'net_ret_fee_{0.001:.5f}'), 100)])
    table(directory / 'T12.tex', ['Strategy', 'Exit reason', 'Trades', 'Share (%)', 'Mean gross (%)',
                                  'Mean net 10 bps (%)'], rows,
          'Exit reasons as recorded in trades.parquet (tp, sl, timeout; no separate gap label exists, so gap '
          'stops are inside sl). Net is at 10 bps per side. Random repeats carry means only: no exit split.')
    rows = []
    for h, group in results.get('horizons', {}).items():
        for model, d in group.get('models', {}).items():
            stability = d.get('threshold_stability', {})
            distribution = ' '.join(f'{rate}:{count}' for rate, count in stability.get('rate_counts', {}).items()
                                    if count) or '--'
            rows.append([f'{h} {model}', number(stability.get('folds_with_rate')), distribution,
                         number(len(stability.get('ambiguous_months', []))) if stability else '--',
                         number(len(stability.get('unmatched_months', []))) if stability else '--',
                         number(stability.get('changes')), number(stability.get('pairs_compared'))])
    table(directory / 'T13.tex', ['Strategy', 'Folds with rate', 'Rate: folds', 'Ambiguous', 'Unmatched',
                                  'Changes', 'Pairs compared'], rows,
          'Chosen signal rate = SIGNAL_RATES value whose validation quantile equals the chosen threshold. '
          'Changes count consecutive months whose matched rate differs; ambiguous folds (tied quantiles) are '
          'excluded from the rate counts.')
    rows = []
    for h, group in results.get('horizons', {}).items():
        for model, d in group.get('models', {}).items():
            c = d.get('auc_ci', {})
            ci = c.get('ci95') or [None, None]
            rows.append([f'{h} {model}', number(c.get('auc')), number(ci[0]), number(ci[1]),
                         number(c.get('p_auc_le_half')), number(c.get('n_days')), c.get('status', 'unavailable')])
    table(directory / 'T14.tex', ['Strategy', 'Pooled AUC', 'CI low', 'CI high', 'p (AUC <= 0.5)',
                                  'Test days', 'Status'], rows,
          'Day-block stationary bootstrap of pooled test rows (mean block 10 days, 1,000 draws, fixed seed); '
          '95% percentile CI. p is the one-sided share of bootstrap AUC <= 0.5.')

    rows = []
    for h, group in results.get('horizons', {}).items():
        for name, data in group.get('inference', {}).items():
            if not name.startswith('random_') or data.get('status') != 'ok':
                continue
            auto = data.get('auto_block', {})
            cond = data.get('conditional', {})
            rows.append([f'{h} {name}', number(data.get('spa', {}).get('consistent')),
                         number(cond.get('spa', {}).get('consistent')), number(auto.get('block_len')),
                         number(auto.get('spa', {}).get('consistent')), number(data.get('rc')),
                         number(auto.get('rc'))])
    table(directory / 'T15.tex', ['Skill family', 'SPA (10-day block)', 'SPA, benchmark fixed',
                                  'Auto block (days)', 'SPA (auto block)', 'RC (10-day)', 'RC (auto block)'], rows,
          'Skill vs the count-matched (random_gross/mid) and volatility-matched (random_vol_*) benchmarks. The first '
          'column redraws the random repeat per fold in every bootstrap draw; the fixed column conditions on its mean. '
          'Auto block: Politis-White with the Patton-Politis-White correction.')

    from cryptolab.research.review_render import review_tables
    review_tables(results, directory)
