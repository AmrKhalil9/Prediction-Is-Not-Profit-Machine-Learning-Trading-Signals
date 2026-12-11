"""One-command, offline F1 results package. Run offline on CPU."""
from __future__ import annotations

import os
# Set before numerical imports; process workers each get one native CPU thread.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cryptolab.research.baselines import FEE_GRID
from cryptolab.research.report_data import concat, file_record, load_book, load_btc, read_run, robustness
from cryptolab.research.report_metrics import (auc_day_bootstrap, curve_data, daily_returns, exit_breakdown,
    fee_key, inference, prediction_summary, random_comparison, random_summary, sharpe_metrics,
    threshold_stability, trading_metrics, unavailable)
from cryptolab.research.stats import break_even_cost, fee_column
from cryptolab.research.report_review import (daily_skill, finalize_sharpes, protocol_trials, skill_benchmark,
                                              skip_diagnostics)

HORIZONS = (6, 24, 96, 480)
MODELS = ('lgbm', 'logreg')
RULES = ('momentum', 'ema_rsi')   # rule baselines: in the cash SPA family and the trial count


def clean_json(value):
    """Strict JSON: nonfinite numbers become null; their enclosing metric carries status."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def evaluate_trades(trades, calendar, months, btc, ledger, n_boot, seed):
    if trades.empty:
        return {'trading': trading_metrics(trades, calendar, months),
                'break_even': unavailable('no trades'), 'sharpe10': unavailable('no trades'),
                'robustness': unavailable('no trades')}
    return {'trading': trading_metrics(trades, calendar, months),
            'break_even': break_even_cost(trades, n_boot=n_boot, block_len=5, seed=seed),
            'sharpe10': sharpe_metrics(daily_returns(trades, fee_column(.001), calendar), ledger),
            'robustness': robustness(trades, btc, calendar)}


def analyze_job(job: tuple) -> dict:
    root, data_root, horizon, model, months, n_boot, seed, ledger = job
    with threadpool_limits(limits=1):
        run = read_run(root, horizon, model, months)
        parts = run['parts']
        # Primary book = continuous execution when produced (research.continuous), else independent months.
        book = load_book(Path(root) / f'wf_h{horizon}', model, months, run)
        trades, random = book['trades'], book['random']
        btc, btc_info = load_btc(data_root)
        end = (pd.Period(months[-1], freq='M') + 1).start_time.tz_localize('UTC') - pd.Timedelta(days=1)
        calendar = pd.date_range(pd.Timestamp(months[0], tz='UTC'), end.floor('D'), freq='D')
        summary = evaluate_trades(trades, calendar, months, btc, ledger, n_boot, seed)
        summary.update(status=run['status'], issues=run['issues'] + book['issues'], execution_mode=book['mode'],
                       prediction={'test': prediction_summary(parts['test_preds']),
                                   'val': prediction_summary(parts['val_preds'])},
                       skill=random_comparison(trades, random),
                       random=random_summary(random), calendar=[str(calendar[0]), str(calendar[-1])])
        if not trades.empty:
            summary['curves'] = curve_data(trades, random, months)
        else:
            summary['curves'] = unavailable('no trades')
        summary['random_vol'] = random_summary(book['random_volmatched'])
        summary['skill_vol'] = random_comparison(trades, book['random_volmatched'])
        if book['mode'] == 'continuous':
            summary['continuity'] = {k: book['summary'][k] for k in ('policy', 'signal_source', 'n_signals', 'execution',
                                                                      'vs_independent_months')}
            summary['monthly_book'] = {
                'label': 'independent monthly books (positions reset each month); secondary to the continuous book',
                'trading': trading_metrics(book['monthly_trades'], calendar, months),
                'break_even': break_even_cost(book['monthly_trades'], n_boot=n_boot, block_len=5, seed=seed)
                if len(book['monthly_trades']) else unavailable('no trades'),
                'skill': random_comparison(book['monthly_trades'], book['monthly_random'])}
        summary['exit_types'] = exit_breakdown(trades)
        summary['threshold_stability'] = threshold_stability(run['manifests'], parts['val_preds'], months)
        summary['auc_ci'] = auc_day_bootstrap(concat(parts['test_preds']), seed=seed)
        summary['execution'] = skip_diagnostics(run, data_root, horizon, model)
        from cryptolab.research.review_analysis import analyze_review
        summary['post_review'] = analyze_review(run, data_root, calendar)
        cash, skill, skill_vol, skill_bench = {}, {}, {}, {}
        if run['status'] == 'complete':
            for fee in FEE_GRID:
                cash[f'h{horizon}.{model}.{fee_key(fee)}'] = daily_returns(trades, fee_column(fee), calendar)
            for kind in ('gross', 'mid'):
                skill[kind] = daily_skill(trades, random, kind, calendar)
                bench = skill_benchmark(trades, random, kind, calendar)
                skill_bench[kind] = bench
                summary['skill'].setdefault(kind, {})['inference'] = inference(
                    pd.DataFrame({model: skill[kind]}), n_boot, 10, 2,
                    benchmark={model: bench} if bench else None, auto_block=True)
                if len(book['random_volmatched']):
                    skill_vol[kind] = daily_skill(trades, book['random_volmatched'], kind, calendar)
                    bench = skill_benchmark(trades, book['random_volmatched'], kind, calendar)
                    skill_bench['vol_' + kind] = bench
                    summary['skill_vol'].setdefault(kind, {})['inference'] = inference(
                        pd.DataFrame({model: skill_vol[kind]}), n_boot, 10, 2,
                        benchmark={model: bench} if bench else None, auto_block=True)
        baselines = {}
        for name in RULES + ('buy_hold',):
            continuous_rule = book['mode'] == 'continuous' and name in RULES
            table = book[name] if continuous_rule else concat(parts[name])
            entry = evaluate_trades(table, calendar, months, btc, ledger, n_boot, seed)
            entry['status'] = 'complete' if continuous_rule or len(parts[name]) == len(months) else 'incomplete'
            entry['execution_mode'] = 'continuous' if continuous_rule else 'monthly_independent'
            if continuous_rule:
                entry['monthly_book'] = {'trading': trading_metrics(concat(parts[name]), calendar, months)}
            entry['unavailable_metrics'] = ['prediction_skill_no_saved_probabilities',
                                            'random_skill_no_baseline_count_matched_repeats']
            if name in RULES and entry['status'] == 'complete':
                entry['cash_series'] = {f'h{horizon}.{name}.{fee_key(f)}': daily_returns(table, fee_column(f), calendar)
                                        for f in FEE_GRID}
            # Results must be identical when duplicated under both trained models.
            entry['signature'] = int(pd.util.hash_pandas_object(
                table.drop(columns=['model'], errors='ignore'), index=False).sum()) if not table.empty else 0
            baselines[name] = entry
        trial_slots = max([len(m.get('selection', [])) for m in run['manifests'].values()] or [0])
        summary['observed_threshold_slots'] = trial_slots
        return {'horizon': horizon, 'model': model, 'summary': summary, 'cash': cash, 'skill': skill,
                'skill_vol': skill_vol, 'skill_bench': skill_bench,
                'baselines': baselines, 'sources': run['sources'] + book['sources'], 'btc_source': btc_info}


def sample_inventory(data_root: Path) -> dict:
    files = sorted(f for f in (data_root / 'parquet').glob('*USDT.parquet'))   # trading pairs only (skip e.g. Fear & Greed)
    if not files:
        return unavailable('raw candle parquet unavailable')
    pairs = {}
    for path in files:
        ts = pd.to_datetime(pd.read_parquet(path, columns=['ts']).ts, utc=True)
        pairs[path.stem] = {'n_bars': len(ts), 'start': str(ts.min()), 'end': str(ts.max())}
    return {'status': 'ok', 'n_pairs': len(pairs), 'n_bars': sum(p['n_bars'] for p in pairs.values()), 'pairs': pairs}


def provenance(root: Path) -> dict:
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    packages = {}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'pyarrow', 'matplotlib', 'shap'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    reference = root / 'f1_stats.py'
    return {'git_commit': commit, 'git_dirty': dirty, 'packages': packages,
            'code': [file_record(p) for p in sorted((repo / 'cryptolab/research').glob('*.py'))],
            'protocol': (file_record(repo / 'docs/RESEARCH_F1_PROTOCOL.md') if (repo / 'docs/RESEARCH_F1_PROTOCOL.md').exists() else unavailable('protocol file not shipped')),
            'reference_script': file_record(reference) if reference.exists() else unavailable('f1_stats.py missing'),
            'reference_definition_parity': {'status': 'definitions_aligned_not_numerically_verified',
                'source': (file_record(repo / 'docs/reference_f1_stats.py') if (repo / 'docs/reference_f1_stats.py').exists() else unavailable('reference script not shipped'))}}


def build_report(args) -> dict:
    root, data_root = args.root, args.data_root
    months = [str(m) for m in pd.period_range(args.first_month, args.last_month, freq='M')]
    ledger = None
    result = {'schema': 1, 'status': 'ok', 'settings': {'n_boot': args.n_boot, 'seed': args.seed,
              'workers': args.workers, 'months': months, 'fees_per_side': list(FEE_GRID)},
              'provenance': provenance(root), 'sample': sample_inventory(data_root), 'horizons': {},
              'definitions': {
                  'daily_pnl': 'sum of unit-stake trade returns on UTC entry date, idle days zero; not capital-normalized',
                  'drawdown': 'absolute peak-to-trough decline in additive unit-stake P&L, initial zero included',
                  'turnover': 'two one-way unit stakes per completed trade; NAV turnover unavailable',
                  'execution': 'continuous: all test-month signals replayed in time order through ONE backtest state '
                               '(max 10 concurrent, one position per pair, same costs and delisting policy; research.continuous); '
                               'monthly_book = independent months with empty state each month (secondary)',
                  'skill_inference': 'daily sum of trade return minus fold random mean; positive=model better; fixed 10-day mean block '
                                     'plus Politis-White/PPW automatic block (auto_block); every bootstrap draw also redraws the random repeat per fold '
                                     '(benchmark uncertainty propagated; the fixed-benchmark p-values are kept as `conditional`)',
                  'vol_matched_random': 'random entries only from bars in the ATR% decile mix of the executed entries (deciles from the fold test-month bars, '
                                        'same pairs as far as possible), 1000 repeats, same exits/costs; second skill benchmark (skill_vol / random_vol_*)',
                  'cash_inference': 'daily entry-attributed summed P&L vs zero; block length 10 days',
                  'families': 'selected-threshold ML plus momentum and EMA/RSI x fees; threshold-wide paths unavailable',
                  'prediction': 'pooled labeled test rows; monthly AUC sample sd; validation overlaps across folds',
                  'random_curves': 'cumulative fold totals with repeat indices paired across independently seeded folds',
                  'break_even': 'per-side fee from mean gross, day-block percentile CI; gross includes slippage',
                  'exit_types': 'model trades by recorded exit_reason; shares of trades; means at 10 bps per side; random has means only',
                  'threshold_stability': 'chosen threshold matched to the SIGNAL_RATES grid via quantiles of saved validation scores; ties are ambiguous',
                  'auc_ci': 'pooled labeled test AUC; UTC day-block stationary bootstrap (mean block 10 days, 1000 draws, fixed seed); p = share of bootstrap AUC <= 0.5'},
              'limitations': ['No random trade timestamps: daily random drawdown/SPA and subgroup random metrics unavailable.',
                             'No full threshold-trial return paths: cash SPA/RC is selected-threshold family only.',
                             'SELL-exit variants and original gates are not present in these input folders.']}
    jobs = [(root, data_root, h, m, months, args.n_boot, args.seed + h + i, ledger)
            for h in HORIZONS for i, m in enumerate(MODELS)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        outputs = list(executor.map(analyze_job, jobs))
    sources, all_cash, minimum_trials = {}, {}, 0
    for h in HORIZONS:
        group = [v for v in outputs if v['horizon'] == h]
        item = {'models': {}, 'baselines': {}, 'inference': {}, 'status': 'complete'}
        cash = {}
        for output in group:
            model, summary = output['model'], output['summary']
            item['models'][model] = summary
            item['baselines']['random_' + model] = summary['random']
            item['baselines']['random_vol_' + model] = summary['random_vol']
            cash.update(output['cash'])
            minimum_trials += summary['observed_threshold_slots'] * len(FEE_GRID)
            sources.update({s['path']: s for s in output['sources']})
            btc = output['btc_source'].get('source')
            if btc:
                sources[btc['path']] = btc
            if summary['status'] != 'complete':
                item['status'] = 'incomplete'
        for name in RULES + ('buy_hold',):
            entries = [v['baselines'][name] for v in group]
            if len({v['signature'] for v in entries}) != 1:
                item['baselines'][name] = unavailable('duplicated baseline artifacts disagree across model folders')
                item['status'] = 'incomplete'
                continue
            entry = entries[0]
            cash.update(entry.pop('cash_series', {}))
            entry.pop('signature', None)
            item['baselines'][name] = entry
        item['inference']['cash'] = inference(pd.DataFrame(cash), args.n_boot, 10, 1, auto_block=True)
        item['inference']['cash']['coverage'] = 'selected thresholds only; not full protocol search family'
        for kind in ('gross', 'mid'):
            frame = pd.DataFrame({v['model']: v['skill'].get(kind, pd.Series(dtype=float)) for v in group})
            bench = {v['model']: v['skill_bench'][kind] for v in group if v['skill_bench'].get(kind)}
            item['inference']['random_' + kind] = inference(frame, args.n_boot, 10, 2,
                                                            benchmark=bench or None, auto_block=True)
            item['inference']['random_' + kind]['period_unit'] = 'day'
            vframe = pd.DataFrame({v['model']: v['skill_vol'].get(kind, pd.Series(dtype=float)) for v in group})
            vbench = {v['model']: v['skill_bench']['vol_' + kind] for v in group if v['skill_bench'].get('vol_' + kind)}
            item['inference']['random_vol_' + kind] = inference(vframe, args.n_boot, 10, 2,
                                                                benchmark=vbench or None, auto_block=True)
        result['horizons'][f'h{h}'] = item
        all_cash.update(cash)
    result['cash_all_horizons'] = inference(pd.DataFrame(all_cash), args.n_boot, 10, 1, auto_block=True)
    result['cash_all_horizons']['coverage'] = 'selected ML, momentum and EMA/RSI x fees x horizons, not all threshold trials'
    result['trial_accounting'] = protocol_trials(pd.DataFrame(all_cash), len(MODELS), len(HORIZONS), rules=len(RULES))
    finalize_sharpes(result, all_cash)
    from cryptolab.research.report_review import reference_parity
    parity = result['provenance']['reference_definition_parity']
    parity['numeric'] = reference_parity(result, root / 'wf_1h_stats.json')
    if parity['numeric']['status'] == 'numerically_verified':
        parity['status'] = 'ok'
    from cryptolab.research.review_finalize import finalize_review
    finalize_review(result, root)
    result['sources'] = list(sources.values())
    if args.skip_shap:
        result['shap'] = unavailable('explicit --skip-shap')
    else:
        from cryptolab.research.report_shap import run_shap
        result['shap'] = run_shap(root, data_root, months, args.workers)
    result['status'] = 'partial' if result['limitations'] else 'ok'
    return clean_json(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results_run'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--first-month', default='2024-01')
    parser.add_argument('--last-month', default='2026-09')
    parser.add_argument('--skip-shap', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.n_boot < 2 or args.first_month > args.last_month:
        parser.error('workers must be 1..8, n-boot >=2, and months ordered')
    # Nice is also imposed here if the outer command omitted it; never raise priority.
    if hasattr(os, 'getpriority'):
        priority = os.getpriority(os.PRIO_PROCESS, 0)
        if priority < 10:
            os.nice(10 - priority)
    out = args.out or args.root / 'report'
    out.mkdir(parents=True, exist_ok=True)
    result = build_report(args)
    path = out / 'results.json'
    temporary = out / 'results.json.tmp'
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + '\n')
    temporary.replace(path)
    from cryptolab.research.report_render import render_report
    render_report(path, out)
    print('horizon model    trades   AUC      net10%    c* bps   DSR')
    for h, data in result['horizons'].items():
        for model, data in data['models'].items():
            def fmt(value, factor=1):
                return 'NA' if value is None else f'{factor * value:.3g}'
            t = data['trading']
            auc = data['prediction']['test'].get('pooled', {}).get('auc')
            net = t.get('fees', {}).get('net10', {}).get('mean')
            print(f"{h:7} {model:7} {t.get('n_trades', 0):7} {fmt(auc):8} {fmt(net, 100):9} "
                  f"{fmt(data['break_even'].get('cost'), 10000):8} {fmt(data['sharpe10'].get('dsr', {}).get('value'))}")
    print(f'Status: {result["status"]}; inspect limitations and per-metric status in {path}')


if __name__ == '__main__':
    main()
