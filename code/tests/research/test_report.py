"""Small synthetic metric/rendering checks; no real market data, training, or network."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cryptolab.research.report_data import robustness
from cryptolab.research.report_metrics import (additive_drawdown, auc_day_bootstrap, curve_data, daily_returns,
    exit_breakdown, prediction_metrics, prediction_summary, random_comparison, sharpe_metrics,
    threshold_stability)
from cryptolab.research.report_shap import attribution_summary, shap_contributions
from cryptolab.research.report_tables import number, numeric_macros, shap_scope, write_macros, write_tables
from cryptolab.research.stats import fee_column


def test_auc_brier_ece_and_unlabeled_rows():
    frame = pd.DataFrame({'label': [0., 0., 1., 1., np.nan], 'probability': [.1, .4, .35, .8, .99]})
    result = prediction_metrics(frame)
    assert result['auc'] == pytest.approx(.75)
    assert result['brier'] == pytest.approx(.158125)
    assert result['ece'] == pytest.approx(.3375)
    assert result['n_scored'] == 5 and result['n_labeled'] == 4
    single = prediction_metrics(pd.DataFrame({'label': [1., 1.], 'probability': [.2, .8]}))
    assert single['status'] == 'single_class' and single['auc'] is None
    with pytest.raises(ValueError):
        prediction_metrics(pd.DataFrame({'label': [1.], 'probability': [2.]}))


def test_auc_month_mean_and_sample_sd_are_not_trade_weighted():
    parts = {'2024-01': pd.DataFrame({'label': [0., 1.], 'probability': [.1, .9]}),
             '2024-02': pd.DataFrame({'label': [0., 1.], 'probability': [.9, .1]})}
    result = prediction_summary(parts)
    assert result['month_auc_mean'] == .5
    assert result['month_auc_sd'] == pytest.approx(np.sqrt(.5))
    assert result['n_auc_months'] == 2


def test_daily_pnl_adds_overlapping_trades_and_drawdown_starts_at_zero():
    days = pd.date_range('2024-01-01', periods=4, tz='UTC')
    trades = pd.DataFrame({'entry_time': [days[0], days[0] + pd.Timedelta(hours=2), days[2]],
                           'net': [-.1, -.2, .2]})
    daily = daily_returns(trades, 'net', days)
    np.testing.assert_allclose(daily, [-.3, 0., .2, 0.])
    assert additive_drawdown(daily) == pytest.approx(.3)
    np.testing.assert_allclose(daily_returns(trades, 'net', days[1:]), [0., .2, 0.])


def test_regime_liquidity_and_delisting_splits():
    days = pd.date_range('2024-01-01', periods=9, tz='UTC')
    btc = pd.Series(np.arange(9, dtype=float) / 100, index=days)
    trades = pd.DataFrame({'entry_time': days, 'pair': ['BTCUSDT', 'ETHUSDT', 'MATICUSDT'] * 3,
                           'gross_ret': .01, 'mid_ret': .011, fee_column(.001): .008})
    result = robustness(trades, btc, days)
    assert {k: v['n_trades'] for k, v in result['regime'].items()} == {'bear': 3, 'side': 3, 'bull': 3}
    assert result['regime_cutoffs'] == pytest.approx([.02666666667, .05333333333])
    assert result['liquidity']['high']['n_trades'] == 9
    assert result['delisted']['with']['n_trades'] == 9
    assert result['delisted']['without']['n_trades'] == 6
    assert result['per_pair']['MATICUSDT']['net10_mean'] == .008


def test_random_comparison_weights_folds_by_actual_trade_counts():
    trades = pd.DataFrame({'fold': ['a', 'b', 'b', 'b'], 'gross_ret': [.1, .2, .2, .2],
                           'mid_ret': [.11, .21, .21, .21]})
    random = pd.DataFrame({'fold': ['a', 'a', 'b', 'b'], 'mean_gross_ret': [0., .1, .1, .2],
                           'mean_mid_ret': [.01, .11, .11, .21]})
    result = random_comparison(trades, random)
    assert result['gross']['excess'] == pytest.approx(.05)
    assert result['gross']['monthly']['a']['percentile'] == 75


def test_macro_format_and_exact_csname_convention(tmp_path):
    result = {'horizons': {'h24': {'models': {'lgbm': {'trading': {'n_trades': 12345,
               'fees': {'net10': {'mean': .001234, 'win_rate': .51234}}},
               'prediction': {'test': {'pooled': {'auc': .67891}}}}}}}}
    macros = numeric_macros(result)
    assert macros['h24.lgbm.net10.mean'] == '0.123'
    assert macros['h24.lgbm.net10.win_rate'] == '51.2'
    assert macros['h24.lgbm.n_trades'] == '12345'
    assert macros['h24.lgbm.prediction.test.pooled.auc'] == '0.679'
    assert number(None) == '--' and number(float('nan')) == '--'
    assert number(.00000123) == '0.00000123'
    assert number(1.2198e-141) == '1.22e-141'
    target = tmp_path / 'macros.tex'
    write_macros(result, target)
    assert r'\expandafter\def\csname r@h24.lgbm.net10.mean\endcsname{0.123}' in target.read_text()
    assert r'\newcommand' not in target.read_text()


def test_shap_prefers_treeexplainer_and_falls_back_to_native(monkeypatch):
    x = pd.DataFrame({'a': [1., 2.], 'b': [3., 4.]})
    class Booster:
        def predict(self, frame, *, pred_contrib, num_iteration):
            assert pred_contrib and num_iteration == 7
            return np.array([[.1, .2, 99.], [.3, .4, 99.]])
    class Explainer:
        def __init__(self, booster):
            pass
        def shap_values(self, frame):
            return np.ones(frame.shape)
    monkeypatch.setitem(sys.modules, 'shap', SimpleNamespace(TreeExplainer=Explainer))
    values, method, reason = shap_contributions(Booster(), x, 7)
    assert method == 'shap.TreeExplainer' and reason is None
    np.testing.assert_array_equal(values, np.ones((2, 2)))
    monkeypatch.setitem(sys.modules, 'shap', None)
    values, method, reason = shap_contributions(Booster(), x, 7)
    assert method == 'LightGBM pred_contrib' and reason
    np.testing.assert_allclose(values, [[.1, .2], [.3, .4]])


def test_shap_stability_and_no_invented_dsr():
    result = attribution_summary({'a': {'x': 2., 'y': 1.}, 'b': {'x': 4., 'y': 2.}})
    assert result['top_features'][0]['feature'] == 'x'
    assert result['top_features'][0]['mean_abs_shap'] == 3.
    assert result['rank_correlation_mean'] == pytest.approx(1.)
    sharpe = sharpe_metrics(pd.Series([.01, -.02, .03, -.01, .02]), None)
    assert sharpe['dsr']['status'] == 'unavailable' and 0 <= sharpe['psr'] <= 1


def test_curve_random_bands_are_exact_fold_totals():
    col = fee_column(0.)
    trades = pd.DataFrame({'fold': ['a', 'b'], col: [.1, .2]})
    random = pd.DataFrame({'fold': ['a', 'a', 'b', 'b'], 'repeat': [0, 1, 0, 1],
                           'n_trades': [1, 1, 1, 1], col: [0., .2, .1, .3]})
    result = curve_data(trades, random, ['a', 'b'])['net0']
    assert result['model'] == pytest.approx([.1, .3])
    assert result['random_p50'] == pytest.approx([.1, .3])


def test_all_tables_and_figures_render_from_json_only(tmp_path):
    from cryptolab.research.report_render import render_report
    # No parquet files, candles or model needed by the renderer.
    feature = {'feature': 'return_1h', 'mean_abs_shap': .2, 'fold_sd': .01,
               'mean_rank': 1., 'top15_fraction': 1.}
    model = {'trading': {'n_trades': 2, 'n_pairs': 1, 'fees': {
        'net0': {'mean': .01, 'win_rate': .5, 'profit_factor': 2., 'max_drawdown': .01},
        'net10': {'mean': .008, 'win_rate': .5, 'profit_factor': 1.8, 'max_drawdown': .012}}},
        'prediction': {'test': {'pooled': {'auc': .75, 'brier': .15, 'ece': .2, 'n_scored': 3, 'n_labeled': 2},
                                'monthly': {'2024-01': {'auc': .75}}, 'month_auc_mean': .75},
                       'val': {'pooled': {'auc': .8}}},
        'skill': {'gross': {'monthly': {'2024-01': {'percentile': 80.}}}},
        'break_even': {'cost': .005, 'ci': [.001, .008], 'status': 'crossing'},
        'curves': {'months': ['2024-01'], 'net0': {'model': [.02], 'random_p05': [-.01],
                    'random_p50': [0.], 'random_p95': [.01]}, 'net10': {'model': [.016]}}}
    model.update(exit_types={'status': 'ok', 'n_trades': 2, 'types': {
                     'tp': {'count': 1, 'share': .5, 'status': 'ok', 'mean_gross': .01, 'mean_net10': .008},
                     'sl': {'count': 1, 'share': .5, 'status': 'ok', 'mean_gross': -.02, 'mean_net10': -.021},
                     'timeout': {'count': 0, 'share': 0., 'status': 'no_trades', 'mean_gross': None, 'mean_net10': None}}},
                 threshold_stability={'status': 'ok', 'folds_with_rate': 1, 'rate_counts': {'0.05': 1},
                     'ambiguous_months': ['2024-02'], 'unmatched_months': [], 'changes': 0, 'pairs_compared': 1},
                 auc_ci={'status': 'ok', 'auc': .75, 'ci95': [.7, .8], 'p_auc_le_half': .01, 'n_days': 2})
    results = {'settings': {'months': ['2024-01'], 'fees_per_side': [0., .001]},
               'sample': {'n_pairs': 1, 'n_bars': 20},
               'horizons': {'h24': {'models': {'lgbm': model}}},
               'shap': {'status': 'ok', 'n_folds': 6, 'top_features': [feature]}}
    source = tmp_path / 'results.json'
    source.write_text(json.dumps(results))
    render_report(source, tmp_path / 'out')
    out = tmp_path / 'out'
    assert (out / 'macros.tex').exists()
    for i in range(1, 15):
        text = (out / 'tables' / f'T{i}.tex').read_text()
        assert r'\toprule' in text and r'\bottomrule' in text
    assert 'Pairs traded' in (out / 'tables/T1.tex').read_text()
    assert 'sl & 1 & 50 & -2 & -2.1' in (out / 'tables/T12.tex').read_text()   # shares and means in percent
    assert '0.05:1' in (out / 'tables/T13.tex').read_text()
    assert '0.75' in (out / 'tables/T14.tex').read_text()
    assert 'return\\_1h' in (out / 'tables/T7.tex').read_text()
    for i in range(1, 6):
        path = out / 'figs' / f'F{i}.pdf'
        assert path.read_bytes().startswith(b'%PDF')
        assert path.stat().st_size > 1000


def test_exit_breakdown_counts_shares_and_conditional_means():
    trades = pd.DataFrame({'exit_reason': ['tp', 'sl', 'sl', 'timeout', 'delisted'],
                           'gross_ret': [.10, -.02, -.04, .01, -.5],
                           fee_column(.001): [.09, -.03, -.05, .0, -.51]})
    out = exit_breakdown(trades)
    assert out['n_trades'] == 5
    assert out['types']['tp']['count'] == 1 and out['types']['tp']['share'] == pytest.approx(.2)
    assert out['types']['sl']['count'] == 2 and out['types']['sl']['share'] == pytest.approx(.4)
    assert out['types']['sl']['mean_gross'] == pytest.approx(-.03)
    assert out['types']['sl']['mean_net10'] == pytest.approx(-.04)
    assert out['types']['timeout']['mean_net10'] == pytest.approx(0.)
    assert out['types']['delisted']['count'] == 1
    assert list(out['types'])[:3] == ['tp', 'sl', 'timeout']   # canonical order, others appended
    one = exit_breakdown(trades.iloc[:1])
    assert one['types']['sl'] == {'count': 0, 'share': 0., 'status': 'no_trades',
                                  'mean_gross': None, 'mean_net10': None}
    assert exit_breakdown(trades.iloc[:0])['status'] == 'unavailable'


def test_threshold_rate_mapping_recovers_every_grid_rate_and_flags_ties():
    from cryptolab.research.walkforward import SIGNAL_RATES
    rng = np.random.default_rng(0)
    probs = rng.random(4000)                              # continuous scores: no ties
    stored = pd.DataFrame({'probability': probs.astype('float32')})   # validation parquet is float32
    months = [f'2024-{i:02d}' for i in range(1, len(SIGNAL_RATES) + 1)]
    manifests = {m: {'threshold': float(np.quantile(probs, 1 - r))} for m, r in zip(months, SIGNAL_RATES)}
    result = threshold_stability(manifests, {m: stored for m in months}, months)
    assert [result['per_fold'][m]['rate'] for m in months] == list(SIGNAL_RATES)
    assert sum(result['rate_counts'].values()) == len(SIGNAL_RATES)
    assert result['changes'] == len(months) - 1 and result['pairs_compared'] == len(months) - 1
    assert result['per_fold'][months[0]]['realized_rate'] == pytest.approx(SIGNAL_RATES[0], abs=.003)


def test_threshold_stability_changes_ambiguous_ties_and_missing_folds():
    # Two top scores tie at 0.9, so quantiles for 0.005 and 0.01 are both 0.9 (a tie); the others are distinct.
    probs = np.r_[np.linspace(0., .4, 98), [.9, .9]]
    stored = pd.DataFrame({'probability': probs.astype('float32')})
    manifests = {'a': {'threshold': float(np.quantile(probs, .95))},   # rate 0.05, unique
                 'b': {'threshold': .9},                                # tied: 0.005 and 0.01
                 'c': {'threshold': .5}}                                # on no grid quantile
    result = threshold_stability(manifests, {m: stored for m in 'abc'}, ['a', 'b', 'c', 'd'])
    assert result['per_fold']['a']['rate'] == .05
    assert result['per_fold']['b']['status'] == 'ambiguous' and result['per_fold']['b']['rate'] is None
    assert result['per_fold']['b']['matched_rates'] == [.005, .01]
    assert result['per_fold']['c']['status'] == 'unmatched'
    assert result['per_fold']['d']['status'] == 'unavailable'
    assert result['rate_counts']['0.05'] == 1 and sum(result['rate_counts'].values()) == 1
    assert result['ambiguous_months'] == ['b'] and result['unmatched_months'] == ['c']
    assert result['changes'] == 1 and result['pairs_compared'] == 1   # only a->b has rates on both sides


def test_auc_day_bootstrap_covers_true_auc_and_pvalue_behaves():
    rng = np.random.default_rng(1)
    days = pd.date_range('2024-01-01', periods=400, freq='D', tz='UTC')
    time = np.repeat(days, 40)
    label = rng.integers(0, 2, len(time)).astype(float)
    # Scores = label * d + N(0,1): population AUC is Phi(d / sqrt(2)).
    separated = pd.DataFrame({'time': time, 'label': label,
                              'probability': label * 1.0 + rng.standard_normal(len(time))})
    true_auc = 0.7602   # Phi(1/sqrt(2))
    result = auc_day_bootstrap(separated, n_boot=300, seed=7)
    assert result['status'] == 'ok' and result['n_days'] == 400
    # The sample AUC sits within sampling error (about 0.004 SE) of the true AUC; the percentile CI
    # must contain the point estimate. Coverage of the true AUC is not asserted for a single draw.
    assert abs(result['auc'] - true_auc) < .02
    assert result['ci95'][0] <= result['auc'] <= result['ci95'][1]
    assert result['p_auc_le_half'] < .01
    null = separated.assign(probability=rng.standard_normal(len(time)))   # no signal: true AUC 0.5
    null_result = auc_day_bootstrap(null, n_boot=300, seed=7)
    assert abs(null_result['auc'] - .5) < .02
    assert null_result['ci95'][0] <= null_result['auc'] <= null_result['ci95'][1]
    assert .1 < null_result['p_auc_le_half'] < .9
    perfect = separated.assign(probability=label + 0.01 * rng.random(len(time)))
    perfect_result = auc_day_bootstrap(perfect, n_boot=100, seed=7)
    assert perfect_result['auc'] == pytest.approx(1.) and perfect_result['ci95'] == pytest.approx([1., 1.])
    assert perfect_result['p_auc_le_half'] == 0.
    assert auc_day_bootstrap(separated.iloc[:0], n_boot=10)['status'] == 'unavailable'
    single = separated.assign(label=1.)
    assert auc_day_bootstrap(single, n_boot=10)['status'] == 'unavailable'


def test_shap_scope_reports_folds_and_rows_from_verified_folds():
    assert shap_scope({'rows_per_fold': {'2024-01': 512, '2024-07': 512}, 'folds_used': ['2024-01', '2024-07']}) \
        == '2 folds x 512 rows (2024-01, 2024-07)'
    assert shap_scope({'rows_per_fold': {'a': 512, 'b': 300}, 'folds_used': ['a', 'b']}) == '2 folds, 300-512 rows each (a, b)'
    assert shap_scope({'status': 'unavailable'}) == 'no verified folds'


def test_auc_day_block_bootstrap_matches_iid_day_bootstrap_on_iid_data():
    """Block length 1 is the iid day bootstrap. On iid days a block-10 bootstrap must not shrink the interval:
    its only (known) shortfall is the small-sample factor sqrt(1 - 2b/n), ~0.99 at 500 days."""
    rng = np.random.default_rng(5)
    days = pd.date_range('2024-01-01', periods=500, freq='D', tz='UTC')
    time = np.repeat(days, 8)
    label = rng.integers(0, 2, len(time)).astype(float)
    frame = pd.DataFrame({'time': time, 'label': label, 'probability': .5 * label + rng.standard_normal(len(time))})
    width = lambda r: r['ci95'][1] - r['ci95'][0]
    iid = auc_day_bootstrap(frame, block_len=1, n_boot=400, seed=11)
    block = auc_day_bootstrap(frame, block_len=10, n_boot=400, seed=12)
    assert iid['n_valid'] == block['n_valid'] == 400
    assert abs(width(block) / width(iid) - 1) < .15
