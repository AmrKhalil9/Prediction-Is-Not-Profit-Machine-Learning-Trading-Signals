"""Regression tests through report inference, using synthetic observations only."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import skew, kurtosis

from cryptolab.backtest import BacktestConfig, run_backtest
from cryptolab.research.report_metrics import daily_returns, inference, sharpe_metrics
from cryptolab.research.report_review import daily_skill, protocol_trials, execution_ids
from cryptolab.research.stats import deflated_sharpe


def test_report_skill_positive_and_negative_sign():
    days = pd.date_range('2024-01-01', periods=600, tz='UTC')
    noise = np.random.default_rng(31).normal(0, .001, len(days))
    random = pd.DataFrame({'fold': ['a'], 'mean_gross_ret': [.002]})
    for edge, upper in [(.001, True), (-.001, False)]:
        trades = pd.DataFrame({'fold': 'a', 'entry_time': days,
                               'gross_ret': .002 + edge + noise})
        series = daily_skill(trades, random, 'gross', days)
        p = inference(pd.DataFrame({'model': series}), 199, 10, 2)['spa']['consistent']
        assert p < .05 if upper else p > .5


def test_reference_entry_day_sum_zero_fill_and_negative_cash_family():
    days = pd.date_range('2024-01-01', periods=90, tz='UTC')
    trades = pd.DataFrame({'entry_time': [days[0], days[0], days[2]],
                           'exit_time': [days[8], days[9], days[10]], 'net': [-.01, -.02, -.03]})
    x = daily_returns(trades, 'net', days)
    assert x.iloc[0] == pytest.approx(-.03) and x.iloc[1] == 0
    assert x.iloc[2] == pytest.approx(-.03) and x.iloc[8] == 0
    result = inference(pd.DataFrame({'a': x, 'b': 2*x}), 99, 10, 1)
    assert result['spa']['consistent'] == 1
    assert result['rc'] == 1


def test_protocol_dsr_matches_reference_estimator():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(rng.normal(.001, .02, (200, 60)))
    context = protocol_trials(frame)
    ratios = frame.mean().to_numpy() / frame.std(ddof=1).to_numpy()
    assert context['n_trials'] == 420
    assert context['sr_variance'] == pytest.approx(np.var(ratios, ddof=1))
    x = frame[0]
    expected = deflated_sharpe(ratios[0], 420, np.var(ratios, ddof=1), len(x),
                              float(skew(x)), float(kurtosis(x, fisher=False)))
    assert sharpe_metrics(x, context)['dsr']['value'] == pytest.approx(expected)


def test_execution_identity_is_not_equal_count():
    a = pd.DataFrame({'pair': ['BTCUSDT'], 'signal_time': ['2024-01-01']})
    b = a.assign(signal_time='2024-01-02')
    assert len(a) == len(b)
    assert execution_ids(a) != execution_ids(b)


def test_saturated_long_horizon_gives_equal_counts_with_distinct_trades():
    """Bug 4: equal trade totals arise from capacity saturation, not shared signals."""
    times = pd.date_range('2024-01-01', periods=200, freq='h', tz='UTC')
    flat = pd.DataFrame({'open': 1., 'high': 1., 'low': 1., 'close': 1.}, index=times)
    pairs = [f'P{i}USDT' for i in range(6)]
    candles = {p: flat for p in pairs}
    cfg = BacktestConfig(tp=.15, sl=.10, horizon=48, max_concurrent=2)
    fired = []
    for chosen in (pairs[:3], pairs[3:]):
        signals = pd.DataFrame([(p, t) for t in times[:150] for p in chosen], columns=['pair', 'time'])
        trades, metrics = run_backtest(candles, signals, cfg)
        skips = metrics['skips']
        assert skips['pair_open'] > 0 and skips['max_concurrent'] > 0
        assert len(trades) + sum(skips.values()) == len(signals)
        fired.append(trades)
    assert len(fired[0]) == len(fired[1])
    assert set(execution_ids(fired[0])).isdisjoint(execution_ids(fired[1]))


def test_review_runs_without_variants_reports_not_run(tmp_path):
    from cryptolab.research.review_runs import VARIANTS, summarize
    result = summarize(tmp_path, ['2024-01'], n_boot=9)
    assert result['additional_trials'] == 0 and result['status'] == 'partial'
    assert result['not_run'] == sorted(VARIANTS)
    assert VARIANTS['lgbm_search'][3] == 30 * 10 * 5


def test_tiny_macro_values_keep_magnitude():
    from cryptolab.research.report_tables import macro_number
    assert macro_number(1.2198e-141) == r'\ensuremath{1.22\times10^{-141}}'
    assert macro_number(-2.33e-5, 100) == '-0.00233'
    assert macro_number(0) == '0' and macro_number(7) == '7'


def test_reference_parity_detects_match_and_mismatch(tmp_path):
    import json
    from cryptolab.research.report_review import reference_parity
    spa = {'consistent': 1., 'lower': 1., 'upper': 1.}
    path = tmp_path / 'wf_1h_stats.json'
    path.write_text(json.dumps({'profit_vs_cash': {'spa': spa}, 'skill_vs_random': {'spa': spa}}))
    result = {'horizons': {'h24': {'inference': {'cash': {'spa': spa}, 'random_gross': {'spa': spa}}}}}
    assert reference_parity(result, path)['status'] == 'numerically_verified'
    result['horizons']['h24']['inference']['random_gross']['spa'] = {**spa, 'lower': .5}
    assert reference_parity(result, path)['status'] == 'not_verified'
    assert reference_parity(result, tmp_path / 'missing.json')['status'] == 'unavailable'


def test_rule_baselines_each_add_five_fees_per_horizon():
    frame = pd.DataFrame(np.random.default_rng(5).normal(0, .01, (50, 4)))
    assert protocol_trials(frame)['n_trials'] == 420             # momentum only (reference generalization)
    assert protocol_trials(frame, rules=2)['n_trials'] == 440    # momentum + EMA/RSI


def test_skill_family_pools_learners_and_needs_two(tmp_path):
    from cryptolab.research.review_runs import skill_family
    calendar = pd.date_range('2024-01-01', periods=120, freq='D', tz='UTC')
    rng = np.random.default_rng(8)
    noise = {f'v.m{i}': pd.Series(rng.normal(0, .01, 120), index=calendar) for i in range(3)}
    assert skill_family(tmp_path, ['2024-01'], calendar, dict(list(noise.items())[:1]), 99, 1)['status'] == 'unavailable'
    pooled = skill_family(tmp_path, ['2024-01'], calendar, noise, 199, 1)
    assert pooled['n_candidates'] == 3 and sorted(pooled['candidates']) == sorted(noise)
    strong = {**noise, 'v.good': pd.Series(rng.normal(.01, .01, 120), index=calendar)}
    assert skill_family(tmp_path, ['2024-01'], calendar, strong, 199, 1)['spa']['consistent'] < .05
