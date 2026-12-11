"""Fast synthetic checks; Monte Carlo sizes deliberately bounded for CI."""
import numpy as np
import pandas as pd
import pytest

from cryptolab.backtest import _net_ret
from cryptolab.research.baselines import net_from_gross
from cryptolab.research.stats import (
    bootstrap_ci, break_even_cost, deflated_sharpe, excess_over_random,
    probabilistic_sharpe, reality_check, spa_test, stationary_bootstrap_indices,
)


def test_net_from_gross_is_exact_backtest_formula():
    rng = np.random.default_rng(4)
    for entry, exit_, fee in zip(rng.uniform(1, 100, 100), rng.uniform(1, 100, 100),
                                  rng.uniform(0, .01, 100)):
        gross, net = _net_ret(entry, exit_, fee)
        assert net_from_gross(gross, fee) == net


def test_stationary_bootstrap_reproducible_and_circular():
    a = stationary_bootstrap_indices(30, 4, 10, 9)
    np.testing.assert_array_equal(a, stationary_bootstrap_indices(30, 4, 10, 9))
    assert a.shape == (10, 30) and a.min() >= 0 and a.max() < 30
    assert np.mean(a[:, 1:] == (a[:, :-1] + 1) % 30) > .6
    assert bootstrap_ci(np.ones(20), np.mean, 3, 20, 1) == (1., 1.)
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(0, 2)


def test_psr_dsr_monotonicity():
    assert probabilistic_sharpe(.2, 100) > probabilistic_sharpe(.1, 100)
    assert probabilistic_sharpe(0, 100) == .5
    dsr = [deflated_sharpe(.2, n, .01, 100) for n in (1, 10, 100, 1000)]
    assert np.all(np.diff(dsr) < 0)
    assert dsr[0] == probabilistic_sharpe(.2, 100)


def test_break_even_absolute_profitability():
    edge = .001
    trades = pd.DataFrame({'entry_time': pd.date_range('2024-01-01', periods=60, tz='UTC'),
                           'gross_ret': edge})
    result = break_even_cost(trades, n_boot=30)
    assert result['cost'] == pytest.approx(edge / (2 + edge), abs=1e-15)
    assert net_from_gross(edge, result['cost']) == pytest.approx(0., abs=1e-15)
    assert result['ci'] == pytest.approx((result['cost'], result['cost']))
    assert result['round_trip_cost'] == 2 * result['cost']
    assert result['round_trip_ci'] == pytest.approx(np.array(result['ci']) * 2)
    # Legacy arguments do not change the absolute-profitability definition or cap it.
    assert break_even_cost(trades, pd.DataFrame(), (0., .00001), n_boot=30) == result
    trades['gross_ret'] = -.01
    unprofitable = break_even_cost(trades, n_boot=10)
    assert unprofitable['cost'] == 0 and unprofitable['status'] == 'not_profitable'
    assert break_even_cost(trades.iloc[:0])['status'] == 'no_trades'


def test_break_even_bootstraps_days_with_all_their_trades():
    times = pd.to_datetime(['2024-01-01', '2024-01-01', '2024-01-03', '2024-01-04'], utc=True)
    trades = pd.DataFrame({'entry_time': times, 'gross_ret': [.01, .03, .02, .05]})
    result = break_even_cost(trades, n_boot=100, block_len=2, seed=7)
    draws = stationary_bootstrap_indices(4, 2, 100, 7)
    daily_sums, daily_counts = np.array([.04, 0., .02, .05]), np.array([2, 0, 1, 1])
    count = daily_counts[draws].sum(axis=1)
    means = daily_sums[draws[count > 0]].sum(axis=1) / count[count > 0]
    expected = np.quantile(means / (2 + means), [.025, .975])
    assert result['ci'] == pytest.approx(expected)
    assert result == break_even_cost(trades, n_boot=100, block_len=2, seed=7)


def test_excess_midrank():
    assert excess_over_random([2, 2], [1, 2, 3]) == (0., 50.)


def test_spa_rc_null_size_and_power():
    rng = np.random.default_rng(186)
    null = {'spa': [], 'rc': []}
    power = {'spa': [], 'rc': []}
    for i in range(200):
        d = rng.normal(size=(256, 3))
        s = spa_test(d, n_boot=199, block_len=3, seed=i)
        assert s['lower'] <= s['consistent'] <= s['upper']
        null['spa'].append(s['consistent'])
        null['rc'].append(reality_check(d, 199, 3, i))
        d[:, 0] += .3
        power['spa'].append(spa_test(d, 199, 3, i)['consistent'])
        power['rc'].append(reality_check(d, 199, 3, i))
    for name in null:
        assert .01 <= np.mean(np.array(null[name]) < .05) <= .12
        assert np.mean(np.array(power[name]) < .05) >= .9


def test_inferior_and_constant_strategies():
    d = np.zeros((100, 2))
    assert spa_test(d, 49)['consistent'] == 1
    assert reality_check(d, 49) == 1
    rng = np.random.default_rng(90)
    d = rng.normal(size=(100, 3)) - 2
    assert spa_test(d, 49)['consistent'] == 1
    assert reality_check(d, 49) == 1
