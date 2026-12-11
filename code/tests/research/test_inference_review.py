"""S1 (random-benchmark uncertainty in skill inference) and S3 (automatic block length)."""
import numpy as np
import pandas as pd
import pytest

from cryptolab.research.report_metrics import inference
from cryptolab.research.report_review import daily_skill, skill_benchmark
from cryptolab.research.stats import _loss_bootstrap, politis_white_block, reality_check, spa_test


def _book(n_days=150, seed=0, spread=0.):
    """Two folds; model trades beat a random benchmark whose repeat means have sd `spread`."""
    rng = np.random.default_rng(seed)
    calendar = pd.date_range('2024-01-01', periods=n_days, freq='D', tz='UTC')
    days = np.repeat(calendar, 3)
    fold = np.where(days < calendar[n_days // 2], '2024-01', '2024-02')
    trades = pd.DataFrame({'entry_time': days, 'fold': fold, 'gross_ret': rng.normal(.004, .02, len(days))})
    repeats = np.arange(400)
    random = pd.concat([pd.DataFrame({'fold': f, 'repeat': repeats,
                                      'mean_gross_ret': rng.normal(0., spread, len(repeats))})
                        for f in ('2024-01', '2024-02')])
    return trades, random, calendar


def test_skill_benchmark_reproduces_the_fixed_daily_skill():
    trades, random, calendar = _book(spread=.002)
    bench = skill_benchmark(trades, random, 'gross', calendar)
    assert bench['counts'].to_numpy().sum() == len(trades) and list(bench['counts'].columns) == ['2024-01', '2024-02']
    fixed = daily_skill(trades, random, 'gross', calendar)
    manual = (trades.groupby(trades.entry_time.dt.floor('D')).gross_ret.sum().reindex(calendar, fill_value=0.)
              - bench['counts'].to_numpy() @ bench['expected'].to_numpy())
    np.testing.assert_allclose(fixed, manual, atol=1e-12)
    assert skill_benchmark(trades, random.drop(columns='mean_gross_ret'), 'gross', calendar) is None


def test_zero_variance_benchmark_changes_nothing_and_noisy_benchmark_widens_the_null():
    trades, random, calendar = _book(spread=0.)
    frame = pd.DataFrame({'m': daily_skill(trades, random, 'gross', calendar)})
    bench = {'m': skill_benchmark(trades, random, 'gross', calendar)}
    plain = inference(frame, 300, 10, 2)
    same = inference(frame, 300, 10, 2, benchmark=bench)
    assert same['spa'] == plain['spa'] and same['rc'] == plain['rc']          # repeats all equal their mean
    # Noisy repeat means: the same observed skill, but every draw also moves the benchmark.
    noisy_trades, noisy_random, calendar = _book(spread=.01)
    noisy = pd.DataFrame({'m': daily_skill(noisy_trades, noisy_random, 'gross', calendar)})
    nb = {'m': skill_benchmark(noisy_trades, noisy_random, 'gross', calendar)}
    d = noisy.to_numpy()
    obs, fixed_boot, _ = _loss_bootstrap(d, 400, 10, 3)
    _, prop_boot, _ = _loss_bootstrap(d, 400, 10, 3, [{'counts': nb['m']['counts'].to_numpy(),
                                                       'expected': nb['m']['expected'].to_numpy(),
                                                       'repeats': nb['m']['repeats'].to_numpy()}])
    assert prop_boot.std() > 1.5 * fixed_boot.std()
    result = inference(noisy, 400, 10, 3, benchmark=nb)
    assert result['spa']['consistent'] >= result['conditional']['spa']['consistent']
    assert 'propagated' in result['benchmark_uncertainty']


def test_benchmark_none_reproduces_legacy_p_values():
    d = np.random.default_rng(4).normal(.002, .02, (120, 3))
    assert spa_test(d, 200, 10, 1) == spa_test(d, 200, 10, 1, benchmark=None)
    assert reality_check(d, 200, 10, 1) == reality_check(d, 200, 10, 1, benchmark=[None, None, None])


def test_politis_white_separates_iid_from_persistent_series():
    rng = np.random.default_rng(11)
    n = 1500
    iid = rng.standard_normal(n)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = .8 * ar[t - 1] + rng.standard_normal()
    b_iid, b_ar = politis_white_block(iid), politis_white_block(ar)
    assert 1 <= b_iid['stationary'] < 4 and b_ar['stationary'] > 3 * b_iid['stationary']
    assert b_ar['circular'] > 0 and b_ar['stationary'] <= 3 * np.sqrt(n)
    assert politis_white_block(np.ones(50))['stationary'] == 1.
    with pytest.raises(ValueError):
        politis_white_block(np.ones(3))


def test_inference_reports_auto_block_next_to_the_fixed_block():
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(rng.normal(0, .01, (200, 2)), index=pd.date_range('2024-01-01', periods=200, tz='UTC'))
    result = inference(frame, 100, 10, 1, auto_block=True)
    auto = result['auto_block']
    assert result['block_len'] == 10 and auto['status'] == 'ok' and 1 <= auto['block_len'] <= 200 / 3
    assert set(auto['spa']) == {'lower', 'upper', 'consistent'} and 0 < auto['rc'] <= 1
    assert 'auto_block' not in inference(frame, 100, 10, 1)
