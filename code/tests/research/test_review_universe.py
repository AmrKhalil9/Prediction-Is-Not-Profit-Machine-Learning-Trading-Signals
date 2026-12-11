"""Item b (rolling universe): offline tests only; the downloader is exercised with a fake fetcher."""
import io
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from cryptolab.data.download_universe import download_symbol, plan, run_jobs
from cryptolab.research.review_universe import eligible, filter_universe, monthly_universe


def _daily(volume, start='2024-01-01', days=91):
    ts = pd.date_range(start, periods=days, freq='D', tz='UTC')
    return pd.DataFrame({'ts': ts, 'quote_volume': volume})


def test_eligibility_rules():
    assert eligible('BTCUSDT') and eligible('ETHUSDT')
    assert not eligible('BTCUPUSDT') and not eligible('ETHDOWNUSDT')
    assert not eligible('USDCUSDT') and not eligible('EURUSDT') and not eligible('BTCBUSD')
    assert eligible('UPUSDT')   # a coin literally named UP is not a leveraged token


def test_selection_is_point_in_time():
    daily = {'AAAUSDT': _daily(100.), 'BBBUSDT': _daily(50.)}
    spike = _daily(50.)
    spike.loc[spike.ts == pd.Timestamp('2024-02-10', tz='UTC'), 'quote_volume'] = 1e9  # inside February
    daily['BBBUSDT'] = spike
    universe = monthly_universe(daily, ['2024-02', '2024-03'], top=1)
    assert universe['months']['2024-02'] == ['AAAUSDT']   # February's own spike is not visible yet
    assert universe['months']['2024-03'] == ['BBBUSDT']   # it is visible for March


def test_partial_windows_and_ineligible_symbols_are_not_ranked():
    daily = {'NEWUSDT': _daily(1e9, start='2024-02-20', days=20), 'OLDUSDT': _daily(1.),
             'BTCUPUSDT': _daily(1e12)}
    universe = monthly_universe(daily, ['2024-03'], top=2)
    assert universe['months']['2024-03'] == ['OLDUSDT']


def test_filter_universe_uses_each_rows_own_month():
    rows = pd.DataFrame({'pair': ['AUSDT', 'AUSDT', 'BUSDT'],
                         'ts': pd.to_datetime(['2024-01-31 23:00', '2024-02-01 00:00', '2024-02-01 00:00'], utc=True)})
    out = filter_universe(rows, {'months': {'2024-01': ['AUSDT'], '2024-02': ['BUSDT']}})
    assert out.pair.tolist() == ['AUSDT', 'BUSDT'] and out.ts.dt.month.tolist() == [1, 2]


def test_download_symbol_writes_parquet_and_manifest_with_404s(tmp_path):
    def fake_fetch(url):
        if '2024-02' in url:
            return None, None
        t0 = int(pd.Timestamp(url[-11:-4] + '-01', tz='UTC').timestamp() * 1000)
        frame = pd.DataFrame({'open_time': [t0, t0 + 86_400_000], 'open': 1., 'high': 1., 'low': 1., 'close': 1.,
                              'volume': 1., 'close_time': 0, 'quote_volume': 2., 'n_trades': 3,
                              'taker_buy_base': 0., 'taker_buy_quote': 0., 'ignore': 0})
        return frame, 'f' * 64
    manifest = io.StringIO()
    result = download_symbol('AAAUSDT', '1d', [(2024, 1), (2024, 2), (2024, 3)], tmp_path, manifest, fetch=fake_fetch)
    lines = [json.loads(x) for x in manifest.getvalue().splitlines()]
    assert [x['status'] for x in lines] == ['ok_checksum_verified', 'missing_404', 'ok_checksum_verified']
    assert result['rows'] == 4
    written = pd.read_parquet(tmp_path / 'AAAUSDT.parquet')
    assert written.columns[0] == 'ts' and str(written.ts.dt.tz) == 'UTC' and written.ts.is_monotonic_increasing


def test_failure_mid_symbol_marks_nothing_done_so_resume_refetches(tmp_path):
    calls = []

    def fetch(url, fail=True):
        calls.append(url)
        if fail and '2024-03' in url:
            raise ConnectionError('transient network failure')
        t0 = int(pd.Timestamp(url[-11:-4] + '-01', tz='UTC').timestamp() * 1000)
        return pd.DataFrame({'open_time': [t0], 'open': 1., 'high': 1., 'low': 1., 'close': 1., 'volume': 1.,
                             'close_time': 0, 'quote_volume': 2., 'n_trades': 3, 'taker_buy_base': 0.,
                             'taker_buy_quote': 0., 'ignore': 0}), 'f' * 64
    months = [(2024, 1), (2024, 2), (2024, 3)]
    manifest = io.StringIO()
    with pytest.raises(ConnectionError):
        download_symbol('AAAUSDT', '1d', months, tmp_path, manifest, fetch=fetch)
    assert manifest.getvalue() == ''     # months 1-2 were fetched but not saved: not recorded as done
    done = {json.loads(x)['url'] for x in manifest.getvalue().splitlines()}
    result = download_symbol('AAAUSDT', '1d', months, tmp_path, manifest, done=done,
                             fetch=lambda url: fetch(url, fail=False))
    assert result['rows'] == 3 and len(manifest.getvalue().splitlines()) == 3


def test_threaded_download_keeps_manifest_lines_whole_and_resumes(tmp_path):
    def fake_fetch(url):
        if 'CCC' in url and '2024-01' in url:
            return None, None
        t0 = int(pd.Timestamp(url[-11:-4] + '-01', tz='UTC').timestamp() * 1000)
        frame = pd.DataFrame({'open_time': [t0], 'open': 1., 'high': 1., 'low': 1., 'close': 1., 'volume': 1.,
                              'close_time': 0, 'quote_volume': 2., 'n_trades': 3, 'taker_buy_base': 0.,
                              'taker_buy_quote': 0., 'ignore': 0})
        return frame, 'f' * 64
    months = [(2024, m) for m in range(1, 13)]
    jobs = [(f'{c * 3}USDT', '1d', months) for c in 'ABCDEFGH']
    manifest = io.StringIO()
    results = run_jobs(jobs, tmp_path, manifest, workers=4, fetch=fake_fetch)
    lines = [json.loads(x) for x in manifest.getvalue().splitlines()]
    assert len(lines) == 8 * 12 and len({x['url'] for x in lines}) == 96
    assert [r['symbol'] for r in results] == [j[0] for j in jobs]
    assert {r['symbol']: r['rows'] for r in results}['CCCUSDT'] == 11
    assert sum(x['status'] == 'missing_404' for x in lines) == 1
    # resume: every url already in the manifest is skipped and no further lines are written
    again = io.StringIO()
    run_jobs(jobs, tmp_path, again, done={x['url'] for x in lines}, workers=4, fetch=fake_fetch)
    assert again.getvalue() == '' and len(pd.read_parquet(tmp_path / 'AAAUSDT.parquet')) == 12


def test_daily_plan_adds_one_trailing_month_and_filters_symbols(tmp_path):
    symbols = tmp_path / 'symbols.txt'
    symbols.write_text('BTCUSDT\nBTCUPUSDT\nUSDCUSDT\nETHUSDT\n')
    args = SimpleNamespace(stage='daily', symbols=symbols, first_month='2022-10', last_month='2022-12')
    jobs = plan(args)
    assert [j[0] for j in jobs] == ['BTCUSDT', 'ETHUSDT']
    assert jobs[0][1] == '1d' and jobs[0][2] == [(2022, 9), (2022, 10), (2022, 11), (2022, 12)]
