"""Read-only artifact loading, sample provenance and descriptive robustness."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cryptolab.data.pairs import PAIRS
from cryptolab.research.baselines import FEE_GRID, net_from_gross
from cryptolab.research.report_metrics import unavailable
from cryptolab.research.stats import fee_column

FILES = ('trades', 'random', 'momentum', 'buy_hold', 'test_preds', 'val_preds', 'ema_rsi')
DELISTED = {'MATICUSDT', 'KLAYUSDT', 'MDXUSDT'}


def file_record(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def read_run(root: Path, horizon: int, model: str, months: list[str]) -> dict:
    """Never substitute superseded wf_1h or silently accept partial fold artifacts."""
    base = root / f'wf_h{horizon}'
    parts = {name: {} for name in FILES}
    manifests, sources, issues = {}, [], []
    for month in months:
        directory = base / month / model
        marker = directory / 'complete.json'
        if not marker.exists():
            issues.append(f'{month}: complete.json missing')
            continue
        metadata = json.loads(marker.read_text())
        barrier = metadata.get('spec', {}).get('barrier', {})
        if barrier.get('horizon_bars') != horizon:
            issues.append(f'{month}: barrier metadata missing or disagrees with horizon')
            continue
        manifests[month] = metadata
        sources.append(file_record(marker))
        for name in FILES:
            path = directory / f'{name}.parquet'
            if not path.exists():
                issues.append(f'{month}: {path.name} missing')
                continue
            frame = pd.read_parquet(path)
            if name in ('trades', 'momentum', 'buy_hold', 'ema_rsi'):
                required = {'pair', 'entry_time', 'exit_time', 'gross_ret'}
                if not required.issubset(frame):
                    issues.append(f'{month}: {name} missing required trade columns')
                    continue
                for column in ('entry_time', 'exit_time'):
                    frame[column] = pd.to_datetime(frame[column], utc=True)
                if frame[['entry_time', 'exit_time']].isna().any().any():
                    raise ValueError(f'invalid trade timestamp: {path}')
                for fee in FEE_GRID:
                    col = fee_column(fee)
                    if col not in frame:
                        frame[col] = net_from_gross(frame.gross_ret, fee)
            elif name.endswith('preds'):
                if not {'pair', 'time', 'probability', 'label'}.issubset(frame):
                    issues.append(f'{month}: {name} missing prediction columns')
                    continue
                frame['time'] = pd.to_datetime(frame.time, utc=True)
                if frame.duplicated(['pair', 'time']).any():
                    raise ValueError(f'duplicate predictions: {path}')
                if name == 'test_preds' and not frame.time.dt.strftime('%Y-%m').eq(month).all():
                    raise ValueError(f'test prediction outside fold: {path}')
            elif name == 'random':
                if not {'repeat', 'n_trades', 'mean_gross_ret'}.issubset(frame):
                    issues.append(f'{month}: random columns missing')
                    continue
                if frame.repeat.duplicated().any():
                    raise ValueError(f'duplicate random repeat: {path}')
            frame['fold'] = month
            parts[name][month] = frame
            sources.append(file_record(path))
        if month in parts['trades'] and month in parts['random']:
            if not parts['random'][month].n_trades.eq(len(parts['trades'][month])).all():
                raise ValueError(f'random trade count mismatch: {directory}')
    return {'parts': parts, 'manifests': manifests, 'sources': sources, 'issues': issues,
            'status': 'complete' if not issues else 'incomplete'}


CONTINUOUS = ('trades', 'random', 'random_volmatched', 'momentum', 'ema_rsi')


def read_continuous(base: Path, model: str, months: list[str]) -> dict | None:
    """Continuous-book artifacts written by cryptolab.research.continuous, or None when not produced.

    Returns {'status': 'complete'|'incomplete', 'issues', 'summary', 'sources', <name>: frame...}. A book built
    from a different set of months is incomplete and must not replace the monthly books.
    """
    directory = Path(base) / 'continuous' / model
    path = directory / 'summary.json'
    if not path.exists():
        return None
    summary = json.loads(path.read_text())
    out = {'summary': summary, 'issues': [], 'sources': [file_record(path)]}
    if summary.get('months') != months:
        out['issues'].append('continuous book covers different months than the report')
    for name in CONTINUOUS:
        file = directory / f'{name}.parquet'
        if not file.exists():
            out['issues'].append(f'continuous {name}.parquet missing')
            continue
        frame = pd.read_parquet(file)
        if name in ('trades', 'momentum', 'ema_rsi'):
            for column in ('entry_time', 'exit_time', 'signal_time'):
                frame[column] = pd.to_datetime(frame[column], utc=True)
            for fee in FEE_GRID:
                if fee_column(fee) not in frame:
                    frame[fee_column(fee)] = net_from_gross(frame.gross_ret, fee)
        out[name] = frame
        out['sources'].append(file_record(file))
    if 'trades' in out and 'random' in out:
        counts = out['trades'].groupby('fold').size()
        expected = out['random'].groupby('fold').n_trades.first().reindex(counts.index)
        if not counts.eq(expected).all():
            raise ValueError(f'continuous random trade count mismatch: {directory}')
    out['status'] = 'complete' if not out['issues'] else 'incomplete'
    return out


def load_book(base: Path, model: str, months: list[str], run: dict) -> dict:
    """Primary trading book: the continuous one when present and complete, else the independent monthly books.

    The monthly (independent) trades/random always come back under `monthly_*` for the labelled secondary table.
    """
    monthly = {'trades': concat(run['parts']['trades']), 'random': concat(run['parts']['random'])}
    book = {'mode': 'monthly_independent', 'trades': monthly['trades'], 'random': monthly['random'],
            'random_volmatched': pd.DataFrame(), 'momentum': None, 'ema_rsi': None, 'summary': None,
            'monthly_trades': monthly['trades'], 'monthly_random': monthly['random'], 'sources': [], 'issues': []}
    cont = read_continuous(base, model, months) if base is not None else None
    if cont is None:
        return book
    book['issues'] = cont['issues']
    if cont['status'] == 'complete':
        book.update(mode='continuous', summary=cont['summary'], sources=cont['sources'],
                    **{name: cont[name] for name in CONTINUOUS})
    return book


def concat(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(parts.values(), ignore_index=True) if parts else pd.DataFrame()


def load_btc(data_root: Path) -> tuple[pd.Series | None, dict]:
    path = data_root / 'parquet/BTCUSDT.parquet'
    if not path.exists():
        return None, unavailable('BTC candles missing')
    raw = pd.read_parquet(path, columns=['ts', 'close'])
    idx = pd.DatetimeIndex(pd.to_datetime(raw.ts, utc=True))
    close = pd.Series(raw.close.to_numpy(float), index=idx).sort_index()
    if close.index.has_duplicates:
        raise ValueError('duplicate BTC timestamps')
    past = close.reindex(close.index - pd.Timedelta(days=30)).to_numpy()
    returns = pd.Series(close.to_numpy() / past - 1, index=close.index + pd.Timedelta(hours=1))
    # A bar close is available one hour after its open timestamp.
    return returns, {'status': 'ok', 'source': file_record(path),
                     'last_bar_close': str(close.index.max() + pd.Timedelta(hours=1))}


def robustness(trades: pd.DataFrame, btc_returns: pd.Series | None,
               calendar: pd.DatetimeIndex) -> dict:
    """Post-hoc regime terciles, frozen Oct-2022 liquidity rank, and delisting exclusion."""
    if trades.empty:
        return unavailable('no trades')
    frame = trades.copy()
    ranks = {pair: rank for rank, pair in enumerate(PAIRS)}
    frame['liquidity'] = frame.pair.map(
        {p: ('high', 'middle', 'low')[min(2, rank * 3 // len(PAIRS))] for p, rank in ranks.items()})
    result = {'liquidity_source': 'cryptolab.data.pairs.PAIRS: frozen Oct-2022 rank',
              'liquidity_unknown_pairs': sorted(set(frame.pair) - set(PAIRS)),
              'regime_definition': 'full-study BTC trailing 30-day return terciles; descriptive, not training inputs'}

    def summary(part):
        if not len(part):
            return {'n_trades': 0, 'status': 'no_trades'}
        return {'status': 'ok', 'n_trades': len(part), 'gross_mean': float(part.gross_ret.mean()),
                'mid_mean': float(part.mid_ret.mean()) if 'mid_ret' in part else None,
                'net10_mean': float(part[fee_column(.001)].mean())}

    if btc_returns is None:
        result['regime'] = unavailable('BTC candles missing')
    else:
        reference = btc_returns.loc[(btc_returns.index >= calendar[0]) &
                                    (btc_returns.index < calendar[-1] + pd.Timedelta(days=1))].dropna()
        if reference.empty:
            result['regime'] = unavailable('no valid 30-day BTC returns')
        else:
            lo, hi = reference.quantile([1 / 3, 2 / 3]).to_numpy()
            values = btc_returns.reindex(pd.DatetimeIndex(frame.entry_time), method='ffill').to_numpy()
            frame['regime'] = np.where(np.isnan(values), 'unknown',
                                       np.where(values <= lo, 'bear', np.where(values <= hi, 'side', 'bull')))
            result['regime_cutoffs'] = [float(lo), float(hi)]
            result['regime'] = {name: summary(g) for name, g in frame.groupby('regime')}
    result['liquidity'] = {name: summary(g) for name, g in frame.groupby('liquidity')}
    result['per_pair'] = {name: summary(g) for name, g in frame.groupby('pair')}
    ordered = sorted(result['per_pair'], key=lambda p: (result['per_pair'][p]['net10_mean'], p))
    result['bottom_pairs'], result['top_pairs'] = ordered[:5], ordered[-5:][::-1]
    result['delisted'] = {'with': summary(frame), 'without': summary(frame.loc[~frame.pair.isin(DELISTED)]),
                          'excluded_pairs': sorted(DELISTED)}
    return result
