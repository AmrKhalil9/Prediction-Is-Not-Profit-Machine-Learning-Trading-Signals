"""Post-review item b: point-in-time rolling universe (monthly top-N USDT pairs by trailing quote volume).

Selection for month m uses only daily bars dated strictly before the first day of m, so a pair's
own month-m activity can never decide whether it is traded in month m. Candidates are every
archived *USDT symbol (survivorship-free), minus leveraged tokens and stablecoin/fiat bases,
using the same exclusion rules as scripts/select_pairs.py. walkforward.run_fold consumes the
resulting JSON-able dict through filter_universe.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LEVERAGED_SUFFIXES = ('UP', 'DOWN', 'BULL', 'BEAR')
STABLE_OR_FIAT_BASES = {
    'USDC', 'BUSD', 'TUSD', 'USDP', 'DAI', 'PAX', 'SUSD', 'GUSD', 'USDD',
    'FDUSD', 'UST', 'USTC', 'EUR', 'GBP', 'AUD', 'TRY', 'BRL', 'RUB', 'UAH',
    'ZAR', 'NGN', 'IDRT', 'BIDR', 'VAI', 'EURI', 'XUSD',
}


def eligible(symbol: str) -> bool:
    """Directional USDT spot coin: not a leveraged token, not a stablecoin or fiat pair."""
    if not symbol.endswith('USDT') or symbol == 'USDT':
        return False
    base = symbol[:-4]
    leveraged = any(base.endswith(s) and len(base) > len(s) for s in LEVERAGED_SUFFIXES)
    return not leveraged and base not in STABLE_OR_FIAT_BASES


def monthly_universe(daily: dict[str, pd.DataFrame], months: list[str], top: int = 30,
                     window_days: int = 30, min_days: int = 25) -> dict:
    """daily: symbol -> frame with UTC 'ts' (day open) and 'quote_volume'.

    A symbol qualifies for month m if it has at least min_days daily bars in the
    window_days days before m (new listings and halted pairs are not ranked on a
    partial window). Ties break by symbol name for determinism.
    """
    if top < 1 or not 1 <= min_days <= window_days:
        raise ValueError('top >= 1 and 1 <= min_days <= window_days required')
    volumes = {}
    for symbol, frame in daily.items():
        if not eligible(symbol) or frame.empty:
            continue
        ts = pd.to_datetime(frame['ts'], utc=True).dt.floor('D')
        series = pd.Series(frame['quote_volume'].to_numpy(float), index=ts)
        if series.index.has_duplicates:
            raise ValueError(f'duplicate daily bars: {symbol}')
        volumes[symbol] = series.sort_index()
    selection, ranking = {}, {}
    for month in months:
        start = pd.Timestamp(month, tz='UTC')
        lo = start - pd.Timedelta(days=window_days)
        scores = []
        for symbol, series in volumes.items():
            window = series.loc[(series.index >= lo) & (series.index < start)].dropna()
            if len(window) >= min_days:
                scores.append((-float(window.sum()), symbol))
        scores.sort()
        selection[month] = [s for _, s in scores[:top]]
        ranking[month] = {s: -v for v, s in scores[:top]}
    return {'definition': f'top {top} eligible USDT pairs by quote volume over the {window_days} days before '
                          f'each month (>= {min_days} daily bars); all archived symbols',
            'top': top, 'window_days': window_days, 'min_days': min_days,
            'months': selection, 'quote_volume': ranking}


def filter_universe(rows: pd.DataFrame, universe: dict) -> pd.DataFrame:
    """Keep rows whose pair belongs to the universe of the row's own UTC calendar month."""
    if rows.empty:
        return rows
    months = pd.to_datetime(rows['ts'], utc=True).dt.strftime('%Y-%m')
    members = universe['months']
    keep = [pair in members.get(month, ()) for pair, month in zip(rows['pair'], months)]
    return rows.loc[keep].copy()


def load_daily(root: Path) -> dict[str, pd.DataFrame]:
    """Daily bars written by cryptolab.data.download_universe (one parquet per symbol)."""
    return {p.stem: pd.read_parquet(p, columns=['ts', 'quote_volume'])
            for p in sorted(Path(root).glob('*USDT.parquet'))}


def build_features(universe_root: Path, base_root: Path = Path('data')) -> list[dict]:
    """features/{SYMBOL}.parquet for every downloaded universe pair, exactly as cryptolab.build_dataset
    builds them for the fixed pairs (same features, BUY label and split); BTC/ETH context and the
    Fear & Greed index come from the primary data tree. SELL datasets are not needed here."""
    from cryptolab.features import compute_features
    from cryptolab.labels import compute_buy_labels
    from cryptolab.split import assign_split
    parquet, out = Path(universe_root) / 'parquet', Path(universe_root) / 'features'
    out.mkdir(parents=True, exist_ok=True)
    context = {name: pd.read_parquet(Path(base_root) / 'parquet' / f'{name}.parquet')
               for name in ('BTCUSDT', 'ETHUSDT', 'fear_greed')}
    summary = []
    for path in sorted(parquet.glob('*USDT.parquet')):
        df = pd.read_parquet(path)
        feats = compute_features(df, btc_df=context['BTCUSDT'], eth_df=context['ETHUSDT'],
                                 fear_greed=context['fear_greed'], symbol=path.stem)
        feats['buy_label'] = compute_buy_labels(df).to_numpy()
        feats['split'] = assign_split(feats['ts']).to_numpy()
        feats.to_parquet(out / path.name, index=False)
        summary.append({'symbol': path.stem, 'rows': len(feats)})
    return summary


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-features', type=Path, metavar='UNIVERSE_ROOT',
                        help='instead of selecting, build features for downloaded universe pairs')
    parser.add_argument('--daily-root', type=Path, default=Path('data/universe/1d'))
    parser.add_argument('--out', type=Path, default=Path('data/universe/universe.json'))
    parser.add_argument('--first-month', default='2022-10')
    parser.add_argument('--last-month', default='2026-09')
    parser.add_argument('--top', type=int, default=30)
    args = parser.parse_args()
    if args.build_features:
        summary = build_features(args.build_features)
        print(f'built features for {len(summary)} pairs under {args.build_features}/features')
        return
    months = [str(m) for m in pd.period_range(args.first_month, args.last_month, freq='M')]
    universe = monthly_universe(load_daily(args.daily_root), months, args.top)
    members = sorted({s for v in universe['months'].values() for s in v})
    universe['all_members'] = members
    args.out.write_text(json.dumps(universe, indent=1, sort_keys=True) + '\n')
    print(f'wrote {args.out}: {len(months)} months, {len(members)} distinct pairs ever selected')


if __name__ == '__main__':
    main()
