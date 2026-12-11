"""Post-review item b: download archives for the point-in-time rolling universe, with a manifest.

Stage `daily`: 1d monthly kline archives for every eligible archived *USDT symbol (survivorship-free
candidate set, data/raw/all_usdt_symbols.txt), used only to rank trailing quote volume.
Stage `hourly`: 1h monthly archives for every symbol that the universe JSON ever selects, written in
the same parquet layout as data/parquet so the feature builder can consume them.

Every archive is verified against its .CHECKSUM file (cryptolab.data.binance_klines); the manifest
(JSON lines) records url, sha256, row count and status for each month, including 404s, so the
download is auditable and resumable. --dry-run prints the planned URLs without any network access.
Only public data.binance.vision endpoints are used.
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import pandas as pd

from cryptolab.data.binance_klines import _monthly_url, month_range

FINAL_COLUMNS = ['ts', 'open', 'high', 'low', 'close', 'volume', 'quote_volume', 'n_trades',
                 'taker_buy_base', 'taker_buy_quote']


def fetch_verified(url: str) -> tuple[pd.DataFrame | None, str | None]:
    """Network fetch: (frame, sha256) after checksum verification; (None, None) on 404."""
    from cryptolab.data.binance_klines import ChecksumError, _get, _parse_zip, _verify_checksum
    data = _get(url)
    if data is None:
        return None, None
    checksum = _get(url + '.CHECKSUM')
    if checksum is None:
        raise ChecksumError(f'archive exists but .CHECKSUM is missing: {url}')
    _verify_checksum(data, checksum.decode(), url)
    return _parse_zip(data), hashlib.sha256(data).hexdigest()


def months_between(first: str, last: str) -> list[tuple[int, int]]:
    (y0, m0), (y1, m1) = (tuple(map(int, first.split('-'))), tuple(map(int, last.split('-'))))
    return list(month_range(y0, m0, y1, m1))


def download_symbol(symbol: str, interval: str, months: list[tuple[int, int]], out_dir: Path,
                    manifest, fetch=fetch_verified, done: set[str] = frozenset()) -> dict:
    """Fetch every month, write one parquet per symbol, append one manifest line per archive.

    Manifest lines are written only after the symbol's parquet is on disk, so a failure part-way
    through a symbol never marks months as done whose rows were not saved (resume re-fetches them).
    """
    frames, records = [], []
    for year, month in months:
        url = _monthly_url(symbol, interval, year, month)
        if url in done:
            continue
        frame, digest = fetch(url)
        records.append({'symbol': symbol, 'interval': interval, 'month': f'{year:04d}-{month:02d}', 'url': url,
                        'status': 'missing_404' if frame is None else 'ok_checksum_verified',
                        'sha256': digest, 'rows': 0 if frame is None else len(frame)})
        if frame is not None and len(frame):
            frames.append(frame)
    path = out_dir / f'{symbol}.parquet'
    result = {'symbol': symbol, 'rows': 0}
    if frames:
        new = pd.concat(frames, ignore_index=True)
        new['ts'] = pd.to_datetime(new['open_time'], unit='ms', utc=True)
        new = new[FINAL_COLUMNS]
        if path.exists():   # resume: merge with what an earlier run already wrote
            new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
        new = new.drop_duplicates('ts').sort_values('ts').reset_index(drop=True)
        new.to_parquet(path, index=False)
        result['rows'] = len(new)
    for record in records:
        manifest.write(json.dumps(record, sort_keys=True) + '\n')
    manifest.flush()
    return result


class LockedLines:
    """Line-atomic manifest writer shared by download threads."""
    def __init__(self, handle):
        self.handle, self.lock = handle, threading.Lock()

    def write(self, line: str) -> None:
        with self.lock:
            self.handle.write(line)
            self.handle.flush()

    def flush(self) -> None:
        pass


def run_jobs(jobs, out_dir: Path, manifest, *, done=frozenset(), workers: int = 1,
             fetch=fetch_verified) -> list[dict]:
    """Download symbols with up to `workers` threads (I/O bound); one parquet file per symbol."""
    writer = LockedLines(manifest)
    def one(job):
        symbol, interval, months = job
        return download_symbol(symbol, interval, months, out_dir, writer, fetch=fetch, done=done)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(one, jobs), 1):
            print(f'[{i}/{len(jobs)}] {result["symbol"]}: {result["rows"]} rows', flush=True)
            results.append(result)
    return results


def plan(args) -> list[tuple[str, str, list[tuple[int, int]]]]:
    from cryptolab.research.review_universe import eligible
    if args.stage == 'daily':
        symbols = [s.strip() for s in Path(args.symbols).read_text().split() if eligible(s.strip())]
        # One extra month before the first universe month supplies the trailing 30-day window.
        first = str(pd.Period(args.first_month, freq='M') - 1)
        return [(s, '1d', months_between(first, args.last_month)) for s in symbols]
    universe = json.loads(Path(args.universe).read_text())
    members = universe.get('all_members') or sorted({s for v in universe['months'].values() for s in v})
    return [(s, '1h', months_between(args.first_month, args.last_month)) for s in members]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['daily', 'hourly'])
    parser.add_argument('--symbols', default='data/raw/all_usdt_symbols.txt')
    parser.add_argument('--universe', default='data/universe/universe.json')
    parser.add_argument('--out', type=Path, default=Path('data/universe'))
    parser.add_argument('--first-month', default='2022-10')
    parser.add_argument('--last-month', default='2026-09')
    parser.add_argument('--workers', type=int, default=1, help='download threads (keep small; public server)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    jobs = plan(args)
    if args.dry_run:
        n = sum(len(m) for _, _, m in jobs)
        print(f'{args.stage}: {len(jobs)} symbols, {n} monthly archives (+ .CHECKSUM each); no network used')
        for symbol, interval, months in jobs[:3]:
            print(' ', _monthly_url(symbol, interval, *months[0]), '...')
        return
    out_dir = args.out / ('1d' if args.stage == 'daily' else 'parquet')
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / f'manifest_{args.stage}.jsonl'
    done = set()
    if manifest_path.exists():
        done = {json.loads(line)['url'] for line in manifest_path.read_text().splitlines() if line.strip()}
    with manifest_path.open('a') as manifest:
        run_jobs(jobs, out_dir, manifest, done=done, workers=args.workers)


if __name__ == '__main__':
    main()
