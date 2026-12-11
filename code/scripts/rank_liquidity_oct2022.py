"""Rank every USDT pair that existed in Oct 2022 by that month's quote volume,
by downloading the Oct-2022 monthly 1h kline archive for each candidate symbol.
This avoids survivorship bias: candidates come from the full historical symbol
list (data/spot/monthly/klines/), not from today's live exchangeInfo list."""
import concurrent.futures as cf
import csv
import io
import sys
import zipfile

import requests

BASE = "/".join(["https://data.binance.vision", "data", "spot", "monthly", "klines"])
MONTH = "2022-10"


def check_one(sym):
    url = f"{BASE}/{sym}/1h/{sym}-1h-{MONTH}.zip"
    try:
        r = requests.get(url, timeout=20)
    except requests.RequestException as e:
        return sym, None, str(e)
    if r.status_code != 200:
        return sym, None, f"http {r.status_code}"
    try:
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        name = zf.namelist()[0]
        raw = zf.read(name).decode()
    except Exception as e:
        return sym, None, f"zip error {e}"
    rows = list(csv.reader(io.StringIO(raw)))
    # columns: open_time, open, high, low, close, volume, close_time, quote_volume, ...
    # skip a header row if present (older/newer files sometimes have one)
    if rows and not rows[0][0].isdigit():
        rows = rows[1:]
    quote_vol = sum(float(row[7]) for row in rows if len(row) > 7)
    n_bars = len(rows)
    return sym, (quote_vol, n_bars), None


def main():
    with open(sys.argv[1]) as f:
        symbols = [l.strip() for l in f if l.strip()]
    results = []
    errors = []
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(check_one, s): s for s in symbols}
        for i, fut in enumerate(cf.as_completed(futs)):
            sym, val, err = fut.result()
            if val is not None:
                results.append((sym, val[0], val[1]))
            else:
                errors.append((sym, err))
            if (i + 1) % 100 == 0:
                print(f"...{i+1}/{len(symbols)}", file=sys.stderr)
    results.sort(key=lambda x: -x[1])
    w = csv.writer(sys.stdout)
    w.writerow(["symbol", "oct2022_quote_volume_usdt", "n_bars"])
    for sym, qv, nb in results:
        w.writerow([sym, f"{qv:.2f}", nb])
    print(f"existed_in_oct2022={len(results)} missing={len(errors)}", file=sys.stderr)


if __name__ == "__main__":
    main()
