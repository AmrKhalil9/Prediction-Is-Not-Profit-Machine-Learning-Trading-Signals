"""Filter the Oct-2022 liquidity ranking down to ~30 genuine USDT spot coin
pairs, excluding leveraged tokens and stablecoin/fiat pairs, then force-include
the 10 dry-run pairs. Prints the final pair list and the report table."""
import csv
import sys

REQUIRED = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "TRX"]

LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
STABLE_OR_FIAT_BASES = {
    "USDC", "BUSD", "TUSD", "USDP", "DAI", "PAX", "SUSD", "GUSD", "USDD",
    "FDUSD", "UST", "USTC", "EUR", "GBP", "AUD", "TRY", "BRL", "RUB", "UAH",
    "ZAR", "NGN", "IDRT", "BIDR", "VAI", "EURI", "XUSD",
}
TARGET_N = 30


def base_of(symbol):
    assert symbol.endswith("USDT")
    return symbol[: -len("USDT")]


def is_leveraged(base):
    return any(base.endswith(suf) and len(base) > len(suf) for suf in LEVERAGED_SUFFIXES)


def main():
    rows = []
    with open(sys.argv[1]) as f:
        for r in csv.DictReader(f):
            sym = r["symbol"]
            base = base_of(sym)
            if is_leveraged(base):
                continue
            if base in STABLE_OR_FIAT_BASES:
                continue
            rows.append((sym, base, float(r["oct2022_quote_volume_usdt"]), int(r["n_bars"])))
    # already sorted by volume desc from input, but re-sort to be safe
    rows.sort(key=lambda x: -x[2])

    selected = []
    seen = set()
    # force-include required pairs first, in their liquidity-rank order
    by_base = {base: row for (sym, base, qv, nb) in rows for row in [(sym, base, qv, nb)]}
    for base in REQUIRED:
        if base not in by_base:
            print(f"WARNING: required pair {base}USDT not found in filtered candidates!", file=sys.stderr)
            continue
        selected.append(by_base[base])
        seen.add(base)
    for sym, base, qv, nb in rows:
        if len(selected) >= TARGET_N:
            break
        if base in seen:
            continue
        selected.append((sym, base, qv, nb))
        seen.add(base)
    # keep required pairs flagged, then re-sort remaining by rank for display but
    # preserve required-first? Better: sort all selected by liquidity rank for the report.
    selected_syms = {s for s, b, qv, nb in selected}
    ordered = [row for row in rows if row[0] in selected_syms]

    w = csv.writer(sys.stdout)
    w.writerow(["rank", "symbol", "oct2022_quote_volume_usdt", "n_bars_oct2022", "dry_run_pair"])
    for i, (sym, base, qv, nb) in enumerate(ordered, 1):
        w.writerow([i, sym, f"{qv:.2f}", nb, "yes" if base in REQUIRED else ""])
    print(f"selected={len(ordered)}", file=sys.stderr)


if __name__ == "__main__":
    main()
