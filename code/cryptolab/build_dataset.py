"""Build the Phase 2-4 deliverables for every pair in cryptolab.data.pairs.PAIRS:
features + BUY label + split -> data/features/{SYMBOL}.parquet
SELL simulated-position dataset -> data/labels/{SYMBOL}_sell.parquet

Run from the repository root:
    python -m cryptolab.build_dataset
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from cryptolab.data.pairs import PAIRS
from cryptolab.features import FEATURE_COLUMNS, compute_features
from cryptolab.labels import compute_buy_labels, compute_sell_dataset
from cryptolab.split import assign_split

DATA_ROOT = Path("data")
PARQUET_DIR = DATA_ROOT / "parquet"
FEATURES_DIR = DATA_ROOT / "features"
LABELS_DIR = DATA_ROOT / "labels"


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    fear_greed = pd.read_parquet(PARQUET_DIR / "fear_greed.parquet")
    btc_df = pd.read_parquet(PARQUET_DIR / "BTCUSDT.parquet")
    eth_df = pd.read_parquet(PARQUET_DIR / "ETHUSDT.parquet")

    summary = []
    for i, symbol in enumerate(PAIRS, 1):
        pair_path = PARQUET_DIR / f"{symbol}.parquet"
        if not pair_path.exists():
            print(f"[{i}/{len(PAIRS)}] {symbol}: SKIP, no parquet found", file=sys.stderr)
            summary.append({"symbol": symbol, "error": "no parquet found"})
            continue
        print(f"[{i}/{len(PAIRS)}] {symbol} ...", file=sys.stderr)
        df = pd.read_parquet(pair_path)

        feats = compute_features(df, btc_df=btc_df, eth_df=eth_df, fear_greed=fear_greed, symbol=symbol)
        buy_label = compute_buy_labels(df)
        split = assign_split(feats["ts"])

        feats_out = feats.copy()
        feats_out["buy_label"] = buy_label.to_numpy()
        feats_out["split"] = split.to_numpy()
        feats_out.to_parquet(FEATURES_DIR / f"{symbol}.parquet", index=False)

        sell_df = compute_sell_dataset(df)
        sell_df["ts"] = feats["ts"].to_numpy()[sell_df["row_idx"].to_numpy()]
        sell_df["split"] = assign_split(sell_df["ts"]).to_numpy()
        # join in the market features at each held hour, by row_idx into feats
        feat_cols = feats[FEATURE_COLUMNS].to_numpy()
        feat_block = pd.DataFrame(feat_cols[sell_df["row_idx"].to_numpy()], columns=FEATURE_COLUMNS)
        sell_out = pd.concat([sell_df.reset_index(drop=True), feat_block], axis=1)
        sell_out.to_parquet(LABELS_DIR / f"{symbol}_sell.parquet", index=False)

        n_labeled_buy = int(buy_label.notna().sum())
        split_counts = feats_out["split"].value_counts().to_dict()
        buy_win_by_split = {}
        for s in ("train", "val", "test"):
            mask = (feats_out["split"] == s) & feats_out["buy_label"].notna()
            n = int(mask.sum())
            wins = int((feats_out.loc[mask, "buy_label"] == "WIN").sum())
            buy_win_by_split[s] = {"n": n, "win_rate": (wins / n) if n else None}

        sell_exit_by_split = {}
        for s in ("train", "val", "test"):
            mask = sell_out["split"] == s
            n = int(mask.sum())
            exits = int((sell_out.loc[mask, "sell_label"] == "EXIT").sum())
            sell_exit_by_split[s] = {"n": n, "exit_rate": (exits / n) if n else None}

        summary.append(
            {
                "symbol": symbol,
                "n_rows": len(df),
                "n_buy_labeled": n_labeled_buy,
                "split_counts": split_counts,
                "buy_win_rate_by_split": buy_win_by_split,
                "n_sell_rows": len(sell_out),
                "sell_exit_rate_by_split": sell_exit_by_split,
            }
        )
        print(
            f"  features {len(feats_out)} rows, sell dataset {len(sell_out)} rows, "
            f"buy win-rate train={buy_win_by_split['train']['win_rate']}",
            file=sys.stderr,
        )

    with open(DATA_ROOT / "raw" / "build_dataset_report.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Wrote {DATA_ROOT / 'raw' / 'build_dataset_report.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
