#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper. CPU only (no GPU). Public data only (Binance archives,
# alternative.me Fear & Greed). Needs ~25 GB of free disk and several days of wall-clock on a many-core CPU
# (the original run used 8 worker processes). Re-running is resumable: finished folds are skipped.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/code" CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORKERS=${WORKERS:-8}
D=data                 # raw archives, parquet, features (created by this script, never redistributed)
R=results_run          # all walk-forward outputs and the generated report
P=$R/post_review       # additional learners and robustness variants
U=$D/universe          # point-in-time rolling universe (robustness variant)
say() { echo "$(date +%F_%T) $*"; }
mkdir -p "$D/raw" "$R" "$P"
wf() { out=$1; shift; python -m cryptolab.research.walkforward --out "$out" --data-root "$D" --workers "$WORKERS" "$@"; }

say "0/7 data: public Binance monthly 1h archives (checksum-verified) for the 30 pinned pairs + Fear & Greed"
python -m cryptolab.data.download_all
python -m cryptolab.build_dataset        # features + labels -> $D/features, $D/labels
# The 30 pairs are pinned in code/cryptolab/data/pairs.py. To re-derive the selection from scratch:
#   python code/scripts/list_usdt_pairs.py > $D/raw/all_usdt_symbols.txt
#   python code/scripts/rank_liquidity_oct2022.py $D/raw/all_usdt_symbols.txt > $D/raw/oct2022_liquidity_rank.csv
#   python code/scripts/select_pairs.py $D/raw/oct2022_liquidity_rank.csv

say "1/7 point-in-time rolling universe (robustness variant): daily archives -> membership -> hourly archives -> features"
[ -s "$D/raw/all_usdt_symbols.txt" ] || python code/scripts/list_usdt_pairs.py > "$D/raw/all_usdt_symbols.txt"
python -m cryptolab.data.download_universe daily --symbols "$D/raw/all_usdt_symbols.txt" --out "$U" --workers 4
python -m cryptolab.research.review_universe --daily-root "$U/1d" --out "$U/universe.json"
python -m cryptolab.data.download_universe hourly --universe "$U/universe.json" --out "$U" --workers 4
python -m cryptolab.research.review_universe --build-features "$U"

say "2/7 primary holds (TP SL HORIZON) -> $R/wf_h*   [LightGBM + logistic regression, monthly walk-forward 2024-01..2026-09]"
for v in "0.015 -0.01 6" "0.03 -0.02 24" "0.06 -0.04 96" "0.15 -0.10 480"; do
  set -- $v
  wf $R/wf_h$3 --models lgbm,logreg --tp $1 --sl $2 --horizon $3
done

say "3/7 additional learners and variants (24-hour hold) -> $P/<name>/wf_h24"
wf $P/symmetric/wf_h24   --models lgbm,logreg --tp 0.025 --sl -0.025 --horizon 24
wf $P/purge7d/wf_h24     --models lgbm,logreg --tp 0.03 --sl -0.02 --horizon 24 --purge-hours 168
wf $P/lgbm_search/wf_h24 --models lgbm_search --tp 0.03 --sl -0.02 --horizon 24
wf $P/catboost/wf_h24    --models catboost    --tp 0.03 --sl -0.02 --horizon 24
wf $P/gru/wf_h24         --models gru         --tp 0.03 --sl -0.02 --horizon 24
wf $P/rolling/wf_h24     --data-root $U --universe $U/universe.json --models lgbm,logreg --tp 0.03 --sl -0.02 --horizon 24

say "4/7 continuous executable books (one book per model; also random and volatility-matched random entries)"
python -m cryptolab.research.continuous --workers 4 --models lgbm,logreg \
  --root $R/wf_h6 $R/wf_h24 $R/wf_h96 $R/wf_h480 $P/symmetric/wf_h24 $P/purge7d/wf_h24 $P/rolling/wf_h24
python -m cryptolab.research.continuous --workers 3 --models lgbm_search --root $P/lgbm_search/wf_h24
python -m cryptolab.research.continuous --workers 3 --models catboost    --root $P/catboost/wf_h24
python -m cryptolab.research.continuous --workers 3 --models gru         --root $P/gru/wf_h24

say "5/7 report (primary trial accounting; fee grid 0-10 bps + 5 bps slippage, SPA / Reality Check / DSR)"
python -m cryptolab.research.report --root $R --data-root $D --workers "$WORKERS"

say "6/7 post-review summary -> $P/runs.json, then the final report (post-review DSRs read from runs.json)"
python -m cryptolab.research.review_runs --root $R --data-root $D
python -m cryptolab.research.report --root $R --data-root $D --workers "$WORKERS"

say "7/7 paper tables and figures"
mkdir -p paper/paper_tables
cp $R/report/tables/* $R/report/figs/* paper/paper_tables/
say "DONE: numbers in $R/report/results.json and $R/report/macros.tex; tables in $R/report/tables; figures in $R/report/figs"
