#!/bin/bash
# P5 regeneration, round 2 (continuous execution, shared delisting policy, vol-matched random, propagated
# benchmark uncertainty, automatic block length). Writes ONLY under results_run; 
# Run from anywhere:
#   nohup nice -n 10 code/scripts/regen_p5_v2.sh > results_run.log 2>&1 &
# One job at a time, <= 8 workers, CPU only, nice 10, no GPU. 
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/code" CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
R=results_run; P=$R/post_review; U=data/universe
say() { echo "$(date +%F_%T) $*"; }
mkdir -p "$R" "$P"
wf() { out=$1; shift; nice -n 10 python -m cryptolab.research.walkforward --out "$out" --workers 8 "$@"; }

say "1/6 primary holds (TP SL HORIZON) -> $R/wf_h*"
for v in "0.015 -0.01 6" "0.03 -0.02 24" "0.06 -0.04 96" "0.15 -0.10 480"; do
  set -- $v
  wf $R/wf_h$3 --models lgbm,logreg --tp $1 --sl $2 --horizon $3
done

say "2/6 post-review variants -> $P/<name>/wf_h24"
wf $P/symmetric/wf_h24  --models lgbm,logreg --tp 0.025 --sl -0.025 --horizon 24
wf $P/purge7d/wf_h24    --models lgbm,logreg --tp 0.03 --sl -0.02 --horizon 24 --purge-hours 168
wf $P/lgbm_search/wf_h24 --models lgbm_search --tp 0.03 --sl -0.02 --horizon 24
wf $P/catboost/wf_h24   --models catboost --tp 0.03 --sl -0.02 --horizon 24
wf $P/gru/wf_h24        --models gru --tp 0.03 --sl -0.02 --horizon 24
wf $P/rolling/wf_h24    --data-root $U --universe $U/universe.json --models lgbm,logreg --tp 0.03 --sl -0.02 --horizon 24

say "3/6 continuous books (one executable book per model; also random + vol-matched random)"
nice -n 10 python -m cryptolab.research.continuous --workers 4 --models lgbm,logreg \
  --root $R/wf_h6 $R/wf_h24 $R/wf_h96 $R/wf_h480 $P/symmetric/wf_h24 $P/purge7d/wf_h24 $P/rolling/wf_h24
nice -n 10 python -m cryptolab.research.continuous --workers 3 --models lgbm_search --root $P/lgbm_search/wf_h24
nice -n 10 python -m cryptolab.research.continuous --workers 3 --models catboost --root $P/catboost/wf_h24
nice -n 10 python -m cryptolab.research.continuous --workers 3 --models gru --root $P/gru/wf_h24

say "4/6 report (primary trial accounting) -> $R/report"
nice -n 10 python -m cryptolab.research.report --root $R --workers 8
say "5/6 post-review summary -> $P/runs.json, then the final report (post-review DSRs from runs.json)"
nice -n 10 python -m cryptolab.research.review_runs --root $R
nice -n 10 python -m cryptolab.research.report --root $R --workers 8

say REGEN_P5_V2_DONE  # numbers: results_run/report/macros.tex; tables+figs: results_run/report/{tables,figs}
