# F1 protocol — fixed before any new run (2026-10-20)

**Working title:** *Prediction is not profit: machine-learning trading signals, transaction costs and the break-even fee in crypto spot markets*

## 1. Questions
- **RQ1 (gross edge):** Do ML models predict short-horizon crypto price moves at all, before costs?
  We measure this as AUC and the gross excess return over random entries.
- **RQ2 (break-even cost):** At what fee does each model's own mean net return per trade reach zero?
  We compare that fee with real exchange fee tiers. Skill (the gross excess over random entries) is reported
  separately, because it does not depend on cost: both strategies pay the same fee per trade.
- **RQ3 (model class):** Does a fine-tuned compact decision model (Laya, a ModernBERT encoder) add anything over gradient boosting (LightGBM)
  and simple rules on the same features and labels?
- **RQ4 (snooping-robust inference):** After controlling for every variant we tried, does any strategy beat the benchmark?
  We use Hansen's SPA test, White's Reality Check, the Deflated Sharpe Ratio and block-bootstrap CIs.

## 2. Data (already built, frozen)
- **Pairs:** 30 USDT spot pairs, chosen by Oct-2022 quote volume from all 735 symbols that ever had a Binance archive.
  This avoids survivorship bias. Delisted pairs (MATIC, KLAY, MDX) are kept up to their last bar.
- **Bars:** 1h from 2022-10-01 to 2026-09-24 (993,458 rows, sha256-verified archives, zero gaps over 2 h), plus 5m bars.
  4h and 1d bars are built by resampling the 1h bars (OHLCV aggregation, UTC-aligned).
- **Features:** cryptolab/features.py, unchanged. Backward-looking windows only; Fear & Greed lagged one day; BTC/ETH context taken as-of.
- **Freeze:** cryptolab commit 111b1d6. Any code change gets a new commit, and the paper reports the final commit hash.

## 3. Labels (triple barrier, long only)
- **1h:** +3% / −2% / 24 bars (the existing setting).
- **Other horizons:** barriers scale with √(horizon) so the hit probability is comparable.
  - 5m: the existing barrier from choose_barrier_5m.py.
  - 4h: ±(6% / 4%) over 24 bars.
  - 1d: ±(15% / 10%) over 20 bars.

## 4. Evaluation design
- **A. Pre-registered gate (already run, reported as-is):** LightGBM 1h on train ≤ 2025-03, val 2025-04 to 2025-06, test from 2025-07,
  touched once. Laya on 5m with a 2-week holdout (2026-09-11 to 09-24). We report these exactly as obtained.
- **B. Walk-forward (new):** expanding-window retraining every month. Test months run Jan 2024 to Sep 2026 (33 months).
  - Thresholds and hyper-parameters are chosen only on the 3 months before each test month.
  - There is a 2-day purge plus a gap equal to the label horizon between training and test, so no label straddles the boundary.
- **Models:**
  - LightGBM (fixed grid of 4 configs)
  - logistic regression (L2)
  - Laya, fine-tuned (1h and 5m; GPU, run after the speech-paper queue)
  - EMA/RSI rule
  - time-series momentum (sign of the past-k return)
- **Benchmarks:**
  - random entries with the same count, same pairs and same holding rules, 1,000 repeats
  - buy-and-hold (equal weight)
  - cash
- **Costs:** fee per side of 0, 2, 5, 7.5 or 10 bps, plus 5 bps slippage per side; stop-loss fills at the gap open.
  This covers the zero-fee, maker/VIP, BNB-discount and standard taker tiers.

## 5. Metrics
- **Prediction:** AUC, Brier score, ECE (calibration).
- **Trading:** trades, win rate, mean gross and net return per trade, profit factor, turnover, max drawdown, Sharpe.
  The portfolio equity curve is additive (not compounded), because positions overlap.
- **Excess over random:** the model's mean net return minus the random-entry mean, with its percentile in the random distribution.
- **Break-even cost c\*:** the per-side fee at which the model's mean net return per trade is 0, solved analytically
  from the gross mean. We report it with a day-block bootstrap 95% CI and its round-trip equivalent.
  *(Protocol correction, 2026-10-20, before any walk-forward run: the first draft defined c\* against random entries.
  That quantity does not depend on cost, a flaw flagged during code review.)*
- **Data-snooping control:** Hansen SPA and White RC over the full set of tried variants (models × horizons × thresholds × fees).
  We also report the Deflated Sharpe Ratio with the true number of trials.

## 6. Robustness
Market regime (bull/bear/sideways, from 30-day BTC return terciles), per pair, liquidity terciles, maker vs taker,
long-only vs long + SELL-model exits, and removing the 3 delisted pairs.

## 7. What counts as a positive finding
A strategy "survives" only if all three hold:
1. its walk-forward excess over random entries is > 0 at the standard taker cost (10 bps + 5 bps slippage);
2. the SPA p-value is < 0.05;
3. the DSR is > 0.95.

If none survives, the paper reports a well-measured negative result. Its contribution is then the gross edge and the
break-even cost, which shows how small the exploitable signal is compared with fees.

## 8. Integrity
- No real orders and no investment advice.
- Every number in the paper is generated from saved per-trade files.
- Code and outputs are released (public repo); the data is reproducible from public Binance archives.
- References are verified (DOI/arXiv) and an AI-use statement is included.

## Amendment A1 (2026-10-20, before any non-1h run)
Horizons are varied through the **holding period and barriers on the same 1h decision grid**, not by resampling bars. This
isolates the question "do longer holds shrink the cost share enough to leave an edge?" while features, decision times and
data stay identical. Variants (TP / SL / max hold):
- +1.5% / −1% / 6 h
- +3% / −2% / 24 h (the primary run)
- +6% / −4% / 96 h
- +15% / −10% / 480 h

Purge and exit tail scale with the hold. Skill is also reported cost-free: AUC on all test rows, and mid-price returns with
slippage removed.

## Amendment A2 (2026-10-21, recorded after the walk-forward runs; documents what the code did, changes no result)
This amendment does not rewrite §4–§5 or A1. It records five implementation choices that the text above leaves open or
states differently. Everything except the post-review search in item 1 was already in `cryptolab/research/walkforward.py`
when the primary walk-forwards ran on 2026-10-20, and all primary results were produced with it. The search was added
on 2026-10-21 as a post-review robustness run.
1. **LightGBM grid.** The primary runs use **one fixed configuration**, not the "fixed grid of 4 configs" in §4:
   `LGBMConfig` defaults: 31 leaves, learning rate 0.05, min_child_samples 50, up to 2,000 rounds with early stopping
   (50 rounds, validation binary log-loss), scale_pos_weight = n_neg/n_pos, a per-fold seed. In addition, a
   **post-review 30-config randomised search** (robustness item f, labelled as post-review) draws 30 distinct configs from
   num_leaves ∈ {7, 15, 31, 63} × learning rate ∈ {0.01, 0.03, 0.05, 0.1} × min_child_samples ∈ {20, 50, 100, 200}. For each
   fold it keeps the config with the best validation objective (as in item 2) and never looks at test data. Its trials are
   added to the DSR trial count.
2. **Threshold grid as fixed signal rates.** The probability threshold is not taken from a fixed probability grid. For every
   model, the candidates are the validation-score quantiles at which **0.5, 1, 2, 3, 5, 7.5, 10, 15, 20 and 30 %** of
   validation rows fire. The chosen candidate maximises the validation mean net return per executed trade (10 bps fee +
   5 bps slippage), subject to at least 30 executed validation trades. Ties go to the lower threshold. If no candidate
   qualifies, the fold does not trade. When scores tie, quantiles merge, so a fold can have fewer than 10 distinct
   candidates. Example: primary 24 h LightGBM, fold 2024-06 (early-stopped at 4 trees, 379 distinct validation scores)
   has 6.
3. **Ranking on raw LightGBM scores.** LightGBM signals rank on the **raw booster probability**, not the isotonic-calibrated
   one. Isotonic calibration maps many scores to the same value, which collapses the signal-rate grid. Thresholding only uses
   the order of the scores, and the raw score keeps that order. ECE/Brier are still reported for the predictions as scored.
   Verified on 2026-10-21 by refitting fold 2024-06 of the primary 24 h run: stored validation scores equal the raw booster
   output (max abs diff 1.5e-8, thread-order rounding) and not the isotonic output (max abs diff 0.24).
4. **Logistic-regression inf handling.** Some ratio features can be ±inf. Before the median imputer, logistic regression maps
   ±inf to NaN (fitted on training rows only). After that come the standard scaler and a one-hot pair encoding, then an L2
   penalty with balanced class weights and max_iter 2000. LightGBM receives the features unchanged.
5. **24 h exit tail.** Signals are restricted to the test month [start, end). The candle window extends **horizon_bars hours
   (24 h for the primary run)** past the month end, so a trade entered near the end reaches its normal barrier/time exit
   instead of being force-closed. The validation window uses the same tail, and it ends at least one purge before the test
   month. Per A1, the tail scales with the hold (6/24/96/480 h).

## Amendment A3 (2026-10-21, before the Laya walk-forward and the EMA/RSI baseline were run)
Two models named in §4 are added to the walk-forward only now. Neither changes an existing model's result.
1. **Laya (RQ3) at 1 h decisions with the primary +3% / −2% / 24 h barrier.** It uses the same folds, purge, signal-rate
   threshold grid (A2 item 2), random benchmark, fee grid and output files as LightGBM. To bound GPU time it is
   **retrained quarterly**, not monthly: one fine-tune per calendar quarter, fitted on that quarter's first monthly fold
   (training ≤ its purge, early stopping on its 3-month validation window). Thresholds are still chosen monthly on each test
   month's own validation window, and tests are still monthly. Each fine-tune uses a seeded uniform subsample of **30,000**
   training rows and **5,000** early-stopping rows, with at most 2 epochs; the other models use every training row.
   The state text is the 34 causal features (no pair identity), serialized as in the 5 m study.
2. **EMA/RSI rule** (EMA50 > EMA200 and Wilder RSI-14 < 35, `cryptolab.baselines`), executed like momentum (same barrier, costs,
   capacity and exit tail). Like momentum it joins the cash SPA/RC families and the trial count: 5 fees × 4 horizons, so the
   primary DSR trial count becomes 2 × 10 × 5 × 4 + 2 × 5 × 4 = 440 (previously 420).

### Note to A3 (2026-10-21 18:02, before any Laya fine-tune was run)
Each quarterly Laya fine-tune runs **1 epoch** (within A3's "at most 2"), to roughly halve the GPU training time; the 5,000
held-out rows are then used for monitoring only. In the earlier 5 m study the second epoch changed validation balanced accuracy
by under half a percentage point and later epochs overfit. Nothing else changes.
