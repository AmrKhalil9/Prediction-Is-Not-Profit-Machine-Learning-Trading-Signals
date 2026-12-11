"""Independent matched random entries and causal momentum for monthly folds."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pandas as pd

from cryptolab.backtest import BacktestConfig, run_backtest
from cryptolab.research.stats import fee_column

FEE_GRID = (0.0, 0.0002, 0.0005, 0.00075, 0.001)


def net_from_gross(gross: np.ndarray | float, fee: float) -> np.ndarray | float:
    """Exact backtest._net_ret formula; gross already includes both slippages."""
    return (1 - fee) / (1 + fee) * (1 + gross) - 1


def mid_from_gross(gross: np.ndarray | float, slippage: float) -> np.ndarray | float:
    """Undo fill slippage, preserving the realized (slipped-entry-based) exit path."""
    return (1 + gross) * (1 + slippage) / (1 - slippage) - 1


def mid_returns(trades: pd.DataFrame, slippage: float) -> pd.Series:
    """Undo entry/exit fill slippage for TP, SL (including gaps), and timeout."""
    return (trades.exit_px.astype(float) / (1 - slippage) /
            (trades.entry_px.astype(float) / (1 + slippage)) - 1)


def with_costs(trades: pd.DataFrame) -> pd.DataFrame:
    """Add a wide net-return column for each fee without resimulating exits."""
    out = trades.copy()
    for fee in FEE_GRID:
        out[fee_column(fee)] = net_from_gross(out['gross_ret'], fee)
    return out


def momentum_signals(candles: dict[str, pd.DataFrame], start: pd.Timestamp,
                     end: pd.Timestamp) -> pd.DataFrame:
    """Enter on positive exact past-24-hour close return; gaps are not 24h bars."""
    parts = []
    for pair, df in candles.items():
        close = df['close']
        past = close.reindex(df.index - pd.Timedelta(hours=24)).to_numpy()
        mask = (close.to_numpy() > past) & (df.index >= start) & (df.index < end)
        parts.extend((pair, t) for t in df.index[mask])
    return pd.DataFrame(parts, columns=['pair', 'time'])


def _draw_indices(pool_size: int, count: int, n_repeats: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Independent uniform subsets via random-key ranks; no replacement per row."""
    if not 0 < count <= pool_size:
        raise ValueError('pair trade count must be positive and no larger than its pool')
    keys = rng.random((n_repeats, pool_size))
    return np.argpartition(keys, count - 1, axis=1)[:, :count]


def build_pools(candles: dict[str, pd.DataFrame], cfg: BacktestConfig, pairs=None, *,
                window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
                delisting: str = 'none', sample_end: pd.Timestamp | None = None
                ) -> dict[str, pd.DataFrame]:
    """Fee-free, unconstrained trade pool per pair: one trade for every eligible signal bar.

    Returns {pair: DataFrame[signal_time, gross_ret]} in entry order. `window` restricts signal bars to
    [start, end). The execution policy (`delisting`, `sample_end`) is the one the strategies use, so a
    delisted pair is liquidated at its last close and entries past the study end are censored, exactly as
    in run_backtest. Under delisting='none' signals stop `horizon` bars before the pair's last bar (legacy).
    """
    if delisting != 'none' and sample_end is None:
        sample_end = max(df.index[-1] for df in candles.values())
    out = {}
    for pair in sorted(candles if pairs is None else pairs):
        df = candles[pair]
        times = df.index[:-cfg.horizon] if delisting == 'none' else df.index[:-1]
        if window is not None:
            times = times[(times >= window[0]) & (times < window[1])]
        if not len(times):
            out[pair] = pd.DataFrame({'signal_time': pd.DatetimeIndex([], tz='UTC'), 'gross_ret': []})
            continue
        pool_cfg = replace(cfg, fee=0., one_position_per_pair=False, max_concurrent=len(df) + 1)
        pool, _ = run_backtest({pair: df}, pd.DataFrame({'pair': pair, 'time': times}), pool_cfg,
                               delisting=delisting, sample_end=sample_end)
        out[pair] = pool[['signal_time', 'gross_ret']].reset_index(drop=True)
    return out


def _result_frame(means: np.ndarray, n: int, counts: dict, cfg: BacktestConfig, **extra) -> pd.DataFrame:
    return pd.DataFrame({
        'repeat': np.arange(len(means)), 'n_trades': n,
        'pair_counts': json.dumps(counts, sort_keys=True), 'mean_gross_ret': means,
        'mean_mid_ret': mid_from_gross(means, cfg.slippage),
        'acceptance_rate': np.nan,  # retained for schema compatibility; no acceptance step
        **{k: v for k, v in extra.items()},
        **{fee_column(f): net_from_gross(means, f) for f in FEE_GRID},
    })


def matched_random(candles: dict[str, pd.DataFrame], trades: pd.DataFrame,
                   cfg: BacktestConfig, *, n_repeats: int = 1000, seed: int = 0,
                   delisting: str = 'none', sample_end: pd.Timestamp | None = None,
                   window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
                   pools: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Independent, unconstrained random-entry benchmark for mean per-trade return.

    Build each pair's eligible fee-free trade pool once (`build_pools`, same delisting policy as the
    strategies; `pools` may be supplied pre-sliced to the fold). Each repeat draws exactly the model's
    executed per-pair count uniformly WITHOUT replacement. Repeats and pairs are independent;
    overlaps/concurrency are intentionally unconstrained. This is not an executable portfolio.
    Slippage and exit rules match the model.
    """
    if n_repeats < 1:
        raise ValueError('n_repeats must be positive')
    counts = {} if trades.empty else {str(p): int(n) for p, n in trades.pair.value_counts().items()}
    rng = np.random.default_rng(seed)
    gross_sums = np.zeros(n_repeats)
    if pools is None:
        pools = build_pools(candles, cfg, list(counts), window=window, delisting=delisting,
                            sample_end=sample_end)
    for pair, count in sorted(counts.items()):
        gross = pools[pair].gross_ret.to_numpy(dtype=float)
        indices = _draw_indices(len(gross), count, n_repeats, rng)
        gross_sums += gross[indices].sum(axis=1)
    means = gross_sums / len(trades) if len(trades) else np.full(n_repeats, np.nan)
    return _result_frame(means, len(trades), counts, cfg)


N_DECILES = 10


def volmatched_random(trades: pd.DataFrame, pools: dict[str, pd.DataFrame],
                      atr: dict[str, pd.Series], cfg: BacktestConfig, *, n_repeats: int = 1000,
                      seed: int = 0) -> pd.DataFrame:
    """Volatility-matched random benchmark for one fold (reviewer request).

    ATR% decile edges come from the fold's own pooled test-month signal bars (`pools` must be restricted
    to the test month; `atr[pair]` is the pair's causal atr_pct series indexed by signal time). Each repeat
    draws, per ATR decile, exactly as many entries as the model's executed entries in that decile, from
    bars of that decile only, without replacement. Draws for a (pair, decile) cell come from that pair's
    bars when it has enough of them; any shortfall comes from the decile's bars of other pairs. Exits, costs and
    execution policy are those of the pools. Executed entries without a finite ATR are dropped and counted.
    """
    if n_repeats < 1:
        raise ValueError('n_repeats must be positive')
    frames = []
    for pair, pool in pools.items():
        if pool.empty or pair not in atr:
            continue
        values = atr[pair].reindex(pd.DatetimeIndex(pool.signal_time)).to_numpy(float)
        frames.append(pd.DataFrame({'pair': pair, 'atr': values, 'gross': pool.gross_ret.to_numpy(float)}))
    cand = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['pair', 'atr', 'gross'])
    cand = cand[np.isfinite(cand.atr)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if trades.empty or cand.empty:
        return _result_frame(np.full(n_repeats, np.nan), 0, {}, cfg, decile_counts='{}',
                             n_shortfall=0, n_missing_atr=len(trades))
    edges = np.quantile(cand.atr.to_numpy(), np.arange(1, N_DECILES) / N_DECILES)
    cand['decile'] = np.searchsorted(edges, cand.atr.to_numpy(), side='right')
    t_atr = np.array([atr[p].get(pd.Timestamp(t), np.nan) if p in atr else np.nan
                      for p, t in zip(trades.pair, trades.signal_time)], float)
    ok = np.isfinite(t_atr)
    matched = pd.DataFrame({'pair': trades.pair.to_numpy()[ok],
                            'decile': np.searchsorted(edges, t_atr[ok], side='right')})
    counts = {str(p): int(n) for p, n in matched.pair.value_counts().items()}
    sums, shortfall = np.zeros(n_repeats), 0
    for decile, group in matched.groupby('decile'):
        in_decile = cand[cand.decile == decile]
        short = 0
        for pair, c in sorted(group.pair.value_counts().items()):
            gross = in_decile.gross[in_decile.pair == pair].to_numpy(float)
            take = min(int(c), len(gross))
            if take:
                sums += gross[_draw_indices(len(gross), take, n_repeats, rng)].sum(axis=1)
            short += int(c) - take
        if short:
            other = in_decile.gross[~in_decile.pair.isin(group.pair)].to_numpy(float)
            other = other if len(other) >= short else in_decile.gross.to_numpy(float)  # all pairs short: any bar
            take = min(short, len(other))
            sums += other[_draw_indices(len(other), take, n_repeats, rng)].sum(axis=1)
            shortfall += short
    n = int(len(matched))
    means = sums / n if n else np.full(n_repeats, np.nan)
    return _result_frame(means, n, counts, cfg,
                         decile_counts=json.dumps({str(int(d)): int(c) for d, c in
                                                   matched.decile.value_counts().sort_index().items()}),
                         n_shortfall=shortfall, n_missing_atr=int((~ok).sum()))
