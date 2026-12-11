"""Post-review execution sensitivity and capital-constrained mark-to-market NAV."""
from __future__ import annotations

from dataclasses import replace
import numpy as np
import pandas as pd

from cryptolab.backtest import TRADE_COLUMNS, _simulate_trade, resolve_hard_exit
from cryptolab.research.baselines import net_from_gross
from cryptolab.research.report_metrics import sharpe_metrics, unavailable


def candidate_trades(candles, signals, cfg, slippages=None, *, delisting='none', sample_end=None):
    """Independent exit outcomes; dynamic entry slippage re-simulates barrier levels.

    delisting/sample_end follow run_backtest: under 'liquidate' a pair whose data ends early is liquidated at
    its last close, and entries whose horizon runs past the study end are censored (skipped).
    """
    if delisting != 'none' and sample_end is None and candles:
        sample_end = max(df.index[-1] for df in candles.values())
    records = []
    for i, signal in enumerate(signals.itertuples(index=False)):
        bars = candles.get(signal.pair)
        if bars is None or signal.time not in bars.index:
            continue
        slip = cfg.slippage if slippages is None else float(slippages[i])
        if not np.isfinite(slip) or not 0 <= slip < 1:
            raise ValueError('slippage must be finite in [0,1)')
        entry_idx = bars.index.get_loc(signal.time) + 1
        if entry_idx >= len(bars):
            continue
        if delisting != 'none' and entry_idx + cfg.horizon - 1 >= len(bars) and bars.index[-1] >= sample_end:
            continue  # censored by the end of the study, not a delisting
        trade = _simulate_trade(signal.pair, bars, entry_idx, signal.time,
                                replace(cfg, slippage=slip), None, delisting)
        if trade is not None:
            records.append(trade)
    return pd.DataFrame(records, columns=TRADE_COLUMNS).sort_values('entry_time', kind='stable')


def constrained_trades(candidates, capacity=10):
    """Same strict bar timing and one-position-per-pair rule as run_backtest."""
    active, accepted = [], []
    for i, row in candidates.sort_values('entry_time', kind='stable').iterrows():
        active = [t for t in active if t.exit_time >= row.entry_time]
        if len(active) < capacity and row.pair not in {t.pair for t in active}:
            active.append(row)
            accepted.append(i)
    return candidates.loc[accepted].copy()


def portfolio(candidates, candles, calendar, slots, fee, trial_context=None):
    """Cash-funded stake NAV/N at each entry open; no borrowing; one position/pair.

    Exits become cash at end of their recorded hourly bar. Open positions are
    marked at candle close without hypothetical liquidation costs. Actual entry
    and exit fills include slippage; fees are paid separately. No monthly reset.
    """
    if slots < 1 or not 0 <= fee < 1:
        raise ValueError('positive slots and fee in [0,1) required')
    ordered = candidates.sort_values('entry_time', kind='stable')
    events = {t: g for t, g in ordered.groupby('entry_time', sort=False)}
    start = calendar[0]
    end = max(calendar[-1]+pd.Timedelta(hours=23), ordered.exit_time.max()) if len(ordered) else calendar[-1]+pd.Timedelta(hours=23)
    cash, active, accepted, rejected = 1., [], 0, 0
    marks, navs = {}, {}
    # Dense price maps make the hourly accounting independent of pandas lookup overhead.
    prices = {p: d[['open', 'close']].reindex(pd.date_range(start, end, freq='h')).ffill()
              for p, d in candles.items() if p in set(ordered.pair)}
    for time in pd.date_range(start, end, freq='h'):
        for position in active:
            price = prices[position['pair']].at[time, 'open']
            if not np.isfinite(price):
                raise ValueError('unavailable mark for open position')
            marks[position['pair']] = price
        for row in events.get(time, pd.DataFrame()).itertuples(index=False):
            if len(active) >= slots or row.pair in {p['pair'] for p in active}:
                rejected += 1
                continue
            equity = cash + sum(p['qty'] * marks[p['pair']] for p in active)
            stake = min(cash, equity/slots)
            if stake <= 1e-14:
                rejected += 1
                continue
            cash -= stake
            active.append({'pair': row.pair, 'qty': stake/(row.entry_px*(1+fee)),
                           'exit_time': row.exit_time, 'exit_px': row.exit_px})
            marks[row.pair] = prices[row.pair].at[time, 'open']
            accepted += 1
        remaining = []
        for p in active:
            if p['exit_time'] == time:
                cash += p['qty'] * p['exit_px'] * (1-fee)
            else:
                marks[p['pair']] = prices[p['pair']].at[time, 'close']
                remaining.append(p)
        active = remaining
        if time.hour == 23:
            navs[time.floor('D')] = cash + sum(p['qty'] * marks[p['pair']] for p in active)
    nav = pd.Series(navs).sort_index()
    returns = nav.div(nav.shift(1).fillna(1.))-1
    curve = np.r_[1., nav.to_numpy()]
    duration = len(nav)/365.25
    return {'status': 'ok', 'slots': slots, 'fee': fee, 'n_trades': accepted, 'skipped': rejected,
            'cagr': float(curve[-1]**(1/duration)-1),
            'max_drawdown': float(np.max(1-curve/np.maximum.accumulate(curve))),
            'sharpe': sharpe_metrics(returns, trial_context),
            'daily_nav': {str(k): float(v) for k, v in nav.items()}}


def resolve_ambiguity(trades, candles, fine, cfg):
    """Resolve both-hit exit bars with complete 12-bar 5m coverage; retain SL on 5m ties."""
    ambiguous = entry_ambiguous = changed = unresolved = 0
    adjusted = trades.gross_ret.to_numpy(float).copy()
    for i, trade in enumerate(trades.itertuples(index=False)):
        tp, sl = trade.entry_px*(1+cfg.tp), trade.entry_px*(1-cfg.sl)
        bars = candles[trade.pair]
        entry = bars.loc[trade.entry_time]
        entry_ambiguous += int(entry.high >= tp and entry.low <= sl)
        bar = bars.loc[trade.exit_time]
        if not (bar.high >= tp and bar.low <= sl):
            continue
        ambiguous += 1
        ticks = pd.date_range(trade.exit_time, periods=12, freq='5min')
        lower = fine.get(trade.pair)
        if lower is None or not ticks.isin(lower.index).all():
            unresolved += 1
            continue
        sub = lower.loc[ticks]
        # Require aggregation agreement; otherwise the two feeds cannot adjudicate this bar.
        if not np.allclose([sub.open.iloc[0], sub.high.max(), sub.low.min(), sub.close.iloc[-1]],
                           [bar.open, bar.high, bar.low, bar.close], rtol=1e-7, atol=1e-10):
            unresolved += 1
            continue
        outcome = None
        for tick in sub.itertuples():
            if tick.high >= tp and tick.low <= sl:
                unresolved += 1
                break
            outcome = resolve_hard_exit(trade.entry_px, tp, sl, False,
                tick.open, tick.high, tick.low, tick.close, cfg.fee, cfg.slippage)
            if outcome:
                adjusted[i] = outcome['gross_ret']
                changed += int(outcome['exit_reason'] != trade.exit_reason)
                break
    return {'status': 'partial' if unresolved else 'ok', 'n_trades': len(trades),
            'entry_both_hit': entry_ambiguous, 'exit_both_hit': ambiguous,
            'unresolved': unresolved, 'outcomes_changed': changed,
            'mean_net10_before': float(net_from_gross(trades.gross_ret, .001).mean()) if len(trades) else None,
            'mean_net10_after': float(net_from_gross(adjusted, .001).mean()) if len(trades) else None,
            'scope': 'fixed primary executed trades; changed exits remain within same hourly bar'}
