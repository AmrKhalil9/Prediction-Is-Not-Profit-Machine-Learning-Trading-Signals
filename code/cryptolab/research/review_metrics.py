"""Post-review diagnostics; never replace the pre-review primary results."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from cryptolab.research.report_metrics import unavailable


def reliability(frame, bins=10):
    """Equal-width reliability bins over all labeled scored observations."""
    x = frame[['probability', 'label']].dropna()
    if x.empty:
        return unavailable('no labeled predictions')
    index = np.minimum((x.probability.to_numpy() * bins).astype(int), bins - 1)
    return {'status': 'ok', 'bins': [
        {'low': i/bins, 'high': (i+1)/bins, 'n': int((index == i).sum()),
         'probability': float(x.loc[index == i, 'probability'].mean()),
         'observed': float(x.loc[index == i, 'label'].mean())}
        for i in range(bins) if np.any(index == i)]}


def rank_ic(frame):
    """Cross-sectional Spearman IC at each timestamp, then equal-time monthly means."""
    outcome = 'label_mid_ret' if 'label_mid_ret' in frame else 'label'
    if frame.empty:
        return unavailable('no predictions')
    rows = []
    for time, group in frame.groupby('time'):
        g = group[['probability', outcome]].dropna()
        if len(g) >= 3 and g.probability.nunique() > 1 and g[outcome].nunique() > 1:
            rows.append((pd.Timestamp(time).strftime('%Y-%m'),
                         float(g.probability.rank().corr(g[outcome].rank()))))
    table = pd.DataFrame(rows, columns=['month', 'ic'])
    monthly = {m: {'mean': float(g.ic.mean()), 'sd': float(g.ic.std()), 'n_times': len(g)}
               for m, g in table.groupby('month')}
    means = np.array([v['mean'] for v in monthly.values()])
    summary = ({'mean_of_months': float(means.mean()), 'months_positive': int((means > 0).sum()),
                'n_months': len(means)} if len(means) else {})
    return {'status': 'ok' if rows else 'no_valid_cross_sections', 'outcome': outcome,
            'monthly': monthly, **summary}


def btc_regression(pnl, btc_returns, lags=10):
    """OLS of additive daily P&L on BTC simple returns; Newey-West standard errors.

    Coefficients are unit-stake P&L exposure, not portfolio-return alpha/beta.
    Calendar days missing BTC prices are omitted, never zero-imputed.
    """
    d = pd.concat([pnl.rename('y'), btc_returns.rename('x')], axis=1).dropna()
    if len(d) <= lags + 2 or d.x.std() == 0:
        return unavailable('insufficient paired daily BTC returns')
    x = np.column_stack([np.ones(len(d)), d.x])
    y = d.y.to_numpy()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    z = x * (y - x @ beta)[:, None]
    meat = z.T @ z
    for lag in range(1, min(lags, len(d)-1)+1):
        cross = z[lag:].T @ z[:-lag]
        meat += (1-lag/(lags+1)) * (cross + cross.T)
    bread = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.maximum(np.diag(bread @ meat @ bread) * len(d)/(len(d)-2), 0))
    p = 2 * norm.sf(np.abs(np.divide(beta, se, out=np.full(2, np.inf), where=se > 0)))
    return {'status': 'ok', 'n_days': len(d), 'alpha_daily': float(beta[0]), 'beta': float(beta[1]),
            'alpha_se': float(se[0]), 'beta_se': float(se[1]), 'alpha_p': float(p[0]),
            'beta_p': float(p[1]), 'hac_lags': lags, 'units': 'additive_unit_stake_pnl'}


def feature_acf(lookup, cutoff, lags=(1, 6, 24, 48, 168)):
    """Training-only ACF, averaging pair correlations; never bridge missing hourly bars."""
    from cryptolab.models.data import BUY_FEATURE_COLUMNS
    result = {}
    for feature in BUY_FEATURE_COLUMNS:
        if feature == 'pair':
            continue
        per_lag = {}
        for lag in lags:
            values = []
            for frame in lookup.values():
                s = frame.loc[frame.index < cutoff, feature].replace([np.inf, -np.inf], np.nan)
                shifted = s.copy()
                shifted.index = shifted.index + pd.Timedelta(hours=lag)
                joined = pd.concat([s, shifted], axis=1).dropna()
                if len(joined) > 10 and (joined.std() > 0).all():
                    values.append(float(joined.iloc[:, 0].corr(joined.iloc[:, 1])))
            per_lag[str(lag)] = float(np.mean(values)) if values else None
        result[feature] = per_lag
    return {'status': 'ok', 'cutoff': str(cutoff), 'lags_hours': list(lags), 'features': result}
