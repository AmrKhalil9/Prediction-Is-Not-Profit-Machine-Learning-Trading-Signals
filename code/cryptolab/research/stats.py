"""Dependence-aware inference using NumPy/SciPy only.

References: Politis & Romano (1994), The Stationary Bootstrap, JASA 89;
White (2000), A Reality Check for Data Snooping, Econometrica 68;
Hansen (2005), A Test for Superior Predictive Ability, JBES 23;
Politis & White (2004), Automatic Block-Length Selection, Econometric Reviews 23, with the
Patton, Politis & White (2009) correction, Econometric Reviews 28 (10.1080/07474930802459016);
Bailey & Lopez de Prado (2012), The Sharpe Ratio Efficient Frontier, JPM 39;
Bailey & Lopez de Prado (2014), The Deflated Sharpe Ratio, JPM 40.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import norm


def stationary_bootstrap_indices(n: int, block_len: float, n_boot: int = 1,
                                 seed: int | None = None) -> np.ndarray:
    """Circular geometric blocks (Politis & Romano 1994); shape (n_boot, n)."""
    if n < 1 or n_boot < 1 or not np.isfinite(block_len) or block_len < 1:
        raise ValueError("positive n/n_boot and finite block_len >= 1 required")
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(n_boot, n))
    restart = rng.random((n_boot, n)) < 1 / block_len
    out = starts.copy()
    for t in range(1, n):
        out[:, t] = np.where(restart[:, t], starts[:, t], (out[:, t - 1] + 1) % n)
    return out


def bootstrap_ci(x: np.ndarray, stat: Callable, block_len: float = 5,
                 n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile stationary-block CI; observation order must be chronological."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite observations")
    draws = stationary_bootstrap_indices(len(x), block_len, n_boot, seed)
    return tuple(np.quantile([stat(x[i]) for i in draws], [.025, .975]))


def excess_over_random(model_gross: np.ndarray, random_means: np.ndarray
                       ) -> tuple[float, float]:
    """Fee-free skill: mean gross excess and midrank percentile (0..100).

    Pass model gross trade returns and random repeat mean gross returns, both
    after slippage and before fees. The percentile is not a hypothesis p-value.
    """
    x, r = np.asarray(model_gross, float), np.asarray(random_means, float)
    if not x.size or not r.size:
        return float('nan'), float('nan')
    if not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError("nonfinite returns")
    m = x.mean()
    return float(m - r.mean()), float(100 * ((r < m).mean() + .5 * (r == m).mean()))


def fee_column(fee: float) -> str:
    """Stable per-side fee column name, shared with research parquet writers."""
    return f"net_ret_fee_{fee:.5f}"


def _profitability_fee(gross: np.ndarray | float) -> np.ndarray:
    """Solve (1-f)/(1+f)*(1+g)-1=0; already unprofitable means zero fee tolerance."""
    gross = np.asarray(gross, dtype=float)
    return np.maximum(gross / (2 + gross), 0.)


def break_even_cost(trades_df: Any, random_df: Any = None,
                    fee_grid: Sequence[float] | None = None, *,
                    n_boot: int = 1000, block_len: float = 5, seed: int = 0) -> dict:
    """Absolute model profitability: analytic per-side fee c* = mean_gross/(2+mean_gross).

    Reads only gross_ret and UTC entry_time. cost/ci are per-side fee units;
    round_trip_cost/round_trip_ci are twice those values. Nonpositive gross means
    have zero fee tolerance (status not_profitable), not a fictitious positive root.
    Stationary day-block bootstrap (Politis & Romano 1994) keeps same-day trades
    together, including empty intervening days. Legacy random_df and fee_grid
    arguments are accepted but ignored: neither defines absolute profitability.
    """
    if not len(trades_df):
        return {"cost": np.nan, "ci": (np.nan, np.nan), "round_trip_cost": np.nan,
                "round_trip_ci": (np.nan, np.nan), "status": "no_trades"}
    values = np.asarray(trades_df['gross_ret'], float)
    if not np.isfinite(values).all() or np.any(values < -1):
        raise ValueError("gross returns must be finite and at least -1")
    # UTC timestamps from writer; astype avoids depending on pandas in this module.
    days = np.asarray([str(t.date()) for t in trades_df['entry_time']], dtype='datetime64[D]')
    if np.isnat(days).any():
        raise ValueError("entry_time must not contain missing dates")
    offsets = (days - days.min()).astype(int)
    count = np.bincount(offsets)
    sums = np.zeros(len(count))
    np.add.at(sums, offsets, values)
    draws = stationary_bootstrap_indices(len(count), block_len, n_boot, seed)
    denominators = count[draws].sum(axis=1)
    valid = denominators > 0
    boot = _profitability_fee(sums[draws[valid]].sum(axis=1) / denominators[valid])
    ci = tuple(np.quantile(boot, [.025, .975])) if len(boot) else (np.nan, np.nan)
    cost = float(_profitability_fee(values.mean()))
    return {"cost": cost, "ci": ci, "round_trip_cost": 2 * cost,
            "round_trip_ci": tuple(2 * v for v in ci),
            "status": "not_profitable" if values.mean() <= 0 else "crossing"}


def politis_white_block(x: np.ndarray) -> dict[str, float]:
    """Automatic mean block length for the stationary (SB) and circular (CB) bootstrap of the mean.

    Politis & White (2004) flat-top lag-window rule with the Patton, Politis & White (2009) correction
    (D_SB = 2 g(0)^2, D_CB = 4/3 g(0)^2, as in the np::b.star reference code). The truncation lag m is the
    smallest lag after which K_N consecutive autocorrelations stay inside +-2 sqrt(log10(n)/n); the
    bandwidth is M = 2 m. Block lengths are clipped to [1, min(3 sqrt(n), n/3)]. A constant series gives 1.
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 8 or not np.isfinite(x).all():
        raise ValueError("at least 8 finite observations required")
    z = x - x.mean()
    k_n = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    m_max = int(np.ceil(np.sqrt(n))) + k_n
    c0 = float(z @ z) / n
    if c0 <= 0:
        return {"stationary": 1., "circular": 1., "m": 0, "lags": 0}
    cov = np.array([float(z[k:] @ z[:n - k]) / n for k in range(m_max + 1)])
    rho = cov[1:] / c0
    band = 2 * np.sqrt(np.log10(n) / n)
    inside = np.abs(rho) < band
    m = 0
    for lag in range(1, m_max - k_n + 2):          # smallest m with k_n insignificant autocorrelations after it
        if inside[lag - 1:lag - 1 + k_n].all():
            m = lag - 1
            break
    else:
        m = m_max
    big_m = min(2 * max(m, 1), m_max)
    k = np.arange(-big_m, big_m + 1)
    t = np.abs(k) / big_m
    window = np.where(t <= .5, 1., 2 * (1 - t))
    gamma = cov[np.abs(k)]
    g = float(np.sum(window * np.abs(k) * gamma))
    long_run = float(np.sum(window * gamma))
    cap = max(1., min(3 * np.sqrt(n), n / 3))
    out = {}
    for name, d in (("stationary", 2 * long_run**2), ("circular", 4 / 3 * long_run**2)):
        b = (2 * g**2 / d)**(1 / 3) * n**(1 / 3) if d > 0 else 1.
        out[name] = float(min(max(b, 1.), cap))
    return {**out, "m": int(m), "lags": int(big_m)}


def _benchmark_shift(ix: np.ndarray, benchmark: list, rng: np.random.Generator) -> np.ndarray:
    """Per-replicate change in a column's mean caused by redrawing its random benchmark (review S1).

    d = model - sum_f E_f * count_f per day, with E_f the fixed mean of fold f's random repeats. A replicate
    replaces E_f by one drawn repeat mean per fold (folds are independently seeded), so its mean moves by
    sum_f cbar_f (E_f - r_f) with cbar_f the resampled days' mean trade count in fold f.
    """
    shift = np.zeros((len(ix), len(benchmark)))
    for k, bench in enumerate(benchmark):
        if bench is None:
            continue
        counts, expected, repeats = bench["counts"], bench["expected"], bench["repeats"]
        draws = rng.integers(len(repeats), size=(len(ix), counts.shape[1]))
        picked = repeats[draws, np.arange(counts.shape[1])]
        for b, i in enumerate(ix):
            shift[b, k] = counts[i].mean(axis=0) @ (expected - picked[b])
    return shift


def _loss_bootstrap(loss_diffs: np.ndarray, n_boot: int, block_len: float,
                    seed: int, benchmark: list | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """benchmark: optional per-column list of None or {counts (T,F), expected (F,), repeats (R,F)}; when given,
    each replicate also redraws that column's random-benchmark repeat per fold (S1). Indices of the day
    resampling are unchanged, so benchmark=None reproduces the conditional (fixed-benchmark) result exactly."""
    d = np.asarray(loss_diffs, float)
    if d.ndim != 2 or d.shape[0] < 3 or d.shape[1] < 1 or not np.isfinite(d).all():
        raise ValueError("finite (T >= 3, K >= 1) differences required")
    ix = stationary_bootstrap_indices(len(d), block_len, n_boot, seed)
    means = d.mean(axis=0)
    # Loop over replicates to avoid a B*T*K temporary.
    centered = np.array([d[i].mean(axis=0) - means for i in ix])
    if benchmark is not None:
        centered = centered + _benchmark_shift(ix, benchmark, np.random.default_rng([seed, 1]))
    centered = centered * np.sqrt(len(d))
    # Hansen's stationary-bootstrap long-run variance estimator, equation (6).
    z = d - means
    n, p = len(d), 1 / block_len
    variance = (z * z).mean(axis=0)
    for lag in range(1, n):
        weight = (1 - lag / n) * (1 - p)**lag + (lag / n) * (1 - p)**(n - lag)
        variance += 2 * weight * (z[:-lag] * z[lag:]).sum(axis=0) / n
    scale = np.sqrt(np.maximum(variance, np.finfo(float).eps))
    return means * np.sqrt(n), centered, scale


def spa_test(loss_diffs: np.ndarray, n_boot: int = 1000, block_len: float = 5,
             seed: int = 0, benchmark: list | None = None) -> dict[str, float]:
    """Hansen (2005) studentized SPA; positive = benchmark loss minus model loss.

    All columns share bootstrap indices. Consistent recentering retains only
    clearly inferior models' negative means; lower retains every negative mean,
    upper imposes the least-favorable zero mean. Uses finite-sample +1 p-values.
    """
    observed, boot, scale = _loss_bootstrap(loss_diffs, n_boot, block_len, seed, benchmark)
    t = max(0., float(np.max(observed / scale)))
    cutoff = -np.sqrt(2 * np.log(np.log(len(loss_diffs))))
    centers = {"lower": np.minimum(observed, 0), "upper": np.zeros_like(observed),
               "consistent": np.where(observed / scale < cutoff, observed, 0.)}
    return {name: float((1 + np.sum(np.maximum(0, ((boot + c) / scale).max(axis=1)) >= t)) /
                        (n_boot + 1)) for name, c in centers.items()}


def reality_check(loss_diffs: np.ndarray, n_boot: int = 1000, block_len: float = 5,
                  seed: int = 0, benchmark: list | None = None) -> float:
    """White (2000) unstudentized, least-favorable max-mean reality check."""
    observed, boot, _ = _loss_bootstrap(loss_diffs, n_boot, block_len, seed, benchmark)
    t = max(0., float(observed.max()))
    return float((1 + np.sum(np.maximum(0, boot.max(axis=1)) >= t)) / (n_boot + 1))


def probabilistic_sharpe(sr: float, n_obs: int, skew: float = 0., kurt: float = 3.,
                         benchmark_sr: float = 0.) -> float:
    """Bailey & Lopez de Prado (2012) PSR; unannualized SR, Pearson kurtosis."""
    v = 1 - skew * sr + (kurt - 1) * sr**2 / 4
    if n_obs < 2 or v <= 0 or not np.isfinite([sr, skew, kurt, benchmark_sr]).all():
        raise ValueError("invalid moments or observation count")
    return float(norm.cdf((sr - benchmark_sr) * np.sqrt(n_obs - 1) / np.sqrt(v)))


def deflated_sharpe(sr: float, n_trials: int, sr_var_across_trials: float,
                    n_obs: int, skew: float = 0., kurt: float = 3.) -> float:
    """Bailey & Lopez de Prado (2014) DSR, expected maximum of independent trials.

    n_trials is the effective independent trial count; variance is across trial
    Sharpe estimates, not the sampling variance of one selected strategy.
    """
    if n_trials < 1 or sr_var_across_trials < 0 or not np.isfinite(sr_var_across_trials):
        raise ValueError("invalid trial count or variance")
    gamma = 0.5772156649015329
    benchmark = 0. if n_trials == 1 else np.sqrt(sr_var_across_trials) * (
        (1 - gamma) * norm.ppf(1 - 1 / n_trials) + gamma * norm.ppf(1 - 1 / (n_trials * np.e)))
    return probabilistic_sharpe(sr, n_obs, skew, kurt, float(benchmark))
