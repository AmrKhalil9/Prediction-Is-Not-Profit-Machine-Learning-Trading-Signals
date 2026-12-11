"""Barrier configuration and compact prediction artifacts for offline research."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cryptolab import config
from cryptolab.labels import compute_buy_labels


@dataclass(frozen=True)
class Barrier:
    """BUY barriers: positive TP, negative SL, and a positive number of 1h bars."""
    tp: float = config.TP_PCT
    sl: float = config.SL_PCT
    horizon_bars: int = config.HORIZON_BARS

    def __post_init__(self) -> None:
        if (not np.isfinite([self.tp, self.sl]).all() or self.tp <= 0 or
                not -1 < self.sl < 0 or isinstance(self.horizon_bars, bool) or
                not isinstance(self.horizon_bars, (int, np.integer)) or self.horizon_bars < 1):
            raise ValueError('require tp > 0, -1 < sl < 0, and positive integer horizon_bars')

    def label_config(self) -> SimpleNamespace:
        """Adapt to labels.py's existing cfg argument without changing that module."""
        return SimpleNamespace(TP_PCT=self.tp, SL_PCT=self.sl, HORIZON_BARS=self.horizon_bars)


def relabel_lookup(lookup: dict[str, pd.DataFrame], candles: dict[str, pd.DataFrame],
                   barrier: Barrier) -> dict[str, pd.DataFrame]:
    """Recompute BUY targets through labels.py and align by candle timestamp.

    Only callers requesting a non-default barrier use this. Drop any stored
    default-barrier outcome rather than misattribute it to the new horizon.
    """
    result = {}
    for pair, rows in lookup.items():
        frame = rows.drop(columns=['label_mid_ret'], errors='ignore').copy()
        labels = compute_buy_labels(candles[pair], cfg=barrier.label_config())
        frame['buy_label'] = labels.reindex(frame.index).to_numpy()
        result[pair] = frame
    return result


def prediction_frame(rows: pd.DataFrame | None = None,
                     probabilities: np.ndarray | None = None) -> pd.DataFrame:
    """Every scored row, in score order; missing outcomes stay NaN, floats are float32.

    label_mid_ret is copied only when explicitly supplied by the label table;
    no trade outcome is substituted for a row's label-window outcome.
    """
    if rows is None:
        return pd.DataFrame({'pair': pd.Series(dtype='str'),
                             'time': pd.Series(dtype='datetime64[ns, UTC]'),
                             'probability': pd.Series(dtype='float32'),
                             'label': pd.Series(dtype='float32')})
    if probabilities is None or len(rows) != len(probabilities):
        raise ValueError('one probability per scored row required')
    labels = rows['buy_label'] if 'buy_label' in rows else pd.Series(np.nan, index=rows.index)
    result = pd.DataFrame({'pair': rows.pair.to_numpy(),
                           'time': pd.to_datetime(rows.ts, utc=True).to_numpy(),
                           'probability': np.asarray(probabilities, dtype=np.float32),
                           'label': labels.map({'WIN': 1., 'LOSS': 0.}).to_numpy(dtype=np.float32)})
    if 'label_mid_ret' in rows:
        result['label_mid_ret'] = rows['label_mid_ret'].to_numpy(dtype=np.float32)
    return result
