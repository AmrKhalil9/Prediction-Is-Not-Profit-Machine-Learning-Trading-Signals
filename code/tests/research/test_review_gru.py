"""Post-review GRU sequence availability (item e)."""
import numpy as np
import pandas as pd

from cryptolab.research.review_gru import sequence_positions


def _index(unit):
    ts = pd.date_range('2024-01-01', periods=120, freq='h', tz='UTC')
    ts = ts.delete(70)   # one missing hourly bar at 2024-01-03 22:00
    return pd.DatetimeIndex(ts).as_unit(unit)


def test_sequence_positions_is_unit_safe_and_rejects_warmup_and_gaps():
    for unit in ('ms', 'us', 'ns'):   # stored feature parquet indexes are ms-unit
        index = _index(unit)
        times = index[[10, 47, 60, 69, 70, 100, 116, 117]]
        positions, good = sequence_positions(index, times)
        assert positions.tolist() == [10, 47, 60, 69, 70, 100, 116, 117]
        # 10: warmup; 47/60/69: contiguous; 70..116: window spans the gap; 117: first full window after it
        assert good.tolist() == [False, True, True, True, False, False, False, True], unit


def test_sequence_positions_matches_bruteforce_definition():
    rng = np.random.default_rng(0)
    full = pd.date_range('2024-01-01', periods=400, freq='h', tz='UTC')
    index = pd.DatetimeIndex(full[np.sort(rng.choice(400, 380, replace=False))]).as_unit('ms')
    positions, good = sequence_positions(index, index)
    for j, pos in enumerate(positions):
        window = index[max(pos-47, 0):pos+1]
        expected = pos >= 47 and bool(np.all(np.diff(window) == pd.Timedelta(hours=1)))
        assert good[j] == expected
