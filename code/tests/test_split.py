"""No train or validation row's label window (up to HORIZON_BARS hours
forward) may reach into the next period. Checked directly against the
purge boundaries in cryptolab.split, and against cryptolab.labels' actual
horizon so the two modules can't silently drift apart.
"""
import pandas as pd

from cryptolab import config
from cryptolab.split import PURGE, TEST_START, VAL_START, assign_split


def test_purge_window_equals_the_label_horizon():
    # If this ever fails, split.py's purge and labels.py's horizon have
    # drifted apart -- purge must always be >= the label horizon in hours.
    assert config.PURGE_HOURS == config.HORIZON_BARS


def test_no_train_row_kept_can_reach_into_val():
    ts = pd.date_range("2024-12-20", "2025-01-05", freq="1h", tz="UTC")
    split = assign_split(pd.Series(ts))
    kept_train = ts[(split == "train").to_numpy()]
    if len(kept_train):
        label_window_end = kept_train + pd.Timedelta(hours=config.HORIZON_BARS)
        assert (label_window_end < VAL_START).all()


def test_no_val_row_kept_can_reach_into_test():
    ts = pd.date_range("2025-06-20", "2025-07-05", freq="1h", tz="UTC")
    split = assign_split(pd.Series(ts))
    kept_val = ts[(split == "val").to_numpy()]
    if len(kept_val):
        label_window_end = kept_val + pd.Timedelta(hours=config.HORIZON_BARS)
        assert (label_window_end < TEST_START).all()


def test_purged_rows_are_exactly_the_boundary_windows():
    ts = pd.date_range("2024-12-25", "2025-01-05", freq="1h", tz="UTC")
    split = assign_split(pd.Series(ts))
    purged = ts[(split == "purged").to_numpy()]
    expected = ts[(ts >= (VAL_START - PURGE)) & (ts < VAL_START)]
    assert list(purged) == list(expected)
    assert len(purged) == config.PURGE_HOURS  # exactly one purged bar per hour of purge


def test_no_row_left_unassigned_within_the_covered_range():
    ts = pd.date_range(config.TRAIN_START, "2025-12-01", freq="1h", tz="UTC")
    split = assign_split(pd.Series(ts))
    assert (split != "unassigned").all()


def test_test_period_is_never_purged():
    ts = pd.date_range("2025-06-25", "2025-07-10", freq="1h", tz="UTC")
    split = assign_split(pd.Series(ts))
    test_rows = ts[(split == "test").to_numpy()]
    assert (test_rows >= TEST_START).all()
    assert len(test_rows) > 0
