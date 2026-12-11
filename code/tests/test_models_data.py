import pandas as pd
import pytest

from cryptolab.models.data import (
    BUY_FEATURE_COLUMNS,
    EXCLUDED_COLUMNS,
    SELL_FEATURE_COLUMNS,
    SplitTracker,
    assert_features_clean,
    load_pooled_buy,
    load_pooled_sell,
)


def test_buy_and_sell_feature_lists_exclude_bookkeeping_and_labels():
    assert not (set(BUY_FEATURE_COLUMNS) & EXCLUDED_COLUMNS)
    assert not (set(SELL_FEATURE_COLUMNS) & EXCLUDED_COLUMNS)
    # pair is an intentional categorical input, never a bookkeeping/label column
    assert "pair" in BUY_FEATURE_COLUMNS and "pair" in SELL_FEATURE_COLUMNS


def test_assert_features_clean_raises_on_excluded_column():
    with pytest.raises(AssertionError):
        assert_features_clean(["return_1h", "split"])
    with pytest.raises(AssertionError):
        assert_features_clean(["return_1h", "row_idx"])
    assert_features_clean(["return_1h", "pair"])  # does not raise


def _write_features_parquet(root, pair, rows):
    (root / "features").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(root / "features" / f"{pair}.parquet", index=False)


def _write_sell_parquet(root, pair, rows):
    (root / "labels").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(root / "labels" / f"{pair}_sell.parquet", index=False)


def test_load_pooled_buy_drops_purged_and_nan_label_rows(tmp_path):
    ts = pd.date_range("2023-01-01", periods=6, freq="h", tz="UTC")
    rows = [
        {"ts": ts[0], "return_1h": 0.1, "buy_label": "WIN", "split": "train"},
        {"ts": ts[1], "return_1h": 0.2, "buy_label": "LOSS", "split": "train"},
        {"ts": ts[2], "return_1h": 0.3, "buy_label": "WIN", "split": "purged"},
        {"ts": ts[3], "return_1h": 0.4, "buy_label": None, "split": "train"},
        {"ts": ts[4], "return_1h": 0.5, "buy_label": "WIN", "split": "val"},
        {"ts": ts[5], "return_1h": 0.6, "buy_label": "LOSS", "split": "test"},
    ]
    _write_features_parquet(tmp_path, "AAAUSDT", rows)

    tracker = SplitTracker()
    train_df = load_pooled_buy(tmp_path, ["AAAUSDT"], ["train"], tracker)

    assert len(train_df) == 2  # purged row and NaN-label row both dropped
    assert set(train_df["buy_label"]) == {"WIN", "LOSS"}
    assert tracker.accessed == {"train"}


def test_load_pooled_sell_drops_purged_and_nan_label_rows(tmp_path):
    ts = pd.date_range("2023-01-01", periods=4, freq="h", tz="UTC")
    rows = [
        {"ts": ts[0], "hours_held": 0, "sell_label": "HOLD", "split": "train", "row_idx": 1, "entry_idx": 0},
        {"ts": ts[1], "hours_held": 1, "sell_label": "EXIT", "split": "purged", "row_idx": 2, "entry_idx": 0},
        {"ts": ts[2], "hours_held": 2, "sell_label": None, "split": "train", "row_idx": 3, "entry_idx": 0},
        {"ts": ts[3], "hours_held": 3, "sell_label": "EXIT", "split": "val", "row_idx": 4, "entry_idx": 0},
    ]
    _write_sell_parquet(tmp_path, "AAAUSDT", rows)

    tracker = SplitTracker()
    val_df = load_pooled_sell(tmp_path, ["AAAUSDT"], ["val"], tracker)

    assert len(val_df) == 1
    assert val_df.iloc[0]["sell_label"] == "EXIT"
    assert tracker.accessed == {"val"}


def test_split_tracker_records_across_calls(tmp_path):
    ts = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
    rows = [
        {"ts": ts[0], "buy_label": "WIN", "split": "train"},
        {"ts": ts[1], "buy_label": "LOSS", "split": "val"},
        {"ts": ts[2], "buy_label": "WIN", "split": "test"},
    ]
    _write_features_parquet(tmp_path, "AAAUSDT", rows)

    tracker = SplitTracker()
    load_pooled_buy(tmp_path, ["AAAUSDT"], ["train"], tracker)
    load_pooled_buy(tmp_path, ["AAAUSDT"], ["val"], tracker)
    assert tracker.accessed == {"train", "val"}
    assert "test" not in tracker.accessed  # the no-test-before-gate property under test

    load_pooled_buy(tmp_path, ["AAAUSDT"], ["test"], tracker)
    assert tracker.accessed == {"train", "val", "test"}
