"""End-to-end smoke test of cryptolab.models.gate on a small synthetic dataset
written in the exact real on-disk layout (see tests/conftest.py:write_gate_dataset).

The synthetic data is a plain random walk with no engineered predictive edge, so
the gate is expected to FAIL -- and that is itself a useful check: if pure noise
ever PASSED the gate, that would point at a leakage bug (e.g. test touched before
the gate step, or a threshold/backtest wired up so it can't help but look good).
"""
from __future__ import annotations

import json

from cryptolab.models.data import SplitTracker, discover_pairs, load_pooled_buy
from cryptolab.models.gate import GateConfig, run_gate
from cryptolab.models.lgbm import LGBMConfig
from tests.conftest import write_gate_dataset

PAIRS = ["AAAUSDT", "BBBUSDT"]
# Calendar dates (train/val/test) are fixed by cryptolab.config, so the fixture
# necessarily spans years of hourly bars just like the real data; the end date
# only controls how much test-period tail is added on top of that, so it is
# kept short here purely to keep this smoke test's runtime reasonable -- the
# SELL-model backtest hook calls the model once per open-trade-bar (see
# cryptolab/models/gate.py:make_sell_fn), which is the dominant cost.
END = "2025-08-15"

# Small/fast LightGBM config -- this test is about plumbing correctness, not
# model quality, so keep boosting rounds low to keep the suite fast.
FAST_LGBM = LGBMConfig(num_leaves=15, max_boost_rounds=60, early_stopping_rounds=10, min_child_samples=50)


def _fast_cfg() -> GateConfig:
    return GateConfig(lgbm=FAST_LGBM, random_repeats=10, sell_thresholds=(0.4, 0.6))


def test_gate_end_to_end_smoke(tmp_path):
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    write_gate_dataset(data_root, PAIRS, end=END)

    report = run_gate(data_root, out_dir, pairs=PAIRS, cfg=_fast_cfg())

    # --- outputs exist and are well-formed -----------------------------------
    assert (out_dir / "GATE.md").exists()
    assert (out_dir / "gate.json").exists()
    on_disk = json.loads((out_dir / "gate.json").read_text())
    assert on_disk["pairs"] == PAIRS
    assert "PASS" in on_disk

    # --- enough data flowed through every stage ------------------------------
    assert report["n_train_buy_rows"] > 1000
    assert report["n_val_buy_rows"] > 1000
    assert report["n_test_buy_rows"] > 100
    assert report["buy_threshold"]["n_val_signals"] >= 100

    without_sell = report["test"]["without_sell_model"]["metrics"]
    with_sell = report["test"]["with_sell_model"]["metrics"]
    assert without_sell["n_trades"] >= 1
    assert with_sell["n_trades"] >= 1

    # --- feature hygiene: neither model's inputs ever include the excluded cols
    from cryptolab.models.data import EXCLUDED_COLUMNS
    for row in report["feature_importance_buy"]:
        assert row["feature"] not in EXCLUDED_COLUMNS
    for row in report["feature_importance_sell"]:
        assert row["feature"] not in EXCLUDED_COLUMNS

    # --- calibration reported for both models --------------------------------
    assert 0.0 <= report["buy_model"]["ece_after"] <= 1.0
    assert 0.0 <= report["sell_model"]["ece_after"] <= 1.0

    # --- the headline verdict is well-formed and, on pure noise, false -------
    verdict = report["test"]["without_sell_model"]["verdict"]
    assert set(verdict["checks"]) == {
        "min_trades", "positive_net_return", "beats_random", "beats_buy_and_hold_risk_adjusted",
    }
    assert verdict["passed"] is False  # no real edge in random-walk synthetic data
    assert report["PASS"] is False


def test_gate_never_touches_test_before_the_final_step(tmp_path, monkeypatch):
    """Instrument load_pooled_buy so we can see exactly when "test" first enters
    the SplitTracker, and assert it is only after train/val have both already
    been read for both models and both thresholds have been picked."""
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    write_gate_dataset(data_root, PAIRS, end=END)

    calls = []
    import cryptolab.models.gate as gate_mod

    real_load_pooled_buy = gate_mod.load_pooled_buy

    def spy(root, pairs, splits, tracker=None):
        calls.append(tuple(splits))
        return real_load_pooled_buy(root, pairs, splits, tracker)

    monkeypatch.setattr(gate_mod, "load_pooled_buy", spy)

    report = run_gate(data_root, out_dir, pairs=PAIRS, cfg=_fast_cfg())

    # exactly one call touches "test", and it is the last load_pooled_buy call
    test_call_indices = [i for i, c in enumerate(calls) if "test" in c]
    assert test_call_indices == [len(calls) - 1]
    # every call before it is train or val only
    for c in calls[:-1]:
        assert "test" not in c
    assert report["splits_accessed_before_test"] == sorted({"train", "val"})


def test_gate_raises_on_missing_pairs(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        run_gate(tmp_path / "empty", tmp_path / "out", pairs=None)


def test_discover_pairs_matches_written_fixture(tmp_path):
    data_root = tmp_path / "data"
    write_gate_dataset(data_root, PAIRS[:2])
    assert discover_pairs(data_root) == sorted(PAIRS[:2])


def test_load_pooled_buy_rejects_test_by_omission(tmp_path):
    """Sanity check on the loader itself: asking for splits=["train","val"] never
    yields a row whose split is "test" (a second, cheaper line of defense besides
    the tracker)."""
    data_root = tmp_path / "data"
    write_gate_dataset(data_root, PAIRS[:1])
    tracker = SplitTracker()
    df = load_pooled_buy(data_root, PAIRS[:1], ["train", "val"], tracker)
    assert set(df["split"]) <= {"train", "val"}
