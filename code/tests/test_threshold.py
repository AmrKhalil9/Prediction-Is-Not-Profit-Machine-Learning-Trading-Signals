import numpy as np
import pytest

from cryptolab.models.threshold import ROUND_TRIP_COST, pick_buy_threshold


def test_pick_buy_threshold_hand_made_curve():
    """Two threshold bands with known, hand-computed win rates. Expected net return
    per trade = win_rate*tp + (1-win_rate)*sl - cost. With tp=0.03, sl=-0.02,
    cost=0.003: at win_rate=0.50 -> 0.5*0.03 - 0.5*0.02 - 0.003 = 0.002;
    at win_rate=0.30 -> 0.3*0.03 - 0.7*0.02 - 0.003 = -0.0071. The higher
    (rarer, higher-precision) band should be picked as long as it clears
    min_signals."""
    n_low, n_high = 400, 150
    # low band: threshold 0.3-0.6, win rate 0.30; high band: threshold 0.6-0.9, win rate 0.50
    probs = np.concatenate([np.full(n_low, 0.4), np.full(n_high, 0.7)])
    rng = np.random.default_rng(0)
    wins_low = rng.random(n_low) < 0.30
    wins_high = rng.random(n_high) < 0.50
    wins = np.concatenate([wins_low, wins_high])

    result = pick_buy_threshold(probs, wins, thresholds=np.array([0.3, 0.6, 0.9]), min_signals=100)

    assert result.threshold == 0.6
    assert result.n_signals == n_high
    assert result.expected_net_return == pytest.approx(
        result.win_rate * 0.03 + (1 - result.win_rate) * (-0.02) - ROUND_TRIP_COST
    )
    # the curve reports every candidate threshold, including the excluded 0.9 one
    assert set(result.curve["threshold"]) == {0.3, 0.6, 0.9}


def test_pick_buy_threshold_enforces_min_signals():
    # only 50 rows total ever clear any threshold -> nothing meets min_signals=100
    probs = np.full(50, 0.9)
    wins = np.ones(50, dtype=bool)
    with pytest.raises(ValueError):
        pick_buy_threshold(probs, wins, thresholds=np.array([0.5, 0.9]), min_signals=100)


def test_pick_buy_threshold_prefers_higher_expected_return_within_eligible_set():
    """A threshold with more signals but a lower win rate should lose to a rarer,
    higher-precision threshold, as long as both clear min_signals."""
    n = 1000
    probs = np.where(np.arange(n) < 500, 0.4, 0.8)  # 500 low-confidence, 500 high-confidence
    rng = np.random.default_rng(1)
    wins = np.concatenate([rng.random(500) < 0.20, rng.random(500) < 0.55])

    result = pick_buy_threshold(probs, wins, thresholds=np.array([0.4, 0.8]), min_signals=100)

    assert result.threshold == 0.8
    assert result.n_signals == 500


def test_pick_buy_threshold_reports_coverage_and_precision_curve():
    n = 300
    probs = np.linspace(0.0, 1.0, n)
    rng = np.random.default_rng(2)
    wins = rng.random(n) < (0.2 + 0.5 * probs)  # higher prob -> higher true win rate

    result = pick_buy_threshold(probs, wins, min_signals=100)

    assert (result.curve["coverage"] <= 1.0).all()
    assert (result.curve["coverage"] >= 0.0).all()
    # precision should trend upward as threshold rises (allow some sampling noise)
    eligible = result.curve.dropna(subset=["precision"])
    low_half = eligible[eligible["threshold"] < 0.5]["precision"].mean()
    high_half = eligible[eligible["threshold"] >= 0.5]["precision"].mean()
    assert high_half > low_half
