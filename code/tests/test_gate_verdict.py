import math

import pytest

from cryptolab.models.gate import decide_verdict, risk_adjusted_ratio


GOOD = dict(n_trades=150, avg_net_ret=0.01, percentile=97.0, model_rar=2.0, bnh_rar=1.0)


def test_all_checks_pass():
    v = decide_verdict(**GOOD)
    assert v.passed is True
    assert all(v.checks.values())
    assert v.reasons == []


def test_fails_below_min_trades_boundary():
    v = decide_verdict(**{**GOOD, "n_trades": 99})
    assert v.passed is False
    assert v.checks["min_trades"] is False

    v_at_boundary = decide_verdict(**{**GOOD, "n_trades": 100})
    assert v_at_boundary.checks["min_trades"] is True


def test_fails_on_zero_or_negative_net_return():
    v_zero = decide_verdict(**{**GOOD, "avg_net_ret": 0.0})
    assert v_zero.passed is False
    assert v_zero.checks["positive_net_return"] is False

    v_negative = decide_verdict(**{**GOOD, "avg_net_ret": -0.001})
    assert v_negative.passed is False


def test_percentile_boundary_is_inclusive():
    v_at_95 = decide_verdict(**{**GOOD, "percentile": 95.0})
    assert v_at_95.checks["beats_random"] is True

    v_below_95 = decide_verdict(**{**GOOD, "percentile": 94.999})
    assert v_below_95.checks["beats_random"] is False
    assert v_below_95.passed is False


def test_risk_adjusted_requires_strictly_better_than_buy_and_hold():
    v_tie = decide_verdict(**{**GOOD, "model_rar": 1.0, "bnh_rar": 1.0})
    assert v_tie.checks["beats_buy_and_hold_risk_adjusted"] is False
    assert v_tie.passed is False

    v_worse = decide_verdict(**{**GOOD, "model_rar": 0.5, "bnh_rar": 1.0})
    assert v_worse.checks["beats_buy_and_hold_risk_adjusted"] is False


def test_nan_inputs_fail_safe_instead_of_raising():
    v = decide_verdict(n_trades=150, avg_net_ret=float("nan"), percentile=float("nan"),
                        model_rar=float("nan"), bnh_rar=1.0)
    assert v.passed is False
    assert v.checks["positive_net_return"] is False
    assert v.checks["beats_random"] is False
    assert v.checks["beats_buy_and_hold_risk_adjusted"] is False


def test_none_bnh_rar_fails_safe():
    v = decide_verdict(**{**GOOD, "bnh_rar": None})
    assert v.passed is False
    assert v.checks["beats_buy_and_hold_risk_adjusted"] is False


def test_multiple_reasons_reported_together():
    v = decide_verdict(n_trades=10, avg_net_ret=-0.01, percentile=10.0, model_rar=0.1, bnh_rar=1.0)
    assert v.passed is False
    assert len(v.reasons) == 4


def test_risk_adjusted_ratio_zero_drawdown():
    assert risk_adjusted_ratio(0.05, 0.0) == float("inf")
    assert math.isnan(risk_adjusted_ratio(-0.05, 0.0))
    assert risk_adjusted_ratio(0.05, -0.02) == pytest.approx(2.5)
