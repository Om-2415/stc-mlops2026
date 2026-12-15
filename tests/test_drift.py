"""Drift: the simulated shift, PSI and the retraining rule."""
import numpy as np
import pytest

from src.drift import TORQUE, apply_drift, decide, make_window, psi, reference


def test_psi_is_near_zero_for_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(40, 10, 8000), rng.normal(40, 10, 1000)
    assert psi(a, b) < 0.05
    assert psi(a, b * 1.15) > 0.2


def test_apply_drift_shifts_torque_and_temperatures_only(processed):
    test = processed[1].head(50)
    d = apply_drift(test)
    assert np.allclose(d[TORQUE], (test[TORQUE] * 1.15).round(1))
    assert np.allclose(d["Air temperature [K]"] - test["Air temperature [K]"], 3.0, atol=0.051)
    assert np.allclose(d["Process temperature [K]"] - test["Process temperature [K]"], 3.0, atol=0.051)
    assert d["Tool wear [min]"].equals(test["Tool wear [min]"])


@pytest.mark.parametrize("torque_psi,n,fired", [(0.05, 0, False), (0.25, 0, True), (0.05, 3, True), (0.2, 2, False)])
def test_retraining_rule(torque_psi, n, fired):
    assert decide(torque_psi, n)[0] is fired


def test_trigger_fires_on_drifted_window_and_not_on_normal(processed):
    pytest.importorskip("evidently")
    from src.drift import evidently_drift

    ref = reference()
    for window, expected in (("normal", False), ("drifted", True)):
        cur = make_window(window)
        _, table, n_drifted, _ = evidently_drift(ref, cur)
        assert decide(psi(ref[TORQUE], cur[TORQUE]), n_drifted)[0] is expected
    assert set(table.loc[table["drifted"], "feature"]) == {TORQUE, "Air temperature [K]", "Process temperature [K]"}
