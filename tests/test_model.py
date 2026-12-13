"""Model layer: minimum performance, invariance and directional tests."""
import numpy as np

from src.features import add_engineered
from src.model import evaluate

# Recall threshold. The untuned Day 1 random forest (raw features, threshold 0.5) catches 0.72 of the
# 68 test-set failures. The tuned champion catches 0.90. 0.80 sits between the two: a regression to an
# untuned model fails CI, while the tuned model has a margin of about 6 failures for seed noise.
# A missed failure costs an unplanned stop, so recall is the metric we protect.
# This is the same gate src/register.py applies before moving the @champion alias.
MIN_RECALL = 0.80
MIN_PRECISION = 0.50   # the constraint used in the Optuna search: at most one false alarm per true one


def test_minimum_performance(model, test_xy):
    X, y = test_xy
    m = evaluate(model, X, y)
    assert m["recall_failure"] >= MIN_RECALL, m
    assert m["precision_failure"] >= MIN_PRECISION, m


def test_invariance_to_identifiers(model, test_xy):
    """Changing UDI or Product ID must not change any prediction."""
    X, _ = test_xy
    base = model.predict_proba(X)[:, 1]
    changed = X.copy()
    changed["UDI"] = changed["UDI"] + 100_000
    changed["Product ID"] = "X" + changed["Product ID"].str[::-1]
    # atol absorbs float rounding from the forest's parallel averaging (about 1e-16).
    np.testing.assert_allclose(model.predict_proba(changed)[:, 1], base, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(changed), model.predict(X))


# Directional test settings.
TORQUE_STEP, WEAR_STEP = 10, 50        # Nm, min: a clearly heavier load and a more worn tool
MAX_DROP = 0.05                        # a probability drop smaller than this is forest noise
MAX_SHARE_DROPPED = 0.05               # at most 5% of rows may drop by more than MAX_DROP
POWER_BAND = (3500, 9000)              # W: outside this band the machine has power failures


def test_directional_torque_and_tool_wear(model, test_xy, processed):
    """Raising torque and tool wear must not lower the failure probability.

    Checked on rows where the change stays physically comparable: power inside the normal band
    before and after (below 3,500 W more torque genuinely *reduces* the power-failure risk) and
    tool wear inside the training range (no extrapolation).
    """
    X, _ = test_xy
    stressed = X.copy()
    stressed["Torque [Nm]"] += TORQUE_STEP
    stressed["Tool wear [min]"] += WEAR_STEP
    power = add_engineered(X)["Power [W]"]
    power_after = add_engineered(stressed)["Power [W]"]
    domain = ((power >= POWER_BAND[0]) & (power_after <= POWER_BAND[1])
              & (stressed["Tool wear [min]"] <= processed[0]["Tool wear [min]"].max())).to_numpy()
    assert domain.sum() > 1000, "too few rows to test"

    base = model.predict_proba(X[domain])[:, 1]
    after = model.predict_proba(stressed[domain])[:, 1]
    share_dropped = ((base - after) > MAX_DROP).mean()
    assert after.mean() > base.mean()
    assert share_dropped <= MAX_SHARE_DROPPED, f"{share_dropped:.1%} of rows got a lower failure probability"
