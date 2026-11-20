import numpy as np
import pandas as pd
from pd.scorecard import woe_bins, ks_stat, psi, to_points
from pd.capital import ead, irb_capital_k


def test_woe_sign_and_iv():
    x = pd.Series([0] * 50 + [1] * 50)
    y = pd.Series([0] * 45 + [1] * 5 + [0] * 25 + [1] * 25)
    _, t = woe_bins(x, y)
    assert t["woe"].iloc[0] > 0 > t["woe"].iloc[1]     # safer bin has positive WoE
    assert t["iv"].sum() > 0.3


def test_ks_perfect_and_random():
    y = np.r_[np.zeros(100), np.ones(100)]
    assert abs(ks_stat(y, np.r_[np.zeros(100), np.ones(100)]) - 1) < 1e-12
    rng = np.random.default_rng(0)
    assert ks_stat(y, rng.random(200)) < 0.25


def test_psi_identical_is_zero():
    s = np.random.default_rng(1).random(1000)
    assert psi(s, s) < 1e-6


def test_score_scaling():
    p_at_base = 1 / 11                                   # odds 10:1
    assert abs(to_points(np.array([p_at_base]), base_odds=10)[0] - 600) < 1e-9
    p_double = 1 / 21                                    # odds 20:1
    assert abs(to_points(np.array([p_double]), base_odds=10)[0] - 620) < 1e-9


def test_ead_and_irb():
    assert ead(np.array([400.0]), np.array([1000.0]))[0] == 400 + 0.75 * 600
    k = irb_capital_k(np.array([0.005, 0.02, 0.10]))
    assert np.all(np.diff(k) > 0) and np.all(k < 0.45) and np.all(k > 0)
