"""Weight-of-evidence binning, information value, logistic scorecard, and validation metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss


def woe_bins(x: pd.Series, y: pd.Series, n_bins=10):
    """Quantile bins -> WoE = ln(%good / %bad) per bin; IV = sum((%good-%bad)*WoE)."""
    if x.nunique() <= n_bins:
        edges = np.sort(x.unique()).astype(float)
        edges = np.r_[-np.inf, (edges[:-1] + edges[1:]) / 2, np.inf]
    else:
        edges = np.unique(np.r_[-np.inf, x.quantile(np.linspace(0, 1, n_bins + 1)[1:-1]).values, np.inf])
    b = pd.cut(x, edges, include_lowest=True)
    t = pd.crosstab(b, y)
    t.columns = ["good", "bad"]
    t = t + 0.5                                   # avoid log(0) in empty cells
    t["pct_good"] = t["good"] / t["good"].sum()
    t["pct_bad"] = t["bad"] / t["bad"].sum()
    t["bad_rate"] = t["bad"] / (t["good"] + t["bad"])
    t["woe"] = np.log(t["pct_good"] / t["pct_bad"])
    t["iv"] = (t["pct_good"] - t["pct_bad"]) * t["woe"]
    return edges, t


def woe_transform(x, edges, table):
    b = pd.cut(x, edges, include_lowest=True)
    return b.map(table["woe"]).astype(float).fillna(0.0)


def ks_stat(y, p):
    d = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False)
    cum_bad = (d["y"] == 1).cumsum() / (d["y"] == 1).sum()
    cum_good = (d["y"] == 0).cumsum() / (d["y"] == 0).sum()
    return float((cum_bad - cum_good).max())


def psi(expected, actual, bins=10):
    """Population stability index between two score distributions (<0.1 stable, >0.25 shifted)."""
    q = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    e = np.histogram(expected, q)[0] / len(expected) + 1e-6
    a = np.histogram(actual, q)[0] / len(actual) + 1e-6
    return float(((a - e) * np.log(a / e)).sum())


def metrics(y, p):
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p), "Brier": brier_score_loss(y, p),
            "Mean PD": float(np.mean(p)), "Observed default rate": float(np.mean(y))}


def calibration(y, p, n=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), n, labels=range(1, n + 1))
    return d.groupby("decile", observed=True).agg(accounts=("y", "size"), predicted_pd=("p", "mean"), observed_default=("y", "mean"))


def to_points(p, pdo=20, base_score=600, base_odds=50):
    """Standard scorecard scaling: 600 points = 50:1 good:bad odds, every 20 points doubles the odds."""
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    odds = (1 - p) / p
    return offset + factor * np.log(odds)
