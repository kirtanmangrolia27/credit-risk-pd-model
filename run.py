"""Train and validate a credit-card probability-of-default model, then size expected loss and Basel capital.

python run.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from pd.features import load_raw, engineer
from pd.scorecard import woe_bins, woe_transform, metrics, calibration, psi, to_points
from pd.capital import ead, irb_capital_k

SEED = 42
raw = load_raw()
X, y = engineer(raw), raw["default"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)

# ---- 1. WoE binning + information value (fit on training data only) ----
bins, ivs = {}, {}
for c in X.columns:
    edges, tab = woe_bins(Xtr[c], ytr)
    bins[c] = (edges, tab); ivs[c] = tab["iv"].sum()
iv = pd.Series(ivs).sort_values(ascending=False)
selected = iv[iv >= 0.02].index.tolist()          # drop "useless" predictors (IV < 0.02)
Wtr = pd.DataFrame({c: woe_transform(Xtr[c], *bins[c]) for c in selected})
Wte = pd.DataFrame({c: woe_transform(Xte[c], *bins[c]) for c in selected})

# ---- 2. Logistic scorecard on WoE features ----
# WoE is built so that higher WoE = safer, so every coefficient must be negative. A positive sign means the
# feature is fighting a correlated one (multicollinearity); drop it and refit until all signs are right.
while True:
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Wtr[selected], ytr)
    bad = [c for c, b in zip(selected, lr.coef_[0]) if b > 0]
    if not bad:
        break
    selected.remove(max(bad, key=lambda c: lr.coef_[0][selected.index(c)]))
Wtr, Wte = Wtr[selected], Wte[selected]
p_lr_tr, p_lr = lr.predict_proba(Wtr)[:, 1], lr.predict_proba(Wte)[:, 1]

# ---- 3. Challenger: gradient boosting on raw engineered features ----
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                    l2_regularization=1.0, random_state=SEED).fit(Xtr, ytr)
p_gb = gb.predict_proba(Xte)[:, 1]

res = pd.DataFrame({"Logistic WoE scorecard": metrics(yte, p_lr), "Gradient boosting": metrics(yte, p_gb)})
stability = psi(p_lr_tr, p_lr)
print(f"{len(X):,} accounts, default rate {y.mean():.1%}; train {len(Xtr):,} / test {len(Xte):,}")
print("\nInformation value\n" + iv.round(3).to_string())
print("\nOut-of-sample performance\n" + res.round(3).to_string())
print(f"\nScore PSI train vs test: {stability:.4f}")
cal = calibration(yte, p_lr)
print("\nCalibration by risk decile (scorecard)\n" + cal.round(3).to_string())

coef = pd.Series(lr.coef_[0], index=selected).sort_values()
print(f"\nDropped for wrong sign: {sorted(set(iv[iv >= 0.02].index) - set(selected))}")
print("\nScorecard coefficients (WoE scale; all negative)\n" + coef.round(3).to_string())

# ---- 4. Score scaling, expected loss and Basel IRB capital on the test book ----
score = to_points(p_lr, base_odds=10)
book = Xte.assign(pd=p_lr, score=score, default=yte.values)
book["ead"] = ead(book["balance_latest"], book["credit_limit"])
LGD = 0.45
book["expected_loss"] = book["pd"] * LGD * book["ead"]
book["capital_k"] = irb_capital_k(book["pd"], LGD)
book["capital"] = book["capital_k"] * book["ead"]
book["rwa"] = book["capital"] * 12.5
book["grade"] = pd.cut(book["score"], [-np.inf, 520, 560, 590, 610, 625, np.inf],
                       labels=["G6 (<520)", "G5 (520-560)", "G4 (560-590)", "G3 (590-610)", "G2 (610-625)", "G1 (625+)"])
grades = book.groupby("grade", observed=True).agg(accounts=("pd", "size"), avg_score=("score", "mean"),
                                                   predicted_pd=("pd", "mean"), observed_default=("default", "mean"),
                                                   ead=("ead", "sum"), expected_loss=("expected_loss", "sum"),
                                                   capital=("capital", "sum"))
port = {"Total EAD (NT$)": book["ead"].sum(), "Expected loss (NT$)": book["expected_loss"].sum(),
        "EL % of EAD": book["expected_loss"].sum() / book["ead"].sum(),
        "IRB capital K (NT$)": book["capital"].sum(), "Capital % of EAD": book["capital"].sum() / book["ead"].sum(),
        "Risk-weighted assets (NT$)": book["rwa"].sum()}
print("\nRisk grades (test book)\n" + grades.round(3).to_string())
print("\nPortfolio\n" + "\n".join(f"  {k:28s} {v:,.4f}" if v < 1 else f"  {k:28s} {v:,.0f}" for k, v in port.items()))

# ---- outputs ----
with pd.ExcelWriter("output/pd_model_results.xlsx", engine="openpyxl") as xw:
    res.to_excel(xw, sheet_name="Performance")
    iv.to_frame("IV").to_excel(xw, sheet_name="Information value")
    coef.to_frame("coefficient").to_excel(xw, sheet_name="Scorecard coefs")
    cal.to_excel(xw, sheet_name="Calibration")
    grades.to_excel(xw, sheet_name="Risk grades")
    pd.Series(port).to_frame("value").to_excel(xw, sheet_name="Portfolio EL & capital")
    for c in selected:
        bins[c][1][["good", "bad", "bad_rate", "woe", "iv"]].to_excel(xw, sheet_name=f"WoE {c}"[:31])

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for name, p in [("Scorecard", p_lr), ("Gradient boosting", p_gb)]:
    f, t, _ = roc_curve(yte, p); ax[0].plot(f, t, label=f"{name} AUC {res.loc['AUC', 'Logistic WoE scorecard' if name=='Scorecard' else name]:.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_title("ROC (test set)"); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].legend()
ax[1].plot(cal["predicted_pd"], cal["observed_default"], "o-"); ax[1].plot([0, 0.8], [0, 0.8], "k--", lw=0.8)
ax[1].set_title("Calibration by decile"); ax[1].set_xlabel("Predicted PD"); ax[1].set_ylabel("Observed default rate")
fig.tight_layout(); fig.savefig("output/roc_calibration.png", dpi=150)
print("\nWrote output/pd_model_results.xlsx and output/roc_calibration.png")
