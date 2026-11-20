# Credit Risk: Probability-of-Default Scorecard, Expected Loss & Basel Capital

End-to-end retail credit risk model on 30,000 real credit-card accounts (UCI "Default of Credit Card Clients", Yeh & Lien 2009, CC BY 4.0): feature engineering, weight-of-evidence scorecard, a machine-learning challenger, model validation, risk grades, expected loss and Basel III IRB capital.

```bash
pip install -r requirements.txt
python run.py     # prints results, writes output/pd_model_results.xlsx + output/roc_calibration.png
pytest -q         # 5 tests
```

## Pipeline
1. **Features** (11 behavioural variables): current and worst delinquency status, months delinquent, utilization (latest, 6-month average, trend), payment-to-bill ratios, months with no payment, limit, balance. Sex, marital status, age and education are deliberately excluded (fair-lending rules).
2. **WoE binning + information value**, fit on the training split only; features with IV < 0.02 dropped.
3. **Logistic regression on WoE** (the bank-standard scorecard). Coefficients are sign-checked; a feature with the wrong sign (multicollinearity) is removed and the model refit.
4. **Challenger:** histogram gradient boosting on the raw features.
5. **Validation** on a 30% stratified hold-out: AUC, Gini, KS, Brier score, decile calibration, population stability index.
6. **Scorecard points:** 600 = 10:1 good:bad odds, 20 points to double the odds; six risk grades.
7. **Loss & capital:** EAD = balance + 75% CCF × undrawn limit; EL = PD × LGD (45%) × EAD; Basel IRB capital for qualifying revolving retail (ρ = 4%, 99.9%), RWA = 12.5 × K.

## Results (test set, 9,000 accounts)
| | Scorecard | Gradient boosting |
|---|---|---|
| AUC | 0.760 | 0.777 |
| Gini | 0.52 | 0.55 |
| KS | 0.39 | 0.42 |
| Brier | 0.140 | 0.135 |

- Predicted PD tracks observed default in every decile (lowest decile 7.1% vs 5.9%, highest 69.1% vs 67.2%); train vs test score PSI 0.001 (stable).
- Strongest predictors by IV: months delinquent (0.89), latest status (0.89), worst status (0.82).
- Risk grades separate cleanly: observed default 5% in G2 to 71% in G6.
- Test book: EAD NT$1.25bn, expected loss 7.8% of EAD, IRB capital 7.4% of EAD.
- Boosting adds ~3 Gini points, but the scorecard is fully explainable (each point traces to a bin), which is why banks still use it for regulated decisions.
