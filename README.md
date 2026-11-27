# Credit Risk: Probability-of-Default Scorecard, Expected Loss and Basel Capital

An end-to-end retail credit risk model on 30,000 real credit-card accounts: a weight-of-evidence scorecard, a gradient-boosting challenger, model validation, risk grades, expected loss and Basel III IRB capital.

## Why it matters
Banks use probability-of-default (PD) models to approve credit, price loans, set loss reserves and calculate regulatory capital. Regulated decisions still mostly run on logistic scorecards because each score can be explained bin by bin. This project builds that bank-standard scorecard, compares it with a machine-learning model, and carries the PDs through to the numbers a risk manager reports: expected loss and Basel capital.

## Key results
Test set: 9,000 accounts (30% stratified hold-out). Default rate 22.1%.

| | Logistic WoE scorecard | Gradient boosting |
|---|---|---|
| AUC | 0.760 | 0.777 |
| Gini | 0.521 | 0.554 |
| KS | 0.394 | 0.424 |
| Brier score | 0.140 | 0.135 |

- **Calibration:** predicted PD tracks observed default across deciles, from 7.1% predicted vs 5.4% observed in the safest decile to 68.8% vs 67.6% in the riskiest.
- **Stability:** the train-vs-test score PSI is 0.0005, well under the 0.10 warning level.
- **Strongest predictors (information value):** months delinquent in the last 6 (0.892), latest payment status (0.887), worst status (0.817).
- **Risk grades separate cleanly:** observed default rises from 5.3% in grade G2 to 70.5% in G6.
- **Test book:** exposure at default NT$1.25bn, expected loss NT$97.6mm (7.8% of EAD), IRB capital NT$92.6mm (7.4% of EAD), risk-weighted assets NT$1.16bn.
- Boosting adds about 3 Gini points. The scorecard gives up that lift in exchange for full explainability, which is the usual trade-off banks make.

![ROC and calibration](output/roc_calibration.png)

## Methodology
1. **Data:** [UCI "Default of Credit Card Clients"](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh & Lien, 2009, CC BY 4.0). It covers 30,000 Taiwanese card holders, with 6 months of payment status, bills and payments, and a next-month default flag.
2. **Features:** 11 behavioural variables: current and worst delinquency status, months delinquent, utilization (latest, 6-month average, trend), payment-to-bill ratios, months with no payment, credit limit and balance. Sex, marital status, age and education are deliberately excluded, as fair-lending rules require.
3. **Weight of evidence (WoE) binning and information value (IV)**, fit on the training split only. Features with IV < 0.02 are dropped.
4. **Logistic regression on WoE.** Every coefficient must be negative (higher WoE means safer). A feature with the wrong sign is removed and the model refit. Here `utilization_latest` was dropped because it was collinear with the 6-month average.
5. **Challenger:** histogram gradient boosting on the raw features.
6. **Validation:** AUC, Gini, KS, Brier score, decile calibration and the population stability index.
7. **Score scaling:** 600 points = 10:1 good:bad odds, 20 points to double the odds. Six risk grades.
8. **Loss and capital:** EAD = balance + 75% CCF × undrawn limit. EL = PD × LGD (45%) × EAD. Capital uses the Basel IRB formula for qualifying revolving retail exposures (correlation 4%, 99.9% confidence), with RWA = 12.5 × K × EAD.

## Project structure
```
run.py             full pipeline: features, scorecard, challenger, validation, EL and capital, outputs
pd/features.py     data loading and feature engineering
pd/scorecard.py    WoE binning, IV, metrics, calibration, PSI, points scaling
pd/capital.py      EAD and the Basel IRB capital formula
tests/test_pd.py   5 tests
output/            pd_model_results.xlsx (performance, IV, coefficients, calibration, grades, WoE tables) and roc_calibration.png
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py     # prints results, writes output/pd_model_results.xlsx and output/roc_calibration.png
pytest -q         # 5 tests
```

## Tech stack
Python 3.11+, pandas, NumPy, scikit-learn (logistic regression, HistGradientBoosting), SciPy (normal distribution for IRB), matplotlib, openpyxl, xlrd.

## Limitations and next steps
- The data is a single 2005 Taiwanese portfolio with a one-month default window, not a 12-month Basel PD. LGD and CCF are assumed, not estimated.
- There is no through-the-cycle calibration or out-of-time test, because the dataset has only one snapshot.
- Next steps: LGD and EAD models, an out-of-time validation on a newer dataset, and SHAP explanations for the boosting challenger.
