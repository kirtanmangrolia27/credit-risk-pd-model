# Credit PD model – study guide

**Expected loss = PD × LGD × EAD.** PD: chance the borrower defaults in 12 months. LGD: share of exposure lost if they do (45% is the Basel foundation value). EAD: exposure at default; for cards, the balance plus a share (CCF) of the unused limit, because people draw down before defaulting.

**Expected vs unexpected loss.** EL is a cost of doing business, covered by pricing and loan-loss reserves. Capital covers *unexpected* loss, the bad tail. The Basel IRB formula gives the 99.9th-percentile loss given the PD and a correlation to the economy, minus EL.

**Weight of evidence.** Bin each variable; WoE = ln(%goods in bin / %bads in bin). Positive = safer than average. **Information value** = Σ(%good − %bad)·WoE measures predictive power: <0.02 useless, 0.1–0.3 medium, >0.3 strong. WoE makes the model linear in log-odds, handles outliers, and makes the scorecard easy to explain.

**Validation metrics**
- *AUC / Gini* (Gini = 2·AUC − 1): ranking power. Retail scorecards usually land at Gini 0.4–0.6. Mine is 0.52.
- *KS:* max gap between cumulative bad and good distributions. Mine is 0.39.
- *Calibration:* do predicted PDs match observed default rates? (They do here, decile by decile.)
- *PSI:* has the population shifted? <0.1 stable. Mine is 0.001.

**Talking points**
- Removed protected attributes on purpose (ECOA/Reg B), even though age might add lift.
- Caught a wrong-signed coefficient (latest utilization overlapped with average utilization) and removed it. Explaining *why* is a good interview story.
- ML challenger beat the scorecard by ~3 Gini points; I'd still put the scorecard in production for explainability and use the boosting model as a benchmark (SR 11-7 model risk thinking).

**Likely questions**
- *What's the difference between PD and default rate?* PD is a forward-looking estimate; default rate is what actually happened.
- *Why not just use accuracy?* With 22% defaults, predicting "no default" for everyone is 78% accurate and useless.
- *How would you monitor this model?* PSI on scores and features, back-test PD vs actual defaults by grade, track Gini over time.

**Limitations:** one 2005 Taiwanese portfolio, a random rather than out-of-time split, LGD and CCF assumed rather than estimated.
