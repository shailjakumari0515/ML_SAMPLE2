# Final Research Audit & Validation Summary

**Project Title:** Identification of an Optimal Set of Risk Factors for Coronary Heart Disease Prediction Using Statistical Feature Selection and Explainable AI  
**Dataset:** Framingham Heart Study (`N = 4,240` records, `15` baseline features, target `TenYearCHD` with `644` [15.19%] positive and `3,596` [84.81%] negative cases)  
**Frozen Final Model:** Logistic Regression (`C = 0.1`, `class_weight='balanced'`, Platt sigmoid calibration, `12` selected features)

---

## 1. Actual Selected & Rejected Risk Factors (Objective 1)

- **Selected (`12/15`, `20.0%` reduction):** `age`, `sysBP`, `diaBP`, `prevalentHyp`, `totChol`, `BMI`, `BPMeds`, `diabetes`, `glucose`, `education`, `prevalentStroke`, `male` (all Benjamini-Hochberg `adj. p < 0.05`).
- **Rejected (`3/15`):**
  - `cigsPerDay` (rank `#13`, Rank-Biserial `r = 0.0556`, BH `adj. p = 0.0351`): statistically significant univariately, excluded by CV parsimony because `k = 12` already satisfied the `<= 0.01` CV ROC-AUC criterion (`0.7223` vs `0.7312` baseline, `PR-AUC = 0.3439`, `Recall = 0.6718`).
  - `heartRate` (rank `#14`, `r = 0.0299`, BH `adj. p = 0.2993`): not statistically significant after FDR correction.
  - `currentSmoker` (rank `#15`, Cramér's `V = 0.0125`, BH `adj. p = 0.4670`): not statistically significant after FDR correction and highly redundant with `cigsPerDay` (Spearman `rho = 0.9332`).

---

## 2. Statistical Relationship Findings (Objective 2)

Multivariable `statsmodels` logistic regression on the training cohort (`n = 3,392`) converged (`McFadden Pseudo-R2 = 0.1222`, `Max VIF = 3.785`):
- **Statistically Significant Positive Adjusted Associations (BH `adj. p < 0.05`):**
  - `prevalentStroke` (Yes vs No): `OR = 3.32` (`95% CI [1.29, 8.54]`, `adj. p = 0.0359`)
  - `age` (per 10 years): `OR = 1.93` (`95% CI [1.68, 2.21]`, `adj. p = 4.62e-19`)
  - `male` (Male vs Female): `OR = 1.52` (`95% CI [1.21, 1.90]`, `adj. p = 0.0022`)
  - `cigsPerDay` (per 10 cigarettes/day): `OR = 1.26` (`95% CI [1.11, 1.43]`, `adj. p = 0.0022`)
  - `glucose` (per 20 mg/dL): `OR = 1.16` (`95% CI [1.05, 1.27]`, `adj. p = 0.0109`)
  - `sysBP` (per 10 mmHg): `OR = 1.15` (`95% CI [1.06, 1.24]`, `adj. p = 0.0022`)
- No variable showed a statistically significant negative multivariable adjusted association after BH correction (all findings indicate statistical association, not causation).

---

## 3. Experimental & Independent Validation Results (Objective 3)

| Evaluation Setting | Balanced Acc. | Accuracy | Precision | Recall (Sens.) | Specificity | F1-Score | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (`most_frequent`, Test) | 0.5000 | 0.8479 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.5000 | 0.1521 | 0.1521 |
| Dummy (`stratified`, Test) | 0.4955 | 0.7323 | 0.1449 | 0.1550 | 0.8359 | 0.1498 | 0.4955 | 0.1510 | 0.2677 |
| Frozen LogReg Uncalibrated (`0.50`, Test) | 0.6249 | 0.6498 | 0.2375 | 0.5891 | 0.6606 | 0.3385 | 0.6882 | 0.2897 | 0.2144 |
| Frozen LogReg Calibrated (`0.20` OOF F1, Test) | 0.6114 | 0.7347 | 0.2692 | 0.4341 | 0.7886 | 0.3323 | 0.6881 | 0.2851 | 0.1214 |
| Frozen LogReg Calibrated (`0.16` OOF Youden, Test) | 0.6220 | 0.6557 | 0.2379 | 0.5736 | 0.6704 | 0.3364 | 0.6881 | 0.2851 | 0.1214 |
| **Independent Nested 5×3 CV (Full Cohort, N=4,240)** | **0.6726** | — | **0.2684** | **0.6753** | — | **0.3838** | **0.7171 ± 0.0252** | **0.3384** | — |

- **Model Comparison (12 Selected Features, 5-Fold Training CV ROC-AUC):** `Logistic Regression` (`0.7275`) > `XGBoost` (`0.7207`) > `Random Forest` (`0.7160`).
- **All (15) vs Selected (12) Impact:** Maintained training CV ROC-AUC within tolerance (`0.7323` → `0.7275`, delta `-0.0048`) with `20.0%` fewer features.
- **Calibration Effect:** Platt sigmoid scaling lowered test Brier score from `0.2144` to `0.1214`. Threshold `0.20` maximizes training OOF F1 (`0.3960`), whereas `0.16` maximizes OOF balanced accuracy (`0.6758`) and preserves higher recall (`57.36%` vs `43.41%` on test).

---

## 4. Explainable AI Findings (Objective 4)

- `shap.LinearExplainer` on the frozen Logistic Regression (`log-odds` scale, `base_value = -0.1318`) ranked global contributors as: `age` (`0.4644`), `male` (`0.2903`), `sysBP` (`0.2254`), `totChol` (`0.0962`), and `education` (`0.0922`).
- Higher `age`, `male=1`, `sysBP`, `totChol`, `prevalentHyp=1`, and `glucose` increase predicted CHD log-odds; higher `education` decreases it.
- Statistical rank vs SHAP rank Spearman correlation is `0.2867` because multivariable SHAP down-weights collinear `diaBP` (`#3` → `#9`) once `sysBP` is present and up-weights `male` (`#12` → `#2`).

---

## 5. Research Contributions, Conclusions, Limitations & Future Scope

- **Research Contributions:** End-to-end leak-free statistical screening + multivariable odds modeling + nested-CV ML benchmarking + Platt calibration + original-feature SHAP attribution packaged in a frozen, reproducible prototype.
- **Objective-wise Conclusions:**
  1. Non-model statistical screening reduced features by `20.0%` (`15` → `12`) within `0.01` CV ROC-AUC of full features.
  2. `age`, `sysBP`, `male`, `cigsPerDay`, `glucose`, and `prevalentStroke` showed significant positive multivariable associations (non-causal).
  3. Regularized Logistic Regression outperformed Random Forest and XGBoost on training CV (`0.7275`), clearly surpassed Dummy baselines (`0.5000`), and achieved calibrated test Brier `0.1214`.
  4. SHAP provided transparent patient-level log-odds attributions aligned with clinical directionality.
- **Limitations:** Univariate screening excluded `cigsPerDay` (`rank #13`) despite its multivariable OR of `1.26`; single historical cohort (`N = 4,240`) with `15.19%` positive class imbalance limits precision (`~24–27%`) and overall discrimination (`Nested CV ROC-AUC = 0.7171`).
- **Future Scope:** External multi-center validation, longitudinal repeated-measurement modeling, and clinical utility curve / cost-sensitive threshold analysis.
