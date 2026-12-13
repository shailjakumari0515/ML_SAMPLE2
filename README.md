# Identification of an Optimal Set of Risk Factors for Coronary Heart Disease Prediction Using Statistical Feature Selection and Explainable AI

An end-to-end, leak-free statistical and machine learning research project built on the **Framingham Heart Study** dataset (`4,240` records, `15` baseline clinical/demographic risk factors, target `TenYearCHD`).

## Research Objectives

1. **Optimal Risk Factor Identification:** Screen risk factors via non-model-based statistical hypothesis testing (Chi-Square / Fisher's Exact + Cramér's V for categorical variables; Mann-Whitney U + rank-biserial correlation for numerical variables), Benjamini-Hochberg FDR correction (`alpha = 0.05`), redundancy analysis, and leak-free 5-fold stratified cross-validation.
2. **Statistical Relationship Analysis:** Quantify unadjusted and multivariable-adjusted associations using `statsmodels` logistic regression with clinically meaningful units, 95% confidence intervals, Variance Inflation Factor (VIF) multicollinearity diagnostics, and convergence verification.
3. **Machine Learning Classification:** Compare **Logistic Regression**, **Random Forest**, and **XGBoost** across all features (Experiment A) vs statistically selected features (Experiment B) under stratified 5-fold CV, select the final model strictly on training CV performance, evaluate on the untouched 20% test set, and check probability calibration (Brier score & reliability curve).
4. **Explainable AI (SHAP):** Compute global and individual SHAP explanations on the final trained optimized model using original feature names and explicitly documented output scales.

## Project Structure

```text
ML_MODEL1/
├── framingham_heart_study.csv   # Original Framingham dataset (preserved)
├── data/
│   └── framingham.csv           # Working copy for pipeline execution
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Dataset inspection, 80:20 split, ColumnTransformer
│   ├── feature_selection.py     # Statistical tests, BH FDR, redundancy, CV subset evaluation
│   ├── statistical_analysis.py  # Statsmodels Logit ORs, CIs, VIF, correlation heatmap, forest plot
│   ├── model_training.py        # Experiment A vs B training, CV selection, calibration
│   ├── explainability.py        # SHAP explainer, global plots, statistical vs SHAP ranking
│   └── prediction.py            # Input validation, inference, individual SHAP waterfall
├── models/                      # Saved preprocessors, trained models, calibration & bundle
├── results/
│   ├── figures/                 # High-resolution (300 DPI) academic PNG figures
│   ├── tables/                  # CSV statistical, CV, comparison, and SHAP ranking tables
│   └── metrics/                 # JSON experimental summaries and manifests
├── tests/                       # Automated unit, integration, and Streamlit app tests
├── main.py                      # Runs the full Phase 1-5 experimental pipeline
├── app.py                       # 6-page interactive Streamlit research application
├── requirements.txt
└── README.md
```

## Windows Execution Instructions (Beginner-Friendly)

Open **PowerShell** or **Command Prompt** inside the project folder (`ML_MODEL1`) and run:

1. **Create and activate a Python virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(In Command Prompt `cmd.exe`, use `.\.venv\Scripts\activate.bat` instead.)*

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the complete training and statistical analysis pipeline:**
   ```powershell
   python main.py
   ```
   This generates all saved models in `models/` and experimental tables, metrics, and figures in `results/`.

4. **Launch the Streamlit interactive research dashboard:**
   ```powershell
   streamlit run app.py
   ```

5. **Run the automated test suite:**
   ```powershell
   pytest -v
   ```

## Academic Disclaimer

This software is an **academic research prototype** trained on the historical Framingham Heart Study cohort. It is **not** a clinically validated medical diagnosis, screening, or risk assessment tool, and statistical associations do not establish causation.
