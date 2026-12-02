# Leakage-Free Tuned Nested Cross-Validation for Breast Cancer Classification (WDBC)

Pure **5×5 Stratified Nested Cross-Validation** implementation on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset (`569` samples, `30` numeric nuclear features; `Malignant = 1`, `Benign = 0`).

## Key Design Principles
- **Zero Non-Nested Baselines**: Every reported model is evaluated exclusively under strict 5×5 Nested Cross-Validation.
- **Zero Data Leakage**: All scaling (`StandardScaler`, `PowerTransformer`), feature selection (`SelectKBest`, `RFE`), hyperparameter tuning, and model selection happen exclusively inside the inner 5-fold CV loop (`GridSearchCV` over scikit-learn `Pipeline` objects).
- **Models Evaluated Under Nested CV**:
  - Unified Model-Selecting Nested-CV Pipeline (jointly selects among tuned `SVM-RBF`, `Logistic Regression`, `MLP`, and `Soft-Voting`)
  - Nested-CV SVM (RBF)
  - Nested-CV Logistic Regression
  - Nested-CV Soft-Voting Ensemble (`LR + SVM + MLP`)
  - Nested-CV MLP Neural Network
  - Nested-CV ExtraTrees
  - Nested-CV XGBoost

## Run

```bash
pip install -r requirements.txt
python nested_cv_wdbc.py
```

## Outputs
- `results/nested_cv_summary_table.csv` — Formatted Mean ± SD (%) table across all Nested-CV pipelines.
- `results/nested_cv_summary_numeric.csv` — Numeric summary table (Mean, SD, Pooled).
- `results/nested_cv_per_fold_details.csv` — Per-fold inner-selected configurations and outer test metrics.
- `results/experiment_report.txt` — Complete text summary report.
- `results/figures/` — Five 600 DPI conference figures (`fig1`–`fig5`).
