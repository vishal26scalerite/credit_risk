# Enterprise Credit Risk Modeling Pipeline

This project builds a production-style LoanTap credit-risk workflow from
`logistic_regression.csv`.

## Quick Run

```powershell
python ".\loantap_credit_risk_pipeline.py" --input "C:\Users\ASUS\Downloads\logistic_regression.csv" --output-dir ".\outputs" --quick
```

## Full Enterprise Run

```powershell
python ".\loantap_credit_risk_pipeline.py" --input "C:\Users\ASUS\Downloads\logistic_regression.csv" --output-dir ".\outputs" --tune
```

Useful options:

- `--quick`: shorter random forest and smaller tuning/explainability samples.
- `--tune`: run `RandomizedSearchCV` and save hyperparameter artifacts.
- `--drop-policy-features`: remove grade, sub-grade, interest rate, and installment for pre-pricing scoring.
- `--skip-optional-models`: skip XGBoost, LightGBM, and CatBoost even if installed.
- `--skip-shap`: skip SHAP plot generation.
- `--skip-cross-validation`: skip 5-fold stratified cross-validation.
- `--no-save-models`: skip writing fitted `.pkl` model files.

## Output Structure

The script creates:

- `outputs/data`: clean model dataset and sample.
- `outputs/reports`: audit, data dictionary, feature selection, performance, calibration, probability analysis, champion-challenger, simulation, stability, portfolio analytics, and executive reports.
- `outputs/metrics`: model performance, cross-validation, hyperparameters, calibration data, scorecard, feature registry, business KPIs, probability distribution, simulation, portfolio analytics, metadata, and model registry CSVs.
- `outputs/models`: fitted model pipelines as `.pkl` files.
- `outputs/plots`: model comparison, confusion matrix, calibration, and portfolio plots.
- `outputs/shap`: SHAP summary, beeswarm, bar, and waterfall plots when `shap` is installed and generation succeeds.
- `outputs/thresholds`: threshold analysis grid.
- `outputs/feature_importance`: mutual information, VIF, and model feature importance files.
