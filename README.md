# Enterprise Credit Risk Modeling Pipeline

This project builds a production-style LoanTap credit-risk workflow from
`logistic_regression.csv`.

## Quick Run

```powershell
python ".\loantap_credit_risk_pipeline.py" --input ".\logistic_regression.csv" --output-dir ".\outputs" --quick
```

## Full Enterprise Run

```powershell
python ".\loantap_credit_risk_pipeline.py" --input ".\logistic_regression.csv" --output-dir ".\outputs" --tune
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

## Credit Risk Model Studio

This app is intended as a portfolio-ready ML/data science project demo. It is
not just a prediction form; it is a credit-risk model development workbench that
shows the full lifecycle:

- business problem framing
- data quality and leakage review
- guided model training runs
- hyperparameter tuning controls
- cross-validation and model comparison
- calibration and threshold analysis
- champion/challenger registry
- model serving and batch scoring

The studio explicitly distinguishes **pre-approval-safe modeling** from
**post-origination analytics**. For pre-approval-safe runs, enable
`--drop-policy-features` or use the Streamlit training toggle named
`Pre-approval safe` so policy/post-pricing fields such as `grade`, `sub_grade`,
`int_rate`, and `installment` are removed.

### Public Recruiter Demo

For online hosting, use the public Streamlit-only app:

```powershell
streamlit run .\streamlit_public_app.py
```

This version loads saved artifacts directly from `outputs/`, disables live
training, and is safe to share with recruiters. See `DEPLOYMENT.md` for
Streamlit Community Cloud and Hugging Face Spaces instructions.

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start the Flask model backend:

```powershell
python .\flask_app.py
```

In another terminal, start the Streamlit frontend:

```powershell
streamlit run .\streamlit_app.py
```

The API exposes:

- `GET /health`: backend and model status.
- `GET /metadata`: model metrics, threshold, feature schema, and UI defaults.
- `GET /studio/artifacts`: model performance, CV, threshold, leakage, registry, and report artifacts.
- `POST /train`: launch a background training run from guided UI settings.
- `GET /training-jobs/<job_id>`: poll training status and logs.
- `POST /predict`: score one or more applications or model-ready feature rows.

Example prediction request:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/predict" -ContentType "application/json" -Body '{
  "application": {
    "loan_amnt": 10000,
    "term_months": 36,
    "annual_inc": 117000,
    "dti": 26.24,
    "open_acc": 16,
    "pub_rec": 0,
    "revol_bal": 36369,
    "revol_util": 41.8,
    "total_acc": 25,
    "mort_acc": 0,
    "pub_rec_bankruptcies": 0,
    "credit_history_years": 24.58,
    "emp_length_years": 10,
    "home_ownership": "RENT",
    "verification_status": "Not Verified",
    "purpose": "vacation",
    "initial_list_status": "w",
    "application_type": "INDIVIDUAL",
    "address_state": "OK",
    "zip3": "226"
  }
}'
```

Optional environment variables:

- `CREDIT_RISK_MODEL_NAME`: model artifact name, for example `lightgbm`.
- `CREDIT_RISK_OUTPUT_DIR`: output artifact directory, default `outputs`.
- `CREDIT_RISK_THRESHOLD`: override the model decision threshold.
- `CREDIT_RISK_API_URL`: Streamlit backend URL, default `http://127.0.0.1:5000`.

## Resume Positioning

Suggested resume bullets:

- Built a credit risk model development workbench to train, validate, compare, govern, and serve loan default prediction models.
- Compared logistic regression, decision tree, random forest, XGBoost, LightGBM, and CatBoost models using ROC AUC, PR AUC, calibration, and threshold analysis.
- Deployed model artifacts behind a Flask API and created a Streamlit Model Studio for training launches, validation review, threshold tuning, registry inspection, and batch scoring.
- Translated model scores into business decisions with threshold tuning, manual-review bands, expected-loss estimates, and portfolio-level risk summaries.
- Added leakage review, feature documentation, model registry artifacts, and optional policy-feature removal for pre-pricing scoring.
