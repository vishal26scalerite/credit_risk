# Feature Importance Report

Primary explanation view for champion model: `logistic_regression`.

## Top 20 Champion Features

| feature | importance |
| --- | --- |
| cat__zip3_937 | 3.59367 |
| cat__zip3_866 | 3.17499 |
| cat__zip3_051 | 3.07021 |
| cat__zip3_116 | 3.02921 |
| cat__zip3_008 | 2.87941 |
| cat__zip3_295 | 2.82893 |
| cat__address_state_WY | 1.36576 |
| cat__address_state_ND | 1.30281 |
| cat__address_state_TX | 1.27977 |
| cat__purpose_other | 1.25578 |
| cat__address_state_HI | 1.21853 |
| cat__address_state_AA | 1.19881 |
| cat__address_state_ID | 1.11155 |
| cat__address_state_SC | 1.08536 |
| cat__address_state_PA | 1.04241 |
| cat__purpose_car | 1.02414 |
| cat__address_state_AL | 1.02080 |
| cat__address_state_AK | 1.01731 |
| cat__address_state_OR | 0.99432 |
| cat__address_state_RI | 0.92327 |

## Business Interpretation

- Higher loan burden, payment burden, utilization, and weaker grade/sub-grade signals usually indicate higher default risk.
- Credit history depth, account history, and lower stress indicators generally support lower risk.
- Treat geography and ZIP-derived fields as portfolio analytics signals and review them carefully for governance/fairness before production use.

## All Model Importance Tables

### logistic_regression

| feature | importance |
| --- | --- |
| cat__zip3_937 | 3.59367 |
| cat__zip3_866 | 3.17499 |
| cat__zip3_051 | 3.07021 |
| cat__zip3_116 | 3.02921 |
| cat__zip3_008 | 2.87941 |
| cat__zip3_295 | 2.82893 |
| cat__address_state_WY | 1.36576 |
| cat__address_state_ND | 1.30281 |
| cat__address_state_TX | 1.27977 |
| cat__purpose_other | 1.25578 |
| cat__address_state_HI | 1.21853 |
| cat__address_state_AA | 1.19881 |
| cat__address_state_ID | 1.11155 |
| cat__address_state_SC | 1.08536 |
| cat__address_state_PA | 1.04241 |
