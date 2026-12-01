# Customer Churn Intelligence

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9+-F7931E.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end Machine Learning pipeline that predicts customer churn, explains the drivers of risk using SHAP, and quantifies a 65% ROI retention strategy.

---

## 1. Project Overview

Subscription telecommunications companies lose recurring revenue when high-value subscribers cancel service before customer acquisition costs are recovered. This project uses the IBM Telco Customer Churn dataset (7,043 customer accounts) where **26.5%** of accounts churned and **73.5%** retained.

Because of this class imbalance, raw classification accuracy is misleading: a trivial classifier that predicts "No Churn" for every customer achieves 73.5% accuracy while identifying zero at-risk accounts. To align modeling with retention operations, this pipeline optimizes **Precision-Recall AUC (PR-AUC)** for probability ranking under imbalance and tunes the decision threshold (`0.35`) to prioritize **Recall** while controlling false-positive outreach cost.

---

## 2. Key Results

| Metric | Result |
| :--- | :--- |
| Model | Regularized Logistic Regression (C=0.1, L2) |
| Test PR-AUC | 0.67 (vs. 0.26 baseline) |
| Test ROC-AUC | 0.85 |
| Recall (at 0.35 threshold) | 73% |
| Identified Revenue at Risk | $1.68M (12-month LTV) |
| Campaign ROI | 65% (assuming 15% save rate) |

---

## 3. Key Features

- **Explainability (SHAP):** Global beeswarm plots, dependence plots, and local per-customer waterfall explanations (`LinearExplainer` in log-odds space) expose exactly why an individual customer is flagged as high risk.
- **Interactive App:** A 5-page Streamlit dashboard (`app.py`) featuring an Executive Dashboard, Data Explorer & Segmentation, Global/Local SHAP Explainability, Batch CSV Prediction, and a real-time "What-If" Interactive Prediction simulator.
- **Production Ready:** Modular `src/` scripts for training (`src/train.py`), feature definitions (`src/features.py`), and batch inference (`src/predict.py`) with input schema validation and automatic binary string-to-integer coercion for external CSV exports.

---

## 4. Streamlit App Preview

![Streamlit Dashboard](assets/streamlit_dashboard.png)

> To display the screenshot above, create an `assets/` directory in the repository root and save your dashboard capture as `assets/streamlit_dashboard.png`.

---

## 5. Project Architecture

```text
customer-churn-intelligence/
├── data/
│   ├── raw/                             # Raw Telco Customer Churn dataset
│   ├── processed/                       # Feature-engineered modeling dataset
│   └── predictions.csv                  # Batch scoring output
├── models/
│   └── churn_model.joblib               # Trained preprocessing + Logistic Regression pipeline
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_shap_analysis.ipynb
│   └── 05_business_report.ipynb
├── src/
│   ├── __init__.py
│   ├── features.py                      # Deterministic feature engineering & ColumnTransformer
│   ├── train.py                         # CLI training & artifact serialization
│   └── predict.py                       # CLI batch inference & binary column coercion
├── tests/
│   └── test_features.py                 # Unit tests for feature engineering
├── app.py                               # 5-page interactive Streamlit application
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## 6. Getting Started

```bash
# 1. Setup
uv venv
uv pip install -r pyproject.toml

# 2. Train the model
python src/train.py

# 3. Run Batch Inference
python src/predict.py

# 4. Launch the Dashboard
streamlit run app.py
```

To run unit tests for feature engineering:

```bash
pytest -q
```

---

## 7. Methodology & Audit Notes

- Strict 80/20 stratified train-test split (`random_state=42`) with zero data leakage between training and holdout sets.
- Preprocessing pipeline (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) fitted strictly inside cross-validation folds.
- Decision threshold (`0.35`) optimized on out-of-fold validation predictions to maximize F1 without tuning on test data.
- Test-set evaluation exposure across Phase 3 candidate models is explicitly documented in `notebooks/03_model_training.ipynb`.
- Automated unit tests in `tests/test_features.py` verify deterministic feature engineering and edge cases (`TotalCharges` parsing, `tenure_group` binning, and `service_score` counts).
