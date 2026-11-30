"""Focused tests for Phase 2 feature engineering and saved dataset integrity."""

import pandas as pd
import pytest

from src.features import (
    BINARY_FEATURE_COLS,
    CONTINUOUS_NUM_COLS,
    MULTI_CAT_COLS,
    SERVICE_COLS,
    TARGET_COL,
    engineer_features,
    load_raw_data,
    resolve_project_root,
)


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "0001-AAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 50.0,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0002-BBB",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 72,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 20.0,
                "TotalCharges": "1440.0",
                "Churn": "Yes",
            },
        ]
    )


def test_engineer_features_boundaries_and_missingness():
    raw = _sample_raw_df()
    raw_copy = raw.copy(deep=True)

    processed, customer_ids = engineer_features(raw)

    # Input DataFrame must not be mutated
    pd.testing.assert_frame_equal(raw, raw_copy)

    # Identifier removed from features and preserved separately
    assert "customerID" not in processed.columns
    assert customer_ids.tolist() == ["0001-AAA", "0002-BBB"]

    # Tenure boundaries: 0 -> 0-1yr, 72 -> 5-6yr
    assert processed["tenure_group"].astype(str).tolist() == ["0-1yr", "5-6yr"]
    assert processed["tenure_group"].isna().sum() == 0

    # Blank TotalCharges -> NaN preserved for pipeline imputation
    assert pd.isna(processed.loc[0, "TotalCharges"])
    assert pd.isna(processed.loc[0, "charge_ratio"])
    assert processed.loc[1, "TotalCharges"] == pytest.approx(1440.0)
    assert processed.loc[1, "charge_ratio"] == pytest.approx(20.0 / 1441.0)

    # Service score counts only "Yes" across the 6 add-ons
    assert processed["service_score"].tolist() == [1, 0]

    # Binary and target encoding
    assert processed["gender"].tolist() == [0, 1]
    assert processed["Churn"].tolist() == [0, 1]
    assert processed["InternetService"].tolist() == ["DSL", "No"]


def test_engineer_features_rejects_invalid_binary_values():
    raw = _sample_raw_df()
    raw.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Unexpected values in Churn"):
        engineer_features(raw)


def test_engineer_features_rejects_missing_columns():
    raw = _sample_raw_df().drop(columns=[SERVICE_COLS[0]])
    with pytest.raises(KeyError, match="Missing required columns"):
        engineer_features(raw)


def test_feature_groups_partition_processed_columns():
    processed, _ = engineer_features(_sample_raw_df())
    expected_cols = (
        set(CONTINUOUS_NUM_COLS)
        | set(BINARY_FEATURE_COLS)
        | set(MULTI_CAT_COLS)
        | {TARGET_COL}
    )
    assert set(processed.columns) == expected_cols
    assert len(CONTINUOUS_NUM_COLS) + len(BINARY_FEATURE_COLS) + len(MULTI_CAT_COLS) + 1 == 23


def test_raw_and_saved_processed_dataset_reproducibility():
    root = resolve_project_root()
    raw_path = root / "data" / "raw" / "Telco-Customer-Churn.csv"
    processed_path = root / "data" / "processed" / "feature_engineered_churn.csv"

    assert raw_path.exists(), f"Missing raw dataset: {raw_path}"
    assert processed_path.exists(), f"Missing processed dataset: {processed_path}"

    raw_df = load_raw_data(raw_path)
    expected_df, customer_ids = engineer_features(raw_df)
    saved_df = pd.read_csv(processed_path)

    assert saved_df.shape == (7043, 23)
    assert len(customer_ids) == 7043
    assert "customerID" not in saved_df.columns
    assert list(saved_df.columns) == list(expected_df.columns)
    assert saved_df["Churn"].value_counts().to_dict() == {0: 5174, 1: 1869}
    assert saved_df["TotalCharges"].isna().sum() == 11
    assert saved_df["charge_ratio"].isna().sum() == 11
    assert saved_df.drop(columns=["TotalCharges", "charge_ratio"]).isna().sum().sum() == 0

    # Verify exact numerical/categorical reproducibility from raw data
    expected_cmp = expected_df.copy()
    expected_cmp["tenure_group"] = expected_cmp["tenure_group"].astype(str)
    pd.testing.assert_frame_equal(saved_df, expected_cmp, check_dtype=False)
