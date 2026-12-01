"""Deterministic Phase 2 data loading and feature engineering utilities.

All transformations in this module are strictly row-wise or fixed-domain
mappings so they can be applied prior to train/test splitting without
introducing data leakage. Learned transformations (imputation, scaling,
one-hot encoding) are intentionally deferred to Phase 3 Scikit-learn
pipelines fitted on training data only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "Churn"
ID_COL = "customerID"

TENURE_BINS = [0, 12, 24, 48, 60, 72]
TENURE_LABELS = ["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5-6yr"]

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

BINARY_MAP = {
    "Yes": 1,
    "No": 0,
    "Male": 1,
    "Female": 0,
}

BINARY_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    TARGET_COL,
]

BINARY_FEATURE_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

MULTI_CAT_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
    "tenure_group",
]

CONTINUOUS_NUM_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "charge_ratio",
    "service_score",
]

EXPECTED_FEATURE_COLS = (
    CONTINUOUS_NUM_COLS + BINARY_FEATURE_COLS + MULTI_CAT_COLS
)


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer tailored to linear or tree models.

    Parameters
    ----------
    scale_numeric:
        When True, applies ``StandardScaler`` after median imputation on
        ``CONTINUOUS_NUM_COLS``. Set to False for tree-based models.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing transformer handling continuous, binary, and
        multi-category predictor groups with ``handle_unknown="ignore"``.
    """
    continuous_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        continuous_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("continuous", Pipeline(continuous_steps), CONTINUOUS_NUM_COLS),
            (
                "binary",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                BINARY_FEATURE_COLS,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                drop="if_binary",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                MULTI_CAT_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def resolve_project_root(start: Path | None = None) -> Path:
    """Locate the project root containing `data/raw`."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "data" / "raw").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not locate 'data/raw' directory from {current}"
    )


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw Telco churn CSV without altering source values."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")
    return pd.read_csv(path)


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Apply deterministic Phase 2 feature engineering to a raw Telco DataFrame.

    Parameters
    ----------
    df:
        Raw Telco Customer Churn DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        ``(processed_df, customer_ids)`` where ``processed_df`` excludes
        ``customerID`` and retains expected ``NaN`` values in ``TotalCharges``
        and ``charge_ratio`` for downstream pipeline imputation.
    """
    required_cols = {
        ID_COL,
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        *SERVICE_COLS,
        *BINARY_COLS,
        *(c for c in MULTI_CAT_COLS if c != "tenure_group"),
    }
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    out = df.copy()

    # Preserve identifiers separately and drop from modeling features
    customer_ids = out[ID_COL].copy()
    out = out.drop(columns=[ID_COL])

    # Parse TotalCharges cleanly; blank strings become NaN for pipeline imputation
    out["TotalCharges"] = pd.to_numeric(
        out["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    )

    # Cohort tenure into interpretable lifecycle bins (inclusive of tenure == 0)
    out["tenure_group"] = pd.cut(
        out["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        include_lowest=True,
    )
    if out["tenure_group"].isna().any():
        raise ValueError(
            "Out-of-range tenure values encountered when building tenure_group."
        )

    # Inverse-tenure / early-billing ratio; +1 guards against zero denominator
    out["charge_ratio"] = out["MonthlyCharges"] / (out["TotalCharges"] + 1.0)

    # Count active internet add-on services (0..6); "No internet service" != "Yes"
    out["service_score"] = (
        out[SERVICE_COLS].eq("Yes").sum(axis=1).astype("int8")
    )

    # Fixed-domain binary mapping (no fitted state; safe before train/test split)
    for col in BINARY_COLS:
        unexpected = set(out[col].dropna().unique()) - set(BINARY_MAP)
        if unexpected:
            raise ValueError(f"Unexpected values in {col}: {sorted(unexpected)}")
        if out[col].isna().any():
            raise ValueError(f"Missing values found in binary column '{col}'.")
        out[col] = out[col].map(BINARY_MAP).astype("int8")

    return out, customer_ids
