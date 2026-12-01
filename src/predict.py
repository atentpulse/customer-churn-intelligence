"""Production inference script for the Customer Churn Intelligence model.

Loads the serialized Scikit-learn pipeline artifact, validates input feature
columns, generates churn probabilities and risk tiers, and writes predictions
to disk.

Usage:
    python src/predict.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    BINARY_FEATURE_COLS,
    CONTINUOUS_NUM_COLS,
    MULTI_CAT_COLS,
    TARGET_COL,
)

EXPECTED_FEATURES = CONTINUOUS_NUM_COLS + BINARY_FEATURE_COLS + MULTI_CAT_COLS
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.35

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging format and level for CLI execution."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def assign_risk_tier(prob: float) -> str:
    """Map a predicted churn probability onto a business risk tier."""
    if prob >= HIGH_RISK_THRESHOLD:
        return "1. High Risk"
    if prob >= MEDIUM_RISK_THRESHOLD:
        return "2. Medium Risk"
    return "3. Low Risk"


def validate_input_features(df: pd.DataFrame) -> None:
    """Verify the input DataFrame is non-empty and contains all model features.

    Raises
    ------
    ValueError
        If the DataFrame is empty or missing required feature columns.
    """
    if df.empty:
        raise ValueError("Input dataset for scoring is empty.")

    missing_cols = sorted(set(EXPECTED_FEATURES) - set(df.columns))
    if missing_cols:
        raise ValueError(
            f"Input dataset is missing required feature columns: {missing_cols}"
        )


def predict_churn(
    model_path: Path,
    input_data_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Load trained model, score customer records, assign risk tiers, and save CSV.

    Parameters
    ----------
    model_path:
        Path to the serialized ``joblib`` model pipeline.
    input_data_path:
        Path to the feature-engineered customer CSV to score.
    output_path:
        Destination path for the scored predictions CSV.

    Returns
    -------
    pd.DataFrame
        Scored DataFrame including ``Churn_Probability`` and ``Risk_Tier``.

    Raises
    ------
    FileNotFoundError
        If ``model_path`` or ``input_data_path`` does not exist.
    ValueError
        If the input CSV is empty or missing required feature columns.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run src/train.py first."
        )
    if not input_data_path.exists():
        raise FileNotFoundError(
            f"Input data not found at {input_data_path}."
        )

    logger.info("Loading model artifact from %s", model_path)
    pipeline = joblib.load(model_path)

    logger.info("Loading input data from %s", input_data_path)
    df = pd.read_csv(input_data_path)
    validate_input_features(df)

    if TARGET_COL in df.columns:
        logger.info("Excluding '%s' target column from scoring features.", TARGET_COL)

    X = df[EXPECTED_FEATURES].copy()

    logger.info("Scoring %d customer records...", len(X))
    probabilities = pipeline.predict_proba(X)[:, 1]

    scored_df = df.copy()
    scored_df["Churn_Probability"] = probabilities
    scored_df["Risk_Tier"] = scored_df["Churn_Probability"].apply(assign_risk_tier)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(output_path, index=False)
    logger.info("Scoring complete. Predictions saved to %s", output_path)

    tier_counts = scored_df["Risk_Tier"].value_counts().sort_index()
    logger.info("Risk Tier Distribution:")
    for tier, count in tier_counts.items():
        logger.info("  %s: %d customers", tier, count)

    return scored_df


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with defaults resolved relative to PROJECT_ROOT."""
    parser = argparse.ArgumentParser(description="Score customer data for churn")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "churn_model.joblib",
        help="Path to the trained model artifact",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "feature_engineered_churn.csv",
        help="Path to input CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "predictions.csv",
        help="Path to save the output predictions CSV",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for batch churn inference."""
    configure_logging()
    args = parse_args()
    predict_churn(args.model, args.input, args.output)


if __name__ == "__main__":
    main()
