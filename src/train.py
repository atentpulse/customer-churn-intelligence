"""Production training script for the Customer Churn Intelligence model.

Reproduces the Phase 3 Tuned Logistic Regression pipeline and persists the
trained Scikit-learn pipeline artifact to disk.

Usage:
    python src/train.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    EXPECTED_FEATURE_COLS,
    TARGET_COL,
    make_preprocessor,
)

OPERATING_THRESHOLD = 0.35

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging format and level for CLI execution."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def validate_training_data(df: pd.DataFrame) -> None:
    """Validate that required predictor columns and target column exist.

    Raises
    ------
    ValueError
        If the DataFrame is empty or missing required columns.
    """
    if df.empty:
        raise ValueError("Training dataset is empty.")

    required = set(EXPECTED_FEATURE_COLS) | {TARGET_COL}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"Training dataset is missing required columns: {missing}"
        )


def train_model(
    data_path: Path,
    model_output_path: Path,
    random_state: int = 42,
) -> tuple[float, float]:
    """Train the Tuned Logistic Regression pipeline and save the artifact.

    Parameters
    ----------
    data_path:
        Path to the feature-engineered training CSV.
    model_output_path:
        Destination path for the serialized ``joblib`` pipeline artifact.
    random_state:
        Random seed controlling stratified splitting and solver reproducibility.

    Returns
    -------
    tuple[float, float]
        ``(pr_auc, roc_auc)`` evaluated on the 20% stratified hold-out split.

    Raises
    ------
    FileNotFoundError
        If ``data_path`` does not exist.
    ValueError
        If the dataset is empty or missing required feature/target columns.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Training dataset not found at {data_path}")

    logger.info("Loading training dataset from %s", data_path)
    df = pd.read_csv(data_path)
    validate_training_data(df)

    X = df[EXPECTED_FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    C=0.1,
                    l1_ratio=0.0,
                    solver="saga",
                    max_iter=5000,
                    random_state=random_state,
                ),
            ),
        ]
    )

    logger.info(
        "Training Tuned Logistic Regression on %d rows...", len(X_train)
    )
    pipeline.fit(X_train, y_train)

    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    pr_auc = float(average_precision_score(y_test, y_pred_proba))
    roc_auc = float(roc_auc_score(y_test, y_pred_proba))

    logger.info("Test PR-AUC:  %.4f", pr_auc)
    logger.info("Test ROC-AUC: %.4f", roc_auc)

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": pipeline,
        "threshold": OPERATING_THRESHOLD,
    }
    joblib.dump(artifact, model_output_path)
    logger.info(
        "Model artifact saved to %s (threshold=%.2f)",
        model_output_path,
        OPERATING_THRESHOLD,
    )

    return pr_auc, roc_auc


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with defaults resolved relative to PROJECT_ROOT."""
    parser = argparse.ArgumentParser(description="Train Churn Model")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "feature_engineered_churn.csv",
        help="Path to feature-engineered input CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "churn_model.joblib",
        help="Path to save the trained model artifact",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for split and solver reproducibility",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training the churn prediction pipeline."""
    configure_logging()
    args = parse_args()
    train_model(args.data, args.output, random_state=args.random_state)


if __name__ == "__main__":
    main()
