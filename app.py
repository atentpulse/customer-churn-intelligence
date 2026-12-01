"""Customer Churn Intelligence — Interactive Multi-Page Streamlit Application.

Provides an executive business dashboard, interactive cohort segmentation,
SHAP model explainability (global and per-customer waterfall), and batch CSV
scoring backed by the trained Logistic Regression pipeline and Phase 2
preprocessing definitions from ``src/features.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    EXPECTED_FEATURE_COLS,
    ID_COL,
    TARGET_COL,
    engineer_features,
)
from src.predict import coerce_binary_columns, unpack_model_artifact

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "feature_engineered_churn.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.20
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.35
LTV_MULTIPLIER = 12

CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]
TIER_ORDER = ["1. High Risk", "2. Medium Risk", "3. Low Risk"]

TIER_COLORS = {
    "1. High Risk": "#E74C3C",
    "2. Medium Risk": "#F39C12",
    "3. Low Risk": "#27AE60",
}
CHURN_COLORS = {
    "Retained": "#2E86AB",
    "Churned": "#E74C3C",
}
CONTRACT_COLORS = {
    "Month-to-month": "#E74C3C",
    "One year": "#F39C12",
    "Two year": "#27AE60",
}


def configure_page() -> None:
    """Configure Streamlit page metadata and enterprise dashboard styling."""
    st.set_page_config(
        page_title="Customer Churn Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        /* Make header transparent so it doesn't block the screen, but keep sidebar toggle */
        header[data-testid="stHeader"] {
            background: transparent !important;
            background-color: transparent !important;
        }

        /* Hide the default Streamlit menu, deploy button, and footer */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stDeployButton"] { display: none; }

        /* Remove the default top padding from Streamlit */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
        }

        /* Subtle enterprise typography for main page titles */
        .main h1, [data-testid="stAppViewContainer"] h1 {
            font-weight: 500;
            letter-spacing: -0.02em;
            color: var(--text-color);
            padding-bottom: 0.25rem;
        }
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3 {
            font-weight: 500;
            letter-spacing: -0.01em;
        }

        /* Add a subtle shadow to the sidebar to separate it from main content */
        section[data-testid="stSidebar"] {
            background-color: var(--secondary-background-color);
            box-shadow: 2px 0 8px rgba(0, 0, 0, 0.1);
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }

        /* Style sidebar radio buttons to look like clickable navigation items */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 4px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            width: 100%;
            padding: 0.75rem 1rem;
            border-radius: 0.5rem;
            margin-bottom: 0.5rem;
            transition: background-color 0.2s ease;
            cursor: pointer;
        }

        /* Hover effect for navigation items */
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: rgba(255, 255, 255, 0.05);
        }

        /* Active/Selected state for navigation items */
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: rgba(59, 130, 246, 0.1);
            border-left: 3px solid #3b82f6;
            font-weight: 600;
        }

        /* Elevated KPI metric cards */
        div[data-testid="stMetric"] {
            background-color: rgba(128, 140, 160, 0.06);
            border: 1px solid rgba(128, 140, 160, 0.22);
            border-radius: 10px;
            padding: 16px 20px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
        }
        div[data-testid="stMetricLabel"] > div {
            font-weight: 600;
            opacity: 0.85;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def assign_risk_tier(prob: float) -> str:
    """Map predicted churn probability onto business risk tiers."""
    if prob >= HIGH_RISK_THRESHOLD:
        return "1. High Risk"
    if prob >= MEDIUM_RISK_THRESHOLD:
        return "2. Medium Risk"
    return "3. Low Risk"


@st.cache_resource
def load_model(model_path: Path = MODEL_PATH) -> tuple[Pipeline, float]:
    """Load the serialized pipeline and operating decision threshold."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python src/train.py` first."
        )
    artifact = joblib.load(model_path)
    return unpack_model_artifact(artifact)


@st.cache_data
def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Phase 2 feature-engineered Telco churn dataset."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {data_path}."
        )
    return pd.read_csv(data_path)


def score_dataframe(
    df: pd.DataFrame,
    pipeline: Pipeline,
    threshold: float = MEDIUM_RISK_THRESHOLD,
) -> pd.DataFrame:
    """Apply trained pipeline to score probabilities, predictions, tiers, and revenue."""
    missing = sorted(set(EXPECTED_FEATURE_COLS) - set(df.columns))
    if missing:
        raise ValueError(
            f"Dataset is missing required model features: {missing}"
        )

    scored = coerce_binary_columns(df)
    X = scored[EXPECTED_FEATURE_COLS].copy()
    probs = pipeline.predict_proba(X)[:, 1]

    scored["Churn_Probability"] = probs
    scored["Predicted_Churn"] = (probs >= threshold).astype(int)
    scored["Risk_Tier"] = pd.Series(probs, index=scored.index).apply(assign_risk_tier)
    scored["Estimated_LTV"] = scored["MonthlyCharges"] * LTV_MULTIPLIER
    scored["Expected_Revenue_At_Risk"] = (
        scored["Churn_Probability"] * scored["Estimated_LTV"]
    )
    if TARGET_COL in scored.columns:
        scored["Churn_Label"] = scored[TARGET_COL].map(
            {0: "Retained", 1: "Churned"}
        )
    return scored


@st.cache_data
def get_scored_reference_data(
    _pipeline: Pipeline,
    threshold: float = MEDIUM_RISK_THRESHOLD,
    data_path: Path = DATA_PATH,
) -> pd.DataFrame:
    """Load and cache the scored reference customer dataset."""
    raw_df = load_dataset(data_path)
    return score_dataframe(raw_df, _pipeline, threshold=threshold)


@st.cache_data
def compute_shap_artifacts(
    _pipeline: Pipeline,
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute global (test-set) and local (full-dataset) Linear SHAP artifacts."""
    preprocessor = _pipeline.named_steps["preprocessor"]
    classifier = _pipeline.named_steps["classifier"]

    X = df[EXPECTED_FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train_enc = preprocessor.transform(X_train)
    X_test_enc = preprocessor.transform(X_test)
    X_all_enc = preprocessor.transform(X)
    feature_names = list(preprocessor.get_feature_names_out())

    background_masker = shap.maskers.Independent(
        X_train_enc,
        max_samples=len(X_train_enc),
    )
    explainer = shap.LinearExplainer(classifier, background_masker)
    base_value = float(explainer.expected_value)

    shap_values_test = explainer.shap_values(X_test_enc)
    shap_values_all = explainer.shap_values(X_all_enc)

    mean_abs_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Mean_Abs_SHAP": np.abs(shap_values_test).mean(axis=0),
                "Mean_Signed_SHAP": shap_values_test.mean(axis=0),
            }
        )
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "feature_names": feature_names,
        "base_value": base_value,
        "X_test_enc": X_test_enc,
        "shap_values_test": shap_values_test,
        "X_all_enc": X_all_enc,
        "shap_values_all": shap_values_all,
        "mean_abs_df": mean_abs_df,
    }


@st.cache_data
def get_training_feature_modes(df: pd.DataFrame) -> dict[str, Any]:
    """Compute mode (most frequent value) per feature on the stratified training set."""
    X = df[EXPECTED_FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    modes: dict[str, Any] = {}
    for col in EXPECTED_FEATURE_COLS:
        val = X_train[col].mode().iloc[0]
        modes[col] = val.item() if hasattr(val, "item") else val
    return modes


@st.cache_resource
def get_linear_explainer(
    _pipeline: Pipeline,
    _df: pd.DataFrame,
) -> tuple[shap.LinearExplainer, list[str], float]:
    """Build and cache a LinearExplainer backed by the stratified training split."""
    preprocessor = _pipeline.named_steps["preprocessor"]
    classifier = _pipeline.named_steps["classifier"]

    X = _df[EXPECTED_FEATURE_COLS].copy()
    y = _df[TARGET_COL].copy()
    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train_enc = preprocessor.transform(X_train)
    feature_names = list(preprocessor.get_feature_names_out())
    background_masker = shap.maskers.Independent(
        X_train_enc,
        max_samples=len(X_train_enc),
    )
    explainer = shap.LinearExplainer(classifier, background_masker)
    return explainer, feature_names, float(explainer.expected_value)


def prepare_batch_features(upload_df: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded CSV and run Phase 2 feature engineering if needed."""
    if upload_df.empty:
        raise ValueError("Uploaded CSV contains zero rows.")

    if set(EXPECTED_FEATURE_COLS).issubset(upload_df.columns):
        return coerce_binary_columns(upload_df)

    working_df = upload_df.copy()
    had_id = ID_COL in working_df.columns
    had_target = TARGET_COL in working_df.columns

    if not had_id:
        working_df[ID_COL] = [f"CUST-{i:05d}" for i in range(len(working_df))]

    if not had_target:
        working_df[TARGET_COL] = "No"
    elif pd.api.types.is_numeric_dtype(working_df[TARGET_COL]):
        working_df[TARGET_COL] = (
            working_df[TARGET_COL].map({0: "No", 1: "Yes"}).fillna("No")
        )

    try:
        engineered_df, customer_ids = engineer_features(working_df)
    except (KeyError, ValueError) as exc:
        raise ValueError(
            "Uploaded CSV matches neither the engineered schema "
            f"({len(EXPECTED_FEATURE_COLS)} required columns) nor the raw Telco "
            f"schema. Details: {exc}"
        ) from exc

    if had_id:
        engineered_df.insert(0, ID_COL, customer_ids.values)
    if not had_target and TARGET_COL in engineered_df.columns:
        engineered_df = engineered_df.drop(columns=[TARGET_COL])
    return engineered_df


def render_executive_dashboard(scored_df: pd.DataFrame) -> None:
    """Render Page 1: KPI summary cards, Contract Churn Rate, and Revenue at Risk."""
    st.title("Executive Churn & Financial Risk Dashboard")
    st.caption(
        "Portfolio-wide churn exposure across 7,043 Telco customers scored by the "
        "calibrated Logistic Regression pipeline (C=0.1, L2 regularization)."
    )

    total_customers = len(scored_df)
    churn_rate_pct = scored_df[TARGET_COL].mean() * 100.0
    total_revenue_at_risk = float(scored_df["Expected_Revenue_At_Risk"].sum())
    avg_tenure = float(scored_df["tenure"].mean())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churn Rate", f"{churn_rate_pct:.1f}%")
    col3.metric(
        "Revenue at Risk",
        f"${total_revenue_at_risk / 1e6:.2f}M",
        help="12-month annualized LTV (MonthlyCharges × 12) weighted by churn probability.",
    )
    col4.metric(
        "Average Tenure",
        f"{avg_tenure:.0f} months",
        help=f"Exact mean tenure: {avg_tenure:.2f} months",
    )

    st.divider()

    chart_left, chart_right = st.columns(2)

    with chart_left:
        contract_summary = (
            scored_df.groupby("Contract", as_index=False)
            .agg(
                Customers=(TARGET_COL, "count"),
                Churn_Rate=(TARGET_COL, "mean"),
                Revenue_At_Risk=("Expected_Revenue_At_Risk", "sum"),
            )
        )
        contract_summary["Churn_Rate_Pct"] = contract_summary["Churn_Rate"] * 100.0
        contract_summary["Contract"] = pd.Categorical(
            contract_summary["Contract"],
            categories=CONTRACT_ORDER,
            ordered=True,
        )
        contract_summary = contract_summary.sort_values("Contract")

        fig_contract = px.bar(
            contract_summary,
            x="Contract",
            y="Churn_Rate_Pct",
            color="Contract",
            color_discrete_map=CONTRACT_COLORS,
            text=contract_summary["Churn_Rate_Pct"].map(lambda v: f"{v:.1f}%"),
            custom_data=["Customers", "Revenue_At_Risk"],
            title="Churn Rate by Contract Type",
            labels={"Churn_Rate_Pct": "Churn Rate (%)", "Contract": "Contract Term"},
        )
        fig_contract.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Churn Rate: %{y:.1f}%<br>"
                "Customers: %{customdata[0]:,}<br>"
                "Revenue at Risk: $%{customdata[1]:,.0f}<extra></extra>"
            ),
        )
        fig_contract.update_layout(
            showlegend=False,
            yaxis_range=[0, contract_summary["Churn_Rate_Pct"].max() * 1.18],
            margin={"t": 55, "b": 20, "l": 20, "r": 20},
            height=430,
        )
        st.plotly_chart(fig_contract, use_container_width=True)

    with chart_right:
        tier_summary = (
            scored_df.groupby("Risk_Tier", as_index=False)
            .agg(
                Customer_Count=("Churn_Probability", "count"),
                Avg_Churn_Prob=("Churn_Probability", "mean"),
                Total_LTV=("Estimated_LTV", "sum"),
                Revenue_At_Risk=("Expected_Revenue_At_Risk", "sum"),
            )
        )
        tier_summary["Risk_Tier"] = pd.Categorical(
            tier_summary["Risk_Tier"],
            categories=TIER_ORDER,
            ordered=True,
        )
        tier_summary = tier_summary.sort_values("Risk_Tier")

        fig_pie = px.pie(
            tier_summary,
            names="Risk_Tier",
            values="Revenue_At_Risk",
            color="Risk_Tier",
            color_discrete_map=TIER_COLORS,
            hole=0.42,
            title="Revenue at Risk by Risk Tier (12-Month Expected Exposure)",
        )
        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent+label",
            pull=[0.0, 0.05, 0.0],
            customdata=tier_summary[["Customer_Count", "Avg_Churn_Prob"]].to_numpy(),
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Revenue at Risk: $%{value:,.0f} (%{percent})<br>"
                "Customers: %{customdata[0]:,}<br>"
                "Avg Churn Prob: %{customdata[1]:.1%}<extra></extra>"
            ),
        )
        fig_pie.update_layout(
            legend_title_text="Risk Tier",
            margin={"t": 55, "b": 20, "l": 20, "r": 20},
            height=430,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Risk Tier Financial Breakdown")
    display_tier = tier_summary.copy()
    display_tier["Pct_Customers"] = (
        display_tier["Customer_Count"] / total_customers * 100.0
    )
    display_tier["Pct_Revenue_At_Risk"] = (
        display_tier["Revenue_At_Risk"] / total_revenue_at_risk * 100.0
    )
    st.dataframe(
        display_tier[
            [
                "Risk_Tier",
                "Customer_Count",
                "Pct_Customers",
                "Avg_Churn_Prob",
                "Total_LTV",
                "Revenue_At_Risk",
                "Pct_Revenue_At_Risk",
            ]
        ].style.format(
            {
                "Customer_Count": "{:,}",
                "Pct_Customers": "{:.1f}%",
                "Avg_Churn_Prob": "{:.1%}",
                "Total_LTV": "${:,.0f}",
                "Revenue_At_Risk": "${:,.0f}",
                "Pct_Revenue_At_Risk": "{:.1f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_data_explorer(scored_df: pd.DataFrame) -> None:
    """Render Page 2: Sidebar-filtered customer segmentation & Plotly visuals."""
    st.title("Data Explorer & Customer Segmentation")
    st.caption(
        "Filter the customer base in the sidebar to inspect tenure dynamics, "
        "monthly spend distributions, and predicted risk clusters."
    )

    st.sidebar.divider()
    st.sidebar.subheader("Cohort Filters")

    contract_options = [
        c for c in CONTRACT_ORDER if c in scored_df["Contract"].unique()
    ]
    selected_contracts = st.sidebar.multiselect(
        "Contract Type",
        options=contract_options,
        default=contract_options,
    )

    internet_options = sorted(scored_df["InternetService"].unique().tolist())
    selected_internet = st.sidebar.multiselect(
        "Internet Service",
        options=internet_options,
        default=internet_options,
    )

    tenure_range = st.sidebar.slider(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=(0, 72),
    )

    filtered_df = scored_df[
        scored_df["Contract"].isin(selected_contracts)
        & scored_df["InternetService"].isin(selected_internet)
        & scored_df["tenure"].between(tenure_range[0], tenure_range[1])
    ].copy()

    if filtered_df.empty:
        st.warning(
            "No customers match the current filter selection. Widen your sidebar "
            "filters to explore distributions."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered Customers", f"{len(filtered_df):,}")
    c2.metric("Cohort Churn Rate", f"{filtered_df[TARGET_COL].mean() * 100:.1f}%")
    c3.metric("Mean Monthly Charge", f"${filtered_df['MonthlyCharges'].mean():.2f}")
    c4.metric(
        "Cohort Revenue at Risk",
        f"${filtered_df['Expected_Revenue_At_Risk'].sum():,.0f}",
    )

    col_left, col_right = st.columns(2)

    with col_left:
        fig_hist = px.histogram(
            filtered_df,
            x="tenure",
            color="Churn_Label",
            color_discrete_map=CHURN_COLORS,
            barmode="overlay",
            nbins=36,
            opacity=0.68,
            title="Tenure Distribution by Churn Outcome",
            labels={"tenure": "Tenure (Months)", "Churn_Label": "Outcome"},
        )
        fig_hist.update_layout(
            yaxis_title="Customer Count",
            margin={"t": 55, "b": 20, "l": 20, "r": 20},
            height=410,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        fig_box = px.box(
            filtered_df,
            x="Churn_Label",
            y="MonthlyCharges",
            color="Churn_Label",
            color_discrete_map=CHURN_COLORS,
            points="outliers",
            title="Monthly Charges Distribution vs. Churn",
            labels={
                "Churn_Label": "Outcome",
                "MonthlyCharges": "Monthly Charges ($)",
            },
        )
        fig_box.update_layout(
            showlegend=False,
            margin={"t": 55, "b": 20, "l": 20, "r": 20},
            height=410,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Interactive Risk Segmentation: Tenure vs. Monthly Charges")
    scatter_df = filtered_df.sort_values("Churn_Probability")
    fig_scatter = px.scatter(
        scatter_df,
        x="tenure",
        y="MonthlyCharges",
        color="Risk_Tier",
        color_discrete_map=TIER_COLORS,
        category_orders={"Risk_Tier": TIER_ORDER},
        opacity=0.68,
        hover_data={
            "Contract": True,
            "InternetService": True,
            "service_score": True,
            "Churn_Probability": ":.1%",
            "Expected_Revenue_At_Risk": ":$,.0f",
        },
        labels={
            "tenure": "Tenure (Months)",
            "MonthlyCharges": "Monthly Charges ($)",
            "Risk_Tier": "Predicted Risk Tier",
        },
        title="Customer Risk Map Across Lifecycle Tenure and Monthly Spend",
    )
    fig_scatter.update_traces(marker={"size": 7})
    fig_scatter.update_layout(
        margin={"t": 55, "b": 20, "l": 20, "r": 20},
        height=490,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


def render_shap_explainability(
    scored_df: pd.DataFrame,
    pipeline: Pipeline,
) -> None:
    """Render Page 3: Global SHAP summary and per-customer Matplotlib waterfall."""
    st.title("Model Explainability (SHAP)")
    st.caption(
        "Exact Linear SHAP attributions in log-odds space computed against the "
        "stratified 80% training background masker, matching Phase 4 methodology."
    )

    shap_data = compute_shap_artifacts(pipeline, scored_df)
    feature_names: list[str] = shap_data["feature_names"]
    base_value: float = shap_data["base_value"]
    mean_abs_df: pd.DataFrame = shap_data["mean_abs_df"]

    st.subheader("Global Feature Drivers (Test Set, n = 1,409)")
    global_left, global_right = st.columns([1.05, 1.15])

    with global_left:
        top_n = st.slider(
            "Features to Display (Global Importance)",
            min_value=8,
            max_value=25,
            value=15,
        )
        top_df = mean_abs_df.head(top_n).sort_values("Mean_Abs_SHAP", ascending=True)
        top_df["Direction"] = np.where(
            top_df["Mean_Signed_SHAP"] >= 0,
            "Net Churn Push (+)",
            "Net Retention Pull (-)",
        )
        fig_global = px.bar(
            top_df,
            x="Mean_Abs_SHAP",
            y="Feature",
            orientation="h",
            color="Mean_Abs_SHAP",
            color_continuous_scale="RdYlBu_r",
            title=f"Top {top_n} Features by Mean |SHAP| (Log-Odds)",
            labels={
                "Mean_Abs_SHAP": "Mean |SHAP Value|",
                "Feature": "Encoded Feature",
            },
        )
        fig_global.update_layout(
            coloraxis_showscale=False,
            margin={"t": 50, "b": 20, "l": 10, "r": 20},
            height=520,
        )
        st.plotly_chart(fig_global, use_container_width=True)

    with global_right:
        st.markdown("**SHAP Beeswarm Plot (Feature Direction & Magnitude)**")
        fig_bee = plt.figure(figsize=(8.5, 6.2))
        shap.summary_plot(
            shap_data["shap_values_test"],
            shap_data["X_test_enc"],
            feature_names=feature_names,
            max_display=top_n,
            show=False,
        )
        plt.title("SHAP Summary Beeswarm (Holdout Test Set)", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig_bee, clear_figure=True)
        plt.close(fig_bee)

    st.divider()
    st.subheader("Local Customer Diagnosis (SHAP Waterfall)")

    sort_mode = st.radio(
        "Customer Ordering",
        options=["Highest Risk First", "Dataset Row Order"],
        horizontal=True,
    )
    if sort_mode == "Highest Risk First":
        ordered_indices = (
            scored_df.sort_values("Churn_Probability", ascending=False)
            .index.tolist()
        )
    else:
        ordered_indices = scored_df.index.tolist()

    def format_customer_option(idx: int) -> str:
        row = scored_df.loc[idx]
        return (
            f"Customer #{idx} | Prob: {row['Churn_Probability']:.1%} "
            f"({row['Risk_Tier']}) | {row['Contract']} | "
            f"{int(row['tenure'])} mo | ${row['MonthlyCharges']:.2f}/mo"
        )

    selected_idx = st.selectbox(
        "Select a Customer to Inspect",
        options=ordered_indices,
        format_func=format_customer_option,
    )

    cust = scored_df.loc[selected_idx]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Churn Prob", f"{cust['Churn_Probability']:.1%}")
    m2.metric("Assigned Risk Tier", str(cust["Risk_Tier"]))
    m3.metric("Contract & Tenure", f"{cust['Contract']} ({int(cust['tenure'])}m)")
    m4.metric(
        "Actual Outcome",
        "Churned" if int(cust[TARGET_COL]) == 1 else "Retained",
    )

    explanation = shap.Explanation(
        values=shap_data["shap_values_all"][selected_idx],
        base_values=base_value,
        data=shap_data["X_all_enc"][selected_idx],
        feature_names=feature_names,
    )

    fig_wf = plt.figure(figsize=(10, 5.5))
    shap.plots.waterfall(explanation, max_display=15, show=False)
    plt.title(
        f"Customer #{selected_idx} Churn Explanation "
        f"(Predicted Probability: {cust['Churn_Probability']:.1%})",
        fontsize=11,
        pad=14,
    )
    plt.tight_layout()
    st.pyplot(fig_wf, clear_figure=True)
    plt.close(fig_wf)


def render_batch_prediction(
    pipeline: Pipeline,
    reference_df: pd.DataFrame,
    threshold: float = MEDIUM_RISK_THRESHOLD,
) -> None:
    """Render Page 4: CSV upload, pipeline scoring, Top 5 risks, and download."""
    st.title("Batch Customer Scoring")
    st.caption(
        "Upload a feature-engineered CSV (or raw Telco CSV) to score churn "
        f"probabilities (decision threshold = {threshold:.2f}) and export "
        "prioritized retention lists."
    )

    with st.expander("Accepted CSV Schema & Sample Template"):
        st.write(
            "Upload either the 22 engineered model feature columns "
            f"(`{', '.join(EXPECTED_FEATURE_COLS[:6])}, ...`) or a raw Telco "
            "Customer Churn CSV (which is automatically transformed using "
            "`src.features.engineer_features`)."
        )
        sample_csv = (
            reference_df.drop(
                columns=[
                    c
                    for c in [
                        "Churn_Probability",
                        "Predicted_Churn",
                        "Risk_Tier",
                        "Estimated_LTV",
                        "Expected_Revenue_At_Risk",
                        "Churn_Label",
                    ]
                    if c in reference_df.columns
                ]
            )
            .head(25)
            .to_csv(index=False)
            .encode("utf-8")
        )
        st.download_button(
            label="Download 25-Row Sample CSV Template",
            data=sample_csv,
            file_name="sample_churn_batch.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV for Scoring",
        type=["csv"],
    )

    if uploaded_file is None:
        st.info("Upload a CSV file above to score customers in batch.")
        return

    try:
        upload_df = pd.read_csv(uploaded_file)
        prepared_df = prepare_batch_features(upload_df)
        scored_batch = score_dataframe(
            prepared_df,
            pipeline,
            threshold=threshold,
        )
    except (
        ValueError,
        KeyError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        st.error(f"Could not score uploaded file: {exc}")
        return

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Customers Scored", f"{len(scored_batch):,}")
    b2.metric(
        "High Risk (≥70%)",
        f"{int((scored_batch['Risk_Tier'] == '1. High Risk').sum()):,}",
    )
    b3.metric(
        "Medium Risk (35–69%)",
        f"{int((scored_batch['Risk_Tier'] == '2. Medium Risk').sum()):,}",
    )
    b4.metric(
        "Batch Revenue at Risk",
        f"${scored_batch['Expected_Revenue_At_Risk'].sum():,.0f}",
    )

    tier_counts = (
        scored_batch["Risk_Tier"]
        .value_counts()
        .reindex(TIER_ORDER, fill_value=0)
        .reset_index()
    )
    tier_counts.columns = ["Risk_Tier", "Customer_Count"]

    fig_batch = px.bar(
        tier_counts,
        x="Risk_Tier",
        y="Customer_Count",
        color="Risk_Tier",
        color_discrete_map=TIER_COLORS,
        text="Customer_Count",
        title="Uploaded Batch Risk Tier Distribution",
        labels={"Risk_Tier": "Risk Tier", "Customer_Count": "Customers"},
    )
    fig_batch.update_traces(textposition="outside")
    fig_batch.update_layout(
        showlegend=False,
        yaxis_range=[0, max(int(tier_counts["Customer_Count"].max()), 1) * 1.18],
        height=340,
        margin={"t": 50, "b": 20, "l": 20, "r": 20},
    )
    st.plotly_chart(fig_batch, use_container_width=True)

    st.subheader("Top 5 Highest-Risk Customers")
    top_5 = scored_batch.nlargest(5, "Churn_Probability").copy()
    preferred_cols = [
        ID_COL,
        "Churn_Probability",
        "Predicted_Churn",
        "Risk_Tier",
        "Expected_Revenue_At_Risk",
        "tenure",
        "MonthlyCharges",
        "Contract",
        "InternetService",
        "PaymentMethod",
    ]
    display_cols = [c for c in preferred_cols if c in top_5.columns]
    st.dataframe(
        top_5[display_cols].style.format(
            {
                "Churn_Probability": "{:.1%}",
                "Expected_Revenue_At_Risk": "${:,.2f}",
                "MonthlyCharges": "${:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    export_df = scored_batch.drop(
        columns=[c for c in ["Churn_Label"] if c in scored_batch.columns]
    )
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Fully Scored CSV",
        data=csv_bytes,
        file_name="scored_churn_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_interactive_prediction(
    scored_df: pd.DataFrame,
    pipeline: Pipeline,
    threshold: float = MEDIUM_RISK_THRESHOLD,
) -> None:
    """Render Page 5: What-If single-customer prediction with gauge and SHAP."""
    st.title("Interactive Prediction")
    st.caption(
        "Adjust key customer attributes to simulate real-time churn risk. "
        "The remaining 16 features in `EXPECTED_FEATURE_COLS` are populated "
        "with their training-set modes before scoring through the pipeline."
    )

    with st.form("interactive_prediction_form"):
        col_left, col_right = st.columns(2)
        with col_left:
            tenure = st.slider(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12,
            )
            monthly_charges = st.slider(
                "Monthly Charges ($)",
                min_value=18.0,
                max_value=120.0,
                value=70.0,
            )
            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"],
            )
        with col_right:
            internet_service = st.selectbox(
                "Internet Service",
                ["Fiber optic", "DSL", "No"],
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"],
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk",
            type="primary",
        )

    if not submitted:
        st.info(
            "Configure the customer profile above and click **Predict Churn Risk** "
            "to compute churn probability and a local SHAP explanation."
        )
        return

    user_inputs: dict[str, Any] = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "Contract": contract,
        "InternetService": internet_service,
        "PaymentMethod": payment_method,
        "OnlineSecurity": online_security,
    }
    feature_row = get_training_feature_modes(scored_df).copy()
    feature_row.update(user_inputs)
    input_df = pd.DataFrame([feature_row], columns=EXPECTED_FEATURE_COLS)

    prob = float(pipeline.predict_proba(input_df)[0, 1])
    predicted_churn = int(prob >= threshold)
    if prob > HIGH_RISK_THRESHOLD:
        risk_label = "High Risk"
        risk_color = "#E74C3C"
    elif prob >= threshold:
        risk_label = "Medium Risk"
        risk_color = "#F39C12"
    else:
        risk_label = "Low Risk"
        risk_color = "#27AE60"

    predicted_label = "Yes (Churn)" if predicted_churn == 1 else "No (Retain)"
    annual_rar = prob * monthly_charges * LTV_MULTIPLIER

    res_left, res_right = st.columns([1.0, 1.3])
    with res_left:
        st.markdown(
            f"""
            <div style="
                border-left: 6px solid {risk_color};
                background-color: rgba(128, 128, 128, 0.08);
                padding: 16px 20px;
                border-radius: 8px;
                margin-bottom: 12px;
            ">
                <div style="font-size: 0.9rem; opacity: 0.85;">
                    Risk Classification
                </div>
                <div style="font-size: 1.6rem; font-weight: 700; color: {risk_color};">
                    {risk_label}
                </div>
                <div style="font-size: 1.05rem; margin-top: 4px;">
                    Churn Probability: <b>{prob:.1%}</b> |
                    Predicted Churn (&ge;{threshold:.2f}): <b>{predicted_label}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Churn Probability", f"{prob:.1%}", delta=risk_label)
        st.metric("Predicted Churn", predicted_label)
        st.metric("12-Month Expected Revenue at Risk", f"${annual_rar:,.0f}")

    with res_right:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100.0,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Predicted Churn Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": risk_color},
                    "steps": [
                        {"range": [0, 35], "color": "rgba(39, 174, 96, 0.20)"},
                        {"range": [35, 70], "color": "rgba(243, 156, 18, 0.22)"},
                        {"range": [70, 100], "color": "rgba(231, 76, 60, 0.22)"},
                    ],
                    "threshold": {
                        "line": {"color": risk_color, "width": 3},
                        "thickness": 0.75,
                        "value": prob * 100.0,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            height=300,
            margin={"t": 45, "b": 10, "l": 25, "r": 25},
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.subheader("Local SHAP Explanation for Simulated Profile")
    explainer, feature_names, base_value = get_linear_explainer(
        pipeline,
        scored_df,
    )
    preprocessor = pipeline.named_steps["preprocessor"]
    x_enc = preprocessor.transform(input_df)
    shap_row = explainer.shap_values(x_enc)[0]

    explanation = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=x_enc[0],
        feature_names=feature_names,
    )
    fig_wf = plt.figure(figsize=(10, 5.2))
    shap.plots.waterfall(explanation, max_display=15, show=False)
    plt.title(
        f"What-If Profile SHAP Waterfall (Predicted Probability: {prob:.1%})",
        fontsize=11,
        pad=14,
    )
    plt.tight_layout()
    st.pyplot(fig_wf, clear_figure=True)
    plt.close(fig_wf)

    with st.expander("View Full 22-Feature Model Input (6 Inputs + 16 Training Modes)"):
        st.dataframe(input_df, use_container_width=True, hide_index=True)


def main() -> None:
    """Entrypoint for the Customer Churn Intelligence Streamlit application."""
    configure_page()

    st.sidebar.markdown("### **Customer Churn Intelligence**")
    st.sidebar.markdown("Production Retention Decision Workbench")
    st.sidebar.divider()

    pages = [
        "Executive Dashboard",
        "Data Explorer & Segmentation",
        "Explainability (SHAP)",
        "Batch Prediction",
        "Interactive Prediction",
    ]
    selected_page = st.sidebar.radio("Navigation", options=pages)

    pipeline, threshold = load_model()
    scored_df = get_scored_reference_data(pipeline, threshold=threshold)

    if selected_page == "Executive Dashboard":
        render_executive_dashboard(scored_df)
    elif selected_page == "Data Explorer & Segmentation":
        render_data_explorer(scored_df)
    elif selected_page == "Explainability (SHAP)":
        render_shap_explainability(scored_df, pipeline)
    elif selected_page == "Batch Prediction":
        render_batch_prediction(pipeline, scored_df, threshold=threshold)
    elif selected_page == "Interactive Prediction":
        render_interactive_prediction(scored_df, pipeline, threshold=threshold)

    st.sidebar.markdown(
        """
        <div style="
            background-color: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 0.5rem;
            padding: 1rem;
            margin-top: 1rem;
            font-size: 0.85rem;
            line-height: 1.6;
            color: #a3a8b8;
        ">
            <strong style="color: #ffffff;">Model Metadata</strong><br>
            <span style="font-size: 0.75rem;">
                Tuned Logistic Regression (C=0.1, L2)
            </span><br><br>
            <strong style="color: #ffffff;">Validation</strong><br>
            <span style="font-size: 0.75rem;">
                Test PR-AUC: 0.6690<br>
                Test ROC-AUC: 0.8485
            </span><br><br>
            <strong style="color: #ffffff;">Risk Tiers</strong><br>
            <span style="font-size: 0.75rem;">
                High &ge;70%<br>
                Med 35&ndash;69%<br>
                Low &lt;35%
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

