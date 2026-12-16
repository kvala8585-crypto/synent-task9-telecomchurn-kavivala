"""
Telecom Customer Churn Prediction
Run: python main.py
This script performs data validation, cleaning, EDA, model training,
evaluation, final model fitting, and holdout predictions.
"""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in (ARTIFACT_DIR, REPORT_DIR, FIGURE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "cell2celltrain.csv"
HOLDOUT_FILE = DATA_DIR / "cell2cellholdout.csv"
TARGET = "Churn"
ID_COLUMN = "CustomerID"
RANDOM_STATE = 42


def load_data():
    """Load the supplied training and holdout CSV files."""
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}\n"
            "Place cell2celltrain.csv inside the data folder."
        )
    train_df = pd.read_csv(TRAIN_FILE)
    holdout_df = pd.read_csv(HOLDOUT_FILE) if HOLDOUT_FILE.exists() else None
    return train_df, holdout_df


def clean_training_data(df):
    """Apply safe, repeatable cleaning without using the target as a feature."""
    data = df.copy()
    data = data.drop_duplicates()
    data[TARGET] = data[TARGET].astype(str).str.strip().str.title()
    data = data[data[TARGET].isin(["Yes", "No"])].copy()

    # Replace common text placeholders with missing values.
    data = data.replace(["?", "NA", "N/A", "null", "None", ""], np.nan)

    # CustomerID is an identifier, not a predictive customer behaviour feature.
    feature_df = data.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    y = data[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    # Convert numeric-looking columns while retaining genuine categorical columns.
    for col in feature_df.columns:
        if pd.api.types.is_numeric_dtype(feature_df[col]):
            feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")
            feature_df[col] = feature_df[col].replace([np.inf, -np.inf], np.nan)
        else:
            feature_df[col] = feature_df[col].astype("object")
    return feature_df, y, data


def build_pipeline(X):
    """Build a preprocessing + classification pipeline."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=10
        ))
    ])

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="liblinear",
        random_state=RANDOM_STATE
    )

    return Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ]), numeric_features, categorical_features


def create_eda(clean_df, X, y):
    """Save key EDA charts and a text summary."""
    sns.set_theme(style="whitegrid")
    summary = {
        "rows_after_cleaning": int(len(clean_df)),
        "columns_in_original_training_file": int(clean_df.shape[1]),
        "feature_count_used_for_model": int(X.shape[1]),
        "churn_yes": int((y == 1).sum()),
        "churn_no": int((y == 0).sum()),
        "churn_rate_percent": round(float(y.mean() * 100), 2),
        "total_missing_cells_before_pipeline_imputation": int(X.isna().sum().sum()),
        "duplicate_rows_after_cleaning": int(clean_df.duplicated().sum())
    }

    # 1. Target distribution
    plt.figure(figsize=(7, 5))
    counts = clean_df[TARGET].value_counts().reindex(["No", "Yes"])
    ax = sns.barplot(x=counts.index, y=counts.values, color="steelblue")
    ax.set(title="Customer Churn Distribution", xlabel="Churn", ylabel="Number of customers")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_churn_distribution.png", dpi=160)
    plt.close()

    # 2. Monthly revenue by churn
    if "MonthlyRevenue" in clean_df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=clean_df, x=TARGET, y="MonthlyRevenue", showfliers=False)
        plt.title("Monthly Revenue by Churn Status")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "02_monthly_revenue_by_churn.png", dpi=160)
        plt.close()

    # 3. Months in service by churn
    if "MonthsInService" in clean_df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=clean_df, x="MonthsInService", hue=TARGET,
                     bins=30, stat="density", common_norm=False, element="step")
        plt.title("Customer Tenure Distribution by Churn")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "03_tenure_by_churn.png", dpi=160)
        plt.close()

    # 4. Monthly minutes by churn
    if "MonthlyMinutes" in clean_df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=clean_df, x=TARGET, y="MonthlyMinutes", showfliers=False)
        plt.title("Monthly Minutes by Churn Status")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "04_monthly_minutes_by_churn.png", dpi=160)
        plt.close()

    # 5. Correlation heatmap for numeric features
    numeric_df = X.select_dtypes(include=["number"])
    if not numeric_df.empty:
        corr_cols = numeric_df.var(numeric_only=True).sort_values(ascending=False).head(15).index
        corr = numeric_df[corr_cols].corr()
        plt.figure(figsize=(12, 9))
        sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
        plt.title("Correlation Heatmap – Top 15 Numeric Features by Variance")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "05_correlation_heatmap.png", dpi=160)
        plt.close()

    # 6. Average churn rate by selected categorical features
    for col in ["CreditRating", "PrizmCode", "MaritalStatus", "HandsetPrice"]:
        if col in clean_df.columns:
            rates = clean_df.groupby(col, dropna=False)[TARGET].apply(
                lambda s: (s == "Yes").mean()
            ).sort_values(ascending=False).head(12)
            plt.figure(figsize=(9, 5))
            sns.barplot(x=rates.values, y=rates.index.astype(str), color="steelblue")
            plt.title(f"Churn Rate by {col}")
            plt.xlabel("Churn rate")
            plt.ylabel(col)
            plt.tight_layout()
            safe_name = col.lower()
            plt.savefig(FIGURE_DIR / f"06_churn_rate_{safe_name}.png", dpi=160)
            plt.close()

    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=4))
    return summary


def main():
    print("\n" + "=" * 65)
    print(" TELECOM CUSTOMER CHURN PREDICTION - END-TO-END PROJECT")
    print("=" * 65)

    train_df, holdout_df = load_data()
    print(f"\nTraining dataset shape: {train_df.shape}")
    if holdout_df is not None:
        print(f"Holdout dataset shape: {holdout_df.shape}")

    X, y, clean_df = clean_training_data(train_df)
    print(f"\nRows after cleaning: {len(X):,}")
    print(f"Features used: {X.shape[1]}")
    print(f"Missing feature values (handled by pipeline): {int(X.isna().sum().sum()):,}")
    print(f"Churn rate: {y.mean() * 100:.2f}%")

    eda_summary = create_eda(clean_df, X, y)
    print("\nEDA summary saved to reports/eda_summary.json")
    print("EDA charts saved to reports/figures/")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    model, numeric_features, categorical_features = build_pipeline(X_train)
    print("\nTraining Logistic Regression pipeline...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "test_rows": int(len(y_test)),
        "positive_class": "Yes (Churn)"
    }

    print("\n========== MODEL EVALUATION ==========")
    for name, value in metrics.items():
        print(f"{name.replace('_', ' ').title()}: {value}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["No Churn", "Churn"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted No", "Predicted Yes"],
                yticklabels=["Actual No", "Actual Yes"])
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "07_confusion_matrix.png", dpi=160)
    plt.close()

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "08_roc_curve.png", dpi=160)
    plt.close()

    # Precision-recall curve
    PrecisionRecallDisplay.from_predictions(y_test, probabilities)
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "09_precision_recall_curve.png", dpi=160)
    plt.close()

    (REPORT_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=4))

    # Refit on all labelled records for the deployed model.
    final_model, _, _ = build_pipeline(X)
    final_model.fit(X, y)
    joblib.dump(final_model, ARTIFACT_DIR / "churn_pipeline.joblib")

    # Save input schema so Streamlit can build controls for all model features.
    schema = {"numeric_features": numeric_features, "categorical_features": categorical_features}
    for col in numeric_features:
        vals = pd.to_numeric(X[col], errors="coerce").dropna()
        schema.setdefault("numeric_defaults", {})[col] = float(vals.median()) if len(vals) else 0.0
    for col in categorical_features:
        vals = X[col].dropna().astype(str)
        mode = vals.mode()
        schema.setdefault("categorical_defaults", {})[col] = str(mode.iloc[0]) if len(mode) else "Unknown"
        schema.setdefault("categorical_options", {})[col] = sorted(vals.unique().tolist())[:250]
    (ARTIFACT_DIR / "input_schema.json").write_text(json.dumps(schema, indent=2))

    # Make predictions for the separate holdout file (its Churn labels are blank).
    if holdout_df is not None:
        holdout_X = holdout_df.drop(columns=[TARGET, ID_COLUMN], errors="ignore").copy()
        holdout_X = holdout_X.reindex(columns=X.columns)
        holdout_X = holdout_X.replace(["?", "NA", "N/A", "null", "None", ""], np.nan)
        for col in holdout_X.columns:
            if col in numeric_features:
                holdout_X[col] = pd.to_numeric(holdout_X[col], errors="coerce")
            else:
                holdout_X[col] = holdout_X[col].astype("object")
        holdout_prob = final_model.predict_proba(holdout_X)[:, 1]
        holdout_pred = (holdout_prob >= 0.5).astype(int)
        output = pd.DataFrame({
            ID_COLUMN: holdout_df[ID_COLUMN] if ID_COLUMN in holdout_df else np.arange(len(holdout_df)),
            "Churn_Prediction": np.where(holdout_pred == 1, "Yes", "No"),
            "Churn_Probability": np.round(holdout_prob, 4)
        })
        output.to_csv(REPORT_DIR / "holdout_predictions.csv", index=False)
        print(f"\nHoldout predictions saved: {REPORT_DIR / 'holdout_predictions.csv'}")

    print("\nModel saved: artifacts/churn_pipeline.joblib")
    print("Input schema saved: artifacts/input_schema.json")
    print("\nPROJECT TRAINING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
