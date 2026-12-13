"""Dataset loading, inspection, stratified splitting, and preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "TenYearCHD"

EXPECTED_FEATURES: list[str] = [
    "male",
    "age",
    "education",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
]

BINARY_FEATURES: list[str] = [
    "male",
    "currentSmoker",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
]

MULTICLASS_CATEGORICAL_FEATURES: list[str] = ["education"]

CATEGORICAL_FEATURES: list[str] = BINARY_FEATURES + MULTICLASS_CATEGORICAL_FEATURES

NUMERICAL_FEATURES: list[str] = [
    "age",
    "cigsPerDay",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
]

EDUCATION_CATEGORIES: list[float] = [1.0, 2.0, 3.0, 4.0]

FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "male": {
        "label": "Biological Sex (Male)",
        "unit": "binary (0 = Female, 1 = Male)",
        "kind": "binary",
        "options": {0: "Female (0)", 1: "Male (1)"},
        "min": 0,
        "max": 1,
        "default": 0,
        "description": "Participant sex recorded at baseline (1 = male, 0 = female).",
    },
    "age": {
        "label": "Age",
        "unit": "years",
        "kind": "numerical",
        "min": 18.0,
        "max": 110.0,
        "default": 50.0,
        "step": 1.0,
        "clinical_unit_step": 10.0,
        "clinical_unit_label": "per 10 years",
        "description": "Participant age at examination in years.",
    },
    "education": {
        "label": "Education Level",
        "unit": "category (1-4)",
        "kind": "categorical",
        "options": {
            1: "1 - Some High School",
            2: "2 - High School / GED",
            3: "3 - Some College / Vocational",
            4: "4 - College Degree",
        },
        "min": 1,
        "max": 4,
        "default": 2,
        "description": "Attained educational level coded from 1 to 4.",
    },
    "currentSmoker": {
        "label": "Current Smoker",
        "unit": "binary (0 = No, 1 = Yes)",
        "kind": "binary",
        "options": {0: "Non-smoker (0)", 1: "Current smoker (1)"},
        "min": 0,
        "max": 1,
        "default": 0,
        "description": "Whether the participant currently smokes cigarettes.",
    },
    "cigsPerDay": {
        "label": "Cigarettes Per Day",
        "unit": "cigarettes/day",
        "kind": "numerical",
        "min": 0.0,
        "max": 100.0,
        "default": 0.0,
        "step": 1.0,
        "clinical_unit_step": 10.0,
        "clinical_unit_label": "per 10 cigarettes/day",
        "description": "Average number of cigarettes smoked per day.",
    },
    "BPMeds": {
        "label": "Blood Pressure Medication",
        "unit": "binary (0 = No, 1 = Yes)",
        "kind": "binary",
        "options": {0: "No (0)", 1: "Yes (1)"},
        "min": 0,
        "max": 1,
        "default": 0,
        "description": "Whether the participant was on antihypertensive medication.",
    },
    "prevalentStroke": {
        "label": "Prevalent Stroke",
        "unit": "binary (0 = No, 1 = Yes)",
        "kind": "binary",
        "options": {0: "No (0)", 1: "Yes (1)"},
        "min": 0,
        "max": 1,
        "default": 0,
        "description": "History of stroke prior to baseline examination.",
    },
    "prevalentHyp": {
        "label": "Prevalent Hypertension",
        "unit": "binary (0 = No, 1 = Yes)",
        "kind": "binary",
        "options": {0: "No (0)", 1: "Yes (1)"},
        "min": 0,
        "max": 1,
        "default": 0,
        "description": "Presence of hypertension at baseline.",
    },
    "diabetes": {
        "label": "Diabetes",
        "unit": "binary (0 = No, 1 = Yes)",
        "kind": "binary",
        "options": {0: "No (0)", 1: "Yes (1)"},
        "min": 0,
        "max": 1,
        "default": 0,
        "description": "History of diabetes mellitus at baseline.",
    },
    "totChol": {
        "label": "Total Cholesterol",
        "unit": "mg/dL",
        "kind": "numerical",
        "min": 80.0,
        "max": 750.0,
        "default": 230.0,
        "step": 1.0,
        "clinical_unit_step": 20.0,
        "clinical_unit_label": "per 20 mg/dL",
        "description": "Serum total cholesterol level in mg/dL.",
    },
    "sysBP": {
        "label": "Systolic Blood Pressure",
        "unit": "mmHg",
        "kind": "numerical",
        "min": 60.0,
        "max": 320.0,
        "default": 128.0,
        "step": 1.0,
        "clinical_unit_step": 10.0,
        "clinical_unit_label": "per 10 mmHg",
        "description": "Systolic blood pressure in mmHg.",
    },
    "diaBP": {
        "label": "Diastolic Blood Pressure",
        "unit": "mmHg",
        "kind": "numerical",
        "min": 30.0,
        "max": 200.0,
        "default": 82.0,
        "step": 1.0,
        "clinical_unit_step": 10.0,
        "clinical_unit_label": "per 10 mmHg",
        "description": "Diastolic blood pressure in mmHg.",
    },
    "BMI": {
        "label": "Body Mass Index (BMI)",
        "unit": "kg/m^2",
        "kind": "numerical",
        "min": 10.0,
        "max": 70.0,
        "default": 25.5,
        "step": 0.1,
        "clinical_unit_step": 5.0,
        "clinical_unit_label": "per 5 kg/m^2",
        "description": "Body mass index in kg/m^2.",
    },
    "heartRate": {
        "label": "Heart Rate",
        "unit": "bpm",
        "kind": "numerical",
        "min": 30.0,
        "max": 220.0,
        "default": 75.0,
        "step": 1.0,
        "clinical_unit_step": 10.0,
        "clinical_unit_label": "per 10 bpm",
        "description": "Resting heart rate in beats per minute.",
    },
    "glucose": {
        "label": "Casual Serum Glucose",
        "unit": "mg/dL",
        "kind": "numerical",
        "min": 20.0,
        "max": 600.0,
        "default": 80.0,
        "step": 1.0,
        "clinical_unit_step": 20.0,
        "clinical_unit_label": "per 20 mg/dL",
        "description": "Casual serum glucose level in mg/dL.",
    },
}


def resolve_dataset_path(project_root: str | Path) -> Path:
    """Locate the Framingham CSV file in the workspace without synthetic fallback."""
    root = Path(project_root)
    candidates = [
        root / "data" / "framingham.csv",
        root / "framingham_heart_study.csv",
        root / "data" / "framingham_heart_study.csv",
        root / "framingham.csv",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    raise FileNotFoundError(
        "Framingham dataset CSV not found in expected locations: "
        + ", ".join(str(p) for p in candidates)
    )


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the Framingham dataset and verify required columns are present."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, na_values=["NA", "na", "NaN", "null", ""])
    required = EXPECTED_FEATURES + [TARGET_COL]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df[required].copy()


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive inspection metrics on the raw dataset."""
    total_records = int(len(df))
    num_features = int(len(EXPECTED_FEATURES))
    duplicate_records = int(df.duplicated().sum())

    missing_summary: list[dict[str, Any]] = []
    for col in df.columns:
        miss_count = int(df[col].isna().sum())
        missing_summary.append(
            {
                "feature": col,
                "role": "Target" if col == TARGET_COL else (
                    "Categorical" if col in CATEGORICAL_FEATURES else "Numerical"
                ),
                "dtype": str(df[col].dtype),
                "missing_count": miss_count,
                "missing_pct": round(100.0 * miss_count / total_records, 2) if total_records else 0.0,
                "non_null_count": total_records - miss_count,
            }
        )

    target_counts = df[TARGET_COL].value_counts().sort_index()
    count_0 = int(target_counts.get(0, 0))
    count_1 = int(target_counts.get(1, 0))
    target_distribution = {
        "negative_count": count_0,
        "positive_count": count_1,
        "negative_pct": round(100.0 * count_0 / total_records, 2) if total_records else 0.0,
        "positive_pct": round(100.0 * count_1 / total_records, 2) if total_records else 0.0,
    }

    # Check clinical and structural validity constraints
    negative_value_counts = {
        col: int((df[col].dropna() < 0).sum()) for col in df.columns
    }
    sys_le_dia = int((df["sysBP"] <= df["diaBP"]).sum())
    nonsmoker_pos_cigs = int(
        ((df["currentSmoker"] == 0) & (df["cigsPerDay"].fillna(0) > 0)).sum()
    )
    smoker_zero_cigs = int(
        ((df["currentSmoker"] == 1) & (df["cigsPerDay"].notna()) & (df["cigsPerDay"] == 0)).sum()
    )
    invalid_binary = {
        col: int((~df[col].dropna().isin([0, 1])).sum())
        for col in BINARY_FEATURES + [TARGET_COL]
    }
    invalid_education = int((~df["education"].dropna().isin([1, 2, 3, 4])).sum())

    invalid_measurements = {
        "negative_values_total": int(sum(negative_value_counts.values())),
        "negative_values_by_col": negative_value_counts,
        "sysBP_less_or_equal_diaBP": sys_le_dia,
        "nonsmoker_with_positive_cigsPerDay": nonsmoker_pos_cigs,
        "smoker_with_zero_cigsPerDay": smoker_zero_cigs,
        "invalid_binary_codes": invalid_binary,
        "invalid_education_codes": invalid_education,
        "any_structural_invalid_found": bool(
            sum(negative_value_counts.values()) > 0
            or sys_le_dia > 0
            or nonsmoker_pos_cigs > 0
            or smoker_zero_cigs > 0
            or sum(invalid_binary.values()) > 0
            or invalid_education > 0
        ),
    }

    numeric_summary = (
        df[NUMERICAL_FEATURES]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .T.reset_index()
        .rename(columns={"index": "feature"})
    )

    return {
        "total_records": total_records,
        "num_features": num_features,
        "feature_names": EXPECTED_FEATURES,
        "target_name": TARGET_COL,
        "duplicate_records": duplicate_records,
        "total_missing_cells": int(df.isna().sum().sum()),
        "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
        "complete_case_rows": int(df.notna().all(axis=1).sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_summary": missing_summary,
        "target_distribution": target_distribution,
        "invalid_measurements": invalid_measurements,
        "numeric_summary_records": numeric_summary.to_dict(orient="records"),
    }


def split_dataset(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train-test split preserving target class proportions."""
    X = df[EXPECTED_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    selected_features: list[str], scale_numeric: bool = True
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for median/mode imputation, encoding, and scaling."""
    num_cols = [f for f in selected_features if f in NUMERICAL_FEATURES]
    bin_cols = [f for f in selected_features if f in BINARY_FEATURES]
    cat_cols = [f for f in selected_features if f in MULTICLASS_CATEGORICAL_FEATURES]

    transformers: list[tuple[str, Any, list[str]]] = []

    if num_cols:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if bin_cols:
        transformers.append(
            ("bin", Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]), bin_cols)
        )

    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                categories=[EDUCATION_CATEGORIES for _ in cat_cols],
                                drop="first",
                                sparse_output=False,
                                handle_unknown="ignore",
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def get_feature_mapping(
    preprocessor: ColumnTransformer, selected_features: list[str]
) -> tuple[list[str], dict[str, str]]:
    """Return transformed feature names and a map from each transformed column to its original feature."""
    encoded_names = list(preprocessor.get_feature_names_out())
    encoded_to_original: dict[str, str] = {}

    for col in encoded_names:
        if col in selected_features:
            encoded_to_original[col] = col
        else:
            matched = next(
                (orig for orig in selected_features if col.startswith(f"{orig}_")),
                col,
            )
            encoded_to_original[col] = matched

    return encoded_names, encoded_to_original


def plot_target_distribution(df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a high-resolution bar plot of the TenYearCHD target class distribution."""
    counts = df[TARGET_COL].value_counts().sort_index()
    total = len(df)
    labels = ["No CHD (TenYearCHD = 0)", "10-Year CHD (TenYearCHD = 1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    pcts = [100.0 * v / total for v in values]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    colors = ["#1B365D", "#C0392B"]
    bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor="#0F2342", linewidth=0.8)

    for bar, val, pct in zip(bars, values, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1A252F",
        )

    ax.set_title("Target Variable Distribution (TenYearCHD)", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Participants", fontsize=11)
    ax.set_ylim(0, max(values) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_dataset_inspection(
    inspection: dict[str, Any],
    df: pd.DataFrame,
    tables_dir: str | Path,
    metrics_dir: str | Path,
    figures_dir: str | Path,
) -> None:
    """Persist dataset inspection summary, tables, and target distribution chart."""
    tables_path = Path(tables_dir)
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    metrics_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    with open(metrics_path / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(inspection, f, indent=2)

    pd.DataFrame(inspection["missing_summary"]).to_csv(
        tables_path / "missing_values_summary.csv", index=False
    )
    pd.DataFrame(inspection["numeric_summary_records"]).to_csv(
        tables_path / "dataset_numeric_summary.csv", index=False
    )
    df.head(50).to_csv(tables_path / "dataset_preview.csv", index=False)
    plot_target_distribution(df, figures_path / "target_distribution.png")
