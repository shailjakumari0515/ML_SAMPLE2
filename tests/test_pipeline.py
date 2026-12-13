"""Automated tests for preprocessing, statistical analysis, ML pipeline, prediction, and Streamlit app."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.feature_selection import run_feature_selection
from src.prediction import load_prediction_artifacts, predict_chd_risk, validate_patient_input
from src.preprocessing import (
    EXPECTED_FEATURES,
    FEATURE_METADATA,
    inspect_dataset,
    load_dataset,
    resolve_dataset_path,
    split_dataset,
)
from src.statistical_analysis import run_statistical_analysis

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def test_dataset_loading_and_inspection() -> None:
    csv_path = resolve_dataset_path(PROJECT_ROOT)
    df = load_dataset(csv_path)
    info = inspect_dataset(df)

    assert info["total_records"] == 4240
    assert info["num_features"] == 15
    assert info["feature_names"] == EXPECTED_FEATURES
    assert info["target_distribution"]["positive_count"] == 644
    assert info["target_distribution"]["negative_count"] == 3596


def test_stratified_split_proportions() -> None:
    df = load_dataset(resolve_dataset_path(PROJECT_ROOT))
    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.2, random_state=42)

    assert len(X_train) == 3392
    assert len(X_test) == 848
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def test_statistical_feature_selection_and_redundancy() -> None:
    df = load_dataset(resolve_dataset_path(PROJECT_ROOT))
    X_train, _, y_train, _ = split_dataset(df, test_size=0.2, random_state=42)
    res = run_feature_selection(X_train, y_train, alpha=0.05, roc_auc_tolerance=0.01, random_state=42)

    fs_tbl = res["feature_table"]
    assert set(fs_tbl["feature"]) == set(EXPECTED_FEATURES)
    assert (fs_tbl["adjusted_p_value"] >= fs_tbl["original_p_value"] - 1e-12).all()
    assert len(res["summary"]["selected_features"]) >= 1

    red_pairs = set(zip(res["redundancy_table"]["feature_1"], res["redundancy_table"]["feature_2"]))
    assert ("sysBP", "diaBP") in red_pairs
    assert ("currentSmoker", "cigsPerDay") in red_pairs
    assert ("diabetes", "glucose") in red_pairs


def test_statistical_relationship_analysis() -> None:
    df = load_dataset(resolve_dataset_path(PROJECT_ROOT))
    X_train, _, y_train, _ = split_dataset(df, test_size=0.2, random_state=42)
    stats_res = run_statistical_analysis(X_train, y_train, alpha=0.05)

    assert stats_res["diagnostics"]["converged"] is True
    assoc = stats_res["association_table"]
    assert len(assoc) >= len(EXPECTED_FEATURES)
    assert "odds_ratio" in assoc.columns
    assert "lower_ci" in assoc.columns
    assert "upper_ci" in assoc.columns


def test_missing_model_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Required trained model artifacts are missing"):
        load_prediction_artifacts(tmp_path)


def test_prediction_profiles_and_validation() -> None:
    artifacts = load_prediction_artifacts(MODELS_DIR)
    bundle = artifacts["bundle"]
    selected = bundle["selected_features"]
    defaults = bundle["train_defaults"]

    # Three distinct realistic profiles covering only selected features
    raw_profiles = [
        # Profile 1: Younger female, normal BP, non-smoker, non-diabetic
        {
            "male": 0,
            "age": 38,
            "education": 3,
            "currentSmoker": 0,
            "cigsPerDay": 0,
            "BPMeds": 0,
            "prevalentStroke": 0,
            "prevalentHyp": 0,
            "diabetes": 0,
            "totChol": 185,
            "sysBP": 112,
            "diaBP": 72,
            "BMI": 22.5,
            "heartRate": 68,
            "glucose": 78,
        },
        # Profile 2: Middle-aged male, borderline BP, moderate cholesterol
        {
            "male": 1,
            "age": 52,
            "education": 2,
            "currentSmoker": 1,
            "cigsPerDay": 15,
            "BPMeds": 0,
            "prevalentStroke": 0,
            "prevalentHyp": 0,
            "diabetes": 0,
            "totChol": 245,
            "sysBP": 136,
            "diaBP": 86,
            "BMI": 27.4,
            "heartRate": 76,
            "glucose": 92,
        },
        # Profile 3: Older hypertensive, diabetic, smoker, elevated BP and glucose
        {
            "male": 1,
            "age": 66,
            "education": 1,
            "currentSmoker": 1,
            "cigsPerDay": 30,
            "BPMeds": 1,
            "prevalentStroke": 0,
            "prevalentHyp": 1,
            "diabetes": 1,
            "totChol": 295,
            "sysBP": 178,
            "diaBP": 102,
            "BMI": 31.8,
            "heartRate": 86,
            "glucose": 185,
        },
    ]

    probs = []
    for full_profile in raw_profiles:
        patient_input = {f: full_profile.get(f, defaults[f]) for f in selected}
        res = predict_chd_risk(patient_input, artifacts, generate_plot=True)
        assert 0.0 <= res["probability"] <= 1.0
        assert res["predicted_class"] in (0, 1)
        assert len(res["contributions"]) == len(selected)
        assert res["waterfall_figure"] is not None
        probs.append(res["probability"])

    # Invalid input tests
    valid_base = {f: raw_profiles[0].get(f, defaults[f]) for f in selected}

    # Missing required feature
    missing_case = dict(valid_base)
    missing_case.pop(selected[0])
    with pytest.raises(ValueError, match="Missing required input"):
        validate_patient_input(missing_case, selected)

    # Out-of-bounds numerical value
    bad_range = dict(valid_base)
    num_feat = next((f for f in selected if FEATURE_METADATA[f]["kind"] == "numerical"), None)
    if num_feat:
        bad_range[num_feat] = -50.0
        with pytest.raises(ValueError, match="outside valid bounds"):
            validate_patient_input(bad_range, selected)

    # Blood pressure consistency check if both sysBP and diaBP selected
    if "sysBP" in selected and "diaBP" in selected:
        bad_bp = dict(valid_base)
        bad_bp["sysBP"] = 90.0
        bad_bp["diaBP"] = 100.0
        with pytest.raises(ValueError, match="strictly greater than Diastolic BP"):
            validate_patient_input(bad_bp, selected)


def test_streamlit_all_pages_and_prediction() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    nav_keys = [
        "nav_Home",
        "nav_Dataset Overview",
        "nav_Risk Factor Analysis",
        "nav_Statistical Relationship",
        "nav_ML Classification",
        "nav_Explainable AI",
        "nav_Risk Prediction",
    ]
    for key in nav_keys:
        btn = next(b for b in at.sidebar.button if b.key == key)
        btn.click().run()
        assert not at.exception, f"Exception on page {key}: {at.exception}"

    # Verify clickable objective card and Start Risk Prediction button on Home
    next(b for b in at.sidebar.button if b.key == "nav_Home").click().run()
    next(b for b in at.button if b.key == "home_obj_0").click().run()
    assert not at.exception
    next(b for b in at.sidebar.button if b.key == "nav_Home").click().run()
    next(b for b in at.button if "Start Risk Prediction" in b.label).click().run()
    assert not at.exception

    # On Risk Prediction page, click Predict, High-Risk Sample, then Reset
    predict_btn = next(b for b in at.button if b.label == "Predict")
    predict_btn.click().run()
    assert not at.exception
    assert not at.error

    high_btn = next(b for b in at.button if b.label == "High-Risk Sample")
    high_btn.click().run()
    assert not at.exception
    assert not at.error

    reset_btn = next(b for b in at.button if b.label == "Reset")
    reset_btn.click().run()
    assert not at.exception

