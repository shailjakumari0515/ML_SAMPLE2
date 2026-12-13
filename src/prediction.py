"""Model loading, patient input validation, prediction, and individual SHAP explanation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.explainability import (
    _extract_class1_shap,
    aggregate_shap_to_original_features,
    get_explainer_and_scale,
    plot_shap_waterfall_single,
)
from src.preprocessing import BINARY_FEATURES, FEATURE_METADATA, MULTICLASS_CATEGORICAL_FEATURES


def load_prediction_artifacts(models_dir: str | Path) -> dict[str, Any]:
    """Load saved preprocessor, trained model, bundle metadata, and optional calibrator."""
    m_dir = Path(models_dir)
    required_files = [
        m_dir / "preprocessor.joblib",
        m_dir / "final_model.joblib",
        m_dir / "model_bundle.joblib",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required trained model artifacts are missing. Run `python main.py` first. "
            f"Missing: {', '.join(missing)}"
        )

    preprocessor = joblib.load(m_dir / "preprocessor.joblib")
    final_model = joblib.load(m_dir / "final_model.joblib")
    bundle = joblib.load(m_dir / "model_bundle.joblib")

    cal_path = m_dir / "calibrated_model.joblib"
    calibrated_model = joblib.load(cal_path) if (bundle.get("use_calibration") and cal_path.exists()) else None
    if bundle.get("use_calibration") and calibrated_model is None:
        raise FileNotFoundError(
            f"Calibrated model artifact expected but missing: {cal_path}"
        )

    return {
        "preprocessor": preprocessor,
        "final_model": final_model,
        "calibrated_model": calibrated_model,
        "bundle": bundle,
    }


def validate_patient_input(
    patient_input: dict[str, Any], selected_features: list[str]
) -> dict[str, float]:
    """Validate and coerce patient input values against clinical bounds and consistency rules."""
    if not isinstance(patient_input, dict):
        raise ValueError("Patient input must be a dictionary of feature values.")

    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for feat in selected_features:
        if feat not in patient_input or patient_input[feat] is None or patient_input[feat] == "":
            errors.append(f"Missing required input for '{feat}'.")
            continue

        raw_val = patient_input[feat]
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"'{feat}' must be numeric (received {raw_val!r}).")
            continue

        if not np.isfinite(val):
            errors.append(f"'{feat}' must be a finite number (received {raw_val!r}).")
            continue

        meta = FEATURE_METADATA[feat]
        if feat in BINARY_FEATURES:
            if val not in (0.0, 1.0):
                errors.append(f"'{feat}' must be 0 or 1 (received {val}).")
                continue
        elif feat in MULTICLASS_CATEGORICAL_FEATURES:
            if val not in (1.0, 2.0, 3.0, 4.0):
                errors.append(f"'{feat}' must be 1, 2, 3, or 4 (received {val}).")
                continue
        else:
            if val < float(meta["min"]) or val > float(meta["max"]):
                errors.append(
                    f"'{feat}' ({val}) is outside valid bounds [{meta['min']}, {meta['max']}] {meta['unit']}."
                )
                continue

        cleaned[feat] = val

    if "sysBP" in cleaned and "diaBP" in cleaned and cleaned["sysBP"] <= cleaned["diaBP"]:
        errors.append(
            f"Systolic BP ({cleaned['sysBP']} mmHg) must be strictly greater than Diastolic BP ({cleaned['diaBP']} mmHg)."
        )

    if "currentSmoker" in cleaned and "cigsPerDay" in cleaned:
        if cleaned["currentSmoker"] == 0.0 and cleaned["cigsPerDay"] > 0.0:
            errors.append(
                "Inconsistent smoking input: non-smoker (currentSmoker = 0) cannot have cigsPerDay > 0."
            )
        if cleaned["currentSmoker"] == 1.0 and cleaned["cigsPerDay"] == 0.0:
            errors.append(
                "Inconsistent smoking input: current smoker (currentSmoker = 1) should have cigsPerDay > 0."
            )

    if errors:
        raise ValueError(" | ".join(errors))

    return cleaned


def predict_chd_risk(
    patient_input: dict[str, Any],
    artifacts: dict[str, Any],
    generate_plot: bool = True,
) -> dict[str, Any]:
    """Validate input, predict 10-year CHD probability, and generate individual SHAP explanation."""
    bundle = artifacts["bundle"]
    selected_features: list[str] = bundle["selected_features"]
    preprocessor = artifacts["preprocessor"]
    final_model = artifacts["final_model"]
    calibrated_model = artifacts["calibrated_model"]
    threshold = float(bundle["classification_threshold"])
    algorithm = str(bundle["final_algorithm"])

    cleaned = validate_patient_input(patient_input, selected_features)
    df_input = pd.DataFrame([cleaned], columns=selected_features)
    X_proc = preprocessor.transform(df_input)

    uncalibrated_prob = float(final_model.predict_proba(X_proc)[0, 1])
    if calibrated_model is not None:
        predicted_prob = float(calibrated_model.predict_proba(X_proc)[0, 1])
    else:
        predicted_prob = uncalibrated_prob

    predicted_prob = float(np.clip(predicted_prob, 0.0, 1.0))
    predicted_class = int(predicted_prob >= threshold)
    predicted_label = (
        "10-Year CHD Positive (Above Threshold)"
        if predicted_class == 1
        else "10-Year CHD Negative (Below Threshold)"
    )

    # Compute individual SHAP explanation on the base estimator with original feature names
    explainer, scale_desc = get_explainer_and_scale(
        algorithm, final_model, bundle["shap_background"]
    )
    sv_enc, base_val = _extract_class1_shap(explainer, X_proc, algorithm)
    sv_orig = aggregate_shap_to_original_features(
        sv_enc,
        bundle["encoded_feature_names"],
        bundle["encoded_to_original"],
        selected_features,
    )[0]

    single_exp = shap.Explanation(
        values=sv_orig,
        base_values=base_val,
        data=df_input.iloc[0].to_numpy(dtype=float),
        feature_names=selected_features,
    )

    contributions = []
    for feat, val, shap_val in zip(selected_features, df_input.iloc[0].tolist(), sv_orig.tolist()):
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_METADATA[feat]["label"],
                "value": float(val),
                "unit": FEATURE_METADATA[feat]["unit"],
                "shap_value": float(shap_val),
                "abs_shap": abs(float(shap_val)),
                "effect": "Increases output" if shap_val > 0 else ("Decreases output" if shap_val < 0 else "Neutral"),
            }
        )
    contributions.sort(key=lambda d: d["abs_shap"], reverse=True)

    waterfall_fig = None
    if generate_plot:
        waterfall_fig = plot_shap_waterfall_single(
            single_exp,
            f"Individual SHAP Waterfall Explanation ({algorithm})",
            output_path=None,
        )

    top_pos = [c for c in contributions if c["shap_value"] > 0][:3]
    top_neg = [c for c in contributions if c["shap_value"] < 0][:3]

    summary_parts: list[str] = []
    if top_pos:
        pos_str = ", ".join(f"{c['feature']}={c['value']:g} ({c['shap_value']:+.3f})" for c in top_pos)
        summary_parts.append(f"Factors pushing model output higher: {pos_str}.")
    if top_neg:
        neg_str = ", ".join(f"{c['feature']}={c['value']:g} ({c['shap_value']:+.3f})" for c in top_neg)
        summary_parts.append(f"Factors pushing model output lower: {neg_str}.")

    return {
        "cleaned_input": cleaned,
        "algorithm": algorithm,
        "probability": predicted_prob,
        "probability_pct": round(predicted_prob * 100.0, 2),
        "uncalibrated_probability": uncalibrated_prob,
        "threshold": threshold,
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "use_calibration": bool(calibrated_model is not None),
        "shap_scale": scale_desc,
        "shap_base_value": float(base_val),
        "contributions": contributions,
        "explanation_text": " ".join(summary_parts),
        "waterfall_figure": waterfall_fig,
    }
