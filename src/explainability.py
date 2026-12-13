"""SHAP model explainability aligned with the trained optimized model and original features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from src.preprocessing import BINARY_FEATURES, MULTICLASS_CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def get_explainer_and_scale(
    algorithm: str, model: Any, background_proc: np.ndarray
) -> tuple[Any, str]:
    """Create a compatible SHAP explainer for the final selected algorithm and return its output scale."""
    if algorithm == "Logistic Regression":
        explainer = shap.LinearExplainer(model, background_proc)
        scale_desc = (
            "Log-odds (linear predictor margin of the uncalibrated balanced Logistic Regression model)"
        )
        return explainer, scale_desc

    if algorithm == "Random Forest":
        explainer = shap.TreeExplainer(model)
        scale_desc = (
            "Class-1 probability margin (uncalibrated balanced Random Forest probability before Platt calibration)"
        )
        return explainer, scale_desc

    if algorithm == "XGBoost":
        try:
            explainer = shap.TreeExplainer(model)
            scale_desc = "Log-odds margin (raw XGBoost margin before sigmoid/Platt transformation)"
        except Exception:
            explainer = shap.Explainer(lambda x: model.predict_proba(x)[:, 1], background_proc)
            scale_desc = "Uncalibrated class-1 probability (permutation explainer fallback)"
        return explainer, scale_desc

    raise ValueError(f"Unsupported algorithm for SHAP explainability: {algorithm}")


def _extract_class1_shap(
    explainer: Any, X_proc: np.ndarray, algorithm: str
) -> tuple[np.ndarray, float]:
    """Extract 2D SHAP values (n_samples, n_encoded_features) and scalar base value for class 1."""
    raw_sv = explainer.shap_values(X_proc)
    expected = explainer.expected_value

    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[1], dtype=float)
        base_val = float(expected[1]) if isinstance(expected, (list, np.ndarray)) else float(expected)
    else:
        arr = np.asarray(raw_sv, dtype=float)
        if arr.ndim == 3:
            sv = arr[:, :, 1]
            if isinstance(expected, (list, np.ndarray)) and len(np.atleast_1d(expected)) > 1:
                base_val = float(np.atleast_1d(expected)[1])
            else:
                base_val = float(np.atleast_1d(expected)[0])
        else:
            sv = arr
            base_val = float(np.atleast_1d(expected)[0])

    return sv, base_val


def aggregate_shap_to_original_features(
    shap_values_encoded: np.ndarray,
    encoded_feature_names: list[str],
    encoded_to_original: dict[str, str],
    selected_features: list[str],
) -> np.ndarray:
    """Aggregate additive SHAP contributions from encoded columns back to original features."""
    n_samples = shap_values_encoded.shape[0]
    n_orig = len(selected_features)
    agg = np.zeros((n_samples, n_orig), dtype=float)
    orig_index = {feat: idx for idx, feat in enumerate(selected_features)}

    for enc_idx, enc_name in enumerate(encoded_feature_names):
        orig_name = encoded_to_original.get(enc_name, enc_name)
        if orig_name in orig_index:
            agg[:, orig_index[orig_name]] += shap_values_encoded[:, enc_idx]

    return agg


def _prepare_display_raw_values(
    X_df: pd.DataFrame, selected_features: list[str], train_defaults: dict[str, float]
) -> pd.DataFrame:
    """Impute missing values with training defaults strictly for readable SHAP plot coloring."""
    df_disp = X_df[selected_features].copy()
    for col in selected_features:
        df_disp[col] = df_disp[col].fillna(train_defaults[col])
    return df_disp


def compute_shap_explanation(
    algorithm: str,
    model: Any,
    preprocessor: Any,
    X_explain_raw: pd.DataFrame,
    X_train_raw: pd.DataFrame,
    selected_features: list[str],
    encoded_feature_names: list[str],
    encoded_to_original: dict[str, str],
    background_proc: np.ndarray,
    train_defaults: dict[str, float],
    use_calibration: bool,
    calibration_method: str,
    df_feature_selection: pd.DataFrame,
) -> dict[str, Any]:
    """Compute global & sample-level SHAP explanations and compare with statistical ranking."""
    X_proc = preprocessor.transform(X_explain_raw[selected_features])
    explainer, scale_desc = get_explainer_and_scale(algorithm, model, background_proc)
    sv_encoded, base_val = _extract_class1_shap(explainer, X_proc, algorithm)

    sv_orig = aggregate_shap_to_original_features(
        sv_encoded, encoded_feature_names, encoded_to_original, selected_features
    )
    df_display = _prepare_display_raw_values(X_explain_raw, selected_features, train_defaults)

    explanation = shap.Explanation(
        values=sv_orig,
        base_values=np.full(len(df_display), base_val, dtype=float),
        data=df_display.to_numpy(dtype=float),
        feature_names=selected_features,
    )

    # Summarize mean |SHAP| and directionality per original feature
    mean_abs_shap = np.mean(np.abs(sv_orig), axis=0)
    mean_signed_shap = np.mean(sv_orig, axis=0)

    feature_rows: list[dict[str, Any]] = []
    fs_lookup = df_feature_selection.set_index("feature").to_dict(orient="index")

    for idx, feat in enumerate(selected_features):
        vals = df_display[feat].to_numpy(dtype=float)
        shaps = sv_orig[:, idx]
        if np.std(vals) > 0 and np.std(shaps) > 0:
            corr_val, _ = spearmanr(vals, shaps)
            corr_val = float(corr_val)
        else:
            corr_val = 0.0

        if corr_val > 0.15:
            direction_note = (
                f"Higher {feat} values generally increase predicted CHD output; lower values decrease it."
            )
        elif corr_val < -0.15:
            direction_note = (
                f"Higher {feat} values generally decrease predicted CHD output; lower values increase it."
            )
        else:
            direction_note = (
                f"{feat} shows non-monotonic or subgroup-dependent contributions across individuals."
            )

        fs_info = fs_lookup.get(feat, {})
        feature_rows.append(
            {
                "feature": feat,
                "mean_abs_shap": float(mean_abs_shap[idx]),
                "mean_signed_shap": float(mean_signed_shap[idx]),
                "value_shap_spearman": round(corr_val, 4),
                "statistical_rank": int(fs_info.get("statistical_rank", idx + 1)),
                "statistical_effect_size": float(fs_info.get("effect_size", np.nan)),
                "statistical_adj_p_value": float(fs_info.get("adjusted_p_value", np.nan)),
                "direction_explanation": direction_note,
            }
        )

    df_shap_rank = pd.DataFrame(feature_rows).sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)
    df_shap_rank["shap_rank"] = np.arange(1, len(df_shap_rank) + 1)
    df_shap_rank["rank_difference_stat_minus_shap"] = (
        df_shap_rank["statistical_rank"] - df_shap_rank["shap_rank"]
    )

    if len(df_shap_rank) >= 2:
        rank_corr, rank_corr_p = spearmanr(
            df_shap_rank["statistical_rank"], df_shap_rank["shap_rank"]
        )
    else:
        rank_corr, rank_corr_p = 1.0, 0.0

    # Pick representative positive-class and negative-class test samples for sample waterfall plots
    raw_probs = model.predict_proba(X_proc)[:, 1]
    high_idx = int(np.argmax(raw_probs))
    low_idx = int(np.argmin(raw_probs))

    calibration_note = (
        f"SHAP values explain the {scale_desc}. The final displayed prediction applies "
        f"{calibration_method} (a strictly monotonic transformation of the base model score) "
        "to map model output onto calibrated 10-year CHD probabilities."
        if use_calibration
        else f"SHAP values directly explain the {scale_desc}."
    )

    summary = {
        "algorithm": algorithm,
        "explainer_type": type(explainer).__name__,
        "explained_output_scale": scale_desc,
        "base_value": float(base_val),
        "use_calibration": use_calibration,
        "calibration_alignment_note": calibration_note,
        "num_explained_samples": int(len(df_display)),
        "top_features_by_shap": df_shap_rank["feature"].head(5).tolist(),
        "stat_vs_shap_rank_spearman": round(float(rank_corr), 4),
        "stat_vs_shap_rank_p_value": float(rank_corr_p),
        "sample_high_risk_index": high_idx,
        "sample_low_risk_index": low_idx,
    }

    return {
        "explanation": explanation,
        "ranking_comparison": df_shap_rank,
        "summary": summary,
    }


def plot_shap_bar(explanation: shap.Explanation, output_path: str | Path) -> None:
    """Save SHAP global feature importance bar plot."""
    plt.figure(figsize=(8.6, 5.4), dpi=300)
    shap.plots.bar(explanation, max_display=len(explanation.feature_names), show=False)
    plt.title("SHAP Global Feature Importance (Mean |SHAP Value|)", fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close("all")


def plot_shap_beeswarm(explanation: shap.Explanation, output_path: str | Path) -> None:
    """Save SHAP beeswarm summary plot showing feature value directionality."""
    plt.figure(figsize=(9.2, 5.8), dpi=300)
    shap.plots.beeswarm(explanation, max_display=len(explanation.feature_names), show=False)
    plt.title("SHAP Summary Beeswarm Plot (Feature Impact Direction)", fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close("all")


def plot_shap_waterfall_single(
    single_explanation: shap.Explanation,
    title: str,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Create (and optionally save) a SHAP waterfall plot for one individual prediction."""
    plt.figure(figsize=(8.6, 5.2), dpi=300)
    shap.plots.waterfall(single_explanation, max_display=len(single_explanation.feature_names), show=False)
    plt.title(title, fontsize=11.5, fontweight="bold", pad=12)
    fig = plt.gcf()
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def save_explainability_results(
    shap_results: dict[str, Any],
    tables_dir: str | Path,
    metrics_dir: str | Path,
    figures_dir: str | Path,
) -> None:
    """Persist SHAP comparison table, metadata summary, and high-res SHAP figures."""
    tables_path = Path(tables_dir)
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    for p in (tables_path, metrics_path, figures_path):
        p.mkdir(parents=True, exist_ok=True)

    shap_results["ranking_comparison"].to_csv(
        tables_path / "shap_vs_statistical_ranking.csv", index=False
    )

    explanation = shap_results["explanation"]
    # Export sample-level SHAP values and clinical values for interactive Plotly beeswarm/dependence charts
    tidy_rows: list[dict[str, Any]] = []
    feat_names = list(explanation.feature_names)
    sv_mat = np.asarray(explanation.values, dtype=float)
    val_mat = np.asarray(explanation.data, dtype=float)
    for col_idx, feat in enumerate(feat_names):
        col_vals = val_mat[:, col_idx]
        v_min, v_max = float(np.min(col_vals)), float(np.max(col_vals))
        denom = (v_max - v_min) if v_max > v_min else 1.0
        for row_idx in range(len(sv_mat)):
            tidy_rows.append(
                {
                    "sample_id": row_idx,
                    "feature": feat,
                    "feature_value": float(col_vals[row_idx]),
                    "normalized_value": float((col_vals[row_idx] - v_min) / denom),
                    "shap_value": float(sv_mat[row_idx, col_idx]),
                }
            )
    pd.DataFrame(tidy_rows).to_csv(tables_path / "shap_test_contributions.csv", index=False)

    with open(metrics_path / "explainability_summary.json", "w", encoding="utf-8") as f:
        json.dump(shap_results["summary"], f, indent=2)
    plot_shap_bar(explanation, figures_path / "shap_feature_importance.png")
    plot_shap_beeswarm(explanation, figures_path / "shap_beeswarm.png")

    high_idx = shap_results["summary"]["sample_high_risk_index"]
    low_idx = shap_results["summary"]["sample_low_risk_index"]
    plot_shap_waterfall_single(
        explanation[high_idx],
        "SHAP Waterfall Explanation: Sample Higher-Probability Test Case",
        figures_path / "shap_waterfall_sample.png",
    )
    plot_shap_waterfall_single(
        explanation[low_idx],
        "SHAP Waterfall Explanation: Sample Lower-Probability Test Case",
        figures_path / "shap_waterfall_low_risk_sample.png",
    )
