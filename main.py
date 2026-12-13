"""End-to-end research pipeline runner for Framingham CHD prediction."""

from __future__ import annotations

import json
from pathlib import Path

from src.explainability import compute_shap_explanation, save_explainability_results
from src.feature_selection import run_feature_selection, save_feature_selection_results
from src.model_training import run_model_training_pipeline, save_model_training_results
from src.preprocessing import (
    inspect_dataset,
    load_dataset,
    resolve_dataset_path,
    save_dataset_inspection,
    split_dataset,
)
from src.statistical_analysis import run_statistical_analysis, save_statistical_analysis_results


def run_pipeline(project_root: str | Path | None = None) -> dict:
    """Execute Phases 1-5 and persist all models, tables, metrics, and figures."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent
    models_dir = root / "models"
    results_dir = root / "results"
    tables_dir = results_dir / "tables"
    metrics_dir = results_dir / "metrics"
    figures_dir = results_dir / "figures"

    # Phase 1: Dataset inspection & stratified 80:20 split
    csv_path = resolve_dataset_path(root)
    df = load_dataset(csv_path)
    inspection = inspect_dataset(df)
    save_dataset_inspection(inspection, df, tables_dir, metrics_dir, figures_dir)
    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.2, random_state=42)

    print(f"[Phase 1] Loaded {csv_path.name}: {inspection['total_records']} rows, {inspection['num_features']} features.")
    print(f"[Phase 1] Split -> Train: {len(X_train)}, Test: {len(X_test)} (stratified 80:20, random_state=42).")

    # Phase 2: Objective 1 - Genuine statistical feature selection (training data only)
    fs_results = run_feature_selection(X_train, y_train, alpha=0.05, roc_auc_tolerance=0.01, random_state=42)
    save_feature_selection_results(fs_results, tables_dir, metrics_dir, figures_dir)
    selected_features = fs_results["summary"]["selected_features"]

    print(
        f"[Phase 2] Selected {len(selected_features)}/{fs_results['summary']['total_features']} features "
        f"({fs_results['summary']['feature_reduction_pct']}% reduction): {selected_features}"
    )

    # Phase 3: Objective 2 - Statistical relationship & odds ratio analysis (training data only)
    stats_results = run_statistical_analysis(X_train, y_train, alpha=0.05)
    save_statistical_analysis_results(stats_results, tables_dir, metrics_dir, figures_dir)
    print(
        f"[Phase 3] Statsmodels Logit converged={stats_results['diagnostics']['converged']}, "
        f"Pseudo-R2={stats_results['diagnostics']['pseudo_r2_mcfadden']:.4f}, "
        f"Max VIF={stats_results['diagnostics']['max_vif']:.2f}."
    )

    # Phase 4: Objective 3 - Baseline vs Optimized ML training, CV selection, and calibration
    ml_results = run_model_training_pipeline(
        X_train, y_train, X_test, y_test, selected_features=selected_features, random_state=42
    )
    save_model_training_results(ml_results, X_train, models_dir, tables_dir, metrics_dir, figures_dir)
    ml_sum = ml_results["summary"]
    print(
        f"[Phase 4] Final model selected by CV: {ml_sum['final_algorithm']} "
        f"(CV ROC-AUC={ml_sum['final_cv_roc_auc']:.4f}, Test ROC-AUC={ml_sum['final_test_metrics_active']['roc_auc']:.4f}, "
        f"Test PR-AUC={ml_sum['final_test_metrics_active']['pr_auc']:.4f}, "
        f"Threshold={ml_sum['classification_threshold']:.2f})."
    )

    import joblib

    bundle = joblib.load(models_dir / "model_bundle.joblib")

    # Phase 5: Objective 4 - SHAP explainability on the trained optimized model
    shap_results = compute_shap_explanation(
        algorithm=ml_sum["final_algorithm"],
        model=ml_results["final_base_model"],
        preprocessor=ml_results["final_preprocessor"],
        X_explain_raw=X_test,
        X_train_raw=X_train,
        selected_features=selected_features,
        encoded_feature_names=ml_sum["encoded_feature_names"],
        encoded_to_original=ml_sum["encoded_to_original"],
        background_proc=bundle["shap_background"],
        train_defaults=bundle["train_defaults"],
        use_calibration=ml_sum["use_calibration"],
        calibration_method=ml_sum["calibration_method"],
        df_feature_selection=fs_results["feature_table"],
    )
    save_explainability_results(shap_results, tables_dir, metrics_dir, figures_dir)
    print(
        f"[Phase 5] SHAP ({shap_results['summary']['explainer_type']}) top drivers: "
        f"{shap_results['summary']['top_features_by_shap']}."
    )

    run_manifest = {
        "dataset_path": str(csv_path),
        "selected_features": selected_features,
        "final_algorithm": ml_sum["final_algorithm"],
        "classification_threshold": ml_sum["classification_threshold"],
        "use_calibration": ml_sum["use_calibration"],
    }
    with open(metrics_dir / "pipeline_manifest.json", "w", encoding="utf-8") as f:
        json.dump(run_manifest, f, indent=2)

    return run_manifest


if __name__ == "__main__":
    run_pipeline()
