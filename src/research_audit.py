"""Final scientific audit and validation across Objectives 1-4 without altering frozen models or UI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.feature_selection import compute_univariate_statistics
from src.prediction import load_prediction_artifacts, predict_chd_risk
from src.preprocessing import (
    EXPECTED_FEATURES,
    build_preprocessor,
    load_dataset,
    resolve_dataset_path,
    split_dataset,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detailed_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute sensitivity/recall, specificity, balanced accuracy, precision, F1, ROC-AUC, PR-AUC, and CM."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def run_final_audit(project_root: str | Path | None = None) -> dict[str, Any]:
    """Audit Objectives 1-4, benchmark DummyClassifier, evaluate nested CV, and freeze model hashes."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    results_dir = root / "results"
    metrics_dir = results_dir / "metrics"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"

    # Load raw dataset & identical stratified 80:20 split
    df = load_dataset(resolve_dataset_path(root))
    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.2, random_state=42)
    y_tr = y_train.to_numpy(dtype=int)
    y_te = y_test.to_numpy(dtype=int)

    # Load frozen artifacts and existing experimental summaries
    artifacts = load_prediction_artifacts(models_dir)
    bundle = artifacts["bundle"]
    selected_features: list[str] = bundle["selected_features"]
    prep = artifacts["preprocessor"]
    base_model = artifacts["final_model"]
    cal_model = artifacts["calibrated_model"]

    with open(metrics_dir / "feature_selection_summary.json", "r", encoding="utf-8") as f:
        fs_sum = json.load(f)
    with open(metrics_dir / "statistical_model_diagnostics.json", "r", encoding="utf-8") as f:
        stat_diag = json.load(f)
    with open(metrics_dir / "ml_evaluation_summary.json", "r", encoding="utf-8") as f:
        ml_sum = json.load(f)
    with open(metrics_dir / "explainability_summary.json", "r", encoding="utf-8") as f:
        shap_sum = json.load(f)

    # ------------------------------------------------------------------
    # Objective 1 Verification: Recompute univariate tests & verify counts
    # ------------------------------------------------------------------
    recomputed_stats = compute_univariate_statistics(X_train, y_train, alpha=0.05)
    saved_fs_tbl = pd.read_csv(tables_dir / "feature_selection_table.csv")
    obj1_matches = (
        recomputed_stats["feature"].tolist() == saved_fs_tbl["feature"].tolist()
        and np.allclose(recomputed_stats["adjusted_p_value"], saved_fs_tbl["adjusted_p_value"])
        and np.allclose(recomputed_stats["effect_size"], saved_fs_tbl["effect_size"])
        and len(selected_features) == 12
        and len(fs_sum["rejected_features"]) == 3
    )

    # ------------------------------------------------------------------
    # Objective 2 Verification: Check statistical table & non-causation
    # ------------------------------------------------------------------
    saved_assoc = pd.read_csv(tables_dir / "statistical_association_table.csv")
    pos_assoc = saved_assoc[
        (saved_assoc["adjusted_p_value"] < 0.05) & (saved_assoc["odds_ratio"] > 1.0)
    ]["risk_factor"].tolist()
    neg_assoc = saved_assoc[
        (saved_assoc["adjusted_p_value"] < 0.05) & (saved_assoc["odds_ratio"] < 1.0)
    ]["risk_factor"].tolist()

    # ------------------------------------------------------------------
    # Objective 3 Audit: DummyClassifier, OOF Thresholds, Cal vs Uncal, Independent Nested CV
    # ------------------------------------------------------------------
    X_tr_proc = prep.transform(X_train[selected_features])
    X_te_proc = prep.transform(X_test[selected_features])

    dummy_results: dict[str, Any] = {}
    for strat in ("most_frequent", "stratified"):
        d_clf = DummyClassifier(strategy=strat, random_state=42)
        d_clf.fit(X_tr_proc, y_tr)
        d_probs = d_clf.predict_proba(X_te_proc)[:, 1]
        dummy_results[strat] = _detailed_binary_metrics(y_te, d_probs, threshold=0.50)

    # Compute out-of-fold (OOF) validation predictions strictly on training data for threshold analysis
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_uncal = np.zeros(len(y_tr), dtype=float)
    oof_cal = np.zeros(len(y_tr), dtype=float)
    for tr_i, val_i in skf5.split(X_train, y_tr):
        p_fold = build_preprocessor(selected_features, scale_numeric=True)
        X_f_tr = p_fold.fit_transform(X_train.iloc[tr_i][selected_features])
        X_f_val = p_fold.transform(X_train.iloc[val_i][selected_features])
        lr_f = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=42)
        lr_f.fit(X_f_tr, y_tr[tr_i])
        oof_uncal[val_i] = lr_f.predict_proba(X_f_val)[:, 1]

        cal_f = CalibratedClassifierCV(
            estimator=LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=42),
            method="sigmoid",
            cv=3,
        )
        cal_f.fit(X_f_tr, y_tr[tr_i])
        oof_cal[val_i] = cal_f.predict_proba(X_f_val)[:, 1]

    # Evaluate OOF threshold candidates (F1-optimal vs Youden's J / Balanced-Accuracy-optimal)
    best_f1_t, best_f1 = 0.20, -1.0
    best_j_t, best_j = 0.15, -1.0
    for t_cand in np.linspace(0.05, 0.50, 46):
        preds_c = (oof_cal >= t_cand).astype(int)
        f1_c = float(f1_score(y_tr, preds_c, zero_division=0))
        ba_c = float(balanced_accuracy_score(y_tr, preds_c))
        if f1_c > best_f1:
            best_f1, best_f1_t = f1_c, round(float(t_cand), 2)
        if ba_c > best_j:
            best_j, best_j_t = ba_c, round(float(t_cand), 2)

    # Evaluate frozen model (uncalibrated vs calibrated) on untouched test split
    test_uncal_probs = base_model.predict_proba(X_te_proc)[:, 1]
    test_cal_probs = cal_model.predict_proba(X_te_proc)[:, 1] if cal_model is not None else test_uncal_probs

    uncal_test_metrics = _detailed_binary_metrics(y_te, test_uncal_probs, threshold=0.50)
    cal_test_saved_thresh = _detailed_binary_metrics(
        y_te, test_cal_probs, threshold=float(bundle["classification_threshold"])
    )
    cal_test_youden_thresh = _detailed_binary_metrics(y_te, test_cal_probs, threshold=best_j_t)

    # Independent Nested 5x3 CV across full dataset (leak-free: screening + scaling + tuning inside each outer fold)
    # Evaluates true generalization variance independently of the 80:20 split
    nested_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    nested_scores: list[dict[str, float]] = []
    X_full = df[EXPECTED_FEATURES]
    y_full = df["TenYearCHD"].to_numpy(dtype=int)
    for out_tr, out_val in nested_outer.split(X_full, y_full):
        X_o_tr, y_o_tr = X_full.iloc[out_tr], y_full[out_tr]
        X_o_val, y_o_val = X_full.iloc[out_val], y_full[out_val]

        # Re-run statistical screening strictly inside outer training fold (top-12)
        fold_screen = compute_univariate_statistics(X_o_tr, pd.Series(y_o_tr, index=X_o_tr.index), alpha=0.05)
        fold_top12 = fold_screen.iloc[:12]["feature"].tolist()

        p_o = build_preprocessor(fold_top12, scale_numeric=True)
        X_o_tr_p = p_o.fit_transform(X_o_tr[fold_top12])
        X_o_val_p = p_o.transform(X_o_val[fold_top12])

        gs = GridSearchCV(
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
            {"C": [0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0]},
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            scoring="roc_auc",
            n_jobs=-1,
        )
        gs.fit(X_o_tr_p, y_o_tr)
        probs_o = gs.best_estimator_.predict_proba(X_o_val_p)[:, 1]
        preds_o = (probs_o >= 0.50).astype(int)
        nested_scores.append(
            {
                "roc_auc": float(roc_auc_score(y_o_val, probs_o)),
                "pr_auc": float(average_precision_score(y_o_val, probs_o)),
                "balanced_accuracy": float(balanced_accuracy_score(y_o_val, preds_o)),
                "recall": float(recall_score(y_o_val, preds_o, zero_division=0)),
                "precision": float(precision_score(y_o_val, preds_o, zero_division=0)),
                "f1_score": float(f1_score(y_o_val, preds_o, zero_division=0)),
            }
        )
    df_nested = pd.DataFrame(nested_scores)

    # ------------------------------------------------------------------
    # Objective 4 & Deliverables Verification: Figures (300 DPI) + Predictions
    # ------------------------------------------------------------------
    required_figures = [
        "statistical_feature_ranking.png",
        "feature_count_vs_performance.png",
        "adjusted_odds_ratio_forest_plot.png",
        "all_vs_selected_performance.png",
        "roc_curve.png",
        "shap_beeswarm.png",
        "shap_waterfall_sample.png",
        "shap_feature_importance.png",
    ]
    figure_audit: dict[str, dict[str, Any]] = {}
    for fname in required_figures:
        fpath = figures_dir / fname
        if fpath.exists():
            with Image.open(fpath) as im:
                dpi = im.info.get("dpi", (0, 0))
                figure_audit[fname] = {
                    "exists": True,
                    "size_px": list(im.size),
                    "dpi": [round(float(d), 1) for d in dpi] if isinstance(dpi, tuple) else dpi,
                    "bytes": fpath.stat().st_size,
                }
        else:
            figure_audit[fname] = {"exists": False}

    # Verify working prediction system across 3 distinct valid profiles
    defaults = bundle["train_defaults"]
    sample_profiles = {
        "low_risk_profile": {"male": 0, "age": 38, "education": 3, "BPMeds": 0, "prevalentStroke": 0, "prevalentHyp": 0, "diabetes": 0, "totChol": 185, "sysBP": 112, "diaBP": 72, "BMI": 22.5, "glucose": 78},
        "moderate_risk_profile": {"male": 1, "age": 52, "education": 2, "BPMeds": 0, "prevalentStroke": 0, "prevalentHyp": 0, "diabetes": 0, "totChol": 245, "sysBP": 136, "diaBP": 86, "BMI": 27.4, "glucose": 92},
        "high_risk_profile": {"male": 1, "age": 66, "education": 1, "BPMeds": 1, "prevalentStroke": 0, "prevalentHyp": 1, "diabetes": 1, "totChol": 295, "sysBP": 178, "diaBP": 102, "BMI": 31.8, "glucose": 185},
    }
    prediction_checks: dict[str, Any] = {}
    for pname, prof in sample_profiles.items():
        inp = {f: prof.get(f, defaults[f]) for f in selected_features}
        res = predict_chd_risk(inp, artifacts, generate_plot=False)
        prediction_checks[pname] = {
            "probability": round(res["probability"], 4),
            "probability_pct": res["probability_pct"],
            "predicted_class": res["predicted_class"],
            "predicted_label": res["predicted_label"],
            "top_contributor": res["contributions"][0]["feature"],
            "top_shap_value": round(res["contributions"][0]["shap_value"], 4),
        }

    # Freeze verified model artifacts via SHA-256 checksums
    model_files = ["final_model.joblib", "calibrated_model.joblib", "preprocessor.joblib", "model_bundle.joblib"]
    freeze_manifest = {
        "frozen": True,
        "final_algorithm": bundle["final_algorithm"],
        "selected_features": selected_features,
        "classification_threshold": bundle["classification_threshold"],
        "use_calibration": bundle["use_calibration"],
        "artifacts_sha256": {
            mf: _sha256(models_dir / mf) for mf in model_files if (models_dir / mf).exists()
        },
    }
    with open(models_dir / "model_freeze_manifest.json", "w", encoding="utf-8") as f:
        json.dump(freeze_manifest, f, indent=2)

    audit_report = {
        "objective_1_audit": {
            "recalculation_matches_saved_table": bool(obj1_matches),
            "original_features": 15,
            "selected_count": len(selected_features),
            "rejected_count": len(fs_sum["rejected_features"]),
            "feature_reduction_pct": fs_sum["feature_reduction_pct"],
            "selected_features": selected_features,
            "rejected_features": fs_sum["rejected_features"],
            "baseline_cv_roc_auc_15_features": round(fs_sum["baseline_cv_roc_auc"], 4),
            "selected_cv_roc_auc_12_features": round(fs_sum["selected_cv_roc_auc"], 4),
            "selected_cv_pr_auc": round(fs_sum["selected_cv_pr_auc"], 4),
            "selected_cv_recall": round(fs_sum["selected_cv_recall"], 4),
        },
        "objective_2_audit": {
            "converged": stat_diag["converged"],
            "pseudo_r2_mcfadden": round(stat_diag["pseudo_r2_mcfadden"], 4),
            "max_vif": round(stat_diag["max_vif"], 3),
            "significant_positive_adjusted_associations": pos_assoc,
            "significant_negative_adjusted_associations": neg_assoc,
        },
        "objective_3_audit": {
            "dummy_classifier_test_comparison": dummy_results,
            "training_oof_validation": {
                "uncalibrated_oof_at_0_50": _detailed_binary_metrics(y_tr, oof_uncal, threshold=0.50),
                "calibrated_oof_f1_optimal_threshold": best_f1_t,
                "calibrated_oof_at_f1_optimal": _detailed_binary_metrics(y_tr, oof_cal, threshold=best_f1_t),
                "calibrated_oof_youden_optimal_threshold": best_j_t,
                "calibrated_oof_at_youden_optimal": _detailed_binary_metrics(y_tr, oof_cal, threshold=best_j_t),
            },
            "untouched_test_evaluation": {
                "uncalibrated_at_0_50": uncal_test_metrics,
                "calibrated_at_frozen_threshold": cal_test_saved_thresh,
                "calibrated_at_youden_oof_threshold": cal_test_youden_thresh,
            },
            "independent_nested_5x3_cv_full_cohort": {
                "roc_auc_mean": round(float(df_nested["roc_auc"].mean()), 4),
                "roc_auc_std": round(float(df_nested["roc_auc"].std(ddof=1)), 4),
                "pr_auc_mean": round(float(df_nested["pr_auc"].mean()), 4),
                "balanced_accuracy_mean": round(float(df_nested["balanced_accuracy"].mean()), 4),
                "recall_mean": round(float(df_nested["recall"].mean()), 4),
                "precision_mean": round(float(df_nested["precision"].mean()), 4),
                "f1_score_mean": round(float(df_nested["f1_score"].mean()), 4),
            },
        },
        "objective_4_audit": {
            "algorithm": shap_sum["algorithm"],
            "explainer_type": shap_sum["explainer_type"],
            "explained_scale": shap_sum["explained_output_scale"],
            "top_features_by_shap": shap_sum["top_features_by_shap"],
            "stat_vs_shap_rank_spearman": shap_sum["stat_vs_shap_rank_spearman"],
        },
        "figure_audit_300dpi": figure_audit,
        "prediction_verification": prediction_checks,
        "model_freeze_manifest": freeze_manifest,
    }

    with open(metrics_dir / "final_research_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    return audit_report


if __name__ == "__main__":
    rep = run_final_audit()
    print("Obj1 match:", rep["objective_1_audit"]["recalculation_matches_saved_table"])
    print("Dummy stratified ROC-AUC:", rep["objective_3_audit"]["dummy_classifier_test_comparison"]["stratified"]["roc_auc"])
    print("Nested 5x3 CV ROC-AUC:", rep["objective_3_audit"]["independent_nested_5x3_cv_full_cohort"]["roc_auc_mean"], "+/-", rep["objective_3_audit"]["independent_nested_5x3_cv_full_cohort"]["roc_auc_std"])
    print("Uncalibrated Test Balanced Acc / Spec / Recall:", rep["objective_3_audit"]["untouched_test_evaluation"]["uncalibrated_at_0_50"]["balanced_accuracy"], rep["objective_3_audit"]["untouched_test_evaluation"]["uncalibrated_at_0_50"]["specificity"], rep["objective_3_audit"]["untouched_test_evaluation"]["uncalibrated_at_0_50"]["recall"])
    print("Calibrated (0.20) Test Balanced Acc / Spec / Recall:", rep["objective_3_audit"]["untouched_test_evaluation"]["calibrated_at_frozen_threshold"]["balanced_accuracy"], rep["objective_3_audit"]["untouched_test_evaluation"]["calibrated_at_frozen_threshold"]["specificity"], rep["objective_3_audit"]["untouched_test_evaluation"]["calibrated_at_frozen_threshold"]["recall"])
    print("Calibrated (Youden OOF) Test Balanced Acc / Spec / Recall:", rep["objective_3_audit"]["untouched_test_evaluation"]["calibrated_at_youden_oof_threshold"]["balanced_accuracy"], rep["objective_3_audit"]["untouched_test_evaluation"]["calibrated_at_youden_oof_threshold"]["specificity"], rep["objective_3_audit"]["untouched_test_evaluation"]["calibrated_at_youden_oof_threshold"]["recall"])
    print("Frozen model SHA256 count:", len(rep["model_freeze_manifest"]["artifacts_sha256"]))
