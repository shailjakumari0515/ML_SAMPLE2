"""Machine learning training, CV comparison, model selection, and probability calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from src.preprocessing import EXPECTED_FEATURES, build_preprocessor, get_feature_mapping


def _get_param_grid(algorithm: str) -> dict[str, list[Any]]:
    """Return hyperparameter search space for leak-free inner cross-validation."""
    if algorithm == "Logistic Regression":
        return {"C": [0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0]}
    if algorithm == "Random Forest":
        return {
            "n_estimators": [300],
            "max_depth": [4, 5, 6],
            "min_samples_leaf": [10, 20, 30],
            "max_features": ["sqrt", 0.5],
        }
    if algorithm == "XGBoost":
        return {
            "n_estimators": [150, 250],
            "max_depth": [2, 3],
            "learning_rate": [0.02, 0.03],
            "min_child_weight": [15, 25],
            "colsample_bytree": [0.7, 0.8],
            "reg_lambda": [2.0, 5.0],
        }
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def _make_estimator(
    algorithm: str,
    y_train_fold: pd.Series | np.ndarray,
    random_state: int = 42,
    params: dict[str, Any] | None = None,
) -> Any:
    """Instantiate an ML estimator with class imbalance handling computed strictly on training fold."""
    y_arr = np.asarray(y_train_fold, dtype=int)
    n_neg = int((y_arr == 0).sum())
    n_pos = int((y_arr == 1).sum())
    pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0
    extra = params or {}

    if algorithm == "Logistic Regression":
        cfg = {
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 2000,
            "solver": "lbfgs",
            "random_state": random_state,
        }
        cfg.update(extra)
        return LogisticRegression(**cfg)
    if algorithm == "Random Forest":
        cfg = {
            "n_estimators": 300,
            "max_depth": 5,
            "min_samples_leaf": 10,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": -1,
        }
        cfg.update(extra)
        return RandomForestClassifier(**cfg)
    if algorithm == "XGBoost":
        cfg = {
            "n_estimators": 250,
            "max_depth": 2,
            "learning_rate": 0.02,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_weight": 20,
            "reg_lambda": 2.0,
            "scale_pos_weight": pos_weight,
            "eval_metric": "logloss",
            "random_state": random_state,
            "n_jobs": -1,
        }
        cfg.update(extra)
        return XGBClassifier(**cfg)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute binary classification metrics at a specified probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def _find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold maximizing F1-score on training out-of-fold probabilities."""
    thresholds = np.linspace(0.05, 0.85, 81)
    best_thresh = 0.5
    best_f1 = -1.0
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(t)
    return round(best_thresh, 2)


def evaluate_experiment_cv_and_test(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    features: list[str],
    feature_set_label: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run 5-fold stratified CV on training set and evaluate refitted models on test set."""
    algorithms = ["Logistic Regression", "Random Forest", "XGBoost"]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results_rows: list[dict[str, Any]] = []
    fitted_artifacts: dict[str, dict[str, Any]] = {}

    y_tr_arr = y_train.to_numpy(dtype=int)
    y_te_arr = y_test.to_numpy(dtype=int)

    for alg in algorithms:
        oof_probs = np.zeros(len(X_train), dtype=float)
        fold_roc: list[float] = []
        fold_pr: list[float] = []
        fold_f1: list[float] = []
        fold_rec: list[float] = []

        for tr_idx, val_idx in skf.split(X_train, y_tr_arr):
            X_f_tr = X_train.iloc[tr_idx][features]
            y_f_tr = y_tr_arr[tr_idx]
            X_f_val = X_train.iloc[val_idx][features]
            y_f_val = y_tr_arr[val_idx]

            prep_fold = build_preprocessor(features, scale_numeric=True)
            X_f_tr_proc = prep_fold.fit_transform(X_f_tr)
            X_f_val_proc = prep_fold.transform(X_f_val)

            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
            gs_fold = GridSearchCV(
                estimator=_make_estimator(alg, y_f_tr, random_state=random_state),
                param_grid=_get_param_grid(alg),
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=-1,
            )
            gs_fold.fit(X_f_tr_proc, y_f_tr)
            val_prob = gs_fold.best_estimator_.predict_proba(X_f_val_proc)[:, 1]
            oof_probs[val_idx] = val_prob

            fm = _compute_metrics(y_f_val, val_prob, threshold=0.5)
            fold_roc.append(fm["roc_auc"])
            fold_pr.append(fm["pr_auc"])
            fold_f1.append(fm["f1_score"])
            fold_rec.append(fm["recall"])

        # Fit preprocessor and tune hyperparameters on full training split via 5-fold CV
        prep_full = build_preprocessor(features, scale_numeric=True)
        X_tr_proc = prep_full.fit_transform(X_train[features])
        X_te_proc = prep_full.transform(X_test[features])

        gs_full = GridSearchCV(
            estimator=_make_estimator(alg, y_tr_arr, random_state=random_state),
            param_grid=_get_param_grid(alg),
            cv=skf,
            scoring="roc_auc",
            n_jobs=-1,
        )
        gs_full.fit(X_tr_proc, y_tr_arr)
        est_full = gs_full.best_estimator_
        best_params = dict(gs_full.best_params_)
        test_probs = est_full.predict_proba(X_te_proc)[:, 1]
        test_metrics = _compute_metrics(y_te_arr, test_probs, threshold=0.5)

        results_rows.append(
            {
                "algorithm": alg,
                "feature_set": feature_set_label,
                "num_features": len(features),
                "cv_roc_auc_mean": round(float(np.mean(fold_roc)), 4),
                "cv_roc_auc_std": round(float(np.std(fold_roc, ddof=1)), 4),
                "cv_pr_auc_mean": round(float(np.mean(fold_pr)), 4),
                "cv_pr_auc_std": round(float(np.std(fold_pr, ddof=1)), 4),
                "cv_recall_mean": round(float(np.mean(fold_rec)), 4),
                "cv_f1_mean": round(float(np.mean(fold_f1)), 4),
                "accuracy": round(test_metrics["accuracy"], 4),
                "precision": round(test_metrics["precision"], 4),
                "recall": round(test_metrics["recall"], 4),
                "f1_score": round(test_metrics["f1_score"], 4),
                "roc_auc": round(test_metrics["roc_auc"], 4),
                "pr_auc": round(test_metrics["pr_auc"], 4),
            }
        )

        fitted_artifacts[alg] = {
            "preprocessor": prep_full,
            "estimator": est_full,
            "best_params": best_params,
            "X_train_proc": X_tr_proc,
            "X_test_proc": X_te_proc,
            "oof_probs": oof_probs,
            "test_probs": test_probs,
            "test_metrics": test_metrics,
        }

    return results_rows, fitted_artifacts


def run_model_training_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    selected_features: list[str],
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Experiment A (All Features) and Experiment B (Selected Features), select final model, and calibrate."""
    baseline_rows, baseline_artifacts = evaluate_experiment_cv_and_test(
        X_train,
        y_train,
        X_test,
        y_test,
        features=EXPECTED_FEATURES,
        feature_set_label="All Features (Baseline)",
        n_splits=5,
        random_state=random_state,
    )

    optimized_rows, optimized_artifacts = evaluate_experiment_cv_and_test(
        X_train,
        y_train,
        X_test,
        y_test,
        features=selected_features,
        feature_set_label="Selected Features (Optimized)",
        n_splits=5,
        random_state=random_state,
    )

    df_comparison = pd.DataFrame(baseline_rows + optimized_rows)

    # Select final model strictly using training CV performance among Optimized (Experiment B) models
    df_opt = df_comparison[df_comparison["feature_set"] == "Selected Features (Optimized)"].copy()
    df_opt = df_opt.sort_values(
        by=["cv_roc_auc_mean", "cv_pr_auc_mean"], ascending=[False, False]
    ).reset_index(drop=True)
    final_algorithm = str(df_opt.iloc[0]["algorithm"])
    final_cv_roc = float(df_opt.iloc[0]["cv_roc_auc_mean"])
    final_cv_pr = float(df_opt.iloc[0]["cv_pr_auc_mean"])

    final_art = optimized_artifacts[final_algorithm]
    final_prep = final_art["preprocessor"]
    final_base_est = final_art["estimator"]
    X_tr_proc = final_art["X_train_proc"]
    X_te_proc = final_art["X_test_proc"]
    y_tr_arr = y_train.to_numpy(dtype=int)
    y_te_arr = y_test.to_numpy(dtype=int)

    # Evaluate probability calibration using training CV out-of-fold Brier score vs Platt scaling
    uncal_oof_probs = final_art["oof_probs"]
    uncal_test_probs = final_art["test_probs"]
    uncal_cv_brier = float(brier_score_loss(y_tr_arr, uncal_oof_probs))
    uncal_test_brier = float(brier_score_loss(y_te_arr, uncal_test_probs))

    # Fit sigmoid (Platt) calibration strictly on training data via Stratified 5-fold CV
    best_params = final_art["best_params"]
    cal_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cal_oof_probs = np.zeros(len(y_tr_arr), dtype=float)
    for tr_idx, val_idx in cal_skf.split(X_tr_proc, y_tr_arr):
        base_inner = _make_estimator(final_algorithm, y_tr_arr[tr_idx], random_state=random_state, params=best_params)
        cal_inner = CalibratedClassifierCV(estimator=base_inner, method="sigmoid", cv=3)
        cal_inner.fit(X_tr_proc[tr_idx], y_tr_arr[tr_idx])
        cal_oof_probs[val_idx] = cal_inner.predict_proba(X_tr_proc[val_idx])[:, 1]

    cal_cv_brier = float(brier_score_loss(y_tr_arr, cal_oof_probs))

    base_for_cal = _make_estimator(final_algorithm, y_tr_arr, random_state=random_state, params=best_params)
    calibrated_model = CalibratedClassifierCV(estimator=base_for_cal, method="sigmoid", cv=5)
    calibrated_model.fit(X_tr_proc, y_tr_arr)
    cal_test_probs = calibrated_model.predict_proba(X_te_proc)[:, 1]
    cal_test_brier = float(brier_score_loss(y_te_arr, cal_test_probs))

    use_calibration = cal_cv_brier < uncal_cv_brier

    if use_calibration:
        active_oof_probs = cal_oof_probs
        active_test_probs = cal_test_probs
        classification_threshold = _find_optimal_threshold(y_tr_arr, active_oof_probs)
    else:
        calibrated_model = None
        active_oof_probs = uncal_oof_probs
        active_test_probs = uncal_test_probs
        classification_threshold = 0.50

    final_test_metrics_at_thresh = _compute_metrics(
        y_te_arr, active_test_probs, threshold=classification_threshold
    )
    final_test_metrics_at_05 = _compute_metrics(y_te_arr, uncal_test_probs, threshold=0.50)

    cm_final = confusion_matrix(
        y_te_arr, (active_test_probs >= classification_threshold).astype(int)
    )

    encoded_names, encoded_to_original = get_feature_mapping(final_prep, selected_features)

    # Compare baseline vs optimized for the winning algorithm and overall
    baseline_best_roc = float(
        df_comparison[df_comparison["feature_set"] == "All Features (Baseline)"]["cv_roc_auc_mean"].max()
    )
    baseline_same_alg_row = df_comparison[
        (df_comparison["feature_set"] == "All Features (Baseline)")
        & (df_comparison["algorithm"] == final_algorithm)
    ].iloc[0]
    opt_same_alg_row = df_opt.iloc[0]

    roc_delta = float(opt_same_alg_row["cv_roc_auc_mean"]) - float(baseline_same_alg_row["cv_roc_auc_mean"])
    if roc_delta > 0.005:
        fs_impact = "improved"
    elif roc_delta >= -0.01:
        fs_impact = "maintained"
    else:
        fs_impact = "reduced"

    total_features = len(EXPECTED_FEATURES)
    reduction_pct = round(100.0 * (total_features - len(selected_features)) / total_features, 2)

    selection_reason = (
        f"{final_algorithm} achieved the highest 5-fold stratified training CV ROC-AUC "
        f"({final_cv_roc:.4f}) and PR-AUC ({final_cv_pr:.4f}) among the three optimized models "
        "evaluated on the statistically selected feature set."
    )

    summary = {
        "final_algorithm": final_algorithm,
        "best_hyperparameters": best_params,
        "optimized_models_best_params": {alg: art["best_params"] for alg, art in optimized_artifacts.items()},
        "selection_reason": selection_reason,
        "selected_features": selected_features,
        "num_total_features": total_features,
        "num_selected_features": len(selected_features),
        "feature_reduction_pct": reduction_pct,
        "feature_selection_impact_on_cv_roc_auc": fs_impact,
        "cv_roc_auc_delta_same_algorithm": round(roc_delta, 4),
        "baseline_best_cv_roc_auc": baseline_best_roc,
        "final_cv_roc_auc": final_cv_roc,
        "final_cv_pr_auc": final_cv_pr,
        "use_calibration": use_calibration,
        "calibration_method": "Sigmoid (Platt Scaling, 5-fold CV on training set)" if use_calibration else "None",
        "classification_threshold": classification_threshold,
        "threshold_rationale": (
            f"Threshold {classification_threshold:.2f} selected by maximizing F1-score on "
            "training out-of-fold calibrated probabilities."
            if use_calibration
            else "Standard 0.50 decision threshold on class-weighted probabilities."
        ),
        "brier_score_train_cv_uncalibrated": round(uncal_cv_brier, 4),
        "brier_score_train_cv_calibrated": round(cal_cv_brier, 4),
        "brier_score_test_uncalibrated": round(uncal_test_brier, 4),
        "brier_score_test_calibrated": round(cal_test_brier, 4),
        "final_test_metrics_active": {k: round(v, 4) for k, v in final_test_metrics_at_thresh.items()},
        "final_test_metrics_base_05": {k: round(v, 4) for k, v in final_test_metrics_at_05.items()},
        "confusion_matrix_test": cm_final.tolist(),
        "encoded_feature_names": encoded_names,
        "encoded_to_original": encoded_to_original,
    }

    return {
        "comparison_table": df_comparison,
        "summary": summary,
        "baseline_artifacts": baseline_artifacts,
        "optimized_artifacts": optimized_artifacts,
        "final_preprocessor": final_prep,
        "final_base_model": final_base_est,
        "calibrated_model": calibrated_model,
        "y_test": y_te_arr,
        "uncal_test_probs": uncal_test_probs,
        "cal_test_probs": cal_test_probs,
        "active_test_probs": active_test_probs,
        "confusion_matrix": cm_final,
    }


def plot_all_vs_selected_comparison(df_comp: pd.DataFrame, output_path: str | Path) -> None:
    """Plot grouped bar chart comparing All Features vs Selected Features CV & Test ROC-AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300, sharey=True)
    algs = ["Logistic Regression", "Random Forest", "XGBoost"]
    x = np.arange(len(algs))
    width = 0.35

    for ax, metric, title in [
        (axes[0], "cv_roc_auc_mean", "5-Fold Training CV ROC-AUC"),
        (axes[1], "roc_auc", "Untouched Test Set ROC-AUC"),
    ]:
        base_vals = [
            float(df_comp[(df_comp["algorithm"] == a) & (df_comp["feature_set"] == "All Features (Baseline)")][metric].iloc[0])
            for a in algs
        ]
        opt_vals = [
            float(df_comp[(df_comp["algorithm"] == a) & (df_comp["feature_set"] == "Selected Features (Optimized)")][metric].iloc[0])
            for a in algs
        ]

        b1 = ax.bar(x - width / 2, base_vals, width, label="All Features (15)", color="#7F8C8D", edgecolor="#1A252F")
        b2 = ax.bar(x + width / 2, opt_vals, width, label="Selected Features", color="#1B365D", edgecolor="#1A252F")

        for bar in list(b1) + list(b2):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(algs, fontsize=9.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylim(0.0, 0.92)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_ylabel("ROC-AUC Score", fontsize=10.5)
    fig.suptitle(
        "All Features vs Statistically Selected Features Performance Comparison",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ml_model_comparison(df_comp: pd.DataFrame, output_path: str | Path) -> None:
    """Plot multi-metric comparison for the three optimized algorithms on the test set."""
    df_opt = df_comp[df_comp["feature_set"] == "Selected Features (Optimized)"].copy()
    metrics = ["roc_auc", "pr_auc", "recall", "f1_score", "precision", "accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "Recall", "F1-Score", "Precision", "Accuracy"]

    x = np.arange(len(metrics))
    width = 0.25
    colors = ["#1B365D", "#2E86AB", "#D35400"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    for idx, alg in enumerate(["Logistic Regression", "Random Forest", "XGBoost"]):
        row = df_opt[df_opt["algorithm"] == alg].iloc[0]
        vals = [float(row[m]) for m in metrics]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=alg, color=colors[idx], edgecolor="#1A252F", linewidth=0.5)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylabel("Score (Threshold = 0.50 on Balanced Class Weights)", fontsize=10)
    ax.set_ylim(0.0, 0.95)
    ax.set_title(
        "Optimized Machine Learning Model Comparison (Statistically Selected Features)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_fig(
    cm: np.ndarray, algorithm: str, threshold: float, output_path: str | Path
) -> None:
    """Plot annotated confusion matrix on the untouched test set."""
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["No CHD (0)", "10-Year CHD (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual Outcome",
        xlabel=f"Predicted Outcome (Threshold = {threshold:.2f})",
        title=f"Test Confusion Matrix: {algorithm}",
    )

    thresh_color = cm.max() / 2.0
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / total if total else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if cm[i, j] > thresh_color else "#1A252F",
            )

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_test: np.ndarray,
    optimized_artifacts: dict[str, dict[str, Any]],
    baseline_artifacts: dict[str, dict[str, Any]],
    final_algorithm: str,
    output_path: str | Path,
) -> None:
    """Plot ROC curves on the untouched test set for all optimized models and baseline winner."""
    fig, ax = plt.subplots(figsize=(7.6, 6.0), dpi=300)
    colors = {
        "Logistic Regression": "#1B365D",
        "Random Forest": "#2E86AB",
        "XGBoost": "#D35400",
    }

    for alg, art in optimized_artifacts.items():
        probs = art["test_probs"]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        lw = 2.6 if alg == final_algorithm else 1.8
        suffix = " [Selected Final]" if alg == final_algorithm else ""
        ax.plot(fpr, tpr, color=colors[alg], linewidth=lw, label=f"{alg} (Optimized, AUC = {auc_val:.3f}){suffix}")

    base_probs = baseline_artifacts[final_algorithm]["test_probs"]
    fpr_b, tpr_b, _ = roc_curve(y_test, base_probs)
    auc_b = roc_auc_score(y_test, base_probs)
    ax.plot(
        fpr_b,
        tpr_b,
        color="#7F8C8D",
        linestyle="--",
        linewidth=1.6,
        label=f"{final_algorithm} (All 15 Features, AUC = {auc_b:.3f})",
    )

    ax.plot([0, 1], [0, 1], color="#BDC3C7", linestyle=":", linewidth=1.2, label="Random Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10.5)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=10.5)
    ax.set_title("Test Set Receiver Operating Characteristic (ROC) Curves", fontsize=12.5, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curve_fig(
    y_test: np.ndarray,
    uncal_probs: np.ndarray,
    cal_probs: np.ndarray,
    algorithm: str,
    uncal_brier: float,
    cal_brier: float,
    output_path: str | Path,
) -> None:
    """Plot reliability diagram comparing uncalibrated vs Platt-calibrated test probabilities."""
    fig, ax = plt.subplots(figsize=(7.0, 5.5), dpi=300)

    prob_true_u, prob_pred_u = calibration_curve(y_test, uncal_probs, n_bins=10, strategy="quantile")
    prob_true_c, prob_pred_c = calibration_curve(y_test, cal_probs, n_bins=10, strategy="quantile")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#7F8C8D", label="Perfect Calibration")
    ax.plot(
        prob_pred_u,
        prob_true_u,
        marker="s",
        linewidth=1.8,
        color="#D35400",
        label=f"Uncalibrated Balanced {algorithm} (Brier = {uncal_brier:.4f})",
    )
    ax.plot(
        prob_pred_c,
        prob_true_c,
        marker="o",
        linewidth=2.2,
        color="#1B365D",
        label=f"Sigmoid-Calibrated {algorithm} (Brier = {cal_brier:.4f})",
    )

    ax.set_xlabel("Mean Predicted Probability", fontsize=10.5)
    ax.set_ylabel("Observed Fraction of 10-Year CHD Cases", fontsize=10.5)
    ax.set_title(f"Probability Calibration Curve (Untouched Test Set)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_model_training_results(
    ml_results: dict[str, Any],
    X_train: pd.DataFrame,
    models_dir: str | Path,
    tables_dir: str | Path,
    metrics_dir: str | Path,
    figures_dir: str | Path,
) -> None:
    """Persist trained models, preprocessors, comparison tables, metrics, and figures."""
    models_path = Path(models_dir)
    tables_path = Path(tables_dir)
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    for p in (models_path, tables_path, metrics_path, figures_path):
        p.mkdir(parents=True, exist_ok=True)

    summary = ml_results["summary"]
    selected_features = summary["selected_features"]

    # Save tables and metrics
    ml_results["comparison_table"].to_csv(tables_path / "model_comparison_table.csv", index=False)

    # Save ROC curve data for interactive Plotly visualization in Streamlit
    roc_records: list[dict[str, Any]] = []
    y_test = ml_results["y_test"]
    for alg, art in ml_results["optimized_artifacts"].items():
        fpr, tpr, _ = roc_curve(y_test, art["test_probs"])
        auc_v = roc_auc_score(y_test, art["test_probs"])
        for f_v, t_v in zip(fpr, tpr):
            roc_records.append({"model": f"{alg} (Optimized)", "auc": round(float(auc_v), 4), "fpr": float(f_v), "tpr": float(t_v)})
    base_winner = ml_results["baseline_artifacts"][summary["final_algorithm"]]
    fpr_b, tpr_b, _ = roc_curve(y_test, base_winner["test_probs"])
    auc_b = roc_auc_score(y_test, base_winner["test_probs"])
    for f_v, t_v in zip(fpr_b, tpr_b):
        roc_records.append({"model": f"{summary['final_algorithm']} (All 15 Baseline)", "auc": round(float(auc_b), 4), "fpr": float(f_v), "tpr": float(t_v)})
    pd.DataFrame(roc_records).to_csv(tables_path / "roc_curve_points.csv", index=False)

    # Save calibration curve points for interactive Plotly reliability diagram
    cal_records: list[dict[str, Any]] = []
    prob_true_u, prob_pred_u = calibration_curve(
        y_test, ml_results["uncal_test_probs"], n_bins=10, strategy="quantile"
    )
    for mp, fp in zip(prob_pred_u, prob_true_u):
        cal_records.append(
            {
                "curve_type": f"Uncalibrated (Brier={summary['brier_score_test_uncalibrated']:.4f})",
                "mean_predicted_prob": float(mp),
                "fraction_of_positives": float(fp),
            }
        )
    prob_true_c, prob_pred_c = calibration_curve(
        y_test, ml_results["cal_test_probs"], n_bins=10, strategy="quantile"
    )
    for mp, fp in zip(prob_pred_c, prob_true_c):
        cal_records.append(
            {
                "curve_type": f"Sigmoid-Calibrated (Brier={summary['brier_score_test_calibrated']:.4f})",
                "mean_predicted_prob": float(mp),
                "fraction_of_positives": float(fp),
            }
        )
    pd.DataFrame(cal_records).to_csv(tables_path / "calibration_curve_points.csv", index=False)

    # Save threshold sensitivity curve on final active test probabilities
    thresh_records: list[dict[str, Any]] = []
    for t_val in np.linspace(0.05, 0.70, 66):
        m_t = _compute_metrics(y_test, ml_results["active_test_probs"], threshold=float(t_val))
        thresh_records.append(
            {
                "threshold": round(float(t_val), 2),
                "accuracy": round(m_t["accuracy"], 4),
                "precision": round(m_t["precision"], 4),
                "recall": round(m_t["recall"], 4),
                "f1_score": round(m_t["f1_score"], 4),
            }
        )
    pd.DataFrame(thresh_records).to_csv(tables_path / "threshold_metrics_curve.csv", index=False)

    with open(metrics_path / "ml_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save fitted preprocessor, base estimator, calibrator, and metadata bundle
    joblib.dump(ml_results["final_preprocessor"], models_path / "preprocessor.joblib")
    joblib.dump(ml_results["final_base_model"], models_path / "final_model.joblib")
    if ml_results["calibrated_model"] is not None:
        joblib.dump(ml_results["calibrated_model"], models_path / "calibrated_model.joblib")
    elif (models_path / "calibrated_model.joblib").exists():
        (models_path / "calibrated_model.joblib").unlink()

    # Compute training defaults (median/mode) for reference & prediction validation
    train_defaults: dict[str, float] = {}
    for col in selected_features:
        if col in ("male", "education", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"):
            train_defaults[col] = float(X_train[col].dropna().mode().iloc[0])
        else:
            train_defaults[col] = float(X_train[col].dropna().median())

    # Store a 200-row preprocessed training background sample for SHAP explainers
    X_tr_proc = ml_results["final_preprocessor"].transform(X_train[selected_features])
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_tr_proc), size=min(200, len(X_tr_proc)), replace=False)

    bundle = {
        "final_algorithm": summary["final_algorithm"],
        "selected_features": selected_features,
        "encoded_feature_names": summary["encoded_feature_names"],
        "encoded_to_original": summary["encoded_to_original"],
        "use_calibration": summary["use_calibration"],
        "classification_threshold": summary["classification_threshold"],
        "train_defaults": train_defaults,
        "shap_background": X_tr_proc[sample_idx],
    }
    joblib.dump(bundle, models_path / "model_bundle.joblib")

    # Save high-resolution figures
    plot_all_vs_selected_comparison(
        ml_results["comparison_table"], figures_path / "all_vs_selected_performance.png"
    )
    plot_ml_model_comparison(
        ml_results["comparison_table"], figures_path / "ml_model_comparison.png"
    )
    plot_confusion_matrix_fig(
        ml_results["confusion_matrix"],
        summary["final_algorithm"],
        summary["classification_threshold"],
        figures_path / "confusion_matrix.png",
    )
    plot_roc_curves(
        y_test,
        ml_results["optimized_artifacts"],
        ml_results["baseline_artifacts"],
        summary["final_algorithm"],
        figures_path / "roc_curve.png",
    )
    plot_calibration_curve_fig(
        y_test,
        ml_results["uncal_test_probs"],
        ml_results["cal_test_probs"],
        summary["final_algorithm"],
        summary["brier_score_test_uncalibrated"],
        summary["brier_score_test_calibrated"],
        figures_path / "calibration_curve.png",
    )
