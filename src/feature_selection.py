"""Genuine statistical feature selection, redundancy analysis, and leak-free CV evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from statsmodels.stats.multitest import multipletests

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    EXPECTED_FEATURES,
    NUMERICAL_FEATURES,
    build_preprocessor,
)


def _cramers_v_from_table(table: pd.DataFrame) -> tuple[float, float, np.ndarray]:
    """Compute uncorrected chi-square statistic, Cramér's V, and expected counts."""
    chi2_val, _, _, expected = chi2_contingency(table, correction=False)
    n = float(table.to_numpy().sum())
    r, c = table.shape
    denom = n * float(min(r - 1, c - 1))
    v = float(np.sqrt(chi2_val / denom)) if denom > 0 else 0.0
    return float(chi2_val), v, expected


def compute_univariate_statistics(
    X_train: pd.DataFrame, y_train: pd.Series, alpha: float = 0.05
) -> pd.DataFrame:
    """Run Chi-Square/Fisher's Exact and Mann-Whitney U tests with BH correction on training data."""
    records: list[dict[str, Any]] = []

    for feat in EXPECTED_FEATURES:
        valid_mask = X_train[feat].notna() & y_train.notna()
        x_valid = X_train.loc[valid_mask, feat]
        y_valid = y_train.loc[valid_mask].astype(int)

        if feat in CATEGORICAL_FEATURES:
            table = pd.crosstab(x_valid, y_valid)
            # Ensure both target classes exist in columns
            for cls in (0, 1):
                if cls not in table.columns:
                    table[cls] = 0
            table = table[[0, 1]]

            chi2_stat, cramers_v, expected = _cramers_v_from_table(table)
            use_fisher = table.shape == (2, 2) and bool((expected < 5.0).any())

            if use_fisher:
                odds_ratio_stat, p_val = fisher_exact(table.to_numpy(), alternative="two-sided")
                test_name = "Fisher's Exact Test"
                stat_val = float(odds_ratio_stat)
            else:
                chi2_test_stat, p_val, _, _ = chi2_contingency(table, correction=False)
                test_name = "Chi-Square Test"
                stat_val = float(chi2_test_stat)

            # Direction via positive class rate comparison where applicable
            pos_rates = y_valid.groupby(x_valid).mean()
            signed_effect = float(cramers_v) if len(pos_rates) < 2 else (
                float(cramers_v) if pos_rates.iloc[-1] >= pos_rates.iloc[0] else -float(cramers_v)
            )
            records.append(
                {
                    "feature": feat,
                    "feature_type": "Categorical",
                    "statistical_test": test_name,
                    "test_statistic": stat_val,
                    "original_p_value": float(p_val),
                    "effect_size": float(cramers_v),
                    "signed_effect_size": signed_effect,
                    "effect_size_metric": "Cramer's V",
                    "sample_size_used": int(len(x_valid)),
                }
            )
        else:
            x_pos = x_valid[y_valid == 1].to_numpy(dtype=float)
            x_neg = x_valid[y_valid == 0].to_numpy(dtype=float)
            u_stat, p_val = mannwhitneyu(x_pos, x_neg, alternative="two-sided")
            n1 = float(len(x_pos))
            n0 = float(len(x_neg))
            r_rb = (2.0 * float(u_stat) / (n1 * n0)) - 1.0 if (n1 * n0) > 0 else 0.0

            records.append(
                {
                    "feature": feat,
                    "feature_type": "Numerical",
                    "statistical_test": "Mann-Whitney U Test",
                    "test_statistic": float(u_stat),
                    "original_p_value": float(p_val),
                    "effect_size": float(abs(r_rb)),
                    "signed_effect_size": float(r_rb),
                    "effect_size_metric": "Rank-Biserial r",
                    "sample_size_used": int(len(x_valid)),
                }
            )

    df_stats = pd.DataFrame(records)
    rejected_null, adj_pvals, _, _ = multipletests(
        df_stats["original_p_value"].to_numpy(), alpha=alpha, method="fdr_bh"
    )
    df_stats["adjusted_p_value"] = adj_pvals
    df_stats["is_significant"] = rejected_null

    # Rank: significant features first (adj p < alpha), then descending effect size, then ascending adj p
    df_stats = df_stats.sort_values(
        by=["is_significant", "effect_size", "adjusted_p_value"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    df_stats["statistical_rank"] = np.arange(1, len(df_stats) + 1)
    return df_stats


def analyze_redundancy(X_train: pd.DataFrame) -> pd.DataFrame:
    """Quantify pairwise redundancy among clinically linked and correlated features on training data."""
    target_pairs = [
        ("sysBP", "diaBP", "Systolic and diastolic blood pressure measure arterial pressure concurrently."),
        ("currentSmoker", "cigsPerDay", "Smoking status indicator directly gates daily cigarette count."),
        ("diabetes", "glucose", "Diabetes diagnosis is clinically coupled with elevated serum glucose."),
        ("prevalentHyp", "sysBP", "Baseline hypertension diagnosis reflects elevated systolic blood pressure."),
        ("prevalentHyp", "diaBP", "Baseline hypertension diagnosis reflects elevated diastolic blood pressure."),
        ("BPMeds", "prevalentHyp", "Antihypertensive medication use occurs predominantly among hypertensive participants."),
        ("age", "sysBP", "Arterial stiffness typically increases systolic pressure with age."),
    ]

    # Compute full Spearman matrix to also catch any unrequested strong pairs (|rho| >= 0.45)
    spearman_corr = X_train[EXPECTED_FEATURES].corr(method="spearman")
    checked_pairs = {(a, b) for a, b, _ in target_pairs} | {(b, a) for a, b, _ in target_pairs}

    rows: list[dict[str, Any]] = []
    for f1, f2, clinical_note in target_pairs:
        rows.append(_evaluate_pair_redundancy(X_train, f1, f2, clinical_note, is_key_clinical_pair=True))

    for i, f1 in enumerate(EXPECTED_FEATURES):
        for f2 in EXPECTED_FEATURES[i + 1 :]:
            if (f1, f2) in checked_pairs:
                continue
            rho = abs(float(spearman_corr.loc[f1, f2]))
            if rho >= 0.40:
                rows.append(
                    _evaluate_pair_redundancy(
                        X_train,
                        f1,
                        f2,
                        "Empirical correlation >= 0.40 detected in training data.",
                        is_key_clinical_pair=False,
                    )
                )

    df_red = pd.DataFrame(rows).sort_values(
        by=["is_key_clinical_pair", "abs_association"], ascending=[False, False]
    )
    return df_red.reset_index(drop=True)


def _evaluate_pair_redundancy(
    X_train: pd.DataFrame,
    f1: str,
    f2: str,
    clinical_note: str,
    is_key_clinical_pair: bool,
) -> dict[str, Any]:
    """Measure association strength for a feature pair using appropriate correlation metrics."""
    valid = X_train[[f1, f2]].dropna()
    v1 = valid[f1].to_numpy(dtype=float)
    v2 = valid[f2].to_numpy(dtype=float)

    rho, rho_p = spearmanr(v1, v2)
    pearson_r, _ = pearsonr(v1, v2)

    if f1 in CATEGORICAL_FEATURES and f2 in CATEGORICAL_FEATURES:
        tbl = pd.crosstab(valid[f1], valid[f2])
        _, cramers_v, _ = _cramers_v_from_table(tbl)
        primary_metric = "Cramer's V"
        primary_val = cramers_v
    elif f1 in NUMERICAL_FEATURES and f2 in NUMERICAL_FEATURES:
        primary_metric = "Spearman rho"
        primary_val = float(rho)
    else:
        primary_metric = "Spearman rho (Point-Biserial equiv.)"
        primary_val = float(rho)

    abs_assoc = abs(float(primary_val))
    if abs_assoc >= 0.70:
        level = "High Redundancy"
    elif abs_assoc >= 0.45:
        level = "Moderate Redundancy"
    else:
        level = "Low / Mild Overlap"

    return {
        "feature_1": f1,
        "feature_2": f2,
        "primary_measure": primary_metric,
        "association_value": round(float(primary_val), 4),
        "abs_association": round(abs_assoc, 4),
        "spearman_rho": round(float(rho), 4),
        "pearson_r": round(float(pearson_r), 4),
        "spearman_p_value": float(rho_p),
        "redundancy_level": level,
        "is_key_clinical_pair": is_key_clinical_pair,
        "clinical_explanation": clinical_note,
    }


def evaluate_candidate_subsets_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate top-k statistically ranked feature subsets inside stratified CV without leakage."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    max_k = len(EXPECTED_FEATURES)
    fold_metrics: dict[int, list[dict[str, float]]] = {k: [] for k in range(1, max_k + 1)}
    fold_sig_counts: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr = X_train.iloc[tr_idx]
        y_tr = y_train.iloc[tr_idx]
        X_val = X_train.iloc[val_idx]
        y_val = y_train.iloc[val_idx]

        # Statistical screening strictly inside the training fold
        fold_ranking = compute_univariate_statistics(X_tr, y_tr, alpha=alpha)
        ordered_features = fold_ranking["feature"].tolist()
        fold_sig_counts.append(int(fold_ranking["is_significant"].sum()))

        for k in range(1, max_k + 1):
            subset_k = ordered_features[:k]
            preprocessor = build_preprocessor(subset_k, scale_numeric=True)
            clf = LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=random_state
            )
            pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
            pipe.fit(X_tr[subset_k], y_tr)

            probs = pipe.predict_proba(X_val[subset_k])[:, 1]
            preds = (probs >= 0.5).astype(int)

            fold_metrics[k].append(
                {
                    "fold": float(fold_idx),
                    "roc_auc": float(roc_auc_score(y_val, probs)),
                    "pr_auc": float(average_precision_score(y_val, probs)),
                    "recall": float(recall_score(y_val, preds, zero_division=0)),
                    "precision": float(precision_score(y_val, preds, zero_division=0)),
                    "f1": float(f1_score(y_val, preds, zero_division=0)),
                    "accuracy": float(accuracy_score(y_val, preds)),
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for k in range(1, max_k + 1):
        df_k = pd.DataFrame(fold_metrics[k])
        summary_rows.append(
            {
                "num_features": k,
                "cv_roc_auc_mean": float(df_k["roc_auc"].mean()),
                "cv_roc_auc_std": float(df_k["roc_auc"].std(ddof=1)),
                "cv_pr_auc_mean": float(df_k["pr_auc"].mean()),
                "cv_pr_auc_std": float(df_k["pr_auc"].std(ddof=1)),
                "cv_recall_mean": float(df_k["recall"].mean()),
                "cv_recall_std": float(df_k["recall"].std(ddof=1)),
                "cv_precision_mean": float(df_k["precision"].mean()),
                "cv_f1_mean": float(df_k["f1"].mean()),
                "cv_accuracy_mean": float(df_k["accuracy"].mean()),
            }
        )

    df_cv = pd.DataFrame(summary_rows)
    baseline_roc_auc = float(df_cv.loc[df_cv["num_features"] == max_k, "cv_roc_auc_mean"].iloc[0])
    baseline_pr_auc = float(df_cv.loc[df_cv["num_features"] == max_k, "cv_pr_auc_mean"].iloc[0])
    baseline_recall = float(df_cv.loc[df_cv["num_features"] == max_k, "cv_recall_mean"].iloc[0])

    df_cv["roc_auc_diff_vs_baseline"] = df_cv["cv_roc_auc_mean"] - baseline_roc_auc
    df_cv["within_0_01_criterion"] = df_cv["cv_roc_auc_mean"] >= (baseline_roc_auc - 0.01)

    cv_meta = {
        "cv_evaluator": "Stratified 5-Fold LogisticRegression(class_weight='balanced')",
        "baseline_num_features": max_k,
        "baseline_cv_roc_auc": baseline_roc_auc,
        "baseline_cv_pr_auc": baseline_pr_auc,
        "baseline_cv_recall": baseline_recall,
        "mean_fold_significant_count": float(np.mean(fold_sig_counts)),
    }
    return df_cv, cv_meta


def run_feature_selection(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alpha: float = 0.05,
    roc_auc_tolerance: float = 0.01,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute full statistical feature selection on training data only."""
    df_stats = compute_univariate_statistics(X_train, y_train, alpha=alpha)
    df_redundancy = analyze_redundancy(X_train)
    df_cv, cv_meta = evaluate_candidate_subsets_cv(
        X_train, y_train, n_splits=5, random_state=random_state, alpha=alpha
    )

    n_significant = int(df_stats["is_significant"].sum())
    baseline_roc = cv_meta["baseline_cv_roc_auc"]
    threshold_roc = baseline_roc - roc_auc_tolerance

    # Only statistically screened subsets (k <= n_significant) are eligible for reduced selection
    eligible_reduced = df_cv[
        (df_cv["num_features"] <= n_significant)
        & (df_cv["num_features"] < len(EXPECTED_FEATURES))
        & (df_cv["cv_roc_auc_mean"] >= threshold_roc)
    ]

    if not eligible_reduced.empty:
        chosen_row = eligible_reduced.sort_values("num_features").iloc[0]
        optimal_k = int(chosen_row["num_features"])
        reduced_criterion_met = True
        selection_outcome_note = (
            f"Reduced statistically screened subset (k={optimal_k}) achieved CV ROC-AUC "
            f"{chosen_row['cv_roc_auc_mean']:.4f}, within {roc_auc_tolerance:.2f} of the "
            f"full-feature baseline ({baseline_roc:.4f})."
        )
    else:
        chosen_row = df_cv.loc[df_cv["num_features"] == len(EXPECTED_FEATURES)].iloc[0]
        optimal_k = len(EXPECTED_FEATURES)
        reduced_criterion_met = False
        selection_outcome_note = (
            f"No statistically screened reduced subset (k <= {n_significant}) reached within "
            f"{roc_auc_tolerance:.2f} of the full-feature CV ROC-AUC ({baseline_roc:.4f}); "
            "retaining full feature baseline honestly without forced reduction."
        )

    selected_features = df_stats.iloc[:optimal_k]["feature"].tolist()
    rejected_features = df_stats.iloc[optimal_k:]["feature"].tolist()

    statuses: list[str] = []
    reasons: list[str] = []
    for _, row in df_stats.iterrows():
        feat = row["feature"]
        rank = int(row["statistical_rank"])
        adj_p = float(row["adjusted_p_value"])
        eff = float(row["effect_size"])
        sig = bool(row["is_significant"])

        if feat in selected_features:
            statuses.append("Selected")
            if sig:
                reasons.append(
                    f"Statistically significant (BH adj. p = {adj_p:.4g} < {alpha}), "
                    f"effect size = {eff:.4f}, rank #{rank}; included in top-{optimal_k} "
                    "subset meeting CV ROC-AUC criterion."
                )
            else:
                reasons.append(
                    f"Retained in full baseline because no reduced subset satisfied the "
                    f"CV ROC-AUC tolerance criterion (adj. p = {adj_p:.4g})."
                )
        else:
            statuses.append("Rejected")
            if not sig:
                reasons.append(
                    f"Not statistically significant after Benjamini-Hochberg FDR correction "
                    f"(adj. p = {adj_p:.4g} >= {alpha}; effect size = {eff:.4f})."
                )
            else:
                reasons.append(
                    f"Statistically significant (adj. p = {adj_p:.4g}, rank #{rank}) but "
                    f"excluded by parsimony criterion: top-{optimal_k} subset already meets "
                    f"the <= {roc_auc_tolerance:.2f} ROC-AUC tolerance."
                )

    df_stats["status"] = statuses
    df_stats["reason"] = reasons

    total_features = len(EXPECTED_FEATURES)
    feature_reduction_pct = round(100.0 * (total_features - len(selected_features)) / total_features, 2)

    df_cv["is_selected_subset"] = df_cv["num_features"] == optimal_k

    summary = {
        "alpha": alpha,
        "roc_auc_tolerance": roc_auc_tolerance,
        "total_features": total_features,
        "num_significant_features": n_significant,
        "optimal_num_features": len(selected_features),
        "feature_reduction_pct": feature_reduction_pct,
        "reduced_criterion_met": reduced_criterion_met,
        "selected_features": selected_features,
        "rejected_features": rejected_features,
        "selected_cv_roc_auc": float(chosen_row["cv_roc_auc_mean"]),
        "selected_cv_pr_auc": float(chosen_row["cv_pr_auc_mean"]),
        "selected_cv_recall": float(chosen_row["cv_recall_mean"]),
        "selection_outcome_note": selection_outcome_note,
        **cv_meta,
    }

    return {
        "feature_table": df_stats,
        "redundancy_table": df_redundancy,
        "cv_table": df_cv,
        "summary": summary,
    }


def plot_statistical_feature_ranking(df_stats: pd.DataFrame, output_path: str | Path) -> None:
    """Plot horizontal bar chart of statistical effect sizes annotated with selection status."""
    df_plot = df_stats.sort_values("statistical_rank", ascending=False).copy()
    colors = ["#1B365D" if s == "Selected" else "#95A5A6" for s in df_plot["status"]]

    fig, ax = plt.subplots(figsize=(9.2, 6.0), dpi=300)
    bars = ax.barh(
        df_plot["feature"],
        df_plot["effect_size"],
        color=colors,
        edgecolor="#1A252F",
        linewidth=0.6,
    )

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        sig_marker = "*" if row["is_significant"] else "ns"
        ax.text(
            bar.get_width() + 0.006,
            bar.get_y() + bar.get_height() / 2.0,
            f"#{int(row['statistical_rank'])} | {row['effect_size']:.3f} ({sig_marker}, adj.p={row['adjusted_p_value']:.2e})",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#1A252F",
        )

    ax.set_xlabel("Association Strength / Effect Size (|Rank-Biserial r| or Cramer's V)", fontsize=10.5)
    ax.set_title(
        "Statistical Feature Ranking on Training Set (Benjamini-Hochberg FDR = 0.05)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, max(df_plot["effect_size"]) * 1.48)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#1B365D", edgecolor="#1A252F", label="Selected Risk Factor"),
        Patch(facecolor="#95A5A6", edgecolor="#1A252F", label="Rejected Risk Factor"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_count_vs_performance(
    df_cv: pd.DataFrame, summary: dict[str, Any], output_path: str | Path
) -> None:
    """Plot feature count k vs 5-fold CV ROC-AUC, PR-AUC, and Recall."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)

    k_vals = df_cv["num_features"]
    ax.plot(
        k_vals,
        df_cv["cv_roc_auc_mean"],
        marker="o",
        linewidth=2.2,
        color="#1B365D",
        label="Mean CV ROC-AUC",
    )
    ax.plot(
        k_vals,
        df_cv["cv_pr_auc_mean"],
        marker="s",
        linewidth=2.0,
        color="#2E86AB",
        label="Mean CV PR-AUC",
    )
    ax.plot(
        k_vals,
        df_cv["cv_recall_mean"],
        marker="^",
        linewidth=2.0,
        color="#D35400",
        label="Mean CV Recall",
    )

    baseline_roc = summary["baseline_cv_roc_auc"]
    tol = summary["roc_auc_tolerance"]
    optimal_k = summary["optimal_num_features"]

    ax.axhline(
        baseline_roc - tol,
        color="#7F8C8D",
        linestyle="--",
        linewidth=1.3,
        label=f"ROC-AUC Tolerance ({baseline_roc - tol:.4f})",
    )
    ax.axvline(
        optimal_k,
        color="#1E8449",
        linestyle=":",
        linewidth=2.0,
        label=f"Selected Subset (k = {optimal_k})",
    )

    ax.set_xticks(k_vals)
    ax.set_xlabel("Number of Top-Ranked Features (k)", fontsize=10.5)
    ax.set_ylabel("5-Fold Stratified CV Score", fontsize=10.5)
    ax.set_title(
        "Feature Count vs Cross-Validation Performance (Leak-Free Screening)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0.0, 1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_feature_selection_results(
    fs_results: dict[str, Any],
    tables_dir: str | Path,
    metrics_dir: str | Path,
    figures_dir: str | Path,
) -> None:
    """Save feature selection tables, summary JSON, and high-res figures."""
    tables_path = Path(tables_dir)
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    metrics_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    fs_results["feature_table"].to_csv(tables_path / "feature_selection_table.csv", index=False)
    fs_results["redundancy_table"].to_csv(tables_path / "redundancy_analysis.csv", index=False)
    fs_results["cv_table"].to_csv(tables_path / "cv_subset_evaluation.csv", index=False)

    with open(metrics_path / "feature_selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(fs_results["summary"], f, indent=2)

    plot_statistical_feature_ranking(
        fs_results["feature_table"], figures_path / "statistical_feature_ranking.png"
    )
    plot_feature_count_vs_performance(
        fs_results["cv_table"],
        fs_results["summary"],
        figures_path / "feature_count_vs_performance.png",
    )
