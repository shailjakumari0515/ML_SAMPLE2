"""Statistical relationship analysis using statsmodels logistic regression, VIF, and forest plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.feature_selection import compute_univariate_statistics
from src.preprocessing import (
    BINARY_FEATURES,
    EXPECTED_FEATURES,
    FEATURE_METADATA,
    NUMERICAL_FEATURES,
    TARGET_COL,
)

CLINICAL_UNITS: dict[str, tuple[float, str]] = {
    "age": (10.0, "per 10 years"),
    "cigsPerDay": (10.0, "per 10 cigarettes/day"),
    "totChol": (20.0, "per 20 mg/dL"),
    "sysBP": (10.0, "per 10 mmHg"),
    "diaBP": (10.0, "per 10 mmHg"),
    "BMI": (5.0, "per 5 kg/m^2"),
    "heartRate": (10.0, "per 10 bpm"),
    "glucose": (20.0, "per 20 mg/dL"),
}


def _prepare_imputed_scaled_design(
    X_train: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """Impute missing values (median/mode on training data) and apply clinical unit scaling."""
    df_work = X_train[EXPECTED_FEATURES].copy()

    for col in NUMERICAL_FEATURES:
        df_work[col] = df_work[col].fillna(df_work[col].median())
    for col in BINARY_FEATURES + ["education"]:
        df_work[col] = df_work[col].fillna(df_work[col].mode().iloc[0])

    # Build clinically scaled design matrix with dummy coding for education (ref = level 1)
    design_cols: dict[str, pd.Series] = {}
    term_to_feature: dict[str, str] = {}
    term_unit_label: dict[str, str] = {}

    for col in EXPECTED_FEATURES:
        if col == "education":
            for level, level_name in [
                (2, "Level 2 (HS/GED) vs Level 1"),
                (3, "Level 3 (Some College) vs Level 1"),
                (4, "Level 4 (College Degree) vs Level 1"),
            ]:
                term = f"education_{level}"
                design_cols[term] = (df_work["education"] == level).astype(float)
                term_to_feature[term] = "education"
                term_unit_label[term] = level_name
        elif col in CLINICAL_UNITS:
            step, label = CLINICAL_UNITS[col]
            design_cols[col] = df_work[col].astype(float) / step
            term_to_feature[col] = col
            term_unit_label[col] = label
        else:
            design_cols[col] = df_work[col].astype(float)
            term_to_feature[col] = col
            term_unit_label[col] = "Yes (1) vs No (0)" if col != "male" else "Male (1) vs Female (0)"

    X_design = pd.DataFrame(design_cols, index=X_train.index)
    return X_design, term_to_feature, term_unit_label


def _is_reliable_estimate(
    or_val: float, ci_low: float, ci_high: float, std_err: float, converged: bool
) -> tuple[bool, str]:
    """Check convergence and numerical stability of an odds ratio estimate."""
    if not converged:
        return False, "Logistic regression optimizer did not converge."
    if not (np.isfinite(or_val) and np.isfinite(ci_low) and np.isfinite(ci_high) and np.isfinite(std_err)):
        return False, "Non-finite odds ratio or confidence interval (possible separation)."
    if std_err > 5.0 or ci_high > 1000.0 or (ci_low > 0 and (ci_high / ci_low) > 200.0):
        return False, (
            f"Unstable estimate due to sparse events / wide CI "
            f"(SE={std_err:.2f}, 95% CI [{ci_low:.2f}, {ci_high:.2f}])."
        )
    return True, ""


def compute_vif(X_design: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factors on the multivariable design matrix."""
    X_const = sm.add_constant(X_design, has_constant="add")
    vif_rows: list[dict[str, Any]] = []
    values = X_const.to_numpy(dtype=float)

    for idx, col in enumerate(X_const.columns):
        if col == "const":
            continue
        vif_val = float(variance_inflation_factor(values, idx))
        if vif_val >= 10.0:
            severity = "Severe Multicollinearity (VIF >= 10)"
        elif vif_val >= 5.0:
            severity = "Moderate Multicollinearity (5 <= VIF < 10)"
        else:
            severity = "Acceptable (VIF < 5)"
        vif_rows.append(
            {
                "model_term": col,
                "vif": round(vif_val, 3),
                "multicollinearity_status": severity,
            }
        )

    return pd.DataFrame(vif_rows).sort_values("vif", ascending=False).reset_index(drop=True)


def _fit_unadjusted_models(
    X_design: pd.DataFrame,
    y_train: pd.Series,
    term_to_feature: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Fit univariable statsmodels Logit models for each term (or grouped education)."""
    unadj: dict[str, dict[str, Any]] = {}
    y = y_train.astype(int)

    edu_terms = [t for t, f in term_to_feature.items() if f == "education"]
    if edu_terms:
        X_edu = sm.add_constant(X_design[edu_terms], has_constant="add")
        try:
            res = sm.Logit(y, X_edu).fit(disp=False, maxiter=200)
            converged = bool(res.mle_retvals.get("converged", True))
            conf = res.conf_int()
            for term in edu_terms:
                coef = float(res.params[term])
                se = float(res.bse[term])
                p_val = float(res.pvalues[term])
                ci_low = float(np.exp(conf.loc[term, 0]))
                ci_high = float(np.exp(conf.loc[term, 1]))
                or_val = float(np.exp(coef))
                ok, note = _is_reliable_estimate(or_val, ci_low, ci_high, se, converged)
                unadj[term] = {
                    "unadj_or": or_val if ok else np.nan,
                    "unadj_ci_low": ci_low if ok else np.nan,
                    "unadj_ci_high": ci_high if ok else np.nan,
                    "unadj_p": p_val,
                    "unadj_reliable": ok,
                    "unadj_note": note,
                }
        except Exception as exc:
            for term in edu_terms:
                unadj[term] = {
                    "unadj_or": np.nan,
                    "unadj_ci_low": np.nan,
                    "unadj_ci_high": np.nan,
                    "unadj_p": np.nan,
                    "unadj_reliable": False,
                    "unadj_note": str(exc),
                }

    for term in X_design.columns:
        if term_to_feature[term] == "education":
            continue
        X_one = sm.add_constant(X_design[[term]], has_constant="add")
        try:
            res = sm.Logit(y, X_one).fit(disp=False, maxiter=200)
            converged = bool(res.mle_retvals.get("converged", True))
            conf = res.conf_int()
            coef = float(res.params[term])
            se = float(res.bse[term])
            p_val = float(res.pvalues[term])
            ci_low = float(np.exp(conf.loc[term, 0]))
            ci_high = float(np.exp(conf.loc[term, 1]))
            or_val = float(np.exp(coef))
            ok, note = _is_reliable_estimate(or_val, ci_low, ci_high, se, converged)
            unadj[term] = {
                "unadj_or": or_val if ok else np.nan,
                "unadj_ci_low": ci_low if ok else np.nan,
                "unadj_ci_high": ci_high if ok else np.nan,
                "unadj_p": p_val,
                "unadj_reliable": ok,
                "unadj_note": note,
            }
        except Exception as exc:
            unadj[term] = {
                "unadj_or": np.nan,
                "unadj_ci_low": np.nan,
                "unadj_ci_high": np.nan,
                "unadj_p": np.nan,
                "unadj_reliable": False,
                "unadj_note": str(exc),
            }

    return unadj


def _build_interpretation(
    risk_factor: str,
    unit_label: str,
    adj_or: float,
    ci_low: float,
    ci_high: float,
    adj_p: float,
    reliable: bool,
    reliability_note: str,
) -> str:
    """Create a concise, non-causal English interpretation grounded in computed results."""
    if not reliable:
        return (
            f"Reliable adjusted odds ratio could not be estimated for {risk_factor} "
            f"({unit_label}): {reliability_note} No causal claim is implied."
        )

    if adj_p < 0.05:
        direction = "higher" if adj_or > 1.0 else "lower"
        pct_change = abs(adj_or - 1.0) * 100.0
        return (
            f"Statistically associated with {direction} odds of 10-year CHD "
            f"(Adjusted OR = {adj_or:.2f}, 95% CI [{ci_low:.2f}, {ci_high:.2f}], "
            f"BH adj. p = {adj_p:.4g}; ~{pct_change:.1f}% change in odds {unit_label}), "
            f"holding other factors constant. Association does not establish causation."
        )

    return (
        f"No statistically significant independent association after multivariable adjustment "
        f"and FDR control (Adjusted OR = {adj_or:.2f}, 95% CI [{ci_low:.2f}, {ci_high:.2f}], "
        f"BH adj. p = {adj_p:.4g} {unit_label}). Does not establish causation."
    )


def run_statistical_analysis(
    X_train: pd.DataFrame, y_train: pd.Series, alpha: float = 0.05
) -> dict[str, Any]:
    """Perform unadjusted & multivariable statsmodels logistic regression, VIF, and correlation analysis."""
    df_uni = compute_univariate_statistics(X_train, y_train, alpha=alpha)
    uni_lookup = df_uni.set_index("feature").to_dict(orient="index")

    X_design, term_to_feature, term_unit_label = _prepare_imputed_scaled_design(X_train)
    y = y_train.astype(int)

    df_vif = compute_vif(X_design)
    vif_lookup = df_vif.set_index("model_term")["vif"].to_dict()

    unadj_results = _fit_unadjusted_models(X_design, y, term_to_feature)

    # Multivariable statsmodels Logit
    X_const = sm.add_constant(X_design, has_constant="add")
    multi_res = sm.Logit(y, X_const).fit(disp=False, maxiter=300)
    multi_converged = bool(multi_res.mle_retvals.get("converged", True))
    multi_conf = multi_res.conf_int()

    terms = list(X_design.columns)
    raw_multi_pvals = [float(multi_res.pvalues[t]) for t in terms]
    _, adj_multi_pvals, _, _ = multipletests(raw_multi_pvals, alpha=alpha, method="fdr_bh")

    rows: list[dict[str, Any]] = []
    for term, bh_p in zip(terms, adj_multi_pvals):
        orig_feat = term_to_feature[term]
        unit_label = term_unit_label[term]
        uni_info = uni_lookup[orig_feat]
        u_info = unadj_results[term]

        coef = float(multi_res.params[term])
        se = float(multi_res.bse[term])
        raw_p = float(multi_res.pvalues[term])
        adj_or = float(np.exp(coef))
        ci_low = float(np.exp(multi_conf.loc[term, 0]))
        ci_high = float(np.exp(multi_conf.loc[term, 1]))

        reliable, rel_note = _is_reliable_estimate(adj_or, ci_low, ci_high, se, multi_converged)

        if not reliable:
            direction = "Unreliable / Inconclusive"
        elif bh_p >= alpha:
            direction = "Not Statistically Significant (Adjusted)"
        elif adj_or > 1.0:
            direction = "Positive (Increases Odds)"
        elif adj_or < 1.0:
            direction = "Negative (Decreases Odds)"
        else:
            direction = "Neutral"

        display_name = (
            f"{orig_feat} ({unit_label})" if orig_feat == "education" else orig_feat
        )

        rows.append(
            {
                "risk_factor": display_name,
                "original_feature": orig_feat,
                "model_term": term,
                "measurement_unit": unit_label,
                "univariate_test": uni_info["statistical_test"],
                "univariate_adj_p_value": float(uni_info["adjusted_p_value"]),
                "effect_size": float(uni_info["effect_size"]),
                "effect_size_metric": uni_info["effect_size_metric"],
                "unadjusted_or": u_info["unadj_or"],
                "unadjusted_lower_ci": u_info["unadj_ci_low"],
                "unadjusted_upper_ci": u_info["unadj_ci_high"],
                "unadjusted_p_value": u_info["unadj_p"],
                "odds_ratio": round(adj_or, 4) if reliable else np.nan,
                "lower_ci": round(ci_low, 4) if reliable else np.nan,
                "upper_ci": round(ci_high, 4) if reliable else np.nan,
                "raw_p_value": raw_p,
                "adjusted_p_value": float(bh_p),
                "std_error": round(se, 4),
                "vif": vif_lookup.get(term, np.nan),
                "reliable_estimate": reliable,
                "limitation_note": rel_note,
                "association_direction": direction,
                "statistical_interpretation": _build_interpretation(
                    display_name, unit_label, adj_or, ci_low, ci_high, float(bh_p), reliable, rel_note
                ),
            }
        )

    df_assoc = pd.DataFrame(rows)

    # Spearman correlation matrix on imputed training data + TenYearCHD
    df_corr_input = X_train[EXPECTED_FEATURES].copy()
    for col in NUMERICAL_FEATURES:
        df_corr_input[col] = df_corr_input[col].fillna(df_corr_input[col].median())
    for col in BINARY_FEATURES + ["education"]:
        df_corr_input[col] = df_corr_input[col].fillna(df_corr_input[col].mode().iloc[0])
    df_corr_input[TARGET_COL] = y.astype(float)
    corr_matrix = df_corr_input.corr(method="spearman")

    model_diagnostics = {
        "n_observations_train": int(len(X_train)),
        "converged": multi_converged,
        "pseudo_r2_mcfadden": float(multi_res.prsquared),
        "llr_p_value": float(multi_res.llr_pvalue),
        "aic": float(multi_res.aic),
        "bic": float(multi_res.bic),
        "log_likelihood": float(multi_res.llf),
        "condition_number": float(np.linalg.cond(X_const.to_numpy(dtype=float))),
        "max_vif": float(df_vif["vif"].max()),
        "alpha": alpha,
        "causality_disclaimer": (
            "All regression coefficients and odds ratios reflect statistical associations "
            "observed in the Framingham cohort training subset and do not establish causal effects."
        ),
    }

    return {
        "association_table": df_assoc,
        "vif_table": df_vif,
        "correlation_matrix": corr_matrix,
        "diagnostics": model_diagnostics,
    }


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, output_path: str | Path) -> None:
    """Plot and save a high-resolution Spearman correlation heatmap."""
    fig, ax = plt.subplots(figsize=(11.5, 9.5), dpi=300)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        cbar_kws={"shrink": 0.8, "label": "Spearman Correlation (rho)"},
        ax=ax,
    )
    ax.set_title(
        "Spearman Correlation Heatmap of Risk Factors and TenYearCHD (Training Set)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_adjusted_odds_ratio_forest(df_assoc: pd.DataFrame, output_path: str | Path) -> None:
    """Plot forest plot of multivariable adjusted odds ratios and 95% CIs on a log scale."""
    df_valid = df_assoc[df_assoc["reliable_estimate"]].copy()
    df_valid = df_valid.sort_values("odds_ratio", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=300)
    y_pos = np.arange(len(df_valid))

    for i, row in df_valid.iterrows():
        sig = row["adjusted_p_value"] < 0.05
        color = "#C0392B" if (sig and row["odds_ratio"] > 1.0) else (
            "#1B365D" if sig else "#7F8C8D"
        )
        or_val = row["odds_ratio"]
        err_low = or_val - row["lower_ci"]
        err_high = row["upper_ci"] - or_val

        ax.errorbar(
            or_val,
            i,
            xerr=[[err_low], [err_high]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.6,
            capsize=4,
            markersize=6.5,
        )
        ax.text(
            row["upper_ci"] * 1.05,
            i,
            f"OR={or_val:.2f} [{row['lower_ci']:.2f}, {row['upper_ci']:.2f}]",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#1A252F",
        )

    ax.axvline(1.0, color="#1A252F", linestyle="--", linewidth=1.2, label="Null Effect (OR = 1.0)")
    ax.set_xscale("log")

    labels = [f"{r['risk_factor']} ({r['measurement_unit']})" if r["original_feature"] != "education" else r["risk_factor"] for _, r in df_valid.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)

    max_ci = float(df_valid["upper_ci"].max()) if not df_valid.empty else 5.0
    min_ci = float(df_valid["lower_ci"].min()) if not df_valid.empty else 0.3
    ax.set_xlim(max(0.15, min_ci * 0.75), max_ci * 2.4)

    ax.set_xlabel("Adjusted Odds Ratio (Log Scale, 95% Confidence Interval)", fontsize=10.5)
    ax.set_title(
        "Multivariable Adjusted Odds Ratios for 10-Year CHD (Statsmodels Logit)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="#C0392B", linestyle="None", label="Significant Risk Factor (OR > 1, adj. p < 0.05)"),
        Line2D([0], [0], marker="o", color="#1B365D", linestyle="None", label="Significant Protective Factor (OR < 1, adj. p < 0.05)"),
        Line2D([0], [0], marker="o", color="#7F8C8D", linestyle="None", label="Not Statistically Significant (adj. p >= 0.05)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.0, frameon=True)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_statistical_analysis_results(
    stats_results: dict[str, Any],
    tables_dir: str | Path,
    metrics_dir: str | Path,
    figures_dir: str | Path,
) -> None:
    """Persist statistical association tables, diagnostics JSON, and visualizations."""
    tables_path = Path(tables_dir)
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    metrics_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    stats_results["association_table"].to_csv(
        tables_path / "statistical_association_table.csv", index=False
    )
    stats_results["vif_table"].to_csv(tables_path / "multicollinearity_vif.csv", index=False)
    stats_results["correlation_matrix"].to_csv(tables_path / "spearman_correlation_matrix.csv")

    with open(metrics_path / "statistical_model_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(stats_results["diagnostics"], f, indent=2)

    plot_correlation_heatmap(
        stats_results["correlation_matrix"], figures_path / "correlation_heatmap.png"
    )
    plot_adjusted_odds_ratio_forest(
        stats_results["association_table"],
        figures_path / "adjusted_odds_ratio_forest_plot.png",
    )
