"""Simple, clean research dashboard matching the light-blue & navy reference UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.prediction import load_prediction_artifacts, predict_chd_risk
from src.preprocessing import (
    BINARY_FEATURES,
    EXPECTED_FEATURES,
    FEATURE_METADATA,
    MULTICLASS_CATEGORICAL_FEATURES,
    TARGET_COL,
    load_dataset,
    resolve_dataset_path,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = PROJECT_ROOT / "models"
HEART_IMG_PATH = PROJECT_ROOT / "assets" / "heart_hero.png"

NAV_ITEMS: list[tuple[str, str]] = [
    ("Home", "🏠"),
    ("Dataset Overview", "🗄️"),
    ("Risk Factor Analysis", "📊"),
    ("Statistical Relationship", "🔗"),
    ("ML Classification", "📚"),
    ("Explainable AI", "✨"),
    ("Risk Prediction", "🎯"),
]

OBJECTIVE_CARDS: list[tuple[str, str, str, str, str, str, str]] = [
    (
        "01",
        "📊",
        "Optimal Risk Factors",
        "Identify an optimal set of risk factors using statistical methods.",
        "Risk Factor Analysis",
        "#EFF6FF",
        "#2563EB",
    ),
    (
        "02",
        "🔍",
        "Statistical Relationship",
        "Investigate the statistical relationships between risk factors and heart disease.",
        "Statistical Relationship",
        "#FFF7ED",
        "#EA580C",
    ),
    (
        "03",
        "📚",
        "ML Classification",
        "Apply the optimized risk factors to machine learning models and compare performance.",
        "ML Classification",
        "#F0FDF4",
        "#16A34A",
    ),
    (
        "04",
        "✨",
        "Explainable AI",
        "Implement Explainable AI (SHAP) to interpret the contribution of risk factors to predictions.",
        "Explainable AI",
        "#F5F3FF",
        "#7C3AED",
    ),
]

SAMPLE_PROFILES: dict[str, dict[str, float]] = {
    "Low-Risk Sample": {
        "male": 0, "age": 38.0, "education": 3, "currentSmoker": 0, "cigsPerDay": 0.0,
        "BPMeds": 0, "prevalentStroke": 0, "prevalentHyp": 0, "diabetes": 0,
        "totChol": 185.0, "sysBP": 112.0, "diaBP": 72.0, "BMI": 22.5, "heartRate": 68.0, "glucose": 78.0,
    },
    "Moderate-Risk Sample": {
        "male": 1, "age": 52.0, "education": 2, "currentSmoker": 1, "cigsPerDay": 15.0,
        "BPMeds": 0, "prevalentStroke": 0, "prevalentHyp": 0, "diabetes": 0,
        "totChol": 245.0, "sysBP": 136.0, "diaBP": 86.0, "BMI": 27.4, "heartRate": 76.0, "glucose": 92.0,
    },
    "High-Risk Sample": {
        "male": 1, "age": 66.0, "education": 1, "currentSmoker": 1, "cigsPerDay": 30.0,
        "BPMeds": 1, "prevalentStroke": 0, "prevalentHyp": 1, "diabetes": 1,
        "totChol": 295.0, "sysBP": 178.0, "diaBP": 102.0, "BMI": 31.8, "heartRate": 86.0, "glucose": 185.0,
    },
}

FALLBACK_HEART_SVG = """
<svg width="210" height="210" viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="60" cy="60" r="54" fill="#EFF6FF"/>
  <path d="M44 30V14H54V28" fill="#DBEAFE" stroke="#0F2342" stroke-width="2.2" stroke-linejoin="round"/>
  <path d="M56 32C56 16 74 12 80 24C82 28 80 34 76 38" fill="#FEE2E2" stroke="#B91C1C" stroke-width="2.4" stroke-linecap="round"/>
  <path d="M46 32C31 32 22 46 25 63C28 81 48 99 63 105C78 99 95 81 94 59C93 43 82 32 67 34C60 35 55 32 46 32Z" fill="#FCA5A5" stroke="#991B1B" stroke-width="2.4"/>
  <path d="M22 64H42L48 50L55 76L62 56L68 64H96" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def _apply_custom_styling() -> None:
    """Apply clean white & soft ice-blue research UI styling matching the reference image."""
    st.markdown(
        """
        <style>
        #MainMenu, footer { visibility: hidden; }
        .stApp {
            background-color: #FFFFFF;
            color: #0F2342;
            font-family: "Inter", "Segoe UI", -apple-system, sans-serif;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1260px;
        }

        /* Clean Light Sidebar matching reference */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #F8FBFF 0%, #EFF6FF 100%);
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] div {
            color: #1E293B;
        }
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            border-radius: 10px;
            padding: 0.58rem 0.9rem;
            font-size: 0.92rem;
            font-weight: 500;
            border: 1px solid transparent;
            margin-bottom: 0.18rem;
            transition: all 0.18s ease;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: transparent;
            color: #334155;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: #E0EDFF;
            color: #0F2342;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2563EB 0%, #3B82F6 100%);
            color: #FFFFFF !important;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        }

        .sb-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.2rem 0.2rem 1rem 0.2rem;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 0.9rem;
        }
        .sb-icon {
            width: 38px;
            height: 38px;
            border-radius: 50%;
            background: linear-gradient(135deg, #2563EB, #1D4ED8);
            color: #FFFFFF !important;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
            flex-shrink: 0;
        }
        .sb-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F2342 !important;
            line-height: 1.2;
        }
        .sb-sub {
            font-size: 0.76rem;
            color: #64748B !important;
        }
        .sb-session {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
            margin-top: 1.2rem;
            font-size: 0.82rem;
            color: #1E3A8A !important;
            font-weight: 600;
        }

        /* Home Hero */
        .hero-wrap {
            background: linear-gradient(125deg, #F8FBFF 0%, #EFF6FF 60%, #F8FAFC 100%);
            border: 1px solid #E2E8F0;
            border-radius: 18px;
            padding: 1.8rem 2rem;
            margin-bottom: 1.35rem;
        }
        .hero-eyebrow {
            font-size: 0.9rem;
            font-weight: 600;
            color: #2563EB;
            margin-bottom: 0.25rem;
        }
        .hero-h1 {
            font-size: 2.55rem;
            font-weight: 800;
            line-height: 1.1;
            color: #0F2342;
            margin: 0 0 0.65rem 0;
        }
        .hero-h1 span {
            color: #2563EB;
        }
        .hero-sub {
            font-size: 1.02rem;
            color: #334155;
            line-height: 1.48;
            margin-bottom: 1rem;
        }
        .pill {
            display: inline-block;
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            padding: 0.34rem 0.9rem;
            font-size: 0.84rem;
            font-weight: 600;
            color: #1E293B;
            margin-right: 0.5rem;
        }
        .session-pill {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 0.5rem 0.95rem;
            font-size: 0.84rem;
            font-weight: 600;
            color: #0F2342;
            text-align: center;
            box-shadow: 0 2px 8px rgba(15, 35, 66, 0.05);
        }

        /* Objective Cards */
        .obj-box {
            border-radius: 14px;
            padding: 1.05rem 1.1rem;
            border: 1px solid #E2E8F0;
            min-height: 162px;
            margin-bottom: 0.45rem;
        }
        .obj-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.55rem;
        }
        .obj-num {
            font-size: 0.78rem;
            font-weight: 700;
            color: #FFFFFF;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
        }
        .obj-title {
            font-size: 1.04rem;
            font-weight: 700;
            color: #0F2342;
            margin-bottom: 0.3rem;
        }
        .obj-desc {
            font-size: 0.85rem;
            color: #475569;
            line-height: 1.4;
        }

        /* Bottom Home Strip */
        .home-footer-strip {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.9rem 1.2rem;
            margin-top: 1.15rem;
        }
        .hf-val {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F2342;
        }
        .hf-lbl {
            font-size: 0.8rem;
            color: #64748B;
        }

        /* Simple Metric Cards for Analysis Pages */
        .kpi-simple {
            background: #F8FBFF;
            border: 1px solid #DBEAFE;
            border-top: 3px solid #2563EB;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.8rem;
        }
        .kpi-lbl {
            font-size: 0.76rem;
            color: #475569;
            text-transform: uppercase;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .kpi-num {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0F2342;
        }
        .kpi-note {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.15rem;
        }

        .chip-sel {
            display: inline-block;
            background: #EFF6FF;
            color: #1E40AF;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.22rem 0.7rem;
            font-size: 0.82rem;
            font-weight: 600;
            margin: 0.18rem;
        }
        .chip-rej {
            display: inline-block;
            background: #F1F5F9;
            color: #475569;
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            padding: 0.22rem 0.7rem;
            font-size: 0.82rem;
            font-weight: 600;
            margin: 0.18rem;
        }
        .disclaimer-bar {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 8px;
            padding: 0.7rem 0.95rem;
            color: #78350F;
            font-size: 0.88rem;
            margin-bottom: 0.9rem;
        }
        .pred-banner {
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin: 0.6rem 0 0.9rem 0;
        }
        .pred-pos { background: #FEF2F2; border: 1px solid #FECACA; border-left: 6px solid #DC2626; color: #7F1D1D; }
        .pred-neg { background: #EFF6FF; border: 1px solid #BFDBFE; border-left: 6px solid #2563EB; color: #0F2342; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str, note: str = "", accent: str = "#2563EB") -> None:
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="kpi-simple" style="border-top-color: {accent};">
            <div class="kpi-lbl">{label}</div>
            <div class="kpi-num">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def _load_json(path_str: str) -> dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def _load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data
def _load_raw_dataset() -> pd.DataFrame:
    return load_dataset(resolve_dataset_path(PROJECT_ROOT))


@st.cache_resource
def _load_models(models_dir_str: str) -> dict[str, Any]:
    return load_prediction_artifacts(models_dir_str)


def _style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F2342"), x=0.02) if title else None,
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        margin=dict(t=44 if title else 20, b=32, l=34, r=20),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    return fig


def _check_artifacts_ready() -> tuple[bool, list[str]]:
    required = [
        METRICS_DIR / "dataset_summary.json",
        METRICS_DIR / "feature_selection_summary.json",
        METRICS_DIR / "statistical_model_diagnostics.json",
        METRICS_DIR / "ml_evaluation_summary.json",
        METRICS_DIR / "explainability_summary.json",
        TABLES_DIR / "feature_selection_table.csv",
        TABLES_DIR / "statistical_association_table.csv",
        TABLES_DIR / "model_comparison_table.csv",
        TABLES_DIR / "shap_vs_statistical_ranking.csv",
        TABLES_DIR / "roc_curve_points.csv",
        TABLES_DIR / "calibration_curve_points.csv",
        TABLES_DIR / "shap_test_contributions.csv",
        MODELS_DIR / "model_bundle.joblib",
        MODELS_DIR / "final_model.joblib",
        MODELS_DIR / "preprocessor.joblib",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
    return len(missing) == 0, missing


# ---------------------------------------------------------------------------
# 1. HOME PAGE (Matches uploaded reference image cleanly)
# ---------------------------------------------------------------------------
def render_home() -> None:
    ds_sum = _load_json(str(METRICS_DIR / "dataset_summary.json"))

    # Hero Section
    hero_l, hero_m, hero_r = st.columns([2.5, 1.35, 0.95])
    with hero_l:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.4rem 0.2rem;">
                <div class="hero-eyebrow">Research Platform</div>
                <div class="hero-h1">Heart Disease<br><span>Prediction</span></div>
                <p class="hero-sub">
                    Identification of an Optimal Set of Risk Factors Using Statistical Analysis,
                    Machine Learning and Explainable AI
                </p>
                <span class="pill">🗄️ Framingham Dataset</span>
                <span class="pill">📅 10-Year CHD Outcome</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_m:
        if HEART_IMG_PATH.exists():
            st.image(str(HEART_IMG_PATH), use_container_width=True)
        else:
            st.markdown(
                f'<div style="display:flex;justify-content:center;">{FALLBACK_HEART_SVG}</div>',
                unsafe_allow_html=True,
            )
    with hero_r:
        st.markdown(
            """
            <div class="session-pill">
                🎓 Academic Session<br><strong>2024 – 28</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Research Objectives Header
    h_l, h_r = st.columns([2.0, 1.5])
    with h_l:
        st.markdown("### 🎯 Research Objectives")
    with h_r:
        st.markdown(
            '<div style="text-align:right;color:#64748B;font-size:0.86rem;padding-top:1rem;">ℹ️ Explore each objective to view the detailed analysis</div>',
            unsafe_allow_html=True,
        )

    # 4 Pastel Clickable Objective Cards
    obj_cols = st.columns(4)
    for idx, (num, icon, title, desc, target_page, bg_clr, badge_clr) in enumerate(OBJECTIVE_CARDS):
        with obj_cols[idx]:
            st.markdown(
                f"""
                <div class="obj-box" style="background:{bg_clr};">
                    <div class="obj-top">
                        <span style="font-size:1.35rem;">{icon}</span>
                        <span class="obj-num" style="background:{badge_clr};">{num}</span>
                    </div>
                    <div class="obj-title">{title}</div>
                    <div class="obj-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Explore →", key=f"home_obj_{idx}", use_container_width=True):
                st.session_state["active_page"] = target_page
                st.rerun()

    # Centered Start Risk Prediction CTA
    st.write("")
    _, cta_col, _ = st.columns([1.3, 1.4, 1.3])
    with cta_col:
        if st.button("❤️  Start Risk Prediction  →", type="primary", use_container_width=True):
            st.session_state["active_page"] = "Risk Prediction"
            st.rerun()

    # Bottom 4-Stat Strip
    st.markdown('<div class="home-footer-strip">', unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown(f'👥 <span class="hf-val">{ds_sum["total_records"]:,}</span><br><span class="hf-lbl">Total Records</span>', unsafe_allow_html=True)
    with b2:
        st.markdown(f'📚 <span class="hf-val">{ds_sum["num_features"]}</span><br><span class="hf-lbl">Input Features</span>', unsafe_allow_html=True)
    with b3:
        st.markdown('🎯 <span class="hf-val">Binary Classification</span><br><span class="hf-lbl">(TenYearCHD)</span>', unsafe_allow_html=True)
    with b4:
        st.markdown('❤️ <span class="hf-val">10-Year CHD Risk</span><br><span class="hf-lbl">Predicted Outcome</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. DATASET OVERVIEW
# ---------------------------------------------------------------------------
def render_dataset_overview() -> None:
    st.title("Dataset Overview")
    ds_sum = _load_json(str(METRICS_DIR / "dataset_summary.json"))
    df_missing = _load_csv(str(TABLES_DIR / "missing_values_summary.csv"))
    df_preview = _load_csv(str(TABLES_DIR / "dataset_preview.csv"))
    df_raw = _load_raw_dataset()
    td = ds_sum["target_distribution"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Total Records", f"{ds_sum['total_records']:,}", "Framingham cohort")
    with c2:
        _kpi_card("Input Features", f"{ds_sum['num_features']}", "7 categorical · 8 numerical")
    with c3:
        _kpi_card("CHD Positive (1)", f"{td['positive_count']:,}", f"{td['positive_pct']}% of cohort", "#DC2626")
    with c4:
        _kpi_card("Duplicate Records", f"{ds_sum['duplicate_records']}", "Clean structural check", "#16A34A")

    col_l, col_r = st.columns(2)
    with col_l:
        fig_t = go.Figure(
            go.Pie(
                labels=["No CHD (0)", "10-Year CHD (1)"],
                values=[td["negative_count"], td["positive_count"]],
                hole=0.55,
                marker=dict(colors=["#1E3A8A", "#DC2626"]),
                textinfo="label+percent+value",
            )
        )
        _style_fig(fig_t, height=340, title="Target Class Distribution (TenYearCHD)")
        st.plotly_chart(fig_t, use_container_width=True)

    with col_r:
        df_nz = df_missing[df_missing["missing_count"] > 0].sort_values("missing_count", ascending=True)
        fig_m = px.bar(
            df_nz, x="missing_count", y="feature", orientation="h",
            text=df_nz.apply(lambda r: f"{int(r['missing_count'])} ({r['missing_pct']}%)", axis=1),
            color_discrete_sequence=["#2563EB"],
            labels={"missing_count": "Missing Count", "feature": ""},
        )
        fig_m.update_traces(textposition="outside")
        fig_m.update_xaxes(range=[0, max(df_nz["missing_count"]) * 1.28])
        _style_fig(fig_m, height=340, title="Missing Values by Feature (Train-Imputed)")
        st.plotly_chart(fig_m, use_container_width=True)

    feat_pick = st.selectbox("Explore Feature Distribution by TenYearCHD", options=EXPECTED_FEATURES, index=1)
    df_p = df_raw[[feat_pick, TARGET_COL]].dropna().copy()
    df_p["Outcome"] = df_p[TARGET_COL].map({0: "No CHD (0)", 1: "10-Year CHD (1)"})
    fig_d = px.histogram(
        df_p, x=feat_pick, color="Outcome", barmode="overlay", opacity=0.7,
        color_discrete_map={"No CHD (0)": "#1E3A8A", "10-Year CHD (1)": "#DC2626"},
    )
    _style_fig(fig_d, height=300, title=f"Distribution of {feat_pick} by Outcome")
    st.plotly_chart(fig_d, use_container_width=True)

    with st.expander("View Missing Summary & Dataset Preview"):
        st.dataframe(df_missing, use_container_width=True, hide_index=True)
        st.dataframe(df_preview, use_container_width=True, height=240, hide_index=True)


# ---------------------------------------------------------------------------
# 3. RISK FACTOR ANALYSIS (OBJECTIVE 1)
# ---------------------------------------------------------------------------
def render_risk_factor_analysis() -> None:
    st.title("Risk Factor Analysis (Objective 1)")
    fs_sum = _load_json(str(METRICS_DIR / "feature_selection_summary.json"))
    df_fs = _load_csv(str(TABLES_DIR / "feature_selection_table.csv"))
    df_cv = _load_csv(str(TABLES_DIR / "cv_subset_evaluation.csv"))
    df_red = _load_csv(str(TABLES_DIR / "redundancy_analysis.csv"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Selected / Original", f"{fs_sum['optimal_num_features']} / {fs_sum['total_features']}", f"{fs_sum['feature_reduction_pct']:.1f}% reduction", "#16A34A")
    with c2:
        _kpi_card("Selected CV ROC-AUC", f"{fs_sum['selected_cv_roc_auc']:.4f}", f"Baseline: {fs_sum['baseline_cv_roc_auc']:.4f}")
    with c3:
        _kpi_card("Selected CV PR-AUC", f"{fs_sum['selected_cv_pr_auc']:.4f}", f"Baseline: {fs_sum['baseline_cv_pr_auc']:.4f}")
    with c4:
        _kpi_card("Selected CV Recall", f"{fs_sum['selected_cv_recall']:.4f}", "5-fold training CV")

    sel_html = "".join(f'<span class="chip-sel">✓ {f}</span>' for f in fs_sum["selected_features"])
    rej_html = "".join(f'<span class="chip-rej">✕ {f}</span>' for f in fs_sum["rejected_features"])
    st.markdown(f"**Selected ({len(fs_sum['selected_features'])}):** {sel_html} &nbsp; **Rejected ({len(fs_sum['rejected_features'])}):** {rej_html}", unsafe_allow_html=True)
    st.caption(fs_sum["selection_outcome_note"])

    col_l, col_r = st.columns(2)
    with col_l:
        df_p = df_fs.sort_values("statistical_rank", ascending=False)
        fig_r = px.bar(
            df_p, x="effect_size", y="feature", color="status", orientation="h",
            text=df_p["effect_size"].map(lambda v: f"{v:.3f}"),
            color_discrete_map={"Selected": "#1E3A8A", "Rejected": "#94A3B8"},
            labels={"effect_size": "Effect Size (|r| or Cramer's V)", "feature": ""},
        )
        fig_r.update_traces(textposition="outside")
        fig_r.update_xaxes(range=[0, max(df_p["effect_size"]) * 1.25])
        _style_fig(fig_r, height=430, title="Statistical Feature Ranking (BH FDR = 0.05)")
        st.plotly_chart(fig_r, use_container_width=True)

    with col_r:
        fig_cv = go.Figure()
        fig_cv.add_trace(go.Scatter(x=df_cv["num_features"], y=df_cv["cv_roc_auc_mean"], mode="lines+markers", name="ROC-AUC", line=dict(color="#1E3A8A", width=2.8)))
        fig_cv.add_trace(go.Scatter(x=df_cv["num_features"], y=df_cv["cv_pr_auc_mean"], mode="lines+markers", name="PR-AUC", line=dict(color="#3B82F6", width=2.2)))
        fig_cv.add_trace(go.Scatter(x=df_cv["num_features"], y=df_cv["cv_recall_mean"], mode="lines+markers", name="Recall", line=dict(color="#EA580C", width=2.2)))
        fig_cv.add_vline(x=fs_sum["optimal_num_features"], line_dash="dot", line_color="#16A34A", annotation_text=f"k={fs_sum['optimal_num_features']}")
        fig_cv.update_xaxes(title="Feature Count (k)", dtick=1)
        fig_cv.update_yaxes(title="5-Fold CV Score", range=[0.0, 0.85])
        _style_fig(fig_cv, height=430, title="Feature Count vs CV Performance")
        st.plotly_chart(fig_cv, use_container_width=True)

    with st.expander("View Statistical Selection & Redundancy Tables"):
        st.dataframe(df_fs[["statistical_rank", "feature", "statistical_test", "adjusted_p_value", "effect_size", "status", "reason"]], use_container_width=True, hide_index=True)
        st.dataframe(df_red[["feature_1", "feature_2", "primary_measure", "association_value", "redundancy_level"]], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 4. STATISTICAL RELATIONSHIP (OBJECTIVE 2)
# ---------------------------------------------------------------------------
def render_statistical_relationship() -> None:
    st.title("Statistical Relationship Analysis (Objective 2)")
    diag = _load_json(str(METRICS_DIR / "statistical_model_diagnostics.json"))
    df_assoc = _load_csv(str(TABLES_DIR / "statistical_association_table.csv"))
    df_vif = _load_csv(str(TABLES_DIR / "multicollinearity_vif.csv"))
    df_corr = pd.read_csv(TABLES_DIR / "spearman_correlation_matrix.csv", index_col=0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Training Sample", f"{diag['n_observations_train']:,}", "No test leakage")
    with c2:
        _kpi_card("Logit Converged", "Yes" if diag["converged"] else "No", f"AIC = {diag['aic']:.1f}", "#16A34A")
    with c3:
        _kpi_card("McFadden Pseudo-R²", f"{diag['pseudo_r2_mcfadden']:.4f}", f"LLR p = {diag['llr_p_value']:.2e}")
    with c4:
        _kpi_card("Max VIF", f"{diag['max_vif']:.2f}", "All VIF < 5.0")

    unique_rf = df_assoc["original_feature"].unique().tolist()
    rf_pick = st.selectbox("Inspect Risk Factor", options=unique_rf, index=unique_rf.index("age") if "age" in unique_rf else 0)
    for _, r in df_assoc[df_assoc["original_feature"] == rf_pick].iterrows():
        st.info(
            f"**{r['risk_factor']}** ({r['measurement_unit']}): Adjusted OR = **{r['odds_ratio']:.2f}** "
            f"(95% CI [{r['lower_ci']:.2f}, {r['upper_ci']:.2f}], BH adj. p = `{r['adjusted_p_value']:.4g}`). "
            f"{r['statistical_interpretation']}"
        )

    col_l, col_r = st.columns(2)
    with col_l:
        df_fp = df_assoc[df_assoc["reliable_estimate"]].sort_values("odds_ratio", ascending=True)
        fig_fp = go.Figure(
            go.Scatter(
                x=df_fp["odds_ratio"], y=df_fp["risk_factor"],
                error_x=dict(type="data", symmetric=False, array=(df_fp["upper_ci"] - df_fp["odds_ratio"]).tolist(), arrayminus=(df_fp["odds_ratio"] - df_fp["lower_ci"]).tolist(), color="#1E3A8A"),
                mode="markers",
                marker=dict(size=9, color=["#DC2626" if (r["adjusted_p_value"] < 0.05 and r["odds_ratio"] > 1) else ("#1E3A8A" if r["adjusted_p_value"] < 0.05 else "#94A3B8") for _, r in df_fp.iterrows()]),
                customdata=df_fp[["lower_ci", "upper_ci", "adjusted_p_value"]].to_numpy(),
                hovertemplate="<b>%{y}</b><br>OR: %{x:.2f} [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>adj. p: %{customdata[2]:.4g}<extra></extra>",
            )
        )
        fig_fp.add_vline(x=1.0, line_dash="dash", line_color="#475569")
        fig_fp.update_xaxes(type="log", title="Adjusted Odds Ratio (Log Scale)")
        _style_fig(fig_fp, height=490, title="Multivariable Adjusted Odds Ratios (95% CI)")
        st.plotly_chart(fig_fp, use_container_width=True)

    with col_r:
        fig_hm = px.imshow(df_corr.round(2), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        _style_fig(fig_hm, height=490, title="Spearman Correlation Heatmap")
        st.plotly_chart(fig_hm, use_container_width=True)

    with st.expander("View Full Association & VIF Tables"):
        st.dataframe(df_assoc[["risk_factor", "measurement_unit", "adjusted_p_value", "effect_size", "unadjusted_or", "odds_ratio", "lower_ci", "upper_ci", "association_direction"]], use_container_width=True, hide_index=True)
        st.dataframe(df_vif, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 5. ML CLASSIFICATION (Clearly shows Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC)
# ---------------------------------------------------------------------------
def render_ml_classification() -> None:
    st.title("Machine Learning Classification (Objective 3)")
    ml_sum = _load_json(str(METRICS_DIR / "ml_evaluation_summary.json"))
    df_comp = _load_csv(str(TABLES_DIR / "model_comparison_table.csv"))
    df_roc = _load_csv(str(TABLES_DIR / "roc_curve_points.csv"))
    df_cal = _load_csv(str(TABLES_DIR / "calibration_curve_points.csv"))

    tm = ml_sum["final_test_metrics_active"]
    st.markdown(
        f"**Final Selected Model:** `{ml_sum['final_algorithm']}` (`{ml_sum['num_selected_features']}` Selected Features, "
        f"Platt-Calibrated Threshold = `{ml_sum['classification_threshold']:.2f}`) — Selected on highest 5-fold training CV ROC-AUC (`{ml_sum['final_cv_roc_auc']:.4f}`)."
    )

    # Clear Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC Metric Cards right on screen
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        _kpi_card("Accuracy", f"{tm['accuracy']*100:.2f}%", "Untouched Test Set", "#2563EB")
    with m2:
        _kpi_card("Precision", f"{tm['precision']*100:.2f}%", "Positive Predictive Val.", "#2563EB")
    with m3:
        _kpi_card("Recall", f"{tm['recall']*100:.2f}%", "Sensitivity (CHD=1)", "#16A34A")
    with m4:
        _kpi_card("F1-Score", f"{tm['f1_score']*100:.2f}%", "Harmonic mean", "#7C3AED")
    with m5:
        _kpi_card("ROC-AUC", f"{tm['roc_auc']:.4f}", f"CV: {ml_sum['final_cv_roc_auc']:.4f}", "#0F2342")
    with m6:
        _kpi_card("PR-AUC", f"{tm['pr_auc']:.4f}", f"Brier: {ml_sum['brier_score_test_calibrated']:.4f}", "#EA580C")

    # Immediately visible clean comparison table across all models & feature sets
    st.subheader("All Models: Accuracy, Precision, Recall, F1-Score, ROC-AUC & PR-AUC")
    df_disp = df_comp[
        ["algorithm", "feature_set", "num_features", "cv_roc_auc_mean", "accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    ].copy()
    df_disp.columns = [
        "Algorithm", "Feature Set", "Features", "CV ROC-AUC", "Accuracy", "Precision", "Recall", "F1-Score", "Test ROC-AUC", "Test PR-AUC"
    ]
    st.dataframe(df_disp, use_container_width=True, hide_index=True)

    col_l, col_r = st.columns(2)
    with col_l:
        df_opt = df_comp[df_comp["feature_set"] == "Selected Features (Optimized)"]
        melted = df_opt.melt(
            id_vars=["algorithm"],
            value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"],
            var_name="Metric",
            value_name="Score",
        )
        fig_m = px.bar(
            melted, x="Metric", y="Score", color="algorithm", barmode="group", text_auto=".2f",
            color_discrete_sequence=["#1E3A8A", "#3B82F6", "#16A34A"],
        )
        fig_m.update_yaxes(range=[0.0, 0.90])
        _style_fig(fig_m, height=370, title="Optimized Models: Accuracy, Precision, Recall, F1 & AUC")
        st.plotly_chart(fig_m, use_container_width=True)

    with col_r:
        fig_roc = px.line(
            df_roc, x="fpr", y="tpr", color="model", hover_data=["auc"],
            color_discrete_sequence=["#1E3A8A", "#3B82F6", "#16A34A", "#94A3B8"],
            labels={"fpr": "False Positive Rate", "tpr": "True Positive Rate"},
        )
        fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#94A3B8"))
        _style_fig(fig_roc, height=370, title="Untouched Test ROC Curves (n = 848)")
        st.plotly_chart(fig_roc, use_container_width=True)

    with st.expander("View Confusion Matrix & Calibration Curve"):
        c_cm, c_cal = st.columns(2)
        with c_cm:
            cm = np.array(ml_sum["confusion_matrix_test"])
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm, x=["Pred: 0", "Pred: 1"], y=["Actual: 0", "Actual: 1"],
                    text=[[str(cm[0,0]), str(cm[0,1])], [str(cm[1,0]), str(cm[1,1])]],
                    texttemplate="%{text}", colorscale="Blues",
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            _style_fig(fig_cm, height=320, title=f"Test Confusion Matrix (Threshold = {ml_sum['classification_threshold']:.2f})")
            st.plotly_chart(fig_cm, use_container_width=True)
        with c_cal:
            fig_cal = px.line(
                df_cal, x="mean_predicted_prob", y="fraction_of_positives", color="curve_type", markers=True,
                color_discrete_sequence=["#EA580C", "#1E3A8A"],
            )
            fig_cal.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#94A3B8"))
            _style_fig(fig_cal, height=320, title="Probability Calibration Curve")
            st.plotly_chart(fig_cal, use_container_width=True)


# ---------------------------------------------------------------------------
# 6. EXPLAINABLE AI
# ---------------------------------------------------------------------------
def render_explainable_ai() -> None:
    st.title("Explainable AI — SHAP Analysis (Objective 4)")
    shap_sum = _load_json(str(METRICS_DIR / "explainability_summary.json"))
    df_rank = _load_csv(str(TABLES_DIR / "shap_vs_statistical_ranking.csv"))
    df_contrib = _load_csv(str(TABLES_DIR / "shap_test_contributions.csv"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Explained Model", shap_sum["algorithm"], shap_sum["explainer_type"])
    with c2:
        _kpi_card("Output Scale", "Log-Odds", f"Base E[f(X)] = {shap_sum['base_value']:.3f}")
    with c3:
        _kpi_card("Top Driver", shap_sum["top_features_by_shap"][0], ", ".join(shap_sum["top_features_by_shap"][1:3]), "#DC2626")
    with c4:
        _kpi_card("Stat vs SHAP Corr", f"{shap_sum['stat_vs_shap_rank_spearman']:.3f}", f"{shap_sum['num_explained_samples']} test cases", "#16A34A")

    st.caption(shap_sum["calibration_alignment_note"])

    col_l, col_r = st.columns(2)
    with col_l:
        fig_bar = px.bar(
            df_rank.sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap", y="feature", orientation="h", text_auto=".3f",
            color_discrete_sequence=["#1E3A8A"],
            labels={"mean_abs_shap": "Mean |SHAP Value| (Log-Odds)", "feature": ""},
        )
        _style_fig(fig_bar, height=430, title="Global SHAP Feature Importance")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        order = df_rank.sort_values("mean_abs_shap", ascending=True)["feature"].tolist()
        rng = np.random.default_rng(42)
        feat_to_y = {f: idx for idx, f in enumerate(order)}
        y_vals = df_contrib["feature"].map(feat_to_y).to_numpy() + rng.uniform(-0.24, 0.24, size=len(df_contrib))
        fig_bee = go.Figure(
            go.Scattergl(
                x=df_contrib["shap_value"], y=y_vals, mode="markers",
                marker=dict(
                    size=5.5, opacity=0.72, color=df_contrib["normalized_value"],
                    colorscale=[[0.0, "#2563EB"], [0.5, "#7C3AED"], [1.0, "#DC2626"]],
                    colorbar=dict(title="Value", tickvals=[0, 1], ticktext=["Low", "High"]),
                ),
                customdata=df_contrib[["feature", "feature_value", "shap_value"]].to_numpy(),
                hovertemplate="<b>%{customdata[0]}</b><br>Value: %{customdata[1]:.2f}<br>SHAP: %{customdata[2]:+.4f}<extra></extra>",
            )
        )
        fig_bee.add_vline(x=0.0, line_dash="dash", line_color="#64748B")
        fig_bee.update_yaxes(tickvals=list(range(len(order))), ticktext=order, title="")
        fig_bee.update_xaxes(title="SHAP Value (Log-Odds Impact)")
        _style_fig(fig_bee, height=430, title="SHAP Beeswarm Summary (848 Test Cases)")
        st.plotly_chart(fig_bee, use_container_width=True)

    with st.expander("View Statistical Rank vs SHAP Rank Table"):
        st.dataframe(df_rank[["shap_rank", "statistical_rank", "feature", "mean_abs_shap", "direction_explanation"]], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 7. RISK PREDICTION
# ---------------------------------------------------------------------------
def render_risk_prediction() -> None:
    st.title("10-Year CHD Risk Prediction")
    st.markdown(
        '<div class="disclaimer-bar"><strong>Academic Research Disclaimer:</strong> Prototype trained on the Framingham Heart Study dataset. Not a clinically validated medical diagnosis or risk assessment system.</div>',
        unsafe_allow_html=True,
    )

    artifacts = _load_models(str(MODELS_DIR))
    ml_sum = _load_json(str(METRICS_DIR / "ml_evaluation_summary.json"))
    bundle = artifacts["bundle"]
    selected_features: list[str] = bundle["selected_features"]
    train_defaults: dict[str, float] = bundle["train_defaults"]

    def _apply_profile(profile_dict: dict[str, float]) -> None:
        for feat in selected_features:
            key = f"pred_input_{feat}"
            val = profile_dict.get(feat, train_defaults.get(feat, FEATURE_METADATA[feat]["default"]))
            if feat in BINARY_FEATURES or feat in MULTICLASS_CATEGORICAL_FEATURES:
                st.session_state[key] = int(round(val))
            elif feat in ("age", "cigsPerDay", "totChol", "sysBP", "diaBP", "heartRate", "glucose"):
                st.session_state[key] = float(round(val, 0))
            else:
                st.session_state[key] = float(round(val, 2))

    def _reset_inputs() -> None:
        _apply_profile(train_defaults)
        st.session_state.pop("last_prediction_result", None)

    for feat in selected_features:
        if f"pred_input_{feat}" not in st.session_state:
            _reset_inputs()
            break

    p_cols = st.columns(len(SAMPLE_PROFILES) + 1)
    for idx, (prof_name, prof_vals) in enumerate(SAMPLE_PROFILES.items()):
        with p_cols[idx]:
            if st.button(prof_name, use_container_width=True):
                _apply_profile(prof_vals)
                st.session_state["last_prediction_result"] = predict_chd_risk(
                    {f: st.session_state[f"pred_input_{f}"] for f in selected_features},
                    artifacts,
                    generate_plot=False,
                )
                st.rerun()
    with p_cols[-1]:
        st.button("Reset Defaults", on_click=_reset_inputs, use_container_width=True)

    cols = st.columns(3)
    user_inputs: dict[str, Any] = {}
    for idx, feat in enumerate(selected_features):
        meta = FEATURE_METADATA[feat]
        key = f"pred_input_{feat}"
        with cols[idx % 3]:
            if feat in BINARY_FEATURES or feat in MULTICLASS_CATEGORICAL_FEATURES:
                options = list(meta["options"].keys())
                user_inputs[feat] = st.selectbox(
                    label=f"{meta['label']} [{feat}]",
                    options=options,
                    format_func=lambda opt, m=meta: m["options"][opt],
                    key=key,
                )
            else:
                user_inputs[feat] = st.number_input(
                    label=f"{meta['label']} ({meta['unit']})",
                    min_value=float(meta["min"]),
                    max_value=float(meta["max"]),
                    step=float(meta.get("step", 1.0)),
                    key=key,
                )

    b1, b2, _ = st.columns([1.2, 1.0, 3.8])
    with b1:
        predict_clicked = st.button("Predict", type="primary", use_container_width=True)
    with b2:
        st.button("Reset", on_click=_reset_inputs, use_container_width=True)

    if predict_clicked:
        try:
            st.session_state["last_prediction_result"] = predict_chd_risk(user_inputs, artifacts, generate_plot=False)
        except ValueError as err:
            st.error(f"Input Validation Error: {err}")
            st.session_state.pop("last_prediction_result", None)
        except Exception as err:
            st.error(f"Prediction Error: {err}")
            st.session_state.pop("last_prediction_result", None)

    result = st.session_state.get("last_prediction_result")
    if result is not None:
        is_pos = result["predicted_class"] == 1
        banner_cls = "pred-pos" if is_pos else "pred-neg"
        st.markdown(
            f"""
            <div class="pred-banner {banner_cls}">
                <div style="font-size:0.8rem;text-transform:uppercase;font-weight:700;">{result['algorithm']} · Threshold = {result['threshold']:.2f}</div>
                <div style="font-size:1.45rem;font-weight:800;margin:0.15rem 0;">{result['predicted_label']} — {result['probability_pct']:.2f}% Probability</div>
                <div style="font-size:0.86rem;">Calibrated Probability: <strong>{result['probability']:.4f}</strong> · Uncalibrated Base: <strong>{result['uncalibrated_probability']:.4f}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Validated Model Accuracy, Precision, Recall, F1, ROC-AUC Strip
        tm = ml_sum["final_test_metrics_active"]
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            _kpi_card("Test Accuracy", f"{tm['accuracy']*100:.2f}%", "n = 848 test set")
        with k2:
            _kpi_card("Test Precision", f"{tm['precision']*100:.2f}%", f"Threshold = {result['threshold']:.2f}")
        with k3:
            _kpi_card("Test Recall", f"{tm['recall']*100:.2f}%", "Sensitivity", "#16A34A")
        with k4:
            _kpi_card("Test F1-Score", f"{tm['f1_score']*100:.2f}%", "Balanced metric", "#7C3AED")
        with k5:
            _kpi_card("ROC-AUC", f"{tm['roc_auc']:.4f}", f"CV: {ml_sum['final_cv_roc_auc']:.4f}", "#0F2342")

        col_g, col_wf = st.columns([0.9, 1.4])
        with col_g:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result["probability_pct"],
                    number={"suffix": "%", "font": {"size": 38, "color": "#0F2342"}},
                    title={"text": "10-Year CHD Probability", "font": {"size": 14, "color": "#0F2342"}},
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%"},
                        "bar": {"color": "#DC2626" if is_pos else "#2563EB", "thickness": 0.32},
                        "bgcolor": "#F1F5F9",
                        "threshold": {"line": {"color": "#0F2342", "width": 4}, "thickness": 0.8, "value": result["threshold"] * 100.0},
                    },
                )
            )
            _style_fig(fig_gauge, height=340)
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_wf:
            contribs_sorted = sorted(result["contributions"], key=lambda c: c["abs_shap"], reverse=True)
            base_val = float(result["shap_base_value"])
            wf_labels = ["Base E[f(X)]"] + [f"{c['feature']}={c['value']:g}" for c in contribs_sorted] + ["Log-Odds f(x)"]
            wf_measures = ["absolute"] + ["relative"] * len(contribs_sorted) + ["total"]
            wf_values = [base_val] + [c["shap_value"] for c in contribs_sorted] + [0.0]
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=wf_measures,
                    x=wf_labels,
                    y=wf_values,
                    text=[f"{v:+.2f}" for v in wf_values[:-1]] + [f"{base_val + sum(c['shap_value'] for c in contribs_sorted):+.2f}"],
                    textposition="outside",
                    increasing={"marker": {"color": "#DC2626"}},
                    decreasing={"marker": {"color": "#2563EB"}},
                    totals={"marker": {"color": "#0F2342"}},
                )
            )
            fig_wf.update_xaxes(tickangle=-30)
            fig_wf.update_yaxes(title="Log-Odds")
            _style_fig(fig_wf, height=340, title="SHAP Waterfall Explanation (Log-Odds)")
            st.plotly_chart(fig_wf, use_container_width=True)

        st.info(f"**Explanation ({result['shap_scale']}):** {result['explanation_text']}")


def main() -> None:
    st.set_page_config(page_title="Heart Disease Prediction · Research Platform", layout="wide", initial_sidebar_state="expanded")
    _apply_custom_styling()

    ready, missing = _check_artifacts_ready()
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"

    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-icon">💓</div>
                <div>
                    <div class="sb-title">Heart Disease<br>Prediction</div>
                    <div class="sb-sub">Research Platform</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for label, icon in NAV_ITEMS:
            is_active = st.session_state["active_page"] == label
            if st.button(
                f"{icon}  {label}",
                key=f"nav_{label}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = label
                st.rerun()

        st.markdown(
            """
            <div class="sb-session">
                🎓 Academic Session<br>2024 – 28
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not ready:
        st.error("Required trained models or results are missing. Run `python main.py` first.")
        st.code("\n".join(missing))
        return

    page = st.session_state["active_page"]
    if page == "Home":
        render_home()
    elif page == "Dataset Overview":
        render_dataset_overview()
    elif page == "Risk Factor Analysis":
        render_risk_factor_analysis()
    elif page == "Statistical Relationship":
        render_statistical_relationship()
    elif page == "ML Classification":
        render_ml_classification()
    elif page == "Explainable AI":
        render_explainable_ai()
    elif page == "Risk Prediction":
        render_risk_prediction()


if __name__ == "__main__":
    main()
