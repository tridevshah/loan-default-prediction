import html
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import loan_pipeline as lp

st.set_page_config(
    page_title="Credit Risk & Loan Default Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Executive Navy, Royal Blue & Slate Palette
NAVY = "#0F172A"
NAVY_MID = "#1E293B"
BLUE = "#1D4ED8"
BLUE_LIGHT = "#EFF6FF"
SLATE = "#475569"
MUTED = "#64748B"
BORDER = "#E2E8F0"
BG = "#F8FAFC"
WHITE = "#FFFFFF"
SUCCESS = "#059669"
SUCCESS_BG = "#ECFDF5"
WARN = "#D97706"
WARN_BG = "#FFFBEB"
RISK = "#DC2626"
RISK_BG = "#FEF2F2"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp, .stApp p, .stApp li, .stApp label, .stApp input, h1, h2, h3, h4 {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}}
.stApp {{
    background-color: {BG};
    color: {NAVY};
}}
.block-container {{
    max-width: 1180px;
    padding-top: 1.8rem;
    padding-bottom: 4rem;
}}
[data-testid="stHeader"] {{
    background: transparent;
}}
footer {{
    visibility: hidden;
}}

/* Executive Navy Sidebar */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, {NAVY_MID} 100%) !important;
    border-right: 1px solid #1E293B;
}}
[data-testid="stSidebar"] * {{
    color: #F8FAFC !important;
}}
[data-testid="stSidebar"] .stRadio > div {{
    gap: 0.35rem;
}}
[data-testid="stSidebar"] .stRadio label {{
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    padding: 0.55rem 0.85rem;
    transition: all 0.15s ease;
}}
[data-testid="stSidebar"] .stRadio label:hover {{
    background: rgba(37, 99, 235, 0.25);
    border-color: rgba(96, 165, 250, 0.45);
}}

/* Hero Banner */
.hero-banner {{
    background: linear-gradient(135deg, {NAVY} 0%, #1E3A8A 100%);
    color: {WHITE};
    padding: 1.75rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.4rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.16);
}}
.hero-tag {{
    display: inline-block;
    background: rgba(59, 130, 246, 0.25);
    border: 1px solid rgba(147, 197, 253, 0.35);
    color: #DBEAFE;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}}
.hero-title {{
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.4rem 0;
    color: {WHITE};
}}
.hero-sub {{
    font-size: 0.98rem;
    color: #CBD5E1;
    margin: 0;
    max-width: 48rem;
    line-height: 1.55;
}}

/* Dashboard Cards */
.dash-card {{
    background: {WHITE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}}
.kpi-card {{
    background: {WHITE};
    border: 1px solid {BORDER};
    border-top: 3px solid {BLUE};
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}}
.kpi-label {{
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {MUTED};
    margin-bottom: 0.35rem;
}}
.kpi-value {{
    font-size: 1.75rem;
    font-weight: 800;
    color: {NAVY};
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}}
.kpi-sub {{
    font-size: 0.82rem;
    color: {SLATE};
    margin-top: 0.3rem;
}}

/* Section Headings */
.sec-title {{
    font-size: 1.15rem;
    font-weight: 700;
    color: {NAVY};
    margin: 0 0 0.25rem 0;
}}
.sec-sub {{
    font-size: 0.88rem;
    color: {MUTED};
    margin: 0 0 1rem 0;
    line-height: 1.5;
}}

/* Risk Gauge & Badges */
.risk-pill {{
    display: inline-block;
    font-size: 0.8rem;
    font-weight: 700;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}}
.meter-track {{
    width: 100%;
    height: 14px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.75rem 0 0.45rem 0;
}}
.meter-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}}

/* Horizontal Bars */
.hb {{
    display: grid;
    grid-template-columns: minmax(150px, 230px) 1fr 78px;
    align-items: center;
    gap: 0.85rem;
    padding: 0.36rem 0;
    font-size: 0.9rem;
}}
.hb-label {{
    color: {NAVY};
    font-weight: 500;
}}
.hb .track {{
    display: block;
    background: #E2E8F0;
    height: 9px;
    border-radius: 999px;
    overflow: hidden;
}}
.hb .track i {{
    display: block;
    height: 9px;
    border-radius: 999px;
}}
.hb .val {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    color: {SLATE};
}}

/* Executive Tables */
.stApp table.exec-table {{
    border-collapse: collapse !important;
    width: 100%;
    margin: 0.4rem 0;
    font-size: 0.92rem;
    font-variant-numeric: tabular-nums;
}}
.stApp table.exec-table th {{
    background: #F1F5F9;
    color: {SLATE};
    font-weight: 700;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 0.65rem 0.85rem;
    border-bottom: 2px solid {BORDER} !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    text-align: right;
}}
.stApp table.exec-table td {{
    padding: 0.7rem 0.85rem;
    border-bottom: 1px solid {BORDER} !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    text-align: right;
    color: {NAVY};
}}
.stApp table.exec-table th:first-child,
.stApp table.exec-table td:first-child {{
    text-align: left;
    font-weight: 600;
}}
.stApp table.exec-table tr.hl td {{
    background: {BLUE_LIGHT};
    color: {BLUE};
    font-weight: 700;
}}

/* Confusion Matrix Grid */
.cm-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
    margin-top: 0.5rem;
}}
.cm-cell {{
    border-radius: 10px;
    padding: 1rem;
    border: 1px solid {BORDER};
}}
.cm-tag {{
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.cm-num {{
    font-size: 1.55rem;
    font-weight: 800;
    margin: 0.2rem 0;
    font-variant-numeric: tabular-nums;
}}
.cm-desc {{
    font-size: 0.8rem;
    color: {SLATE};
}}
</style>
"""

NICE = {
    "dtir1": "Debt-to-Income Ratio (DTI)",
    "lump_sum_payment": "Lump-Sum Payment",
    "Neg_ammortization": "Negative Amortization",
    "interest_only": "Interest-Only Option",
    "loan_to_income_ratio": "Loan-to-Income Ratio",
    "property_to_income_ratio": "Property-to-Income Ratio",
    "property_to_loan_ratio": "Property-to-Loan Ratio",
    "income": "Annual / Recorded Income",
    "LTV": "Loan-to-Value (LTV)",
    "Credit_Score": "Credit Score",
    "loan_amount": "Loan Amount",
    "property_value": "Property Value",
    "term": "Loan Term (Months)",
    "age": "Applicant Age Bracket",
    "total_units": "Property Units",
    "submission_of_application": "Direct Institution Submission",
    "Credit_Worthiness": "Credit Worthiness Class",
    "approv_in_adv": "Pre-Approval Status",
    "business_or_commercial": "Business / Commercial Purpose",
    "open_credit": "Open Credit Line",
    "construction_type": "Construction Type",
    "loan_limit": "Loan Limit Class",
    "co-applicant_credit_type": "Co-Applicant Credit Bureau",
    "type2": "Loan Type 2",
    "type3": "Loan Type 3",
    "p2": "Purpose: p2",
    "p3": "Purpose: p3",
    "p4": "Purpose: p4",
    "pr": "Occupancy: Primary",
    "sr": "Occupancy: Secondary",
    "CRIF": "Bureau: CRIF",
    "EXP": "Bureau: EXP",
    "Joint": "Joint Applicants",
    "Male": "Male Applicant",
    "Sex Not Available": "Sex Not Available",
    "North-East": "Region: North-East",
    "central": "Region: Central",
    "south": "Region: South",
}

YESNO = {
    "approv_in_adv": ("Pre-approved in advance", {"No": "nopre", "Yes": "pre"}),
    "business_or_commercial": ("Business or commercial loan", {"No": "nob/c", "Yes": "b/c"}),
    "open_credit": ("Open credit line", {"No": "nopc", "Yes": "opc"}),
    "Neg_ammortization": ("Negative amortization", {"No": "not_neg", "Yes": "neg_amm"}),
    "interest_only": ("Interest-only payments", {"No": "not_int", "Yes": "int_only"}),
    "lump_sum_payment": ("Lump-sum payment", {"No": "not_lpsm", "Yes": "lpsm"}),
    "construction_type": ("Construction type", {"Site-built": "sb", "Manufactured home": "mh"}),
    "loan_limit": ("Loan limit class", {"Conforming": "cf", "Non-conforming": "ncf"}),
    "submission_of_application": ("Application channel", {"Direct to institution": "to_inst", "Indirect / broker": "not_inst"}),
    "Credit_Worthiness": ("Credit worthiness tier", {"Tier l1": "l1", "Tier l2": "l2"}),
    "co-applicant_credit_type": ("Co-applicant credit bureau", {"CIB": "CIB", "EXP": "EXP"}),
}

CATEGORY_LABELS = {
    "Gender": "Applicant gender",
    "loan_type": "Loan type",
    "loan_purpose": "Loan purpose",
    "occupancy_type": "Occupancy type",
    "credit_type": "Primary credit bureau",
    "Region": "Geographic region",
    "age": "Applicant age bracket",
    "total_units": "Number of units",
}

FIELD_NAMES = {
    **{k: v[0] for k, v in YESNO.items()},
    **CATEGORY_LABELS,
    "loan_amount": "Loan amount",
    "property_value": "Property value",
    "income": "Income",
    "Credit_Score": "Credit score",
    "dtir1": "Debt-to-income ratio",
    "term": "Loan term",
}


def nice(name: str) -> str:
    return NICE.get(name, name.replace("_", " ").title())


def _h(text) -> str:
    return html.escape(str(text), quote=False).replace("$", "&#36;")


def hero(tag: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-tag">{_h(tag)}</div>
            <div class="hero-title">{_h(title)}</div>
            <p class="hero-sub">{_h(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str, accent: str = BLUE):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color:{accent};">
            <div class="kpi-label">{_h(label)}</div>
            <div class="kpi-value">{_h(value)}</div>
            <div class="kpi-sub">{_h(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def exec_table(header, rows, highlight=None):
    head = "".join(f"<th>{_h(c)}</th>" for c in header)
    body = ""
    for i, r in enumerate(rows):
        cls = ' class="hl"' if i == highlight else ""
        body += f"<tr{cls}>" + "".join(f"<td>{_h(c)}</td>" for c in r) + "</tr>"
    st.markdown(
        f'<table class="exec-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
        unsafe_allow_html=True,
    )


def hbars(rows, signed=False):
    peak = max((abs(v) for _, v in rows), default=0) or 1
    out = ""
    for label, v in rows:
        color = (RISK if v > 0 else BLUE) if signed else BLUE
        text = f"{v:+.1f} pts" if signed else f"{v:.1%}"
        width = min(abs(v) / peak * 100, 100)
        out += (
            f'<div class="hb">'
            f'<span class="hb-label">{_h(label)}</span>'
            f'<span class="track"><i style="width:{width:.1f}%;background:{color}"></i></span>'
            f'<span class="val">{_h(text)}</span>'
            f'</div>'
        )
    st.markdown(out, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading credit risk model...")
def load():
    if not (lp.MODEL_PATH.exists() and lp.REPORT_PATH.exists()):
        return None, None
    return joblib.load(lp.MODEL_PATH), json.loads(lp.REPORT_PATH.read_text(encoding="utf-8"))


def build_raw(v: dict) -> dict:
    raw = dict(v)
    raw["LTV"] = raw["loan_amount"] / max(raw["property_value"], 1) * 100
    return raw


def default_probability(art, values: dict) -> float:
    X, _ = lp.preprocess(pd.DataFrame([build_raw(values)]), art["state"])
    if art["scaler"] is not None:
        X = pd.DataFrame(art["scaler"].transform(X), columns=X.columns)
    p = float(art["model"].predict_proba(X)[0, 1])
    if art.get("prior"):
        odds = p / max(1 - p, 1e-9) * art["prior"] / (1 - art["prior"])
        p = odds / (1 + odds)
    return p


# ------------------------------------------------------------------ Page 1: Executive Overview
def page_overview(art, rep):
    f = rep["final"]
    m = f["metrics"]
    hero(
        "Credit Risk Intelligence · Leakage-Controlled Pipeline",
        "Loan Default Prediction Dashboard",
        "End-to-end credit underwriting analytics powered by a leakage-audited Gradient Boosting classifier "
        "trained exclusively on complete pre-approval borrower records.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Raw Dataset Audited", f"{rep['n_rows_total']:,}", "Kaggle Loan Default records", NAVY)
    with c2:
        kpi_card("Clean Complete Cases", f"{rep['n_rows_used']:,}", "Zero imputed leakage flags", BLUE)
    with c3:
        kpi_card("Champion ROC-AUC", f"{m['ROC-AUC']:.3f}", f"{f['name']} (holdout test)", SUCCESS)
    with c4:
        kpi_card("Portfolio Default Rate", f"{rep['base_rate']:.1%}", f"Across {rep['n_test']:,} test loans", WARN)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="sec-title">Executive Summary & Risk Governance</div>
                <p class="sec-sub">Key architectural safeguards implemented to ensure realistic underwriting scores.</p>
                <ul style="color:{NAVY}; font-size:0.93rem; line-height:1.65; padding-left:1.2rem; margin-bottom:0;">
                    <li><b>Post-Approval Leakage Removed:</b> Dropped <code>rate_of_interest</code>, <code>Interest_rate_spread</code>, and <code>Upfront_charges</code>, which were recorded only after loan approval and artificially inflated accuracy to 99.99%.</li>
                    <li><b>Missingness-Flag Leakage Eliminated:</b> Audited 28,144 incomplete records where blank <code>property_value</code> or <code>dtir1</code> acted as a proxy for default; trained strictly on complete applications.</li>
                    <li><b>Domain Ratio Engineering:</b> Added <code>loan_to_income_ratio</code>, <code>property_to_income_ratio</code>, and <code>property_to_loan_ratio</code> inside a leak-free train/test split.</li>
                    <li><b>Interactive Underwriting Simulator:</b> Use <b>Loan Risk Assessment</b> in the sidebar to stress-test borrower profiles and inspect feature-level risk drivers.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            '<div class="dash-card"><div class="sec-title">Top Predictive Risk Drivers</div>'
            '<p class="sec-sub">Relative split importance in the deployed Gradient Boosting model.</p>',
            unsafe_allow_html=True,
        )
        hbars([(nice(n), float(v)) for n, v in f["importance"][:7]])
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="dash-card"><div class="sec-title">Model Benchmark Snapshot</div>'
        '<p class="sec-sub">Stratified 70/30 holdout comparison across five supervised classifiers.</p>',
        unsafe_allow_html=True,
    )
    exec_table(
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        [
            [
                r["Model"],
                f"{r['Accuracy']:.1%}",
                f"{r['Precision']:.1%}",
                f"{r['Recall']:.1%}",
                f"{r['F1']:.3f}",
                f"{r['ROC-AUC']:.3f}",
            ]
            for r in rep["comparison"]
        ],
        highlight=0,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ Page 2: Loan Risk Assessment
def page_predict(art, rep):
    inp = rep["inputs"]
    hero(
        "Interactive Underwriting Simulator",
        "Loan Risk Assessment",
        "Adjust borrower financials, loan structure, and property collateral below. Every control defaults to the "
        "dataset median or mode so you can isolate individual risk factors.",
    )

    result_box = st.container()
    values = {}

    def money(key, label, step):
        r = inp["ranges"][key]
        lo, hi = int(r["min"]), int(r["max"])
        values[key] = st.number_input(
            label, lo, hi, int(np.clip(round(inp["defaults"][key]), lo, hi)), step, key=f"in_{key}"
        )

    def slider(key, label, step=1):
        r = inp["ranges"][key]
        lo, hi = int(r["min"]), int(r["max"])
        values[key] = st.slider(
            label, lo, hi, int(np.clip(round(inp["defaults"][key]), lo, hi)), step, key=f"in_{key}"
        )

    def choice(key):
        if key in YESNO:
            label, mapping = YESNO[key]
            labels = list(mapping)
            current = next((l for l, code in mapping.items() if code == inp["defaults"][key]), labels[0])
            values[key] = mapping[st.selectbox(label, labels, index=labels.index(current), key=f"in_{key}")]
        else:
            options = inp["categories"][key]
            values[key] = st.selectbox(
                CATEGORY_LABELS[key], options, index=options.index(inp["defaults"][key]), key=f"in_{key}"
            )

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### 1. Borrower Profile")
            choice("age")
            money("income", "Recorded Income (USD)", 100)
            slider("Credit_Score", "Credit Score")
            slider("dtir1", "Debt-to-Income Ratio (%)")
    with c2:
        with st.container(border=True):
            st.markdown("#### 2. Loan Structure")
            money("loan_amount", "Loan Amount (USD)", 5000)
            slider("term", "Loan Term (Months)", 12)
            choice("loan_purpose")
            choice("Neg_ammortization")
            choice("lump_sum_payment")
            choice("interest_only")
    with c3:
        with st.container(border=True):
            st.markdown("#### 3. Property & Collateral")
            money("property_value", "Property Value (USD)", 10000)
            choice("occupancy_type")
            choice("total_units")
            choice("construction_type")
            ltv_live = values["loan_amount"] / max(values["property_value"], 1) * 100
            st.caption(f"Calculated Loan-to-Value (LTV): **{ltv_live:.1f}%**")

    with st.expander("Additional Underwriting & Bureau Attributes (Defaulted to Portfolio Mode)"):
        e1, e2, e3 = st.columns(3)
        with e1:
            choice("Gender")
            choice("loan_limit")
            choice("loan_type")
            choice("Credit_Worthiness")
        with e2:
            choice("open_credit")
            choice("business_or_commercial")
            choice("approv_in_adv")
            choice("credit_type")
        with e3:
            choice("co-applicant_credit_type")
            choice("submission_of_application")
            choice("Region")

    p = default_probability(art, values)
    ltv = values["loan_amount"] / max(values["property_value"], 1) * 100
    lti = values["loan_amount"] / max(values["income"], 1)
    pti = values["property_value"] / max(values["income"], 1)

    if p < 0.15:
        tier, pill_fg, pill_bg, bar_color = "Low Default Risk", SUCCESS, SUCCESS_BG, SUCCESS
    elif p < 0.35:
        tier, pill_fg, pill_bg, bar_color = "Moderate Default Risk", WARN, WARN_BG, WARN
    else:
        tier, pill_fg, pill_bg, bar_color = "Elevated Default Risk", RISK, RISK_BG, RISK

    drivers = []
    for key in FIELD_NAMES:
        if values[key] == inp["defaults"][key] or (
            key in inp["ranges"] and round(inp["defaults"][key]) == values[key]
        ):
            continue
        typical = {**values, key: inp["defaults"][key]}
        drivers.append((FIELD_NAMES[key], (p - default_probability(art, typical)) * 100))
    drivers = sorted([d for d in drivers if abs(d[1]) >= 0.05], key=lambda d: -abs(d[1]))[:6]

    with result_box:
        st.markdown('<div class="dash-card">', unsafe_allow_html=True)
        top_l, top_r = st.columns([1.3, 1])
        with top_l:
            st.markdown(
                f"""
                <span class="risk-pill" style="color:{pill_fg}; background:{pill_bg};">{_h(tier)}</span>
                <div style="font-size:2.25rem; font-weight:800; color:{NAVY}; margin-top:0.45rem; line-height:1.1;">
                    {p:.1%} <span style="font-size:1rem; font-weight:500; color:{SLATE};">estimated default probability</span>
                </div>
                <div class="meter-track">
                    <div class="meter-fill" style="width:{min(p * 100, 100):.1f}%; background:{bar_color};"></div>
                </div>
                <div style="font-size:0.86rem; color:{MUTED};">
                    Portfolio baseline default rate: <b>{rep['base_rate']:.1%}</b> · Approximately <b>{int(round(p * 100))} in 100</b> applications with this profile default.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_r:
            r1, r2, r3 = st.columns(3)
            with r1:
                kpi_card("Live LTV", f"{ltv:.1f}%", "Loan / Property", BLUE)
            with r2:
                kpi_card("Loan / Income", f"{lti:.2f}x", "Leverage ratio", NAVY)
            with r3:
                kpi_card("Prop / Income", f"{pti:.2f}x", "Asset coverage", SLATE)

        if drivers:
            st.markdown("<hr style='margin:1rem 0; border-color:#E2E8F0;'>", unsafe_allow_html=True)
            st.markdown(
                '<div class="sec-title" style="font-size:1rem;">Sensitivity Drivers vs. Typical Borrower</div>'
                '<p class="sec-sub" style="margin-bottom:0.5rem;">Percentage-point shift caused by each modified field (red increases risk; blue lowers risk).</p>',
                unsafe_allow_html=True,
            )
            hbars(drivers, signed=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ Page 3: Model Performance
def page_performance(art, rep):
    f = rep["final"]
    m = f["metrics"]
    (tn, fp), (fn, tp) = f["confusion"]
    total_cm = max(tn + fp + fn + tp, 1)

    hero(
        "Holdout Validation & Diagnostics",
        "Model Performance & Benchmarking",
        f"Evaluated on {rep['n_test']:,} unseen test applications (stratified 30% holdout). Because {rep['base_rate']:.1%} "
        "of loans default, ROC-AUC, Precision, and Recall provide far stronger signal than raw accuracy.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("ROC-AUC Score", f"{m['ROC-AUC']:.3f}", "Ranking discrimination", BLUE)
    with c2:
        kpi_card("Precision (Default)", f"{m['Precision']:.1%}", "Flagged loans that default", SUCCESS)
    with c3:
        kpi_card("Recall (Default)", f"{m['Recall']:.1%}", "Actual defaults captured", WARN)
    with c4:
        kpi_card("F1-Score / Accuracy", f"{m['F1']:.3f}", f"Overall accuracy: {m['Accuracy']:.1%}", NAVY)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="dash-card"><div class="sec-title">Classifier Comparison (Same Clean Dataset)</div>'
        '<p class="sec-sub">Sorted by ROC-AUC. Gradient Boosting is deployed with tuned hyperparameters from RandomizedSearchCV.</p>',
        unsafe_allow_html=True,
    )
    exec_table(
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        [
            [
                r["Model"],
                f"{r['Accuracy']:.1%}",
                f"{r['Precision']:.1%}",
                f"{r['Recall']:.1%}",
                f"{r['F1']:.3f}",
                f"{r['ROC-AUC']:.3f}",
            ]
            for r in rep["comparison"]
        ],
        highlight=0,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    col_cm, col_imp = st.columns([1, 1.15])
    with col_cm:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="sec-title">Confusion Matrix (50% Threshold)</div>
                <p class="sec-sub">Classification breakdown across {total_cm:,} holdout test loans.</p>
                <div class="cm-grid">
                    <div class="cm-cell" style="background:{SUCCESS_BG}; border-color:#A7F3D0;">
                        <div class="cm-tag" style="color:{SUCCESS};">True Negative (TN)</div>
                        <div class="cm-num" style="color:{NAVY};">{tn:,}</div>
                        <div class="cm-desc">{tn / total_cm:.1%} · Correctly cleared</div>
                    </div>
                    <div class="cm-cell" style="background:{WARN_BG}; border-color:#FDE68A;">
                        <div class="cm-tag" style="color:{WARN};">False Positive (FP)</div>
                        <div class="cm-num" style="color:{NAVY};">{fp:,}</div>
                        <div class="cm-desc">{fp / total_cm:.1%} · False alarm</div>
                    </div>
                    <div class="cm-cell" style="background:{RISK_BG}; border-color:#FECACA;">
                        <div class="cm-tag" style="color:{RISK};">False Negative (FN)</div>
                        <div class="cm-num" style="color:{NAVY};">{fn:,}</div>
                        <div class="cm-desc">{fn / total_cm:.1%} · Missed default</div>
                    </div>
                    <div class="cm-cell" style="background:{BLUE_LIGHT}; border-color:#BFDBFE;">
                        <div class="cm-tag" style="color:{BLUE};">True Positive (TP)</div>
                        <div class="cm-num" style="color:{NAVY};">{tp:,}</div>
                        <div class="cm-desc">{tp / total_cm:.1%} · Default caught</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_imp:
        st.markdown(
            '<div class="dash-card"><div class="sec-title">Feature Importance Ranking</div>'
            '<p class="sec-sub">Top 12 predictors by split contribution in the final Gradient Boosting model.</p>',
            unsafe_allow_html=True,
        )
        hbars([(nice(n), float(v)) for n, v in f["importance"][:12]])
        st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ Page 4: Data Leakage Audit
def page_leak(art, rep):
    lk = rep["leak"]
    gb = next(r for r in rep["comparison"] if r["Model"] == "Gradient Boosting")

    hero(
        "Data Integrity & Leakage Prevention",
        "Data Leakage Audit",
        "How post-approval loan terms and systematic missing-value flags inflated baseline scores—and how strict "
        "feature governance resolved both leaks.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="dash-card" style="border-left: 4px solid {RISK};">
                <div class="sec-title">Leak #1: Post-Approval Terms</div>
                <p class="sec-sub">Columns populated only after underwriting decisions.</p>
                <p style="font-size:0.92rem; color:{NAVY}; line-height:1.6;">
                    <code>rate_of_interest</code>, <code>Interest_rate_spread</code>, and <code>Upfront_charges</code> are
                    missing nearly 100% of the time on defaulted loans. Including them allows models to achieve an artificial
                    <b>99.99% accuracy</b> by reading administrative bookkeeping rather than borrower risk.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="dash-card" style="border-left: 4px solid {WARN};">
                <div class="sec-title">Leak #2: Missing-Value Indicators</div>
                <p class="sec-sub">Hidden target leakage inside application blanks.</p>
                <p style="font-size:0.92rem; color:{NAVY}; line-height:1.6;">
                    Blank <code>property_value</code> and <code>LTV</code> rows default <b>100.0%</b> of the time, while blank
                    <code>dtir1</code> rows default <b>67.6%</b> of the time. Keeping binary missingness flags gave those two
                    flags <b>{lk['flag_importance_share']:.0%}</b> of total model importance (inflated ROC-AUC: <b>{lk['auc_with_flags']:.3f}</b>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="dash-card"><div class="sec-title">Missingness Target-Rate Audit Table</div>'
        '<p class="sec-sub">Comparison of default rates when a field is blank versus recorded across all 148,670 rows.</p>',
        unsafe_allow_html=True,
    )
    exec_table(
        ["Audited Column", "Blank Records", "Default Rate (When Blank)", "Default Rate (When Recorded)"],
        [
            [f["field"], f"{f['n_missing']:,}", f"{f['rate_missing']:.1%}", f"{f['rate_present']:.1%}"]
            for f in lk["fields"]
        ],
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="dash-card"><div class="sec-title">Impact of Leakage Remediation (Gradient Boosting)</div>'
        '<p class="sec-sub">Removing missing-value flags and incomplete records yields a realistic, deployable underwriting model.</p>',
        unsafe_allow_html=True,
    )
    exec_table(
        ["Pipeline Version", "ROC-AUC", "Default Recall", "Deployment Validity"],
        [
            [
                "With median imputation & missing flags",
                f"{lk['auc_with_flags']:.3f}",
                f"{lk['recall_with_flags']:.1%}",
                "Invalid (relies on post-hoc blanks)",
            ],
            [
                "Complete-case pre-approval records only",
                f"{gb['ROC-AUC']:.3f}",
                f"{gb['Recall']:.1%}",
                "Valid (uses genuine borrower signals)",
            ],
        ],
        highlight=1,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ Page 5: Methodology
def page_method(art, rep):
    hero(
        "Technical Documentation",
        "Methodology & Model Governance",
        "Summary of data filtering, leak-free preprocessing, feature engineering, model selection, and operational boundaries.",
    )

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="sec-title">1. Data Auditing & Complete-Case Filtering</div>
                <p style="font-size:0.93rem; color:{NAVY}; line-height:1.65;">
                    Starting from <b>{rep['n_rows_total']:,}</b> Kaggle loan records, <b>{rep['n_rows_total'] - rep['n_rows_used']:,}</b>
                    rows containing blanks in application fields were excluded so no synthetic median values or missingness
                    indicators could leak target information, leaving <b>{rep['n_rows_used']:,}</b> verified applications.
                </p>
            </div>
            <div class="dash-card">
                <div class="sec-title">2. Leak-Free Preprocessing & Feature Engineering</div>
                <p style="font-size:0.93rem; color:{NAVY}; line-height:1.65;">
                    A stratified <b>70/30</b> train/test split is performed prior to fitting any transformer. Binary attributes
                    are mapped to <code>0/1</code>, nominal categories are one-hot encoded, and three financial leverage ratios
                    are engineered: <b>Loan-to-Income</b>, <b>Property-to-Income</b>, and <b>Property-to-Loan</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="sec-title">3. Model Selection & Hyperparameter Tuning</div>
                <p style="font-size:0.93rem; color:{NAVY}; line-height:1.65;">
                    Five classifiers (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and K-Nearest
                    Neighbors) were benchmarked on ROC-AUC. LASSO (L1) was evaluated strictly as a linear diagnostic rather
                    than a hard filter so non-linear tree interactions were preserved.
                </p>
            </div>
            <div class="dash-card">
                <div class="sec-title">4. Operational Scope & Limitations</div>
                <ul style="font-size:0.93rem; color:{NAVY}; line-height:1.65; padding-left:1.2rem; margin-bottom:0;">
                    <li>Predicted probabilities are uncalibrated model scores and should be threshold-tuned to institution risk appetite.</li>
                    <li>Trained on a single historical cross-section; macroeconomic shifts require periodic recalibration.</li>
                    <li>Built as an analytical decision-support prototype rather than an automated credit-denial system.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


PAGES = {
    "Executive Overview": page_overview,
    "Loan Risk Assessment": page_predict,
    "Model Performance": page_performance,
    "Data Leakage Audit": page_leak,
    "Methodology & Limits": page_method,
}


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    art, rep = load()
    if art is None:
        st.error("Model artifacts not found in `models/`. Run `python train_model.py` first.")
        st.stop()

    st.sidebar.markdown(
        """
        <div style="padding: 0.4rem 0 1rem 0; border-bottom: 1px solid rgba(255,255,255,0.12); margin-bottom: 1rem;">
            <div style="font-size:0.72rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#93C5FD;">
                Credit Risk Analytics
            </div>
            <div style="font-size:1.25rem; font-weight:800; color:#FFFFFF; margin-top:0.2rem;">
                Loan Default Studio
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    choice = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.sidebar.markdown(
        f"""
        <div style="margin-top: 1.5rem; padding: 0.85rem; background: rgba(255,255,255,0.05); border-radius: 8px; font-size: 0.8rem; color: #CBD5E1;">
            <div style="font-weight:700; color:#FFFFFF; margin-bottom:0.25rem;">Deployed Model</div>
            <div>{rep['final']['name']}</div>
            <div style="margin-top:0.35rem; color:#93C5FD;">Holdout ROC-AUC: <b>{rep['final']['metrics']['ROC-AUC']:.3f}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    PAGES[choice](art, rep)


if __name__ == "__main__":
    main()
# Credit Risk & Loan Default Analytics Studio
