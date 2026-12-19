from pathlib import Path

import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="CHURN IQ | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
RAW_FILE = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"

# ---- Theme (matches the PrivAnalytix reference) ----
MAGENTA = "#FF1FF0"
PINK = "#FF5CAA"
PURPLE = "#A855F7"
LIGHT_PURPLE = "#C79BFF"
BG = "#0B0B14"
PANEL = "#151722"
MUTED = "#8E8AA0"
GREEN = "#4ADE80"
RED = "#F87171"

USER_NAME = "Prince"          # shown in the top-right profile chip
USER_STATUS = "Online (Offline Analytics)"

NAV_PAGES = [
    "Overview",
    "Customer Risk",
    "Model Analytics",
    "Churn Factors",
    "Customer Explorer",
    "Project Details",
]


# ============================================================
# 2. LOAD DATA
# ============================================================

@st.cache_data
def load_csv(path):
    if Path(path).exists():
        return pd.read_csv(path)
    return None


risk_df = load_csv(REPORT_DIR / "customer_risk_predictions.csv")
model_df = load_csv(REPORT_DIR / "model_comparison.csv")
importance_df = load_csv(REPORT_DIR / "feature_importance.csv")
test_df = load_csv(REPORT_DIR / "test_predictions.csv")
raw_df = load_csv(RAW_FILE)


# ============================================================
# 3. COLUMN DETECTION
# ============================================================

def find_col(df, candidates):

    if df is None:
        return None

    normalise = lambda x: (
        str(x).strip().lower().replace("_", "").replace(" ", "")
    )

    columns = {normalise(col): col for col in df.columns}

    for candidate in candidates:
        key = normalise(candidate)
        if key in columns:
            return columns[key]

    return None


customer_id_col = find_col(risk_df, ["customerID", "customer_id"])

risk_col = find_col(
    risk_df,
    ["Risk_Category", "Risk Category", "Risk_Level", "Risk Level", "Risk"]
)

prob_col = find_col(
    risk_df,
    ["Churn_Probability", "Churn Probability", "Probability",
     "Predicted_Probability", "Risk_Probability"]
)

actual_col = find_col(risk_df, ["Churn", "Actual_Churn", "Actual Churn"])

feature_col = find_col(importance_df, ["Feature", "Feature_Name", "Variable"])

importance_value_col = find_col(
    importance_df,
    ["Importance", "Mean_Importance", "Permutation_Importance"]
)


# ============================================================
# 4. HISTORICAL CHURN RATE
# ============================================================

total_customers = 0
historical_churned = 0
historical_churn_rate = 0.0

if raw_df is not None:

    raw_churn_col = find_col(raw_df, ["Churn"])
    total_customers = len(raw_df)

    if raw_churn_col:
        actual_churn = (
            raw_df[raw_churn_col].astype(str).str.strip().str.lower()
        )
        historical_churned = actual_churn.isin(
            ["yes", "1", "true", "churned"]
        ).sum()

        if total_customers:
            historical_churn_rate = historical_churned / total_customers * 100

elif risk_df is not None:

    total_customers = len(risk_df)

    if actual_col:
        actual_churn = (
            risk_df[actual_col].astype(str).str.strip().str.lower()
        )
        historical_churned = actual_churn.isin(
            ["yes", "1", "true", "churned"]
        ).sum()

        if total_customers:
            historical_churn_rate = historical_churned / total_customers * 100


# ============================================================
# 5. PREPARE RISK DATA
# ============================================================

if risk_df is not None:

    risk_df = risk_df.copy()

    if risk_col:
        risk_df["Dashboard_Risk"] = (
            risk_df[risk_col].astype(str).str.strip().str.title()
        )

    elif prob_col:
        probability = pd.to_numeric(risk_df[prob_col], errors="coerce")

        # Uses the project's selected threshold of 0.35.
        risk_df["Dashboard_Risk"] = probability.apply(
            lambda value:
                "High Risk" if value >= 0.55
                else "Medium Risk" if value >= 0.35
                else "Low Risk"
        )

    else:
        risk_df["Dashboard_Risk"] = "Unknown"


# ============================================================
# 6. PREMIUM DESIGN (PrivAnalytix-style dark / magenta theme)
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ---------- App background ---------- */
.stApp {
    background:
        radial-gradient(ellipse at 0% 0%, rgba(255,31,240,0.10), transparent 40%),
        radial-gradient(ellipse at 100% 100%, rgba(168,85,247,0.10), transparent 40%),
        #0B0B14;
    color: #E8E4F2;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
    animation: pageEntrance 0.7s ease-out;
}

@keyframes pageEntrance {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* hide sidebar, menu, footer */
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; height: 0; }

h1, h2, h3, h4 { color: #FFFFFF !important; }
p, label, span { color: #D9D4E6; }

/* ---------- Top navigation bar ---------- */
.st-key-topbar {
    background: linear-gradient(180deg, #171925, #12131D);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 6px 18px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.35);
}

.brand {
    display: flex; align-items: center; gap: 10px;
    font-size: 19px; font-weight: 700; color: #fff; padding-top: 6px;
}
.brand-logo {
    width: 26px; height: 26px; border-radius: 7px;
    background: linear-gradient(135deg, #FF1FF0, #A855F7);
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; color: #fff; box-shadow: 0 0 14px rgba(255,31,240,0.55);
}
.brand b { color: #FF1FF0; font-weight: 700; }

/* nav radio -> tab look */
.st-key-topbar div[role="radiogroup"] {
    gap: 4px; flex-wrap: nowrap; justify-content: flex-start;
}
.st-key-topbar label[data-baseweb="radio"] {
    padding: 14px 14px 12px; margin: 0; border-radius: 0;
    border-bottom: 2px solid transparent;
    transition: all .25s ease; cursor: pointer;
}
.st-key-topbar label[data-baseweb="radio"] > div:first-child { display: none; }
.st-key-topbar label[data-baseweb="radio"] p {
    font-size: 14px; font-weight: 500; color: #8E8AA0; white-space: nowrap;
}
.st-key-topbar label[data-baseweb="radio"]:hover p { color: #fff; }
.st-key-topbar label[data-baseweb="radio"]:has(input:checked) {
    border-bottom: 2px solid #FF1FF0;
    box-shadow: 0 8px 14px -10px rgba(255,31,240,0.9);
}
.st-key-topbar label[data-baseweb="radio"]:has(input:checked) p { color: #fff; }

/* search input in topbar */
.st-key-topbar .stTextInput input {
    background: #1B1D2A !important;
    color: #fff !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 10px !important;
    height: 38px;
}
.st-key-topbar .stTextInput input:focus {
    border-color: #FF1FF0 !important;
    box-shadow: 0 0 0 1px rgba(255,31,240,0.4) !important;
}

.user-chip {
    display: flex; align-items: center; justify-content: flex-end;
    gap: 10px; padding-top: 4px;
}
.user-avatar {
    width: 36px; height: 36px; border-radius: 50%;
    background: linear-gradient(135deg, #FF5CAA, #A855F7);
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; color: #fff; font-size: 14px;
}
.user-name { font-size: 13px; font-weight: 600; color: #fff; line-height: 1.2; }
.user-status { font-size: 10.5px; color: #4ADE80; line-height: 1.2; }

/* ---------- KPI cards ---------- */
.kpi-card {
    position: relative; overflow: hidden;
    background: linear-gradient(145deg, rgba(34,36,52,0.95), rgba(19,20,31,0.97));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 18px 20px;
    min-height: 128px;
    transition: all .3s ease;
    animation: cardEntrance .6s ease both;
    box-shadow: 0 8px 24px rgba(0,0,0,0.28);
}
.kpi-card:hover {
    transform: translateY(-5px);
    border-color: rgba(255,31,240,0.55);
    box-shadow: 0 12px 32px rgba(255,31,240,0.16);
}
.kpi-card.featured::before {
    content: ""; position: absolute; inset: 0;
    background: radial-gradient(circle at 0% 0%, rgba(255,31,240,0.22), transparent 60%);
    pointer-events: none;
}
@keyframes cardEntrance {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
.kpi-label { font-size: 15px; font-weight: 500; color: #D3CEE2; }
.kpi-icon {
    position: absolute; top: 14px; right: 14px;
    width: 30px; height: 30px; border-radius: 8px;
    background: rgba(255,31,240,0.14);
    border: 1px solid rgba(255,31,240,0.35);
    color: #FF1FF0; font-size: 14px;
    display: flex; align-items: center; justify-content: center;
}
.kpi-value {
    font-size: 33px; font-weight: 800; color: #fff; margin-top: 8px;
    letter-spacing: -0.5px;
}
.kpi-caption { font-size: 11.5px; margin-top: 8px; color: #8E8AA0; }
.kpi-caption .up   { color: #4ADE80; }
.kpi-caption .down { color: #F87171; }
.kpi-spark { position: absolute; right: 14px; bottom: 14px; opacity: .95; }

/* ---------- Panels (st.container(border=True)) ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(27,29,43,0.95), rgba(17,18,28,0.97));
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 14px !important;
    transition: border-color .3s ease, box-shadow .3s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(255,31,240,0.30) !important;
    box-shadow: 0 0 24px rgba(255,31,240,0.07);
}
/* the top bar should not get the hover glow */
.st-key-topbar:hover { box-shadow: 0 10px 30px rgba(0,0,0,0.35) !important; }

.panel-title { font-size: 17px; font-weight: 600; color: #fff; margin-bottom: 2px; }
.panel-sub   { font-size: 12px; color: #8E8AA0; margin-bottom: 12px; }
.small-muted { font-size: 11px; color: #8E8AA0; letter-spacing: .6px; }

/* ---------- Top predictors list ---------- */
.bar-row { margin-bottom: 13px; }
.bar-head {
    display: flex; justify-content: space-between;
    font-size: 12.5px; color: #E6E1F2; margin-bottom: 5px;
}
.bar-head span:last-child { color: #A9A4BC; }
.bar-track {
    height: 7px; border-radius: 6px; background: rgba(255,255,255,0.07);
    overflow: hidden;
}
.bar-fill {
    height: 100%; border-radius: 6px;
    background: linear-gradient(90deg, #A855F7, #FF1FF0);
    box-shadow: 0 0 10px rgba(255,31,240,0.5);
    animation: barGrow 1.1s cubic-bezier(.2,.8,.2,1) both;
}
@keyframes barGrow { from { width: 0 !important; } }

/* ---------- Buttons ---------- */
.stButton button, .stDownloadButton button {
    background: linear-gradient(100deg, #A855F7, #FF1FF0);
    color: #fff !important; border: none; border-radius: 10px;
    font-weight: 600; transition: all .3s ease;
}
.stButton button:hover, .stDownloadButton button:hover {
    transform: translateY(-3px);
    box-shadow: 0 0 22px rgba(255,31,240,0.45);
}

/* ---------- Inputs ---------- */
.stSelectbox div[data-baseweb="select"] > div {
    background: #1B1D2A !important;
    color: #fff !important;
    border-color: rgba(255,255,255,0.12) !important;
    border-radius: 10px !important;
}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { color: #8E8AA0; }
.stTabs [aria-selected="true"] { color: #FF1FF0 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #FF1FF0 !important; }

[data-testid="stDataFrame"] {
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
}

hr { border-color: rgba(255,255,255,0.07); }

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 7. HELPER FUNCTIONS
# ============================================================

def section_title(title, subtitle=""):
    html = f'<div class="panel-title">{title}</div>'
    if subtitle:
        html += f'<div class="panel-sub">{subtitle}</div>'
    st.markdown(html, unsafe_allow_html=True)


def sparkline_svg(values, color=MAGENTA, width=110, height=36):
    """Tiny inline SVG sparkline used inside KPI cards."""
    if values is None or len(values) < 2:
        return ""
    vals = np.array(values, dtype=float)
    span = vals.max() - vals.min()
    norm = (vals - vals.min()) / span if span else np.zeros_like(vals)
    xs = np.linspace(2, width - 2, len(vals))
    ys = height - 3 - norm * (height - 8)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (
        f'<svg class="kpi-spark" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<polyline points="{pts}" fill="none" stroke="{color}" '
        f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
        f'style="filter:drop-shadow(0 0 4px {color});"/></svg>'
    )


def metric_card(title, value, caption="", icon="◉", featured=False,
                trend="", spark=None):
    css_class = "kpi-card featured" if featured else "kpi-card"
    arrow = {"up": '<span class="up">▲</span> ',
             "down": '<span class="down">▼</span> ',
             "": ""}[trend]

    render_html(f"""
    <div class="{css_class}">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-caption">{arrow}{caption}</div>
        {sparkline_svg(spark) if spark is not None else ""}
    </div>
    """)


def chart_style(fig, height=330):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#EDE5F5", size=11),
        margin=dict(l=15, r=15, t=35, b=15),
        height=height,
        transition=dict(duration=650, easing="cubic-in-out"),
        hoverlabel=dict(
            bgcolor="#21152D",
            bordercolor=MAGENTA,
            font=dict(color="white")
        ),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zeroline=False),
    )

    return fig


def show_chart(filename, caption):

    path = FIGURE_DIR / filename

    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.caption(f"{filename} not found.")


def render_html(html):
    """Render raw HTML safely: strip indentation and blank lines so
    Markdown never turns part of it into a code block."""
    cleaned = "\n".join(
        line.strip() for line in html.splitlines() if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


def format_model_table(df):
    """Show model metrics as percentages (e.g. 0.7658 -> 76.58%)."""
    if df is None:
        return None
    out = df.copy()
    for col in out.columns:
        if "threshold" in str(col).lower():
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            values = out[col].dropna()
            if not values.empty and values.between(0, 1).all():
                out[col] = out[col].apply(
                    lambda v: f"{v * 100:.2f}%" if pd.notna(v) else ""
                )
    return out


def format_value(value):
    """Round decimals to two places for display."""
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}" if pd.notna(value) else ""
    return str(value)


def format_customer_table(df):
    """Round float columns (e.g. probabilities) to two decimals."""
    out = df.copy()
    float_cols = out.select_dtypes(include="float").columns
    out[float_cols] = out[float_cols].round(2)
    return out


def scoring_notes():
    """Interpretation notes shown wherever risk scores appear."""
    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">How to read these scores</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            "**Risk labels:** High, Medium and Low are operational "
            "screening categories based on churn-probability thresholds. "
            "They help prioritise retention outreach and are **not "
            "guaranteed outcomes**."
        )
        st.markdown(
            "**Customer-level scores:** these scores come from a model "
            "trained on only a subset of this same IBM Telco dataset. "
            "They are **not predictions for genuinely new customers**."
        )


def get_risk_counts(df):

    if df is None:
        return 0, 0, 0

    values = df["Dashboard_Risk"].astype(str).str.lower()

    high = values.str.contains("high", na=False).sum()
    medium = values.str.contains("medium", na=False).sum()
    low = values.str.contains("low", na=False).sum()

    return int(high), int(medium), int(low)


def probability_series(df):
    """Churn probability scaled to 0-1, or None."""
    if df is None or not prob_col:
        return None
    p = pd.to_numeric(df[prob_col], errors="coerce").dropna()
    if p.empty:
        return None
    return p / 100 if p.max() > 1 else p


def probability_spark(df, bins=14):
    p = probability_series(df)
    if p is None:
        return None
    counts, _ = np.histogram(p, bins=bins, range=(0, 1))
    return counts


def predictor_bars(imp, feat_col, val_col, n=7):
    """Progress-bar list (like the 'Top Pages' panel)."""
    top = imp.dropna(subset=[val_col]).sort_values(
        val_col, ascending=False
    ).head(n)

    max_val = top[val_col].abs().max() or 1
    html = ""
    for _, row in top.iterrows():
        width = max(abs(row[val_col]) / max_val * 100, 3)
        html += f"""
        <div class="bar-row">
            <div class="bar-head">
                <span>{row[feat_col]}</span>
                <span>{row[val_col]:.3f}</span>
            </div>
            <div class="bar-track">
                <div class="bar-fill" style="width:{width:.1f}%;"></div>
            </div>
        </div>"""
    return html


def donut_chart(high, medium, low, total, height=330):

    fig = go.Figure(data=[
        go.Pie(
            labels=["High Risk", "Medium Risk", "Low Risk"],
            values=[high, medium, low],
            hole=0.62,
            sort=False,
            marker=dict(
                colors=[MAGENTA, PINK, LIGHT_PURPLE],
                line=dict(color="#12131D", width=4)
            ),
            textinfo="percent",
            textfont=dict(size=13, color="white"),
            hovertemplate="%{label}<br>%{value:,} customers<extra></extra>"
        )
    ])

    fig.update_layout(
        annotations=[dict(
            text=f"<b>{total:,}</b><br><span style='font-size:11px'>Customers</span>",
            x=0.5, y=0.5, font=dict(size=20, color="white"),
            showarrow=False
        )],
        showlegend=True,
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05)
    )

    return chart_style(fig, height)


# ============================================================
# 8. TOP NAVIGATION BAR
# ============================================================

with st.container(key="topbar"):

    c_brand, c_nav, c_search, c_user = st.columns([1.7, 5.2, 2.1, 2.0])

    with c_brand:
        render_html("""
        <div class="brand">
            <div class="brand-logo">✦</div>
            <div>CHURN<b>IQ</b></div>
        </div>
        """)

    with c_nav:
        page = st.radio(
            "Navigation",
            NAV_PAGES,
            horizontal=True,
            label_visibility="collapsed"
        )

    with c_search:
        search_text = st.text_input(
            "Search",
            placeholder="🔍  Search customer ID...",
            label_visibility="collapsed"
        )

    with c_user:
        initials = USER_NAME[:1].upper()
        render_html(f"""
        <div class="user-chip">
            <div style="text-align:right;">
                <div class="user-name">{USER_NAME}</div>
                <div class="user-status">● {USER_STATUS}</div>
            </div>
            <div class="user-avatar">{initials}</div>
        </div>
        """)


# ============================================================
# 9. PAGE HEADER
# ============================================================

st.markdown(
    '<div class="small-muted">BUSINESS INTELLIGENCE / CUSTOMER ANALYTICS</div>'
    '<div style="font-size:26px;font-weight:800;color:#fff;margin:2px 0 14px;">'
    'Customer Churn Intelligence</div>',
    unsafe_allow_html=True
)


# ============================================================
# 10. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    if risk_df is None:
        st.error(
            "Customer risk report not found. "
            "Run src/churn_prediction.py first."
        )
        st.stop()

    high, medium, low = get_risk_counts(risk_df)
    total = len(risk_df)
    risk_pct = high / total * 100 if total else 0
    spark = probability_spark(risk_df)

    # ---------- KPI row ----------
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Customers", f"{total:,}",
            "Customers in risk report",
            icon="◉", featured=True, spark=spark
        )

    with c2:
        metric_card(
            "High-Risk Customers", f"{high:,}",
            f"{risk_pct:.1f}% of customers",
            icon="⚠", trend="down"
        )

    with c3:
        metric_card(
            "Medium-Risk Customers", f"{medium:,}",
            f"{medium / total * 100:.1f}% of customers" if total else "",
            icon="◈", trend="up"
        )

    with c4:
        metric_card(
            "Historical Churn Rate", f"{historical_churn_rate:.2f}%",
            f"{historical_churned:,} actual churned customers",
            icon="↗"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------- Main row: overview chart + top predictors ----------
    left, right = st.columns([2.1, 1])

    with left:

        with st.container(border=True):

            section_title(
                "Customer Risk Overview",
                "Risk distribution, probability curve and model results"
            )

            tab_names = ["Risk Distribution", "Probability Curve",
                         "Model Performance"]
            tab1, tab2, tab3 = st.tabs(tab_names)

            # ---- Risk distribution (bar) ----
            with tab1:

                risk_data = pd.DataFrame({
                    "Category": ["High Risk", "Medium Risk", "Low Risk"],
                    "Customers": [high, medium, low]
                })

                fig = px.bar(
                    risk_data, x="Category", y="Customers",
                    color="Category", text="Customers",
                    color_discrete_map={
                        "High Risk": MAGENTA,
                        "Medium Risk": PINK,
                        "Low Risk": LIGHT_PURPLE
                    }
                )

                fig.update_traces(
                    textposition="outside",
                    marker_line_width=0,
                    hovertemplate="%{x}<br>%{y:,} customers<extra></extra>"
                )
                fig.update_layout(showlegend=False)
                fig = chart_style(fig, 350)

                st.plotly_chart(
                    fig, use_container_width=True,
                    config={"displayModeBar": False}
                )

            # ---- Probability curve (multi-line area, like the event chart) ----
            with tab2:

                probs = probability_series(risk_df)

                if probs is None:
                    st.warning("Churn probability column not available.")
                else:
                    edges = np.linspace(0, 1, 21)
                    centers = ((edges[:-1] + edges[1:]) / 2 * 100).round(1)

                    fig = go.Figure()
                    series = [
                        ("All Customers", None, MAGENTA),
                        ("High Risk", "high", PINK),
                        ("Medium Risk", "medium", PURPLE),
                        ("Low Risk", "low", LIGHT_PURPLE),
                    ]

                    for name, key, color in series:
                        if key is None:
                            subset = probs
                        else:
                            mask = risk_df["Dashboard_Risk"].astype(
                                str).str.lower().str.contains(key, na=False)
                            subset = probability_series(risk_df[mask])
                            if subset is None:
                                continue
                        counts, _ = np.histogram(subset, bins=edges)
                        fig.add_trace(go.Scatter(
                            x=centers, y=counts, name=name,
                            mode="lines", line=dict(color=color, width=2.5,
                                                    shape="spline"),
                            fill="tozeroy" if key is None else None,
                            fillcolor="rgba(255,31,240,0.14)"
                            if key is None else None,
                            hovertemplate=(
                                f"{name}<br>%{{x}}% probability"
                                "<br>%{y:,} customers<extra></extra>"
                            )
                        ))

                    fig.update_layout(
                        xaxis_title="Churn probability (%)",
                        yaxis_title="Customers",
                        hovermode="x unified",
                        legend=dict(orientation="h", y=1.12, x=0)
                    )
                    fig = chart_style(fig, 350)

                    st.plotly_chart(
                        fig, use_container_width=True,
                        config={"displayModeBar": False}
                    )

            # ---- Model performance table ----
            with tab3:

                if model_df is not None:
                    st.dataframe(
                        format_model_table(model_df), use_container_width=True, hide_index=True
                    )
                else:
                    st.warning("Model comparison report is unavailable.")

    with right:

        with st.container(border=True):

            section_title("Top Churn Predictors", "By importance")

            if (
                importance_df is not None
                and feature_col
                and importance_value_col
            ):
                imp = importance_df.copy()
                imp[importance_value_col] = pd.to_numeric(
                    imp[importance_value_col], errors="coerce"
                )
                render_html(
                    predictor_bars(imp, feature_col, importance_value_col, 7)
                )
            else:
                show_chart("top_churn_factors.png", "Top churn predictors")

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------- Lower row: model performance + risk segmentation ----------
    lower_left, lower_right = st.columns([2.1, 1])

    with lower_left:

        with st.container(border=True):

            section_title("Model Performance", "Comparison of trained models")

            show_chart(
                "model_performance_comparison.png",
                "Model performance comparison"
            )

            if model_df is not None:
                st.dataframe(
                    format_model_table(model_df), use_container_width=True, hide_index=True
                )

    with lower_right:

        with st.container(border=True):

            section_title("Risk Segmentation", "Donut chart")

            st.plotly_chart(
                donut_chart(high, medium, low, total, 380),
                use_container_width=True,
                config={"displayModeBar": False}
            )

    st.markdown("<br>", unsafe_allow_html=True)
    scoring_notes()


# ============================================================
# 11. CUSTOMER RISK PAGE
# ============================================================

elif page == "Customer Risk":

    section_title("Customer Risk Management")

    if risk_df is None:
        st.error("Customer risk data unavailable.")
        st.stop()

    scoring_notes()

    with st.container(border=True):

        selected_risk = st.selectbox(
            "Select customer risk category",
            ["All", "High Risk", "Medium Risk", "Low Risk"]
        )

        filtered = risk_df.copy()

        if selected_risk != "All":
            filtered = filtered[filtered["Dashboard_Risk"] == selected_risk]

        # top-bar search box filters by customer ID
        if search_text and customer_id_col:
            filtered = filtered[
                filtered[customer_id_col].astype(str).str.contains(
                    search_text.strip(), case=False, na=False
                )
            ]

        st.markdown(f"### {len(filtered):,} customers found")

        st.dataframe(
            format_customer_table(filtered),
            use_container_width=True, hide_index=True
        )

        st.download_button(
            "⬇ Download Risk Report",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="customer_risk_report.csv",
            mime="text/csv"
        )


# ============================================================
# 12. MODEL ANALYTICS PAGE
# ============================================================

elif page == "Model Analytics":

    section_title("Machine Learning Performance")

    with st.container(border=True):

        if model_df is not None:
            st.dataframe(format_model_table(model_df), use_container_width=True, hide_index=True)

        show_chart(
            "model_performance_comparison.png",
            "Model performance comparison"
        )

        show_chart(
            "confusion_matrix_comparison.png",
            "Confusion matrix comparison"
        )

    if test_df is not None:

        with st.container(border=True):

            section_title("Test Dataset Predictions")

            st.dataframe(
                test_df.head(100), use_container_width=True, hide_index=True
            )

            st.download_button(
                "⬇ Download Test Predictions",
                data=test_df.to_csv(index=False).encode("utf-8"),
                file_name="test_predictions.csv",
                mime="text/csv"
            )


# ============================================================
# 13. CHURN FACTORS PAGE
# ============================================================

elif page == "Churn Factors":

    section_title("Customer Churn Drivers")

    if (
        importance_df is not None
        and feature_col
        and importance_value_col
    ):
        imp = importance_df.copy()
        imp[importance_value_col] = pd.to_numeric(
            imp[importance_value_col], errors="coerce"
        )
        imp = imp.dropna(subset=[importance_value_col]).sort_values(
            importance_value_col, ascending=True
        )

        with st.container(border=True):

            fig = px.bar(
                imp.tail(15),
                x=importance_value_col,
                y=feature_col,
                orientation="h",
                color=importance_value_col,
                color_continuous_scale=[PURPLE, PINK, MAGENTA]
            )
            fig.update_layout(coloraxis_showscale=False)
            fig = chart_style(fig, 500)

            st.plotly_chart(fig, use_container_width=True)

        with st.container(border=True):
            st.dataframe(
                importance_df, use_container_width=True, hide_index=True
            )

    else:
        st.warning("Feature importance report unavailable.")

    st.info(
        "Feature importance measures predictive usefulness. "
        "It does not prove that a feature causes customer churn."
    )


# ============================================================
# 14. CUSTOMER EXPLORER PAGE
# ============================================================

elif page == "Customer Explorer":

    section_title("Individual Customer Intelligence")

    if risk_df is None or customer_id_col is None:
        st.error("Customer ID column not found in the risk report.")
        st.stop()

    ids = (
        risk_df[customer_id_col].dropna().astype(str).unique().tolist()
    )

    if search_text:
        matched = [i for i in ids if search_text.strip().lower() in i.lower()]
        ids = matched or ids

    customer_id = st.selectbox("Search Customer ID", sorted(ids))

    customer = risk_df[
        risk_df[customer_id_col].astype(str) == customer_id
    ]

    if not customer.empty:

        record = customer.iloc[0]

        left, right = st.columns([1.3, 1])

        with left:

            with st.container(border=True):

                section_title("Customer Profile")

                profile = customer.T.reset_index()
                profile.columns = ["Field", "Value"]
                profile["Value"] = profile["Value"].apply(format_value)

                st.dataframe(
                    profile, use_container_width=True, hide_index=True
                )

        with right:

            with st.container(border=True):

                section_title("Risk Assessment")

                st.metric("Risk Category", str(record["Dashboard_Risk"]))

                if prob_col:

                    probability = pd.to_numeric(
                        record[prob_col], errors="coerce"
                    )

                    if pd.notna(probability):

                        display_probability = (
                            probability * 100
                            if probability <= 1 else probability
                        )

                        st.metric(
                            "Churn Probability",
                            f"{display_probability:.2f}%"
                        )

                        st.progress(
                            min(max(float(display_probability) / 100, 0), 1)
                        )

        st.markdown("<br>", unsafe_allow_html=True)

        category = str(record["Dashboard_Risk"]).lower()

        with st.container(border=True):

            section_title("Suggested Retention Strategy")

            if "high" in category:
                st.warning(
                    "HIGH PRIORITY: Review service concerns, "
                    "customer satisfaction and possible retention "
                    "offers for this customer."
                )
            elif "medium" in category:
                st.info(
                    "MEDIUM PRIORITY: Consider proactive engagement "
                    "and monitor customer satisfaction."
                )
            elif "low" in category:
                st.success(
                    "LOW PRIORITY: Maintain regular engagement "
                    "and continue monitoring satisfaction."
                )

        scoring_notes()


# ============================================================
# 15. PROJECT DETAILS PAGE
# ============================================================

elif page == "Project Details":

    section_title("About This Project")

    with st.container(border=True):

        st.markdown("""
        # Customer Churn Intelligence System

        An end-to-end business analytics and machine-learning
        portfolio project.

        ### Objective

        Analyse customer behaviour, identify churn patterns,
        estimate customer churn risk, and support data-driven
        retention decisions.

        ### Technology Stack

        - Python
        - Pandas and NumPy
        - Scikit-learn
        - Plotly
        - Streamlit
        - Microsoft Excel
        - Power BI

        ### Machine Learning Models

        - Logistic Regression
        - Random Forest Classifier

        ### Business Applications

        - Customer retention planning
        - Risk segmentation
        - Customer behaviour analysis
        - Churn factor identification
        - Management decision support

        ### Dataset

        IBM Telco Customer Churn public benchmark dataset.

        This is an offline portfolio project using benchmark data.
        It is not connected to a live telecom company's
        customer database.
        """)

    render_html("""
    <div style="background:#151722;padding:15px;border-radius:13px;border:1px solid rgba(255,255,255,0.08);margin-top:12px;">
        <div style="font-size:12px;">Analytics Engine</div>
        <div style="color:#FF1FF0;font-size:11px;margin-top:8px;">● Local reports available</div>
    </div>
    """)


# ============================================================
# 16. FOOTER
# ============================================================

render_html("""
<div style="text-align:center;color:#8C8099;font-size:11px;padding:25px 0 5px;border-top:1px solid rgba(255,255,255,0.08);margin-top:30px;">
<span style="color:#FF1FF0;">✦ CHURN IQ</span>
<br>
CUSTOMER INTELLIGENCE PLATFORM · OFFLINE ANALYTICS · IBM TELCO BENCHMARK DATA
<br>
BUSINESS GROWTH INTELLIGENCE · PORTFOLIO PROJECT 01
</div>
""")
