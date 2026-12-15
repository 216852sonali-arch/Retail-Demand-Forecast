
from pathlib import Path
import sys
import pandas as pd
import json
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.panel.model import PanelForecaster  # noqa: E402
from retail_forecast.panel.inventory import recommend_inventory  # noqa: E402
from retail_forecast.profiling.report import profile  # noqa: E402

DATA = ROOT / "data" / "industrial_demo" / "store_sku_daily.csv"
MODEL = ROOT / "models" / "panel" / "global_panel_model.joblib"


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Retail Intelligence | Demand & Inventory",
    page_icon="📦",
    layout="wide"
)


# ---------------------------------------------------------
# PROFESSIONAL LIGHT THEME
# ---------------------------------------------------------

px.defaults.template = "plotly_white"

st.markdown("""
<style>

:root {
    --page-bg: #f3f6fb;
    --surface: #ffffff;
    --surface-muted: #f8fafc;
    --text-main: #172b4d;
    --text-muted: #52647a;
    --border: #d8e1ec;
    --accent: #1769aa;
}

/* Main application background */

.stApp,
[data-testid="stAppViewContainer"] {
    background: var(--page-bg);
    color: var(--text-main);
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1500px;
}

/* General text readability */

.stApp,
.stApp p,
.stApp label,
.stApp li,
.stApp span,
.stApp small,
[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"] {
    color: var(--text-main);
}

/* Headings */

h1, h2, h3, h4, h5, h6 {
    color: #102a43 !important;
    font-weight: 700 !important;
}

/* Captions */

[data-testid="stCaptionContainer"] p,
.stCaption,
small {
    color: var(--text-muted) !important;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 16px 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(16, 42, 67, 0.05);
}

[data-testid="stMetricLabel"] p {
    color: #52647a !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #102a43 !important;
    font-weight: 750 !important;
}

[data-testid="stMetricDelta"] {
    color: #176b48 !important;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #eaf0f7;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: #172b4d !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-weight: 600;
}

/* Tabs */

.stTabs [data-baseweb="tab"] {
    color: #334e68 !important;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    color: #075985 !important;
}

/* Inputs and dropdowns */

[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stDateInput"] input,
textarea {
    background: #ffffff !important;
    color: #172b4d !important;
    border-color: #b8c7d8 !important;
}

/* Dropdown menus */

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
    background: #ffffff !important;
    color: #172b4d !important;
}

[role="option"],
[data-baseweb="menu"] * {
    color: #172b4d !important;
}

/* Tables */

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Buttons */

.stButton > button,
[data-testid="stDownloadButton"] button {
    background: #1769aa;
    color: #ffffff !important;
    border: 1px solid #1769aa;
    border-radius: 8px;
    font-weight: 650;
}

.stButton > button:hover,
[data-testid="stDownloadButton"] button:hover {
    background: #12558b;
    border-color: #12558b;
    color: #ffffff !important;
}

/* Dividers */

hr {
    border-color: #d8e1ec !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# APPLICATION HEADER
# ---------------------------------------------------------

st.title("Retail Intelligence Platform")

st.caption(
    "Multi-store demand forecasting • "
    "Inventory optimization • Business analytics"
)


# ---------------------------------------------------------
# CHECK REQUIRED FILES
# ---------------------------------------------------------

if not DATA.exists() or not MODEL.exists():

    st.error(
        "Demo data/model not found. "
        "Run scripts\\prepare_industrial_demo.bat first."
    )

    st.stop()


# ---------------------------------------------------------
# LOAD DATA AND MODEL
# ---------------------------------------------------------

@st.cache_resource
def load_forecaster():
    return PanelForecaster(DATA, MODEL)


@st.cache_data
def load_data():
    return pd.read_csv(DATA, parse_dates=["date"])


forecaster = load_forecaster()
df = load_data()

catalog = forecaster.catalog()


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

with st.sidebar:

    st.header("Workspace")

    page = st.radio(
        "Navigate",
        [
            "Executive Overview",
            "Demand Forecasting",
            "Inventory Optimization",
            "Business Analytics",
            "Dataset Quality"
        ]
    )

    st.divider()

    st.caption("DEMO DATA NOTICE")

    st.warning(
        "This release uses generated synthetic store/SKU data "
        "to demonstrate panel workflows. Replace with validated "
        "retail/ERP data before operational use."
    )

    st.caption(
        f"History: {catalog['history_start']} → "
        f"{catalog['history_end']}"
    )


# =========================================================
# 1. EXECUTIVE OVERVIEW
# =========================================================

if page == "Executive Overview":

    st.subheader("Executive Overview")

    latest = df[df.date == df.date.max()]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Stores",
        f"{df.store_id.nunique():,}"
    )

    c2.metric(
        "Active SKUs",
        f"{df.product_id.nunique():,}"
    )

    c3.metric(
        "Latest-day sales",
        f"{latest.units_sold.sum():,.0f}"
    )

    c4.metric(
        "Stockout incidence",
        f"{df.stockout_flag.mean() * 100:.1f}%"
    )

    trend = df.groupby("date", as_index=False).agg(
        units_sold=("units_sold", "sum"),
        demand_demo=("true_demand_demo_only", "sum")
    )

    st.plotly_chart(
        px.line(
            trend,
            x="date",
            y=["units_sold", "demand_demo"],
            title="Observed sales vs simulated unconstrained demand"
        ),
        use_container_width=True
    )

    st.info(
        "In real retail data, true unconstrained demand is not "
        "directly observed during stockouts. This demo includes "
        "a synthetic ground-truth field only to demonstrate "
        "censored-demand handling."
    )

    st.subheader("Recent stockout hotspots")

    hot = df.groupby(
        ["store_id", "product_id"],
        as_index=False
    ).agg(
        stockout_rate=("stockout_flag", "mean"),
        sales=("units_sold", "sum")
    )

    hot = hot.sort_values(
        "stockout_rate",
        ascending=False
    ).head(10)

    st.dataframe(
        hot.style.format({
            "stockout_rate": "{:.1%}",
            "sales": "{:,.0f}"
        }),
        use_container_width=True
    )


# =========================================================
# 2. DEMAND FORECASTING
# =========================================================

elif page == "Demand Forecasting":

    st.subheader("Store & SKU Demand Forecast")

    a, b, c = st.columns(3)

    store = a.selectbox(
        "Store",
        catalog["stores"]
    )

    sku = b.selectbox(
        "Product / SKU",
        catalog["products"]
    )

    horizon = c.slider(
        "Forecast horizon (days)",
        1,
        28,
        7
    )

    result = forecaster.forecast(
        store,
        sku,
        horizon
    )

    st.plotly_chart(
        px.line(
            result,
            x="date",
            y=[
                "forecast_units",
                "lower_indicative",
                "upper_indicative"
            ],
            markers=True,
            title=f"{store} • {sku} • {horizon}-day forecast"
        ),
        use_container_width=True
    )

    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True
    )

    hist = df[
        (df.store_id == store) &
        (df.product_id == sku)
    ].tail(60)

    st.plotly_chart(
        px.line(
            hist,
            x="date",
            y="units_sold",
            title="Recent observed sales (last 60 days)"
        ),
        use_container_width=True
    )

    st.caption(
        f"Model: {forecaster.bundle['model_name']} | "
        f"Holdout WAPE: "
        f"{forecaster.bundle['test_wape_pct']:.2f}% "
        f"(synthetic demo only)"
    )


# =========================================================
# 3. INVENTORY OPTIMIZATION
# =========================================================

elif page == "Inventory Optimization":

    st.subheader("Inventory Replenishment Recommendation")

    a, b, c = st.columns(3)

    store = a.selectbox(
        "Store",
        catalog["stores"],
        key="inv_store"
    )

    sku = b.selectbox(
        "SKU",
        catalog["products"],
        key="inv_sku"
    )

    horizon = c.slider(
        "Forecast horizon",
        3,
        28,
        14
    )

    item = df[
        (df.store_id == store) &
        (df.product_id == sku)
    ].sort_values("date").iloc[-1]

    x, y, z = st.columns(3)

    on_hand = x.number_input(
        "On-hand units",
        min_value=0,
        value=int(item.inventory_on_hand)
    )

    on_order = y.number_input(
        "On-order units",
        min_value=0,
        value=0
    )

    lead = z.number_input(
        "Supplier lead time (days)",
        min_value=0,
        max_value=27,
        value=int(item.supplier_lead_time_days)
    )

    review = st.number_input(
        "Review period (days)",
        min_value=1,
        max_value=7,
        value=1
    )

    q, r, s = st.columns(3)

    service = q.select_slider(
        "Target service level",
        options=[.90, .95, .97, .98, .99],
        value=.95,
        format_func=lambda v: f"{v:.0%}"
    )

    moq = r.number_input(
        "Minimum order quantity",
        min_value=1,
        value=1
    )

    pack = s.number_input(
        "Pack size",
        min_value=1,
        value=1
    )

    fc = forecaster.forecast(
        store,
        sku,
        horizon
    )

    try:

        rec = recommend_inventory(
            fc,
            on_hand,
            on_order,
            int(lead),
            int(review),
            float(service),
            float(item.unit_cost),
            moq=int(moq),
            pack_size=int(pack)
        )

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Recommended order",
            f"{rec['recommended_order_qty']:,} units"
        )

        k2.metric(
            "Reorder point",
            f"{rec['reorder_point']:.0f} units"
        )

        k3.metric(
            "Safety stock",
            f"{rec['safety_stock']:.0f} units"
        )

        k4.metric(
            "Days of cover",
            f"{rec['days_of_cover']:.1f}"
            if rec['days_of_cover'] is not None
            else "N/A"
        )

        if rec["stockout_risk"]:

            st.error(
                "Inventory position is below the calculated "
                "reorder point."
            )

        else:

            st.success(
                "Inventory position is currently above the "
                "calculated reorder point."
            )

        st.json(rec)

        st.caption(
            "Recommendations are decision-support estimates. "
            "Validate lead times, costs, supplier constraints "
            "and forecast residual calibration before purchasing."
        )

    except ValueError as exc:

        st.error(str(exc))


# =========================================================
# 4. BUSINESS ANALYTICS
# =========================================================

elif page == "Business Analytics":

    st.subheader("Business Analytics")

    a, b = st.columns(2)

    by_store = df.groupby(
        "store_id",
        as_index=False
    ).agg(
        units_sold=("units_sold", "sum"),
        stockout_rate=("stockout_flag", "mean")
    )

    by_sku = df.groupby(
        "product_id",
        as_index=False
    ).agg(
        units_sold=("units_sold", "sum"),
        lost_sales_demo=(
            "estimated_lost_sales_demo_only",
            "sum"
        )
    )

    a.plotly_chart(
        px.bar(
            by_store,
            x="store_id",
            y="units_sold",
            title="Sales by store"
        ),
        use_container_width=True
    )

    b.plotly_chart(
        px.bar(
            by_sku,
            x="product_id",
            y="units_sold",
            title="Sales by SKU"
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.bar(
            by_store,
            x="store_id",
            y="stockout_rate",
            title="Stockout incidence by store"
        ),
        use_container_width=True
    )

    performance = df.groupby(
        ["store_id", "product_id"],
        as_index=False
    ).agg(
        units_sold=("units_sold", "sum"),
        stockout_rate=("stockout_flag", "mean")
    )

    st.download_button(
        "Download store/SKU performance CSV",
        performance.to_csv(index=False),
        "store_sku_performance.csv",
        "text/csv"
    )


# =========================================================
# 5. DATASET QUALITY
# =========================================================

else:

    st.subheader("Dataset Profiling & Data Quality")

    st.caption(
        "Automated profiling of the synthetic store-SKU "
        "demonstration dataset. IQR outliers are review flags, "
        "not automatic errors."
    )

    report = profile(
        DATA,
        ROOT / "docs" / "reports"
    )

    q = report["dataset"]

    a, b, c, d = st.columns(4)

    a.metric(
        "Records",
        f"{q['rows']:,}"
    )

    b.metric(
        "Stores",
        q["stores"]
    )

    c.metric(
        "SKUs",
        q["skus"]
    )

    d.metric(
        "Duplicate business keys",
        f"{report['duplicate_business_keys']:,}"
    )

    st.write(
        f"**Date range:** {q['date_start']} → "
        f"{q['date_end']}  |  **Grain:** {q['grain']}"
    )

    st.subheader("Quality checks")

    st.dataframe(
        pd.DataFrame(report["quality_checks"]),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Missing values")

    missing_df = pd.DataFrame([
        {
            "column": key,
            "missing_count": value
        }
        for key, value in report["missing_values"].items()
    ])

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Store-wise and SKU-wise sales")

    left, right = st.columns(2)

    left.plotly_chart(
        px.bar(
            pd.DataFrame(report["store_sales_distribution"]),
            x="store_id",
            y="units_sold",
            title="Units sold by store"
        ),
        use_container_width=True
    )

    right.plotly_chart(
        px.bar(
            pd.DataFrame(report["sku_sales_distribution"]),
            x="product_id",
            y="units_sold",
            title="Units sold by SKU"
        ),
        use_container_width=True
    )

    st.subheader("Stockout analysis")

    st.metric(
        "Stockout incidence",
        f"{report['stockout_analysis']['stockout_rate'] * 100:.2f}%"
    )

    st.caption(
        "Lost sales and unconstrained demand are synthetic "
        "ground truth in this demo only; real retail data "
        "requires availability-aware estimation."
    )

    st.subheader("Chronological split guidance")

    st.json(report["date_splits"])

    st.download_button(
        "Download full quality report (JSON)",
        json.dumps(report, indent=2),
        "dataset_quality_report.json",
        "application/json"
    )

    report_path = (
        ROOT / "docs" / "reports" /
        "dataset_quality_report.md"
    )

    if report_path.exists():

        st.download_button(
            "Download full quality report (Markdown)",
            report_path.read_text(encoding="utf-8"),
            "dataset_quality_report.md",
            "text/markdown"
        )

    else:

        st.warning(
            "Markdown quality report has not been generated yet."
        )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Retail Intelligence Platform • Demo build • "
    "Do not use synthetic demo outputs for live purchasing decisions."
)
