"""Fixed Income Portfolio Analytics — Streamlit dashboard."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.portfolio_risk import (
        compute_key_rate_durations,
        compute_portfolio_summary,
        enrich_portfolio_analytics,
        load_portfolio_data,
        run_parallel_rate_shocks,
    )
    from src.bond_pricing import bond_price_from_ytm, calculate_bond_analytics
except ImportError as exc:
    st.error("Analytics modules could not be loaded.")
    st.exception(exc)
    st.stop()

# -----------------------------------------------------------------------------
# Theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Bond Desk",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
  --bg: #0b0f14;
  --panel: #111821;
  --panel-2: #151d27;
  --line: #202b38;
  --text: #eef3f8;
  --muted: #8b98a8;
  --accent: #67d7c5;
  --accent-2: #7aa2ff;
  --warning: #f0b86e;
}
html, body, [class*="css"] { font-family: Inter, "Segoe UI", sans-serif; }
.stApp { background: var(--bg); }
.block-container { max-width: 1480px !important; padding: 1.15rem 2rem 2.5rem 2rem; }
section[data-testid="stSidebar"] { background: #0e1319; border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .block-container { padding: 1.4rem 1.1rem; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
[data-testid="stMetric"] {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 14px 16px;
  min-height: 112px;
}
[data-testid="stMetricLabel"] { color: var(--muted); font-size: 0.76rem; letter-spacing: .02em; }
[data-testid="stMetricValue"] { color: var(--text); font-size: 1.42rem; font-weight: 650; }
[data-testid="stMetricDelta"] { color: var(--accent); }
div[data-testid="stVerticalBlockBorderWrapper"] > div {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 10px;
}
div[data-testid="stTabs"] button {
  color: var(--muted);
  border-bottom: 2px solid transparent;
  padding: 0.7rem 1.05rem;
  font-size: 0.88rem;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--text);
  border-bottom: 2px solid var(--accent);
}
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 9px; overflow: hidden; }
[data-testid="stExpander"] { border: 1px solid var(--line) !important; background: var(--panel); border-radius: 9px; }
.stCaption, .caption { color: var(--muted) !important; }
hr { border-color: var(--line); }
.eyebrow { color: var(--accent); font-size: .70rem; letter-spacing: .16em; text-transform: uppercase; }
.hero-title { color: var(--text); font-size: 1.85rem; line-height: 1.15; margin: .2rem 0 .35rem 0; font-weight: 680; }
.hero-sub { color: var(--muted); font-size: .86rem; }
.section-title { color: var(--text); font-size: 1.02rem; font-weight: 650; margin: .25rem 0 .55rem; }
.section-copy { color: var(--muted); font-size: .80rem; margin: -.35rem 0 .7rem; }
.status-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--accent); margin-right: 7px; box-shadow: 0 0 10px rgba(103,215,197,.55); }
.status-bar { color: var(--muted); font-size: .78rem; border: 1px solid var(--line); background: var(--panel); border-radius: 8px; padding: 8px 12px; }
</style>
""", unsafe_allow_html=True)

PLOT_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "margin": {"l": 42, "r": 16, "t": 48, "b": 44},
    "font": {"family": "Inter, Segoe UI, sans-serif", "size": 12, "color": "#dce4ec"},
    "legend": {"orientation": "h", "y": 1.12, "x": 0, "font": {"size": 11, "color": "#8b98a8"}},
    "hoverlabel": {"bgcolor": "#151d27", "bordercolor": "#334151", "font": {"color": "#eef3f8"}},
}

ACCENT = "#67d7c5"
ACCENT_2 = "#7aa2ff"
SOFT = "#8b98a8"
GRID = "#202b38"


def money(value, currency="USD", decimals=None):
    symbol = "$" if currency == "USD" else currency + " "
    if decimals is None:
        decimals = 4 if 0 < abs(float(value)) < 1 else (2 if abs(float(value)) < 100 else 0)
    return f"{symbol}{value:,.{decimals}f}"


def pct(value, digits=2):
    return f"{value:.{digits}f}%"


def safe_download_name(date_value):
    return pd.Timestamp(date_value).strftime("%Y%m%d")


@st.cache_data(show_spinner=False)
def load_default_workbook(path):
    return load_portfolio_data(path)


def validate_workbook(portfolio, curve):
    required_portfolio = {"Bond_ID", "Issuer", "Sector", "Credit_Rating", "Bond_Type", "Day_Count", "Face_Value", "Quantity", "Coupon_Rate", "Frequency", "Maturity_Date", "Yield_to_Maturity"}
    required_curve = {"Tenor_Years", "Tenor_Label", "Benchmark_Yield"}
    missing_portfolio = required_portfolio.difference(portfolio.columns)
    missing_curve = required_curve.difference(curve.columns)
    if missing_portfolio or missing_curve:
        problems = []
        if missing_portfolio:
            problems.append("Portfolio sheet missing: " + ", ".join(sorted(missing_portfolio)))
        if missing_curve:
            problems.append("Treasury_Curve sheet missing: " + ", ".join(sorted(missing_curve)))
        raise ValueError(" | ".join(problems))
    if portfolio.empty or curve.empty:
        raise ValueError("Portfolio and Treasury_Curve sheets must contain data.")

    for field in ["Face_Value", "Quantity", "Coupon_Rate", "Frequency", "Yield_to_Maturity"]:
        values = pd.to_numeric(portfolio[field], errors="coerce")
        if values.isna().any() or not np.isfinite(values.astype(float)).all():
            raise ValueError(f"{field} contains missing or non-numeric values.")
    if (pd.to_numeric(portfolio["Face_Value"]) <= 0).any():
        raise ValueError("Face_Value must be positive.")
    if (pd.to_numeric(portfolio["Quantity"]) <= 0).any():
        raise ValueError("Quantity must be positive.")
    frequencies = pd.to_numeric(portfolio["Frequency"])
    if ((frequencies <= 0) | (frequencies % 1 != 0)).any():
        raise ValueError("Frequency must be a positive integer.")
    if portfolio["Bond_ID"].astype(str).duplicated().any():
        raise ValueError("Bond_ID values must be unique.")
    if "ISIN" in portfolio and portfolio["ISIN"].astype(str).duplicated().any():
        raise ValueError("ISIN values must be unique.")
    if (pd.to_numeric(portfolio["Yield_to_Maturity"]) <= -1).any():
        raise ValueError("Yield_to_Maturity must be greater than -100%.")

    tenors = pd.to_numeric(curve["Tenor_Years"], errors="coerce")
    yields = pd.to_numeric(curve["Benchmark_Yield"], errors="coerce")
    if tenors.isna().any() or yields.isna().any():
        raise ValueError("Treasury curve tenors and yields must be complete and numeric.")
    if (tenors <= 0).any() or tenors.duplicated().any():
        raise ValueError("Treasury curve tenors must be positive and unique.")


# -----------------------------------------------------------------------------
# Sidebar and data loading
# -----------------------------------------------------------------------------
st.sidebar.markdown("## Bond Desk")
st.sidebar.caption("Portfolio monitoring")
st.sidebar.divider()
valuation_date = st.sidebar.date_input("Valuation date", value=pd.Timestamp("2026-12-08").date())
uploaded_file = st.sidebar.file_uploader("Load portfolio workbook", type=["xlsx"], help="Required sheets: Portfolio and Treasury_Curve")

try:
    if uploaded_file is not None:
        portfolio_raw = pd.read_excel(uploaded_file, sheet_name="Portfolio")
        curve_raw = pd.read_excel(uploaded_file, sheet_name="Treasury_Curve")
    else:
        workbook_path = ROOT / "data" / "bond_portfolio.xlsx"
        if not workbook_path.exists():
            st.error("Default workbook not found. Upload an `.xlsx` workbook in the sidebar.")
            st.stop()
        portfolio_raw, curve_raw = load_default_workbook(str(workbook_path))

    validate_workbook(portfolio_raw, curve_raw)
    portfolio_raw["Maturity_Date"] = pd.to_datetime(portfolio_raw["Maturity_Date"], errors="coerce")
    if portfolio_raw["Maturity_Date"].isna().any():
        raise ValueError("One or more Maturity_Date values could not be parsed.")
    curve_raw["Tenor_Years"] = pd.to_numeric(curve_raw["Tenor_Years"], errors="coerce")
    curve_raw["Benchmark_Yield"] = pd.to_numeric(curve_raw["Benchmark_Yield"], errors="coerce")
    curve_raw = curve_raw.dropna(subset=["Tenor_Years", "Benchmark_Yield"]).sort_values("Tenor_Years")

    expired = portfolio_raw.loc[portfolio_raw["Maturity_Date"].dt.date <= valuation_date, "Bond_ID"].astype(str).tolist()
    if expired:
        raise ValueError("Maturity date must be after valuation date. Expired: " + ", ".join(expired))

    analytics_df = enrich_portfolio_analytics(portfolio_raw, curve_raw, valuation_date=valuation_date)

    dv01_per_bond = []
    for _, row in analytics_df.iterrows():
        y = float(row["Yield_to_Maturity"])
        bump = 0.0001
        args = {"maturity_years": float(row["Years_to_Maturity"]), "face_value": float(row["Face_Value"]), "coupon_rate": float(row["Coupon_Rate"]), "frequency": int(row["Frequency"]), "bond_type": str(row["Bond_Type"])}
        p_down = bond_price_from_ytm(ytm=y - bump, **args)
        p_up = bond_price_from_ytm(ytm=y + bump, **args)
        if p_down <= p_up:
            raise ValueError(f"Price/yield monotonicity failed for {row['Bond_ID']}.")
        dv01_per_bond.append((p_down - p_up) / 2.0)

    analytics_df["DV01_Per_Bond"] = dv01_per_bond
    analytics_df["DV01_Position"] = analytics_df["DV01_Per_Bond"] * analytics_df["Quantity"].astype(float)
    analytics_df["CS01_Position"] = np.where(
        analytics_df["Sector"].astype(str).str.strip().str.lower().eq("sovereign"),
        0.0,
        analytics_df["DV01_Position"],
    )
    total_dv01 = float(analytics_df["DV01_Position"].sum())
    analytics_df["DV01_Contribution_%"] = analytics_df["DV01_Position"] / total_dv01 * 100 if total_dv01 else 0.0

    summary = compute_portfolio_summary(analytics_df)
    krd_df = compute_key_rate_durations(analytics_df)
    curve_min = float(curve_raw["Tenor_Years"].min())
    curve_max = float(curve_raw["Tenor_Years"].max())
    out_of_curve = analytics_df.loc[(analytics_df["Years_to_Maturity"] < curve_min) | (analytics_df["Years_to_Maturity"] > curve_max), "Bond_ID"].astype(str).tolist()

    if not np.isfinite(analytics_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Calculated analytics contain non-finite values.")
    if (analytics_df["Clean_or_Model_Price"] <= 0).any():
        raise ValueError("One or more model prices are non-positive.")
except Exception as exc:
    st.error("The portfolio could not be processed.")
    st.exception(exc)
    st.stop()

CURRENCY = "USD"

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown('<div class="eyebrow">Fixed income · portfolio monitor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Portfolio analytics</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-sub">{pd.Timestamp(valuation_date).strftime("%d %b %Y")} &nbsp;·&nbsp; {len(analytics_df)} holdings &nbsp;·&nbsp; {analytics_df["Issuer"].nunique()} issuers</div>', unsafe_allow_html=True)
st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)
st.markdown(f'<div class="status-bar"><span class="status-dot"></span>Workbook loaded' + (" · benchmark extrapolation active" if out_of_curve else " · benchmark coverage complete") + '</div>', unsafe_allow_html=True)
st.markdown("<div style='height:.25rem'></div>", unsafe_allow_html=True)

overview, bond_view, risk_view, curve_view, data_view, bond_lab = st.tabs(["Overview", "Bond detail", "Risk", "Yield curve", "Holdings", "Bond Lab"])

# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
with overview:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Market value", money(summary["Total_Market_Value"], CURRENCY))
    k2.metric("Weighted YTM", pct(summary["Weighted_YTM_%"], 3))
    k3.metric("Modified duration", f'{summary["Weighted_Modified_Duration"]:.2f} yrs')
    k4.metric("Portfolio DV01", money(summary["Total_Portfolio_DV01"], CURRENCY))
    k5.metric("Yield differential", f'{summary["Weighted_G_Spread_bps"]:.1f} bps')

    st.markdown("<div style='height:.45rem'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown('<div class="section-title">Exposure by sector</div>', unsafe_allow_html=True)
        sector_df = analytics_df.groupby("Sector", as_index=False)["Market_Value"].sum()
        fig = px.pie(sector_df, names="Sector", values="Market_Value", hole=.68, color_discrete_sequence=[ACCENT, ACCENT_2, "#d59be7", "#f0b86e", "#7fb3d5", "#8ed081"])
        fig.update_traces(textposition="outside", textinfo="percent", textfont={"size": 11})
        fig.update_layout(**{**PLOT_LAYOUT, "height": 330, "margin": {"l": 12, "r": 12, "t": 18, "b": 12}, "showlegend": True})
        fig.add_annotation(text=f'{len(sector_df)}<br><span style="font-size:11px">sectors</span>', x=.5, y=.5, showarrow=False, font={"size": 21, "color": "#eef3f8"})
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown('<div class="section-title">Credit quality</div>', unsafe_allow_html=True)
        rating_df = analytics_df.groupby("Credit_Rating", as_index=False)["Market_Value"].sum().sort_values("Market_Value")
        fig = px.bar(rating_df, x="Market_Value", y="Credit_Rating", orientation="h", text_auto=".3s", color="Market_Value", color_continuous_scale=["#1d4e50", ACCENT])
        fig.update_layout(**{**PLOT_LAYOUT, "height": 330, "margin": {"l": 12, "r": 12, "t": 18, "b": 44}, "coloraxis_showscale": False, "xaxis_title": "Market value (USD)", "yaxis_title": ""})
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Maturity ladder</div><div class="section-copy">Where the portfolio is concentrated across repayment dates.</div>', unsafe_allow_html=True)
    maturity = analytics_df.copy()
    maturity["Maturity_Year"] = maturity["Maturity_Date"].dt.year.astype(str)
    maturity_df = maturity.groupby("Maturity_Year", as_index=False).agg(Market_Value=("Market_Value", "sum"), DV01=("DV01_Position", "sum"))
    fig = px.area(maturity_df, x="Maturity_Year", y="Market_Value", markers=True, hover_data=["DV01"])
    fig.update_traces(line={"color": ACCENT, "width": 2}, marker={"size": 7, "color": ACCENT}, fillcolor="rgba(103,215,197,.12)")
    fig.update_layout(**PLOT_LAYOUT, height=300, xaxis_title="Maturity year", yaxis_title="Market value (USD)")
    st.plotly_chart(fig, use_container_width=True)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Macaulay duration", f'{summary["Weighted_Macaulay_Duration"]:.2f} yrs')
    r2.metric("Convexity", f'{summary["Weighted_Convexity"]:.2f}')
    r3.metric("Corporate CS01 proxy", money(summary["Total_Portfolio_CS01"], CURRENCY))
    r4.metric("Weighted differential", f'{summary["Weighted_G_Spread_bps"]:.1f} bps')

# -----------------------------------------------------------------------------
# Bond detail
# -----------------------------------------------------------------------------
with bond_view:
    selected_id = st.selectbox("Choose a holding", analytics_df["Bond_ID"].astype(str).tolist())
    bond = analytics_df.loc[analytics_df["Bond_ID"].astype(str) == selected_id].iloc[0]

    st.markdown(f'<div class="section-title">{bond["Issuer"]}</div><div class="section-copy">{bond["Bond_ID"]} · {bond["Sector"]} · {bond["Credit_Rating"]} · Maturity {pd.Timestamp(bond["Maturity_Date"]).strftime("%d %b %Y")}</div>', unsafe_allow_html=True)

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Model price", f'{bond["Clean_or_Model_Price"]:,.2f}')
    b2.metric("Position value", money(bond["Market_Value"], CURRENCY))
    b3.metric("YTM", pct(float(bond["Yield_to_Maturity"])*100, 3))
    b4.metric("Modified duration", f'{bond["Modified_Duration"]:.3f}')
    b5.metric("DV01", money(bond["DV01_Position"], CURRENCY))

    col_terms, col_risk = st.columns(2)
    with col_terms:
        st.markdown('<div class="section-title">Instrument terms</div>', unsafe_allow_html=True)
        terms = pd.DataFrame({"Field": ["Face value", "Quantity", "Coupon", "Payments", "Bond type", "Day count"], "Value": [money(float(bond["Face_Value"]), CURRENCY), f'{float(bond["Quantity"]):,.0f}', pct(float(bond["Coupon_Rate"])*100, 3), f'{int(bond["Frequency"])} / year', str(bond["Bond_Type"]), str(bond["Day_Count"])]})
        st.dataframe(terms, hide_index=True, use_container_width=True)
    with col_risk:
        st.markdown('<div class="section-title">Risk snapshot</div>', unsafe_allow_html=True)
        risk_fields = pd.DataFrame({"Measure": ["Years to maturity", "Macaulay duration", "Modified duration", "Convexity", "Yield differential", "CS01 proxy"], "Value": [f'{bond["Years_to_Maturity"]:.2f}', f'{bond["Macaulay_Duration"]:.4f}', f'{bond["Modified_Duration"]:.4f}', f'{bond["Convexity"]:.4f}', f'{bond["G_Spread_bps"]:.1f} bps', money(float(bond["CS01_Position"]), CURRENCY)]})
        st.dataframe(risk_fields, hide_index=True, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio weight", pct(float(bond["Portfolio_Weight_%"])))
    c2.metric("DV01 contribution", pct(float(bond["DV01_Contribution_%"])))
    c3.metric("Benchmark yield", pct(float(bond["Benchmark_Yield"])*100, 3))

    st.markdown('<div class="section-title">Yield → price sensitivity</div><div class="section-copy">Move yields up or down to see the model price respond.</div>', unsafe_allow_html=True)
    shock_values = np.array([-200, -150, -100, -50, -25, 0, 25, 50, 100, 150, 200])
    base_yield = float(bond["Yield_to_Maturity"])
    scenario_rows = []
    for shock in shock_values:
        shocked_yield = max(base_yield + shock/10000, -0.02)
        price = bond_price_from_ytm(ytm=shocked_yield, maturity_years=float(bond["Years_to_Maturity"]), face_value=float(bond["Face_Value"]), coupon_rate=float(bond["Coupon_Rate"]), frequency=int(bond["Frequency"]), bond_type=str(bond["Bond_Type"]))
        scenario_rows.append({"Shock_bps": int(shock), "Price": price})
    bond_scenarios = pd.DataFrame(scenario_rows)
    fig = px.line(bond_scenarios, x="Shock_bps", y="Price", markers=True)
    fig.update_traces(line={"color": ACCENT, "width": 3}, marker={"size": 8, "color": ACCENT})
    fig.add_vline(x=0, line_dash="dot", line_color=SOFT)
    fig.update_layout(**PLOT_LAYOUT, height=310, xaxis_title="Yield shock (bps)", yaxis_title="Price per bond")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Risk
# -----------------------------------------------------------------------------
with risk_view:
    st.markdown('<div class="section-title">Where duration lives</div><div class="section-copy">A maturity-based allocation used as a practical monitoring view.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(krd_df, x="Tenor", y="Key_Rate_Duration", text="Key_Rate_Duration", color_discrete_sequence=[ACCENT])
        fig.update_layout(**PLOT_LAYOUT, height=300, xaxis_title="Maturity bucket", yaxis_title="Duration allocation")
        fig.update_traces(textposition="outside", marker_line_width=0)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(krd_df, x="Tenor", y="Key_Rate_DV01", text="Key_Rate_DV01", color_discrete_sequence=[ACCENT_2])
        fig.update_layout(**PLOT_LAYOUT, height=300, xaxis_title="Maturity bucket", yaxis_title="DV01 (USD)")
        fig.update_traces(textposition="outside", marker_line_width=0)
        st.plotly_chart(fig, use_container_width=True)

    st.caption("Proxy only: this allocates total DV01 across maturity buckets; it does not shock individual curve nodes.")

    st.markdown('<div class="section-title">Parallel yield shock lab</div>', unsafe_allow_html=True)
    shock_range = st.slider("Scenario range", 25, 300, 200, 25, help="Symmetric positive and negative shifts")
    selected_shocks = [x for x in sorted(set([-shock_range, -100, -50, -25, 0, 25, 50, 100, shock_range])) if abs(x) <= shock_range]
    scenario_view = run_parallel_rate_shocks(analytics_df, shocks_bps=selected_shocks)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=scenario_view["Shock_bps"], y=scenario_view["Exact_PnL"], mode="lines+markers", name="Exact repricing", line={"color": ACCENT, "width": 3}))
    fig.add_trace(go.Scatter(x=scenario_view["Shock_bps"], y=scenario_view["Duration_Only_PnL"], mode="lines+markers", name="Duration", line={"color": SOFT, "width": 2, "dash": "dot"}))
    fig.add_trace(go.Scatter(x=scenario_view["Shock_bps"], y=scenario_view["Duration_Convexity_PnL"], mode="lines+markers", name="Duration + convexity", line={"color": ACCENT_2, "width": 2}))
    fig.add_hline(y=0, line_dash="dot", line_color=SOFT)
    fig.update_layout(**PLOT_LAYOUT, height=360, xaxis_title="Yield shock (bps)", yaxis_title="P&L (USD)")
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(scenario_view.style.format({"Shocked_Market_Value": "${:,.2f}", "Exact_PnL": "${:,.2f}", "Duration_Only_PnL": "${:,.2f}", "Duration_Convexity_PnL": "${:,.2f}", "Convexity_Gain_vs_Linear": "${:,.2f}"}), hide_index=True, use_container_width=True)

# -----------------------------------------------------------------------------
# Yield curve
# -----------------------------------------------------------------------------
with curve_view:
    st.markdown('<div class="section-title">Treasury benchmark curve</div>', unsafe_allow_html=True)
    curve_plot = curve_raw.copy()
    curve_plot["Benchmark_Yield_Pct"] = curve_plot["Benchmark_Yield"] * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve_plot["Tenor_Years"], y=curve_plot["Benchmark_Yield_Pct"], mode="lines+markers", name="Benchmark", line={"color": ACCENT, "width": 3}, marker={"size": 9, "color": ACCENT, "line": {"color": "#0b0f14", "width": 1}}))
    fig.update_layout(**PLOT_LAYOUT, height=340, xaxis_title="Tenor (years)", yaxis_title="Yield (%)")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([1.35, .65])
    with left:
        st.markdown('<div class="section-title">Yield differential by holding</div>', unsafe_allow_html=True)
        spread_view = analytics_df.sort_values("G_Spread_bps")
        fig = px.bar(spread_view, x="G_Spread_bps", y="Bond_ID", orientation="h", color="Sector", hover_data=["Issuer", "Yield_to_Maturity", "Benchmark_Yield", "Credit_Rating"])
        fig.update_layout(**PLOT_LAYOUT, height=390, xaxis_title="Differential (bps)", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section-title">Curve points</div>', unsafe_allow_html=True)
        curve_table = curve_raw.rename(columns={"Tenor_Years": "Tenor", "Tenor_Label": "Label", "Benchmark_Yield": "Yield"})
        st.dataframe(curve_table.style.format({"Yield": "{:.3%}"}), hide_index=True, use_container_width=True)

    st.caption("The benchmark is linearly interpolated from workbook yields. The workbook does not identify these points as par, zero or fitted spot rates.")

# -----------------------------------------------------------------------------
# Holdings
# -----------------------------------------------------------------------------
with data_view:
    st.markdown('<div class="section-title">Holdings explorer</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    sectors = sorted(analytics_df["Sector"].dropna().astype(str).unique())
    ratings = sorted(analytics_df["Credit_Rating"].dropna().astype(str).unique())
    bond_types = sorted(analytics_df["Bond_Type"].dropna().astype(str).unique())
    sector_filter = col1.multiselect("Sector", sectors, default=sectors)
    rating_filter = col2.multiselect("Rating", ratings, default=ratings)
    bond_type_filter = col3.multiselect("Bond type", bond_types, default=bond_types)

    filtered = analytics_df[
        analytics_df["Sector"].astype(str).isin(sector_filter)
        & analytics_df["Credit_Rating"].astype(str).isin(rating_filter)
        & analytics_df["Bond_Type"].astype(str).isin(bond_type_filter)
    ].copy()

    display_cols = ["Bond_ID", "Issuer", "Sector", "Credit_Rating", "Bond_Type", "Maturity_Date", "Coupon_Rate", "Yield_to_Maturity", "Clean_or_Model_Price", "Market_Value", "Modified_Duration", "Convexity", "DV01_Position", "G_Spread_bps", "CS01_Position", "Portfolio_Weight_%"]
    st.caption(f"Showing {len(filtered)} of {len(analytics_df)} holdings")
    st.dataframe(filtered[display_cols].style.format({"Maturity_Date": lambda x: pd.Timestamp(x).strftime("%d %b %Y"), "Coupon_Rate": "{:.3%}", "Yield_to_Maturity": "{:.3%}", "Clean_or_Model_Price": "{:,.3f}", "Market_Value": "${:,.2f}", "Modified_Duration": "{:.3f}", "Convexity": "{:.3f}", "DV01_Position": "${:,.2f}", "G_Spread_bps": "{:.1f}", "CS01_Position": "${:,.2f}", "Portfolio_Weight_%": "{:.2f}%"}), hide_index=True, use_container_width=True)

    st.download_button("Download enriched portfolio", data=analytics_df.to_csv(index=False).encode("utf-8"), file_name=f"bond_portfolio_analytics_{safe_download_name(valuation_date)}.csv", mime="text/csv")

st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Bond Lab — user-defined bond analytics
# -----------------------------------------------------------------------------
with bond_lab:
    st.markdown('<div class="section-title">Build a bond</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-copy">Enter the terms of a bond to calculate its price and interest-rate risk. This is separate from the loaded portfolio.</div>', unsafe_allow_html=True)

    default_maturity = (pd.Timestamp(valuation_date) + pd.DateOffset(years=5)).date()
    with st.form("custom_bond_form"):
        input_left, input_mid, input_right = st.columns(3)
        with input_left:
            custom_face = st.number_input("Face value", min_value=1.0, value=1000.0, step=100.0)
            custom_coupon_pct = st.number_input("Annual coupon (%)", min_value=0.0, max_value=100.0, value=8.0, step=0.25)
            custom_bond_type = st.selectbox("Bond type", ["Fixed", "Zero"])
        with input_mid:
            custom_ytm_pct = st.number_input("Yield to maturity (%)", min_value=-5.0, max_value=100.0, value=9.0, step=0.25)
            custom_frequency = st.selectbox("Coupon payments per year", [1, 2, 4, 12], index=1, disabled=custom_bond_type == "Zero")
            custom_day_count = st.selectbox("Day-count convention", ["ACT/ACT", "30/360"])
        with input_right:
            custom_maturity = st.date_input("Maturity date", value=default_maturity, min_value=(pd.Timestamp(valuation_date) + pd.Timedelta(days=1)).date())
            custom_quantity = st.number_input("Number of bonds", min_value=1.0, value=1.0, step=1.0)
        submitted = st.form_submit_button("Calculate bond analytics", type="primary", use_container_width=True)

    if submitted:
        try:
            if custom_maturity <= valuation_date:
                raise ValueError("Maturity date must be after the valuation date.")
            effective_coupon = 0.0 if custom_bond_type == "Zero" else custom_coupon_pct / 100.0
            effective_frequency = 1 if custom_bond_type == "Zero" else int(custom_frequency)
            custom_analytics = calculate_bond_analytics(
                valuation_date=valuation_date,
                maturity_date=custom_maturity,
                ytm=custom_ytm_pct / 100.0,
                face_value=float(custom_face),
                coupon_rate=effective_coupon,
                frequency=effective_frequency,
                quantity=float(custom_quantity),
                day_count=custom_day_count,
                bond_type=custom_bond_type,
            )
            st.session_state["bond_lab_result"] = {
                "inputs": {
                    "face_value": float(custom_face),
                    "coupon_rate": effective_coupon,
                    "ytm": custom_ytm_pct / 100.0,
                    "frequency": effective_frequency,
                    "quantity": float(custom_quantity),
                    "bond_type": custom_bond_type,
                },
                "analytics": custom_analytics,
            }
        except Exception as exc:
            st.error(f"Unable to calculate this bond: {exc}")

    custom_result = st.session_state.get("bond_lab_result")
    if custom_result:
        a = custom_result["analytics"]
        terms = custom_result["inputs"]
        st.divider()
        st.markdown('<div class="section-title">Valuation and risk</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Price per bond", f'{a["Clean_or_Model_Price"]:,.2f}')
        m2.metric("Position value", money(a["Market_Value"], CURRENCY))
        m3.metric("Macaulay duration", f'{a["Macaulay_Duration"]:.3f} yrs')
        m4.metric("Modified duration", f'{a["Modified_Duration"]:.3f} yrs')
        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Convexity", f'{a["Convexity"]:.3f}')
        m6.metric("DV01 per bond", money(a["DV01_Per_Bond"], CURRENCY))
        m7.metric("Position DV01", money(a["DV01_Position"], CURRENCY))
        m8.metric("Years to maturity", f'{a["Years_to_Maturity"]:.2f} yrs')

        st.markdown('<div class="section-title">Yield and price sensitivity</div>', unsafe_allow_html=True)
        shocks = np.arange(-200, 201, 25)
        base_yield = terms["ytm"]
        scenario_rows = []
        for shock in shocks:
            shocked_yield = max(base_yield + shock / 10000.0, -0.02)
            shocked_price = bond_price_from_ytm(
                ytm=shocked_yield,
                maturity_years=a["Years_to_Maturity"],
                face_value=terms["face_value"],
                coupon_rate=terms["coupon_rate"],
                frequency=terms["frequency"],
                bond_type=terms["bond_type"],
            )
            scenario_rows.append({
                "Yield shock (bps)": int(shock),
                "Price per bond": shocked_price,
                "Position value": shocked_price * terms["quantity"],
            })
        custom_scenarios = pd.DataFrame(scenario_rows)
        fig = px.line(custom_scenarios, x="Yield shock (bps)", y="Price per bond", markers=True)
        fig.update_traces(line={"color": ACCENT, "width": 3}, marker={"size": 7, "color": ACCENT})
        fig.add_vline(x=0, line_dash="dot", line_color=SOFT)
        fig.update_layout(**PLOT_LAYOUT, height=330, xaxis_title="Change in yield (bps)", yaxis_title="Model price")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(custom_scenarios, hide_index=True, use_container_width=True)
        st.caption(f'Valued as of {pd.Timestamp(valuation_date).strftime("%d %b %Y")} · {terms["bond_type"]} bond · {terms["frequency"]} payment(s) per year')
    else:
        st.info("Enter the bond terms above and select Calculate bond analytics to view its valuation and risk profile.")

st.caption("BOND DESK · FIXED INCOME PORTFOLIO ANALYTICS")
