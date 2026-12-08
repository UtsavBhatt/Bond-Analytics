"""Fixed Income Portfolio Analytics | Streamlit application.

Run from the repository root:
    streamlit run app.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure imports work when Streamlit is launched from the repository root or
# when the app is launched by an IDE with a different working directory.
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
    from src.bond_pricing import bond_price_from_ytm
except ImportError as exc:
    st.error(
        "Could not import the analytics modules from `src/`. "
        "Check that `src/bond_pricing.py` and `src/portfolio_risk.py` are present."
    )
    st.exception(exc)
    st.stop()


# ---------------------------------------------------------------------------
# Page configuration and visual system
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fixed Income | Portfolio Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.35rem; padding-bottom: 2rem; max-width: 1500px;}
      [data-testid="stMetric"] {background: #111827; border: 1px solid #263244;
        padding: 15px 17px; border-radius: 7px;}
      [data-testid="stMetricLabel"] {color: #9ca3af; font-size: .78rem;}
      [data-testid="stMetricValue"] {color: #f9fafb; font-size: 1.55rem;}
      .eyebrow {color:#8b9bb0; font-size:.72rem; letter-spacing:.14em;
        text-transform:uppercase; margin-bottom:.2rem;}
      .main-title {font-size:1.8rem; font-weight:650; letter-spacing:-.035em;
        color:#f3f4f6; margin:0;}
      .sub-title {color:#9ca3af; font-size:.9rem; margin-top:.25rem;}
      div[data-testid="stTabs"] button {font-weight:600;}
      .note {color:#9ca3af; font-size:.78rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "margin": {"l": 12, "r": 12, "t": 38, "b": 12},
    "font": {"family": "Arial, sans-serif", "size": 12},
    "legend": {"orientation": "h", "y": 1.12, "x": 0},
}


def money(value: float, currency: str = "USD", decimals: int | None = None) -> str:
    """Format currency without hiding small risk numbers through whole-dollar rounding."""
    symbol = "$" if currency == "USD" else currency + " "
    if decimals is None:
        decimals = 4 if 0 < abs(float(value)) < 1 else (2 if abs(float(value)) < 100 else 0)
    return f"{symbol}{value:,.{decimals}f}"


def pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}%"


def safe_download_name(date_value) -> str:
    return pd.Timestamp(date_value).strftime("%Y%m%d")


@st.cache_data(show_spinner=False)
def load_default_workbook(path: str):
    return load_portfolio_data(path)


def validate_workbook(portfolio: pd.DataFrame, curve: pd.DataFrame):
    required_portfolio = {
        "Bond_ID", "Issuer", "Sector", "Credit_Rating", "Bond_Type", "Day_Count",
        "Face_Value", "Quantity", "Coupon_Rate", "Frequency", "Maturity_Date",
        "Yield_to_Maturity",
    }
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
        raise ValueError("The Portfolio and Treasury_Curve sheets must both contain data.")
    numeric_fields = ["Face_Value", "Quantity", "Coupon_Rate", "Frequency", "Yield_to_Maturity"]
    for field in numeric_fields:
        values = pd.to_numeric(portfolio[field], errors="coerce")
        if values.isna().any() or not np.isfinite(values.astype(float)).all():
            raise ValueError(f"{field} contains missing or non-numeric values.")
    if (pd.to_numeric(portfolio["Face_Value"]) <= 0).any():
        raise ValueError("Face_Value must be positive for every holding.")
    if (pd.to_numeric(portfolio["Quantity"]) <= 0).any():
        raise ValueError("Quantity must be positive for every holding.")
    frequencies = pd.to_numeric(portfolio["Frequency"])
    if ((frequencies <= 0) | (frequencies % 1 != 0)).any():
        raise ValueError("Coupon payment Frequency must be a positive integer.")
    if portfolio["Bond_ID"].astype(str).duplicated().any():
        raise ValueError("Bond_ID values must be unique.")
    if "ISIN" in portfolio and portfolio["ISIN"].astype(str).duplicated().any():
        raise ValueError("ISIN values must be unique.")
    if (pd.to_numeric(portfolio["Yield_to_Maturity"]) <= -1).any():
        raise ValueError("Yield_to_Maturity must be greater than -100%.")
    curve_tenors = pd.to_numeric(curve["Tenor_Years"], errors="coerce")
    curve_yields = pd.to_numeric(curve["Benchmark_Yield"], errors="coerce")
    if curve_tenors.isna().any() or curve_yields.isna().any():
        raise ValueError("Treasury curve tenors and yields must be numeric and complete.")
    if (curve_tenors <= 0).any() or curve_tenors.duplicated().any():
        raise ValueError("Treasury curve tenors must be positive and unique.")


# ---------------------------------------------------------------------------
# Sidebar: data and valuation controls
# ---------------------------------------------------------------------------
st.sidebar.markdown("### FIXED INCOME")
st.sidebar.caption("Portfolio analytics terminal")
st.sidebar.divider()

valuation_date = st.sidebar.date_input("Valuation date", value=pd.Timestamp("2026-12-08").date())
uploaded_file = st.sidebar.file_uploader(
    "Use another portfolio workbook", type=["xlsx"], help="Expected sheets: Portfolio and Treasury_Curve."
)

try:
    if uploaded_file is not None:
        portfolio_raw = pd.read_excel(uploaded_file, sheet_name="Portfolio")
        curve_raw = pd.read_excel(uploaded_file, sheet_name="Treasury_Curve")
    else:
        workbook_path = ROOT / "data" / "bond_portfolio.xlsx"
        if not workbook_path.exists():
            st.error("Default workbook not found at `data/bond_portfolio.xlsx`. Upload the workbook in the sidebar.")
            st.stop()
        portfolio_raw, curve_raw = load_default_workbook(str(workbook_path))

    validate_workbook(portfolio_raw, curve_raw)
    portfolio_raw["Maturity_Date"] = pd.to_datetime(portfolio_raw["Maturity_Date"], errors="coerce")
    if portfolio_raw["Maturity_Date"].isna().any():
        raise ValueError("One or more Maturity_Date values could not be parsed.")
    curve_raw["Tenor_Years"] = pd.to_numeric(curve_raw["Tenor_Years"], errors="coerce")
    curve_raw["Benchmark_Yield"] = pd.to_numeric(curve_raw["Benchmark_Yield"], errors="coerce")
    curve_raw = curve_raw.dropna(subset=["Tenor_Years", "Benchmark_Yield"]).sort_values("Tenor_Years")
    if (portfolio_raw["Maturity_Date"].dt.date <= valuation_date).any():
        expired = portfolio_raw.loc[portfolio_raw["Maturity_Date"].dt.date <= valuation_date, "Bond_ID"].astype(str).tolist()
        raise ValueError("Maturity date must be after valuation date. Expired holdings: " + ", ".join(expired))
    if not np.isfinite(curve_raw[["Tenor_Years", "Benchmark_Yield"]].to_numpy(dtype=float)).all():
        raise ValueError("Treasury curve contains non-finite values.")

    analytics_df = enrich_portfolio_analytics(
        portfolio_raw, curve_raw, valuation_date=valuation_date
    )

    # Central-difference DV01 from +/-1bp repricing. This is exact relative to
    # the repository's simplified cash-flow pricing function, not contractual terms.
    dv01_per_bond = []
    for _, row in analytics_df.iterrows():
        y = float(row["Yield_to_Maturity"])
        bump = 0.0001
        args = {
            "maturity_years": float(row["Years_to_Maturity"]),
            "face_value": float(row["Face_Value"]),
            "coupon_rate": float(row["Coupon_Rate"]),
            "frequency": int(row["Frequency"]),
            "bond_type": str(row["Bond_Type"]),
        }
        p_down = bond_price_from_ytm(ytm=y - bump, **args)
        p_up = bond_price_from_ytm(ytm=y + bump, **args)
        if p_down <= p_up:
            raise ValueError(f"Price/yield monotonicity check failed for {row['Bond_ID']}.")
        dv01_per_bond.append((p_down - p_up) / 2.0)
    analytics_df["DV01_Per_Bond"] = dv01_per_bond
    analytics_df["DV01_Position"] = analytics_df["DV01_Per_Bond"] * analytics_df["Quantity"].astype(float)
    analytics_df["CS01_Position"] = np.where(
        analytics_df["Sector"].astype(str).str.strip().str.lower().eq("sovereign"),
        0.0, analytics_df["DV01_Position"]
    )
    total_dv01 = float(analytics_df["DV01_Position"].sum())
    analytics_df["DV01_Contribution_%"] = (
        analytics_df["DV01_Position"] / total_dv01 * 100.0 if total_dv01 else 0.0
    )
    summary = compute_portfolio_summary(analytics_df)
    krd_df = compute_key_rate_durations(analytics_df)
    scenario_df = run_parallel_rate_shocks(analytics_df)
    if not np.isfinite(analytics_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Calculated analytics contain non-finite values. Check workbook inputs.")
    if (analytics_df["Clean_or_Model_Price"] <= 0).any():
        raise ValueError("One or more model prices are non-positive. Check yields and bond terms.")
    curve_min, curve_max = float(curve_raw["Tenor_Years"].min()), float(curve_raw["Tenor_Years"].max())
    out_of_curve = analytics_df.loc[
        (analytics_df["Years_to_Maturity"] < curve_min) | (analytics_df["Years_to_Maturity"] > curve_max), "Bond_ID"
    ].astype(str).tolist()
except Exception as exc:
    st.error("The portfolio could not be processed. Check the workbook structure and input values.")
    st.exception(exc)
    st.stop()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="eyebrow">MARKETS • FIXED INCOME • RISK</div>', unsafe_allow_html=True)
st.markdown('<p class="main-title">Portfolio Analytics</p>', unsafe_allow_html=True)
st.markdown(
    f'<p class="sub-title">Valuation date: {pd.Timestamp(valuation_date).strftime("%d %b %Y")} '
    f'&nbsp; | &nbsp; {len(analytics_df)} bonds &nbsp; | &nbsp; '
    f'{analytics_df["Issuer"].nunique()} issuers</p>',
    unsafe_allow_html=True,
)
st.warning(
    "Model outputs, not live market marks. The workbook does not contain observed bond prices, "
    "coupon dates, accrued-interest inputs, or a documented Treasury curve methodology. "
    "Treat model values and spread measures as indicative until those inputs are supplied."
)
if out_of_curve:
    st.warning("These bonds are outside the supplied Treasury curve tenor range; benchmark yields are extrapolated at the nearest endpoint: " + ", ".join(out_of_curve))

with st.expander("Model scope, assumptions and data limitations"):
    st.markdown(
        """
        - **Pricing:** the current engine builds a simplified remaining cash-flow schedule from maturity and coupon frequency. It does not use contractual coupon dates, accrued interest, settlement lag, business-day adjustments, or separate clean/dirty prices.
        - **Day count:** ACT/ACT is approximated using 365.25 days; 30/360 is simplified. These are not full instrument-specific market conventions.
        - **Portfolio value:** model price × face value × quantity; it is not an observed market value because no market prices are supplied.
        - **Spread:** the yield differential is against a linearly interpolated workbook benchmark. The curve type and timestamp are not documented, so this is not represented as a validated G-spread/OAS.
        - **Credit risk:** corporate CS01 is a DV01 proxy, not an independent credit-spread repricing result. Sovereign CS01 is set to zero by the current classification rule.
        - **Curve risk:** the maturity-bucket DV01 allocation is an allocation proxy, not independently bumped key-rate duration. Parallel scenarios shift each bond's YTM, not Treasury rates and credit spreads separately.
        """
    )
st.divider()

# Keep currency explicit: workbook contains US Treasury and US corporate identifiers.
CURRENCY = "USD"

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
tab_overview, tab_bonds, tab_risk, tab_curve, tab_data = st.tabs(
    ["Portfolio overview", "Bond analytics", "Risk & scenarios", "Treasury curve", "Holdings & data"]
)


# ---------------------------------------------------------------------------
# 1. Portfolio overview
# ---------------------------------------------------------------------------
with tab_overview:
    st.subheader("Portfolio snapshot")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Model portfolio value", money(summary["Total_Market_Value"], CURRENCY))
    k2.metric("Weighted YTM", pct(summary["Weighted_YTM_%"], 3))
    k3.metric("Modified duration", f'{summary["Weighted_Modified_Duration"]:.2f} yrs')
    k4.metric("Portfolio DV01", money(summary["Total_Portfolio_DV01"], CURRENCY))
    k5.metric("Weighted yield differential", f'{summary["Weighted_G_Spread_bps"]:.1f} bps')

    st.markdown(" ")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### Market value by sector")
        sector_df = analytics_df.groupby("Sector", as_index=False)["Market_Value"].sum()
        fig_sector = px.pie(
            sector_df, names="Sector", values="Market_Value", hole=0.62,
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_sector.update_layout(**PLOT_LAYOUT, showlegend=True,
                                 legend={"orientation": "h", "y": -0.18, "x": 0, "font": {"size": 10}},
                                 margin={"l": 8, "r": 8, "t": 10, "b": 90})
        fig_sector.update_traces(textposition="inside", textinfo="percent")
        st.plotly_chart(fig_sector, use_container_width=True)
    with right:
        st.markdown("#### Credit rating distribution")
        rating_df = analytics_df.groupby("Credit_Rating", as_index=False)["Market_Value"].sum()
        rating_df = rating_df.sort_values("Market_Value", ascending=True)
        fig_rating = px.bar(
            rating_df, x="Market_Value", y="Credit_Rating", orientation="h",
            title="Market value by rating", text_auto=".3s",
        )
        fig_rating.update_layout(**PLOT_LAYOUT, xaxis_title="Market value (USD)", yaxis_title="")
        st.plotly_chart(fig_rating, use_container_width=True)

    st.markdown("#### Maturity profile")
    maturity_view = analytics_df.copy()
    maturity_view["Maturity_Year"] = maturity_view["Maturity_Date"].dt.year.astype(str)
    maturity_df = maturity_view.groupby("Maturity_Year", as_index=False).agg(
        Market_Value=("Market_Value", "sum"), DV01=("DV01_Position", "sum")
    )
    fig_maturity = px.bar(
        maturity_df, x="Maturity_Year", y="Market_Value", hover_data=["DV01"],
        title="Market value by maturity year", text_auto=".3s",
    )
    fig_maturity.update_layout(**PLOT_LAYOUT, xaxis_title="Maturity year", yaxis_title="Market value (USD)")
    st.plotly_chart(fig_maturity, use_container_width=True)

    st.markdown("#### Aggregate risk measures")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Macaulay duration", f'{summary["Weighted_Macaulay_Duration"]:.2f} yrs')
    r2.metric("Convexity", f'{summary["Weighted_Convexity"]:.2f}')
    r3.metric("Corporate CS01 proxy", money(summary["Total_Portfolio_CS01"], CURRENCY))
    r4.metric("Weighted yield differential", f'{summary["Weighted_G_Spread_bps"]:.1f} bps')


# ---------------------------------------------------------------------------
# 2. Bond-level analytics
# ---------------------------------------------------------------------------
with tab_bonds:
    st.subheader("Bond analytics")
    bond_ids = analytics_df["Bond_ID"].astype(str).tolist()
    selected_id = st.selectbox("Select a bond", bond_ids)
    bond = analytics_df.loc[analytics_df["Bond_ID"].astype(str) == selected_id].iloc[0]

    st.markdown(f"#### {bond['Issuer']}")
    st.caption(
        f"{bond['Bond_ID']}  |  {bond['ISIN']}  |  {bond['Sector']}  |  "
        f"{bond['Credit_Rating']}  |  Matures {pd.Timestamp(bond['Maturity_Date']).strftime('%d %b %Y')}"
    )
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Model price (per face value)", f'{bond["Clean_or_Model_Price"]:,.2f}')
    b2.metric("Model position value", money(bond["Market_Value"], CURRENCY))
    b3.metric("YTM", pct(float(bond["Yield_to_Maturity"]) * 100, 3))
    b4.metric("Modified duration", f'{bond["Modified_Duration"]:.3f}')
    b5.metric("DV01", money(bond["DV01_Position"], CURRENCY))

    details_left, details_right = st.columns(2)
    with details_left:
        st.markdown("#### Instrument terms")
        terms = pd.DataFrame(
            {
                "Field": ["Face value", "Quantity", "Coupon rate", "Payment frequency", "Bond type", "Day count"],
                "Value": [
                    money(float(bond["Face_Value"]), CURRENCY),
                    f'{float(bond["Quantity"]):,.0f}',
                    pct(float(bond["Coupon_Rate"]) * 100, 3),
                    f'{int(bond["Frequency"])} per year',
                    str(bond["Bond_Type"]),
                    str(bond["Day_Count"]),
                ],
            }
        )
        st.dataframe(terms, hide_index=True, use_container_width=True)
    with details_right:
        st.markdown("#### Risk and spread measures")
        risk_fields = [
            ("Years to maturity", f'{bond["Years_to_Maturity"]:.2f}'),
            ("Macaulay duration", f'{bond["Macaulay_Duration"]:.4f}'),
            ("Modified duration", f'{bond["Modified_Duration"]:.4f}'),
            ("Convexity", f'{bond["Convexity"]:.4f}'),
            ("DV01 per bond", money(float(bond["DV01_Per_Bond"]), CURRENCY, decimals=4)),
            ("Indicative yield differential", f'{bond["G_Spread_bps"]:.1f} bps'),
            ("CS01 proxy / position", money(float(bond["CS01_Position"]), CURRENCY, decimals=2)),
        ]
        st.dataframe(pd.DataFrame(risk_fields, columns=["Measure", "Value"]), hide_index=True, use_container_width=True)

    analytic_dv01 = float(bond["Modified_Duration"]) * float(bond["Clean_or_Model_Price"]) * 0.0001
    bump_dv01 = float(bond["DV01_Per_Bond"])
    dv01_gap = bump_dv01 - analytic_dv01
    st.caption(
        f"DV01 validation (per bond): central-difference repricing = {money(bump_dv01, CURRENCY, decimals=4)}; "
        f"duration approximation = {money(analytic_dv01, CURRENCY, decimals=4)}; "
        f"difference = {money(dv01_gap, CURRENCY, decimals=6)}. "
        "This checks internal numerical consistency under the current pricing engine, not market-convention accuracy."
    )

    st.markdown("#### Position contribution")
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio weight", pct(float(bond["Portfolio_Weight_%"])))
    c2.metric("DV01 contribution", pct(float(bond["DV01_Contribution_%"])))
    c3.metric("Benchmark yield", pct(float(bond["Benchmark_Yield"]) * 100, 3))

    # Price sensitivity is calculated from the existing bond-pricing function
    # through the portfolio scenario engine; this chart isolates the selected bond
    # by repricing its cash flows using the same engine's exact-repricing convention.
    from src.bond_pricing import bond_price_from_ytm
    shock_values = np.array([-200, -150, -100, -50, -25, 0, 25, 50, 100, 150, 200])
    base_yield = float(bond["Yield_to_Maturity"])
    bond_scenario = []
    for shock in shock_values:
        shocked_yield = max(base_yield + shock / 10000.0, -0.02)
        shocked_price = bond_price_from_ytm(
            ytm=shocked_yield,
            maturity_years=float(bond["Years_to_Maturity"]),
            face_value=float(bond["Face_Value"]),
            coupon_rate=float(bond["Coupon_Rate"]),
            frequency=int(bond["Frequency"]),
            bond_type=str(bond["Bond_Type"]),
        )
        bond_scenario.append({
            "Shock_bps": int(shock),
            "Price": shocked_price,
            "Position_Value": shocked_price * float(bond["Quantity"]),
        })
    bond_scenario_df = pd.DataFrame(bond_scenario)
    fig_bond = px.line(
        bond_scenario_df, x="Shock_bps", y="Price", markers=True,
        title="Model price under parallel yield shocks",
    )
    fig_bond.add_vline(x=0, line_dash="dot", line_color="#9ca3af")
    fig_bond.update_layout(**PLOT_LAYOUT, xaxis_title="Yield shock (bps)", yaxis_title="Price per bond")
    st.plotly_chart(fig_bond, use_container_width=True)


# ---------------------------------------------------------------------------
# 3. Portfolio risk and scenario analysis
# ---------------------------------------------------------------------------
with tab_risk:
    st.subheader("Portfolio risk")
    st.markdown("#### Maturity-bucket DV01 allocation (proxy)")
    krd_left, krd_right = st.columns([1.1, 1])
    with krd_left:
        fig_krd = px.bar(
            krd_df, x="Tenor", y="Key_Rate_Duration", text="Key_Rate_Duration",
            title="Duration-equivalent allocation by maturity bucket",
        )
        fig_krd.update_layout(**PLOT_LAYOUT, xaxis_title="Maturity bucket", yaxis_title="Duration-equivalent contribution")
        st.plotly_chart(fig_krd, use_container_width=True)
    with krd_right:
        fig_krd_dv01 = px.bar(
            krd_df, x="Tenor", y="Key_Rate_DV01", text="Key_Rate_DV01",
            title="DV01 allocation by tenor",
        )
        fig_krd_dv01.update_layout(**PLOT_LAYOUT, xaxis_title="Maturity bucket", yaxis_title="Allocated DV01 (USD)")
        st.plotly_chart(fig_krd_dv01, use_container_width=True)

    st.caption("This is a linear maturity allocation of total DV01. It is not a true key-rate duration calculation because individual curve nodes are not shocked and bonds are not repriced against a zero/spot curve.")
    st.markdown("#### Parallel yield shocks")
    shock_range = st.slider(
        "Scenario range (basis points)", min_value=25, max_value=300,
        value=200, step=25, help="Displays symmetric positive and negative parallel shifts."
    )
    selected_shocks = sorted(set([-shock_range, -100, -50, -25, 0, 25, 50, 100, shock_range]))
    selected_shocks = [x for x in selected_shocks if abs(x) <= shock_range]
    scenario_view = run_parallel_rate_shocks(analytics_df, shocks_bps=selected_shocks)

    fig_scenarios = go.Figure()
    fig_scenarios.add_trace(go.Scatter(
        x=scenario_view["Shock_bps"], y=scenario_view["Exact_PnL"],
        mode="lines+markers", name="Exact repricing",
    ))
    fig_scenarios.add_trace(go.Scatter(
        x=scenario_view["Shock_bps"], y=scenario_view["Duration_Only_PnL"],
        mode="lines+markers", name="Duration only",
    ))
    fig_scenarios.add_trace(go.Scatter(
        x=scenario_view["Shock_bps"], y=scenario_view["Duration_Convexity_PnL"],
        mode="lines+markers", name="Duration + convexity",
    ))
    fig_scenarios.add_hline(y=0, line_dash="dot", line_color="#9ca3af")
    fig_scenarios.update_layout(**PLOT_LAYOUT, title="Portfolio P&L under parallel shifts",
                                xaxis_title="Yield shock (bps)", yaxis_title="P&L (USD)")
    st.plotly_chart(fig_scenarios, use_container_width=True)
    st.dataframe(
        scenario_view.style.format({
            "Shocked_Market_Value": "${:,.2f}", "Exact_PnL": "${:,.2f}",
            "Duration_Only_PnL": "${:,.2f}", "Duration_Convexity_PnL": "${:,.2f}",
            "Convexity_Gain_vs_Linear": "${:,.2f}",
        }),
        hide_index=True, use_container_width=True,
    )
    st.caption(
        "Exact repricing revalues each bond using the existing cash-flow pricing function. "
        "Duration and duration-plus-convexity are portfolio-level approximations. "
        "These scenarios apply a parallel shift to each bond's YTM. They do not separate Treasury-rate risk from issuer-spread risk and are not key-rate curve shocks."
    )


# ---------------------------------------------------------------------------
# 4. Treasury benchmark curve
# ---------------------------------------------------------------------------
with tab_curve:
    st.subheader("Treasury benchmark curve")
    curve_plot = curve_raw.copy()
    curve_plot["Benchmark_Yield_Pct"] = curve_plot["Benchmark_Yield"] * 100
    fig_curve = go.Figure()
    fig_curve.add_trace(go.Scatter(
        x=curve_plot["Tenor_Years"], y=curve_plot["Benchmark_Yield_Pct"],
        mode="lines+markers+text", text=curve_plot["Tenor_Label"], textposition="top center",
        name="Benchmark Treasury yield",
    ))
    fig_curve.update_layout(**PLOT_LAYOUT, title="Treasury benchmark yields by tenor",
                            xaxis_title="Tenor (years)", yaxis_title="Benchmark yield (%)")
    st.plotly_chart(fig_curve, use_container_width=True)

    st.markdown("#### Indicative yield differential vs Treasury benchmark")
    spread_view = analytics_df.sort_values("G_Spread_bps", ascending=True)
    fig_spread = px.bar(
        spread_view, x="G_Spread_bps", y="Bond_ID", orientation="h",
        color="Sector", hover_data=["Issuer", "Yield_to_Maturity", "Benchmark_Yield", "Credit_Rating"],
        title="Yield differential to interpolated workbook benchmark",
    )
    fig_spread.update_layout(**PLOT_LAYOUT, xaxis_title="Yield differential (bps)", yaxis_title="Bond")
    st.plotly_chart(fig_spread, use_container_width=True)
    st.dataframe(
        curve_raw.rename(columns={"Tenor_Years": "Tenor (years)", "Tenor_Label": "Tenor", "Benchmark_Yield": "Yield"})
        .style.format({"Yield": "{:.3%}"}),
        hide_index=True, use_container_width=True,
    )
    st.caption("Benchmark yields are taken directly from the workbook and linearly interpolated by remaining maturity. The workbook does not identify whether these are par, zero, or fitted spot rates; the differential is therefore indicative, not a validated G-spread.")


# ---------------------------------------------------------------------------
# 5. Holdings and downloadable outputs
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("Holdings and calculated metrics")
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    sectors = sorted(analytics_df["Sector"].dropna().astype(str).unique())
    ratings = sorted(analytics_df["Credit_Rating"].dropna().astype(str).unique())
    sector_filter = filter_col1.multiselect("Sector", sectors, default=sectors)
    rating_filter = filter_col2.multiselect("Credit rating", ratings, default=ratings)
    bond_type_filter = filter_col3.multiselect(
        "Bond type", sorted(analytics_df["Bond_Type"].dropna().astype(str).unique()),
        default=sorted(analytics_df["Bond_Type"].dropna().astype(str).unique()),
    )
    filtered = analytics_df[
        analytics_df["Sector"].astype(str).isin(sector_filter)
        & analytics_df["Credit_Rating"].astype(str).isin(rating_filter)
        & analytics_df["Bond_Type"].astype(str).isin(bond_type_filter)
    ].copy()

    display_cols = [
        "Bond_ID", "Issuer", "Sector", "Credit_Rating", "Bond_Type", "Maturity_Date",
        "Coupon_Rate", "Yield_to_Maturity", "Clean_or_Model_Price", "Market_Value",
        "Modified_Duration", "Convexity", "DV01_Position", "G_Spread_bps",
        "CS01_Position", "Portfolio_Weight_%",
    ]
    st.caption(f"Showing {len(filtered)} of {len(analytics_df)} holdings")
    st.dataframe(
        filtered[display_cols].style.format({
            "Maturity_Date": lambda x: pd.Timestamp(x).strftime("%d %b %Y"),
            "Coupon_Rate": "{:.3%}", "Yield_to_Maturity": "{:.3%}",
            "Clean_or_Model_Price": "{:,.3f}", "Market_Value": "${:,.2f}",
            "Modified_Duration": "{:.3f}", "Convexity": "{:.3f}",
            "DV01_Position": "${:,.2f}", "G_Spread_bps": "{:.1f}",
            "CS01_Position": "${:,.2f}", "Portfolio_Weight_%": "{:.2f}%",
        }),
        hide_index=True, use_container_width=True,
    )

    csv_bytes = analytics_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download enriched portfolio (CSV)", data=csv_bytes,
        file_name=f"bond_portfolio_analytics_{safe_download_name(valuation_date)}.csv",
        mime="text/csv",
    )

    st.markdown("#### Calculation notes")
    st.caption(
        "The exported fields retain the engine's internal names for traceability. `Market_Value` "
        "is model price × face value × quantity; `G_Spread_bps` is an indicative yield differential; "
        "`CS01_Position` is a DV01 proxy for corporate bonds; and the key-rate output is a linear "
        "maturity allocation. These are not substitutes for market-price, coupon-schedule, accrued-interest, "
        "spread-curve, or key-rate repricing data."
    )

st.divider()
st.markdown(
    '<p class="note">FIXED INCOME PORTFOLIO ANALYTICS &nbsp; • &nbsp; '
    'Model outputs are dependent on workbook inputs and the conventions implemented in the source modules.</p>',
    unsafe_allow_html=True,
)