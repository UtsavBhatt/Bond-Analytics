from datetime import date, datetime
from typing import Union
import numpy as np
import pandas as pd
from src.bond_pricing import calculate_bond_analytics, bond_price_from_ytm


KEY_RATE_TENORS = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]


def load_portfolio_data(excel_path: str = "data/bond_portfolio.xlsx") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Portfolio and Treasury_Curve tabs from the Excel workbook."""
    portfolio_df = pd.read_excel(excel_path, sheet_name="Portfolio")
    curve_df = pd.read_excel(excel_path, sheet_name="Treasury_Curve").sort_values("Tenor_Years")
    return portfolio_df, curve_df


def interpolate_benchmark_yield(maturity_years: float, curve_df: pd.DataFrame) -> float:
    """Linearly interpolate risk-free Treasury yield for a given maturity in years."""
    tenors = curve_df["Tenor_Years"].astype(float).values
    yields = curve_df["Benchmark_Yield"].astype(float).values
    return float(np.interp(maturity_years, tenors, yields))


def enrich_portfolio_analytics(
    portfolio_df: pd.DataFrame,
    curve_df: pd.DataFrame,
    valuation_date: Union[str, date, datetime] = "2026-12-08",
) -> pd.DataFrame:
    """Compute bond-level pricing, risk metrics, interpolated benchmark yields, and G-Spreads."""
    records = []
    for _, row in portfolio_df.iterrows():
        analytics = calculate_bond_analytics(
            valuation_date=valuation_date,
            maturity_date=row["Maturity_Date"],
            ytm=float(row["Yield_to_Maturity"]),
            face_value=float(row["Face_Value"]),
            coupon_rate=float(row["Coupon_Rate"]),
            frequency=int(row["Frequency"]),
            quantity=float(row["Quantity"]),
            day_count=str(row.get("Day_Count", "ACT/ACT")),
            bond_type=str(row.get("Bond_Type", "Fixed")),
        )

        t_mat = analytics["Years_to_Maturity"]
        bench_ytm = interpolate_benchmark_yield(t_mat, curve_df)
        g_spread_bps = (float(row["Yield_to_Maturity"]) - bench_ytm) * 10000.0
        # Sovereign bonds have 0 credit spread sensitivity; corporate bonds carry CS01 = DV01
        is_sovereign = str(row["Sector"]).strip().lower() == "sovereign"
        cs01_position = 0.0 if is_sovereign else analytics["DV01_Position"]

        record = {
            **row.to_dict(),
            **analytics,
            "Benchmark_Yield": round(bench_ytm, 5),
            "G_Spread_bps": round(g_spread_bps, 1),
            "CS01_Position": round(cs01_position, 2),
        }
        records.append(record)

    enriched_df = pd.DataFrame(records)
    total_mv = enriched_df["Market_Value"].sum()
    enriched_df["Portfolio_Weight_%"] = (enriched_df["Market_Value"] / total_mv * 100.0).round(2)
    enriched_df["DV01_Contribution_%"] = (
        enriched_df["DV01_Position"] / enriched_df["DV01_Position"].sum() * 100.0
    ).round(2)
    return enriched_df


def compute_portfolio_summary(enriched_df: pd.DataFrame) -> dict[str, float]:
    """Aggregate market-value-weighted portfolio risk and yield metrics."""
    total_mv = float(enriched_df["Market_Value"].sum())
    weights = enriched_df["Market_Value"] / total_mv

    w_ytm = float(np.sum(weights * enriched_df["Yield_to_Maturity"]))
    w_mod_dur = float(np.sum(weights * enriched_df["Modified_Duration"]))
    w_mac_dur = float(np.sum(weights * enriched_df["Macaulay_Duration"]))
    w_conv = float(np.sum(weights * enriched_df["Convexity"]))
    w_g_spread = float(np.sum(weights * enriched_df["G_Spread_bps"]))
    total_dv01 = float(enriched_df["DV01_Position"].sum())
    total_cs01 = float(enriched_df["CS01_Position"].sum())

    return {
        "Total_Market_Value": round(total_mv, 2),
        "Weighted_YTM_%": round(w_ytm * 100.0, 3),
        "Weighted_Macaulay_Duration": round(w_mac_dur, 3),
        "Weighted_Modified_Duration": round(w_mod_dur, 3),
        "Weighted_Convexity": round(w_conv, 2),
        "Weighted_G_Spread_bps": round(w_g_spread, 1),
        "Total_Portfolio_DV01": round(total_dv01, 2),
        "Total_Portfolio_CS01": round(total_cs01, 2),
    }


def compute_key_rate_durations(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Allocate each bond's Modified Duration and DV01 across standard key rate tenors via linear tent weights."""
    total_mv = float(enriched_df["Market_Value"].sum())
    krd_dv01 = {t: 0.0 for t in KEY_RATE_TENORS}

    for _, row in enriched_df.iterrows():
        t_mat = float(row["Years_to_Maturity"])
        dv01 = float(row["DV01_Position"])

        if t_mat <= KEY_RATE_TENORS[0]:
            krd_dv01[KEY_RATE_TENORS[0]] += dv01
        elif t_mat >= KEY_RATE_TENORS[-1]:
            krd_dv01[KEY_RATE_TENORS[-1]] += dv01
        else:
            for i in range(len(KEY_RATE_TENORS) - 1):
                t_low, t_high = KEY_RATE_TENORS[i], KEY_RATE_TENORS[i + 1]
                if t_low <= t_mat <= t_high:
                    w_high = (t_mat - t_low) / (t_high - t_low)
                    w_low = 1.0 - w_high
                    krd_dv01[t_low] += dv01 * w_low
                    krd_dv01[t_high] += dv01 * w_high
                    break

    rows = []
    for tenor in KEY_RATE_TENORS:
        dv01_val = krd_dv01[tenor]
        # KRD = (KRD_DV01 / 0.0001) / Total_Market_Value
        krd_val = (dv01_val / 0.0001) / total_mv if total_mv > 0 else 0.0
        rows.append({
            "Tenor": f"{int(tenor)}Y",
            "Tenor_Years": tenor,
            "Key_Rate_Duration": round(krd_val, 4),
            "Key_Rate_DV01": round(dv01_val, 2),
        })
    return pd.DataFrame(rows)


def run_parallel_rate_shocks(
    enriched_df: pd.DataFrame,
    shocks_bps: list[int] = None,
) -> pd.DataFrame:
    """Compare Exact Repricing vs. Duration-Only and Duration+Convexity approximations across yield shocks."""
    if shocks_bps is None:
        shocks_bps = [-200, -150, -100, -50, -25, 0, 25, 50, 100, 150, 200]

    base_mv = float(enriched_df["Market_Value"].sum())
    # Use full-precision bond analytics for scenario approximations.
    # compute_portfolio_summary rounds display values and should not feed calculations.
    weights = enriched_df["Market_Value"] / base_mv if base_mv else enriched_df["Market_Value"] * 0.0
    port_dur = float(np.sum(weights * enriched_df["Modified_Duration"]))
    port_conv = float(np.sum(weights * enriched_df["Convexity"]))

    results = []
    for bps in shocks_bps:
        dy = bps / 10000.0
        shocked_mv = 0.0
        for _, row in enriched_df.iterrows():
            new_ytm = max(float(row["Yield_to_Maturity"]) + dy, -0.02)
            new_price = bond_price_from_ytm(
                ytm=new_ytm,
                maturity_years=float(row["Years_to_Maturity"]),
                face_value=float(row["Face_Value"]),
                coupon_rate=float(row["Coupon_Rate"]),
                frequency=int(row["Frequency"]),
                bond_type=str(row.get("Bond_Type", "Fixed")),
            )
            shocked_mv += new_price * float(row["Quantity"])

        exact_pnl = shocked_mv - base_mv
        dur_only_pnl = -port_dur * dy * base_mv
        dur_conv_pnl = (-port_dur * dy + 0.5 * port_conv * (dy ** 2)) * base_mv

        results.append({
            "Shock_bps": bps,
            "Shocked_Market_Value": round(shocked_mv, 2),
            "Exact_PnL": round(exact_pnl, 2),
            "Duration_Only_PnL": round(dur_only_pnl, 2),
            "Duration_Convexity_PnL": round(dur_conv_pnl, 2),
            "Convexity_Gain_vs_Linear": round(exact_pnl - dur_only_pnl, 2),
        })
    return pd.DataFrame(results)

