from datetime import date, datetime
from typing import Union
import numpy as np
from scipy.optimize import brentq


def _parse_date(d: Union[str, date, datetime]) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()


def year_fraction(
    start_date: Union[str, date, datetime],
    end_date: Union[str, date, datetime],
    day_count: str = "ACT/ACT",
) -> float:
    """Compute time in years between start_date and end_date under ACT/ACT or 30/360."""
    d1 = _parse_date(start_date)
    d2 = _parse_date(end_date)
    if d2 <= d1:
        return 0.0

    dc = (day_count or "ACT/ACT").upper().strip()
    if dc == "30/360":
        y1, m1, day1 = d1.year, d1.month, min(d1.day, 30)
        y2, m2, day2 = d2.year, d2.month, min(d2.day, 30) if day1 == 30 else d2.day
        days_360 = (y2 - y1) * 360 + (m2 - m1) * 30 + (day2 - day1)
        return max(days_360 / 360.0, 0.0)

    # Default: ACT/ACT approximation using average calendar year length
    return (d2 - d1).days / 365.25


def _schedule_times_and_flows(
    maturity_years: float,
    face_value: float,
    coupon_rate: float,
    frequency: int,
    bond_type: str = "Fixed",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate remaining payment times (in years) and cash flows."""
    btype = (bond_type or "Fixed").lower().strip()
    freq = max(int(frequency or 2), 1)

    if maturity_years <= 0:
        return np.array([]), np.array([])

    if btype in {"zero", "zero-coupon", "strips"} or coupon_rate == 0.0:
        times = np.array([maturity_years], dtype=float)
        flows = np.array([float(face_value)], dtype=float)
        return times, flows

    # Build backward from maturity at exact coupon intervals so final payment lands on maturity
    step = 1.0 / freq
    times_list = []
    t = maturity_years
    while t > 1e-9:
        times_list.append(round(t, 8))
        t -= step
    times = np.array(sorted(times_list), dtype=float)

    coupon_pmt = float(face_value) * float(coupon_rate) / freq
    flows = np.full_like(times, coupon_pmt, dtype=float)
    flows[-1] += float(face_value)
    return times, flows


def bond_price_from_ytm(
    ytm: float,
    maturity_years: float,
    face_value: float = 1000.0,
    coupon_rate: float = 0.0,
    frequency: int = 2,
    bond_type: str = "Fixed",
) -> float:
    """Compute bond price (per bond) given annualized nominal YTM."""
    times, flows = _schedule_times_and_flows(
        maturity_years, face_value, coupon_rate, frequency, bond_type
    )
    if len(flows) == 0:
        return float(face_value)

    freq = max(int(frequency or 2), 1)
    y_per = float(ytm) / freq
    # Use continuous/fractional period exponent t * freq for non-standard stub periods
    discount_factors = (1.0 + y_per) ** (times * freq)
    return float(np.sum(flows / discount_factors))


def solve_ytm(
    target_price: float,
    maturity_years: float,
    face_value: float = 1000.0,
    coupon_rate: float = 0.0,
    frequency: int = 2,
    bond_type: str = "Fixed",
) -> float:
    """Solve for annualized nominal YTM given a target bond price."""
    if maturity_years <= 0:
        return 0.0

    def objective(y: float) -> float:
        return (
            bond_price_from_ytm(
                y, maturity_years, face_value, coupon_rate, frequency, bond_type
            )
            - target_price
        )

    return float(brentq(objective, -0.05, 0.50, xtol=1e-10, maxiter=200))


def calculate_bond_analytics(
    valuation_date: Union[str, date, datetime],
    maturity_date: Union[str, date, datetime],
    ytm: float,
    face_value: float = 1000.0,
    coupon_rate: float = 0.0,
    frequency: int = 2,
    quantity: float = 1.0,
    day_count: str = "ACT/ACT",
    bond_type: str = "Fixed",
) -> dict[str, float]:
    """Compute price, market value, Macaulay/Modified Duration, Convexity, and DV01."""
    t_mat = year_fraction(valuation_date, maturity_date, day_count=day_count)
    times, flows = _schedule_times_and_flows(
        t_mat, face_value, coupon_rate, frequency, bond_type
    )

    freq = max(int(frequency or 2), 1)
    y_per = float(ytm) / freq

    if len(flows) == 0:
        price = float(face_value)
        mac_dur = 0.0
        mod_dur = 0.0
        convexity = 0.0
    else:
        periods = times * freq
        pv_cfs = flows / ((1.0 + y_per) ** periods)
        price = float(np.sum(pv_cfs))
        mac_dur = float(np.sum(times * pv_cfs) / price)
        mod_dur = float(mac_dur / (1.0 + y_per))
        # Second derivative d^2P/dy^2 divided by P (annualized)
        convexity = float(
            np.sum(pv_cfs * periods * (periods + 1.0))
            / (price * ((1.0 + y_per) ** 2) * (freq ** 2))
        )

    market_value = float(price * quantity)
    # Dollar Value of 1 basis point (0.0001) for the entire position
    dv01_per_bond = mod_dur * price * 0.0001
    dv01_position = dv01_per_bond * float(quantity)
    # Dollar convexity per $100 or per bond for +100 bps shock: 0.5 * Conv * Price * (dy)^2
    dollar_convexity_position = 0.5 * convexity * market_value * (0.01 ** 2)

    return {
        "Years_to_Maturity": round(t_mat, 4),
        "Clean_or_Model_Price": round(price, 4),
        "Market_Value": round(market_value, 2),
        "Macaulay_Duration": round(mac_dur, 4),
        "Modified_Duration": round(mod_dur, 4),
        "Convexity": round(convexity, 4),
        "DV01_Per_Bond": round(dv01_per_bond, 4),
        "DV01_Position": round(dv01_position, 2),
        "Dollar_Convexity_100bps": round(dollar_convexity_position, 2),
    }

