from pathlib import Path
from functools import lru_cache

import pandas as pd


# ============================================================
# LONG-TERM SEASONAL THREE-LEVEL TARIFF ENGINE
# ============================================================
#
# Real data:
#   Annual sector-level electricity prices for California.
#
# Model:
#   Actual annual base price
#       × seasonal factor
#       × daily TOU factor
#
# This way:
#   - real year-to-year price changes are preserved,
#   - seasonality is added,
#   - three price levels are created within each day.
#
# IMPORTANT:
# This is not a real 15-minute spot/LMP price model.
# It should be described as a
# "Historical annual retail price calibrated seasonal TOU".
# ============================================================


PRICE_CSV_FILE = (
    Path(__file__).resolve().parent / "California_Annual_Electricity_Prices.csv"
)


# ============================================================
# SEASONAL FACTORS
# ============================================================
#
# Each of the four seasons lasts 3 months, so:
#
# (0.95 + 0.90 + 1.15 + 1.00) / 4 = 1.00
#
# This preserves the annual average price level.
# ============================================================

SEASON_FACTORS = {"winter": 0.95, "spring": 0.90, "summer": 1.15, "fall": 1.00}


# ============================================================
# THREE-LEVEL TIME-OF-USE FACTORS
# ============================================================
#
# Off-Peak : 00:00 - 07:00  -> 7 hours
# Normal   : 07:00 - 16:00  -> 9 hours
# Peak     : 16:00 - 21:00  -> 5 hours
# Normal   : 21:00 - 24:00  -> 3 hours
#
# Normal total = 12 hours
#
# Daily weighted average:
#
# 7×0.75 + 12×1.00 + 5×1.35 = 24
#
# so the daily average factor = 1.00
# ============================================================

TOU_FACTORS = {"off_peak": 0.75, "normal": 1.00, "peak": 1.35}


# ============================================================
# CSV LOADING
# ============================================================


@lru_cache(maxsize=4)
def load_annual_price_data(csv_path=None):

    if csv_path is None:

        path = PRICE_CSV_FILE

    else:

        path = Path(csv_path)

    if not path.exists():

        raise FileNotFoundError(f"Electricity price CSV file not found: " f"{path}")

    df = pd.read_csv(path)

    required_columns = {
        "Year",
        "Residential_cents_kWh",
        "Commercial_cents_kWh",
        "Industrial_cents_kWh",
        "Commercial_USD_kWh",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:

        raise ValueError(
            "Price CSV file is missing columns: " f"{sorted(missing_columns)}"
        )

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

    df = df.dropna(subset=["Year"]).copy()

    df["Year"] = df["Year"].astype(int)

    return df


# ============================================================
# SEASON LOOKUP
# ============================================================


def get_season(month):

    month = int(month)

    if month in [12, 1, 2]:

        return "winter"

    elif month in [3, 4, 5]:

        return "spring"

    elif month in [6, 7, 8]:

        return "summer"

    elif month in [9, 10, 11]:

        return "fall"

    raise ValueError(f"Invalid month: {month}")


# ============================================================
# ACTUAL ANNUAL BASE PRICE
# ============================================================


def get_annual_base_price(year, sector="commercial", csv_path=None):

    df = load_annual_price_data(csv_path)

    year = int(year)

    row = df[df["Year"] == year]

    if len(row) == 0:

        available_years = sorted(df["Year"].unique().tolist())

        raise ValueError(
            f"No price data found for year {year}. "
            f"Available years: {available_years}"
        )

    sector = str(sector).strip().lower()

    if sector == "commercial":

        # The CSV already provides this column in $/kWh
        price_usd_kwh = float(row.iloc[0]["Commercial_USD_kWh"])

    elif sector == "residential":

        price_usd_kwh = float(row.iloc[0]["Residential_cents_kWh"]) / 100.0

    elif sector == "industrial":

        price_usd_kwh = float(row.iloc[0]["Industrial_cents_kWh"]) / 100.0

    else:

        raise ValueError(
            "sector must be one of "
            "'commercial', "
            "'residential' or "
            "'industrial'."
        )

    return price_usd_kwh


# ============================================================
# TOU PERIOD OF AN HOUR
# ============================================================


def get_tou_period(hour):

    hour = int(hour)

    if hour < 0 or hour > 23:

        raise ValueError("Hour must be between 0 and 23.")

    # 00:00 - 07:00
    if 0 <= hour < 7:

        return "off_peak"

    # 07:00 - 16:00
    elif 7 <= hour < 16:

        return "normal"

    # 16:00 - 21:00
    elif 16 <= hour < 21:

        return "peak"

    # 21:00 - 24:00
    else:

        return "normal"


# ============================================================
# 24-HOUR TARIFF FOR A REPRESENTATIVE DATE
# ============================================================


def get_tariff_profile(representative_date, sector="commercial", csv_path=None):

    date = pd.Timestamp(representative_date).normalize()

    year = int(date.year)

    month = int(date.month)

    # --------------------------------------------------------
    # 1) ACTUAL ANNUAL BASE PRICE
    # --------------------------------------------------------

    annual_base_price = get_annual_base_price(
        year=year, sector=sector, csv_path=csv_path
    )

    # --------------------------------------------------------
    # 2) SEASONAL FACTOR
    # --------------------------------------------------------

    season = get_season(month)

    season_factor = SEASON_FACTORS[season]

    seasonal_base_price = annual_base_price * season_factor

    # --------------------------------------------------------
    # 3) THREE DAILY TARIFF LEVELS
    # --------------------------------------------------------

    off_peak_price = seasonal_base_price * TOU_FACTORS["off_peak"]

    normal_price = seasonal_base_price * TOU_FACTORS["normal"]

    peak_price = seasonal_base_price * TOU_FACTORS["peak"]

    # --------------------------------------------------------
    # 4) 24-HOUR PRICE VECTOR
    # --------------------------------------------------------

    hourly_prices = []

    hourly_periods = []

    for hour in range(24):

        period = get_tou_period(hour)

        hourly_periods.append(period)

        if period == "off_peak":

            price = off_peak_price

        elif period == "normal":

            price = normal_price

        else:

            price = peak_price

        hourly_prices.append(float(price))

    daily_average_price = sum(hourly_prices) / 24.0

    return {
        "date": str(date.date()),
        "year": year,
        "month": month,
        "season": season,
        "sector": sector,
        "annual_base_price": annual_base_price,
        "season_factor": season_factor,
        "seasonal_base_price": seasonal_base_price,
        "off_peak_price": off_peak_price,
        "normal_price": normal_price,
        "peak_price": peak_price,
        "hourly_prices": hourly_prices,
        "hourly_periods": hourly_periods,
        "daily_average_price": daily_average_price,
        # ============================================================
        # TARIFF METHODOLOGY
        # ============================================================
        "tariff_model": (
            "Historical annual retail base price " "+ seasonal factor + three-level TOU"
        ),
        "price_source_type": "Retail",
        "is_spot_lmp": False,
        "source_base_resolution": "Annual",
        "optimization_time_step_minutes": 60,
        "subhourly_preprocessing_supported": True,
    }


# ============================================================
# 24-DIMENSIONAL PRICE FEATURE VECTOR
# FOR REPRESENTATIVE-DAY CLUSTERING
# ============================================================


def build_tariff_feature_vector(
    representative_date, sector="commercial", csv_path=None
):

    tariff = get_tariff_profile(
        representative_date=representative_date, sector=sector, csv_path=csv_path
    )

    return list(tariff["hourly_prices"])
