from copy import deepcopy
import pandas as pd
from network_engine import get_network_bus_zone

# ============================================================
# RESIDENTIAL / INDUSTRIAL / COMMERCIAL
# LONG-TERM LOAD PROFILE ENGINE
# ============================================================

# ------------------------------------------------------------
# 1) REFERENCE 24-HOUR PROFILES
# ------------------------------------------------------------

BASE_LOAD_PROFILES = {
    "commercial": [
        0.10,
        0.10,
        0.10,
        0.10,
        0.12,
        0.15,
        0.30,
        0.60,
        0.85,
        0.95,
        0.98,
        1.00,
        0.95,
        0.98,
        1.00,
        0.95,
        0.80,
        0.50,
        0.30,
        0.20,
        0.15,
        0.10,
        0.10,
        0.10,
    ],
    "industrial": [
        0.80,
        0.80,
        0.82,
        0.85,
        0.85,
        0.85,
        0.75,
        0.85,
        0.95,
        1.00,
        0.98,
        0.95,
        0.85,
        0.95,
        1.00,
        0.95,
        0.85,
        0.80,
        0.85,
        0.90,
        0.90,
        0.90,
        0.85,
        0.80,
    ],
    "residential": [
        0.30,
        0.25,
        0.22,
        0.20,
        0.22,
        0.25,
        0.35,
        0.55,
        0.60,
        0.50,
        0.45,
        0.45,
        0.40,
        0.40,
        0.45,
        0.50,
        0.65,
        0.85,
        0.95,
        1.00,
        0.90,
        0.80,
        0.60,
        0.40,
    ],
}


# ============================================================
# 2) GENERIC NETWORK ZONING
# IEEE-33 / IEEE-69
# ============================================================


def get_bus_zone(bus_number, network_key="IEEE33"):

    return get_network_bus_zone(network_key=network_key, bus_number=bus_number)


MONTH_FACTORS = {
    "residential": {
        1: 1.15,
        2: 1.12,
        3: 1.04,
        4: 0.96,
        5: 0.93,
        6: 1.00,
        7: 1.08,
        8: 1.10,
        9: 1.02,
        10: 0.96,
        11: 1.05,
        12: 1.14,
    },
    "commercial": {
        1: 1.02,
        2: 1.00,
        3: 0.98,
        4: 0.98,
        5: 1.02,
        6: 1.08,
        7: 1.12,
        8: 1.11,
        9: 1.05,
        10: 1.00,
        11: 1.02,
        12: 1.04,
    },
    "industrial": {
        1: 0.98,
        2: 1.00,
        3: 1.02,
        4: 1.02,
        5: 1.03,
        6: 1.02,
        7: 1.00,
        8: 0.98,
        9: 1.02,
        10: 1.03,
        11: 1.02,
        12: 0.99,
    },
}


# ============================================================
# 4) WEEKDAY / WEEKEND FACTORS
# ============================================================

DAY_TYPE_FACTORS = {
    "weekday": {"residential": 1.00, "commercial": 1.00, "industrial": 1.00},
    "saturday": {"residential": 1.05, "commercial": 0.80, "industrial": 0.85},
    "sunday": {"residential": 1.10, "commercial": 0.70, "industrial": 0.70},
}


# ============================================================
# 5) ANNUAL LOAD GROWTH RATES
# ============================================================

# Reference year:
# roughly the middle of the California study window.
#
# For 2015-2019:
# earlier years carry lower load,
# later years carry slightly higher load.

REFERENCE_YEAR = 2017

ANNUAL_GROWTH_RATE = {
    "residential": 0.012,  # 1.2% / year
    "commercial": 0.010,  # 1.0% / year
    "industrial": 0.008,  # 0.8% / year
}


def get_day_type(date):

    date = pd.Timestamp(date)

    weekday = date.weekday()

    # Monday = 0
    # Saturday = 5
    # Sunday = 6

    if weekday == 5:
        return "saturday"

    elif weekday == 6:
        return "sunday"

    else:
        return "weekday"


def get_year_factor(zone, year):

    growth_rate = ANNUAL_GROWTH_RATE[zone]

    year_difference = int(year) - REFERENCE_YEAR

    return (1.0 + growth_rate) ** year_difference


# ============================================================
# 6) DATE-BASED 24-HOUR LOAD PROFILE
# ============================================================


def get_load_profile(representative_date=None):
    """
    Returns the Residential / Industrial / Commercial
    24-hour load profiles.

    If representative_date is None:
        returns BASE_LOAD_PROFILES, identical to the old model.

    If representative_date is given:
        base profile
        × month factor
        × weekday/weekend factor
        × yearly growth factor

    is applied.
    """

    # --------------------------------------------------------
    # BACKWARD COMPATIBILITY
    # --------------------------------------------------------

    if representative_date is None:

        return deepcopy(BASE_LOAD_PROFILES)

    date = pd.Timestamp(representative_date).normalize()

    month = date.month
    year = date.year
    day_type = get_day_type(date)

    result = {"commercial": [], "industrial": [], "residential": []}

    for zone in ["commercial", "industrial", "residential"]:

        month_factor = MONTH_FACTORS[zone][month]

        day_factor = DAY_TYPE_FACTORS[day_type][zone]

        year_factor = get_year_factor(zone, year)

        total_factor = month_factor * day_factor * year_factor

        result[zone] = [
            float(value) * total_factor for value in BASE_LOAD_PROFILES[zone]
        ]

    return result


# ============================================================
# 7) SINGLE BUS / HOUR LOAD MULTIPLIER
# ============================================================


def get_load_multiplier(bus_number, hour, load_profiles, network_key="IEEE33"):

    if hour < 0 or hour > 23:

        raise ValueError("Hour must be between 0 and 23.")

    zone = get_bus_zone(bus_number=bus_number, network_key=network_key)
    return float(load_profiles[zone][hour])


# ============================================================
# 8) IEEE-33 HOURLY P / Q LOADS
# ============================================================


def build_bus_loads(
    ieee33_bus=None, hour=None, load_profiles=None, network_key="IEEE33", bus_data=None
):
    """
    Builds the hourly P/Q loads shared by IEEE-33 and IEEE-69.

    bus_data:
        {
            bus: (P_base_pu, Q_base_pu)
        }

    The ieee33_bus parameter is kept only so that
    old calls do not break.
    """

    # --------------------------------------------------------
    # BACKWARD COMPATIBILITY
    # --------------------------------------------------------

    if bus_data is None:

        bus_data = ieee33_bus

    if bus_data is None:

        raise ValueError("bus_data must be given for build_bus_loads.")

    P_load = {}
    Q_load = {}

    for node, (p_base, q_base) in bus_data.items():

        multiplier = get_load_multiplier(
            bus_number=node,
            hour=hour,
            load_profiles=load_profiles,
            network_key=network_key,
        )

        P_load[node] = p_base * multiplier

        Q_load[node] = q_base * multiplier

    return (P_load, Q_load)


# ============================================================
# 9) 72-DIMENSIONAL CONVENTIONAL LOAD FEATURE VECTOR
# FOR REPRESENTATIVE DAYS
# ============================================================


def build_load_feature_vector(representative_date):
    """
    Builds a 72-dimensional feature vector for K-Means:

        24 Commercial
        +
        24 Industrial
        +
        24 Residential
    """

    profiles = get_load_profile(representative_date=representative_date)

    feature_vector = []

    # The fixed order matters.
    # Representative-day clustering must
    # use the same order for every day.

    for zone in ["commercial", "industrial", "residential"]:

        feature_vector.extend(profiles[zone])

    return feature_vector
