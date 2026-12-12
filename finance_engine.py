# ============================================================
# FINANCE ENGINE
#
# Lifecycle Cost / Financial Planning Model
#
# Purpose: collect the following calculations
# - Initial CAPEX
# - Annual OPEX
# - Annual O&M
# - Project lifetime
# - Discount rate
# - Net Present Cost (NPC)
# - Capital Recovery Factor (CRF)
# - Equivalent Annual Cost (EAC)
#
# in a single central finance engine.
# ============================================================


def normalize_rate(rate_pct):
    """
    Converts a percentage rate to a decimal value.

    Example:
        8.0 -> 0.08
    """

    return float(rate_pct) / 100.0


# ============================================================
# 1. CAPITAL RECOVERY FACTOR
# ============================================================


def calculate_crf(discount_rate_pct, project_lifetime_years):
    """
    Capital Recovery Factor:

             r(1+r)^N
    CRF = ----------------
           (1+r)^N - 1

    Used to compute the equivalent annual cost
    of the CAPEX.
    """

    r = normalize_rate(discount_rate_pct)

    n = int(project_lifetime_years)

    if n <= 0:

        raise ValueError("Project lifetime must be greater than zero.")

    # If the interest / discount rate is 0,
    # CAPEX is simply divided by the project lifetime.
    if abs(r) < 1e-12:

        return 1.0 / n

    crf = r * (1.0 + r) ** n / ((1.0 + r) ** n - 1.0)

    return crf


# ============================================================
# 2. PRESENT VALUE OF A SINGLE FUTURE COST
# ============================================================


def present_value(future_cost, year, discount_rate_pct):

    r = normalize_rate(discount_rate_pct)

    return float(future_cost) / ((1.0 + r) ** int(year))


# ============================================================
# 3. EQUIVALENT ANNUAL OPEX FROM HISTORICAL OPEX
# ============================================================


def calculate_equivalent_annual_opex(historical_operational_cost, historical_years):
    """
    Converts the total historical operating cost,
    obtained with representative-day weights, into an
    equivalent annual value.

    Example:

        2016-2019 = 4 years

        historical_operational_cost
        --------------------------------
                     4

        = Annual Equivalent OPEX
    """

    historical_years = float(historical_years)

    if historical_years <= 0:

        raise ValueError("historical_years must be greater than zero.")

    return float(historical_operational_cost) / historical_years


# ============================================================
# 4. ANNUAL O&M COST
# ============================================================


def calculate_annual_om_cost(initial_capex, annual_om_rate_pct):
    """
    The annual operation and maintenance cost is
    modelled as a percentage of the initial CAPEX.

    Example:
        CAPEX = 10,000 $
        O&M = %3

        Annual O&M = 300 $
    """

    om_rate = normalize_rate(annual_om_rate_pct)

    return float(initial_capex) * om_rate


# ============================================================
# 5. PROJECT YEAR OPEX
# ============================================================


def calculate_yearly_opex(
    base_annual_operational_cost, annual_om_cost, year, annual_opex_growth_pct=0.0
):
    """
    Builds the operating cost for each project year.

    annual_opex_growth_pct:
        optional scenario parameter for energy price
        growth / operating cost growth.

    A value of 0 can be used initially.
    """

    growth_rate = normalize_rate(annual_opex_growth_pct)

    growth_factor = (1.0 + growth_rate) ** (int(year) - 1)

    variable_opex = float(base_annual_operational_cost) * growth_factor

    total_opex = variable_opex + float(annual_om_cost)

    return {
        "variable_opex": variable_opex,
        "annual_om": float(annual_om_cost),
        "total_opex": total_opex,
    }


# ============================================================
# 6. ANA LIFECYCLE FINANCE MODEL
# ============================================================


def calculate_lifecycle_finance(
    initial_capex,
    historical_operational_cost,
    historical_years,
    project_lifetime_years=15,
    discount_rate_pct=8.0,
    annual_om_rate_pct=3.0,
    annual_opex_growth_pct=0.0,
):
    """
    Main finance function.

    ------------------------------------------------------------
    INPUT
    ------------------------------------------------------------

    initial_capex:
        Initial investment / installation cost.

    historical_operational_cost:
        Total operating cost over the historical period,
        obtained from representative-day aggregation.

    historical_years:
        Length of the historical period used.
        For California this is currently 2016-2019 = 4 years.

    project_lifetime_years:
        Economic lifetime of the station investment.

    discount_rate_pct:
        Discount / interest rate.

    annual_om_rate_pct:
        Annual O&M as a share of CAPEX.

    annual_opex_growth_pct:
        Annual operating cost growth.
        A value of 0 can be used for now.

    ------------------------------------------------------------
    OUTPUT
    ------------------------------------------------------------

    - Initial CAPEX
    - Annual Equivalent Operational Cost
    - Annual O&M
    - Discounted OPEX
    - Net Present Cost
    - CRF
    - Annualized CAPEX
    - Equivalent Annual Cost
    - Year-by-year cash-flow
    """

    initial_capex = float(initial_capex)

    project_lifetime_years = int(project_lifetime_years)

    if initial_capex < 0:

        raise ValueError("Initial CAPEX cannot be negative.")

    if project_lifetime_years <= 0:

        raise ValueError("Project lifetime must be greater than zero.")

    # ========================================================
    # A) HISTORICAL OPEX -> ANNUAL OPEX
    # ========================================================

    annual_operational_cost = calculate_equivalent_annual_opex(
        historical_operational_cost=historical_operational_cost,
        historical_years=historical_years,
    )

    # ========================================================
    # B) ANNUAL O&M
    # ========================================================

    annual_om_cost = calculate_annual_om_cost(
        initial_capex=initial_capex, annual_om_rate_pct=annual_om_rate_pct
    )

    # ========================================================
    # C) PROJECT CASH-FLOW
    # ========================================================

    cash_flow = []

    discounted_opex_total = 0.0

    for year in range(1, project_lifetime_years + 1):

        yearly = calculate_yearly_opex(
            base_annual_operational_cost=annual_operational_cost,
            annual_om_cost=annual_om_cost,
            year=year,
            annual_opex_growth_pct=annual_opex_growth_pct,
        )

        discounted_opex = present_value(
            future_cost=yearly["total_opex"],
            year=year,
            discount_rate_pct=discount_rate_pct,
        )

        discounted_opex_total += discounted_opex

        cash_flow.append(
            {
                "year": year,
                "variable_opex": yearly["variable_opex"],
                "annual_om": yearly["annual_om"],
                "total_opex": yearly["total_opex"],
                "discount_factor": 1.0
                / ((1.0 + normalize_rate(discount_rate_pct)) ** year),
                "discounted_opex": discounted_opex,
            }
        )

    # ========================================================
    # D) NET PRESENT COST
    # ========================================================

    net_present_cost = initial_capex + discounted_opex_total

    # ========================================================
    # E) CAPITAL RECOVERY FACTOR
    # ========================================================

    crf = calculate_crf(
        discount_rate_pct=discount_rate_pct,
        project_lifetime_years=project_lifetime_years,
    )

    # Equivalent annual CAPEX
    annualized_capex = initial_capex * crf

    # ========================================================
    # F) EQUIVALENT ANNUAL COST
    # ========================================================

    equivalent_annual_cost = net_present_cost * crf

    year_1_total_opex = annual_operational_cost + annual_om_cost

    return {
        # ----------------------------------------------------
        # MODEL PARAMETERS
        # ----------------------------------------------------
        "project_lifetime_years": project_lifetime_years,
        "discount_rate_pct": float(discount_rate_pct),
        "annual_om_rate_pct": float(annual_om_rate_pct),
        "annual_opex_growth_pct": float(annual_opex_growth_pct),
        "historical_years": float(historical_years),
        # ----------------------------------------------------
        # CAPEX
        # ----------------------------------------------------
        "initial_capex": initial_capex,
        "crf": crf,
        "annualized_capex": annualized_capex,
        # ----------------------------------------------------
        # OPEX
        # ----------------------------------------------------
        "historical_operational_cost": float(historical_operational_cost),
        "annual_operational_cost": annual_operational_cost,
        "annual_om_cost": annual_om_cost,
        "year_1_total_opex": year_1_total_opex,
        "discounted_opex": discounted_opex_total,
        # ----------------------------------------------------
        # LIFECYCLE
        # ----------------------------------------------------
        "net_present_cost": net_present_cost,
        "equivalent_annual_cost": equivalent_annual_cost,
        # ----------------------------------------------------
        # DETAILED CASH FLOW
        # ----------------------------------------------------
        "cash_flow": cash_flow,
    }
