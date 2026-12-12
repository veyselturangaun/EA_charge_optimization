import sys
import pandas as pd
import numpy as np

# NOTE: CPLEX path
sys.path.append("/opt/ibm/ILOG/CPLEX_Studio2211/cplex/python/3.10/x86-64_linux")
from pyscipopt import Model as ScipModel, quicksum
from load_profile_engine import get_load_profile, build_bus_loads
from network_engine import load_network

OLTC_STEP_SIZE = 0.0125  # 1.25% per step
OLTC_MIN_STEP = -4
OLTC_MAX_STEP = 4

OLTC_MIN_RATIO = 1.0 + OLTC_MIN_STEP * OLTC_STEP_SIZE

OLTC_MAX_RATIO = 1.0 + OLTC_MAX_STEP * OLTC_STEP_SIZE

VOLTAGE_MIN_PU = 0.955
VOLTAGE_MAX_PU = 1.05

# ============================================================
# NETWORK THERMAL / TRANSFORMER CAPACITY LIMITS
# ============================================================

BASE_MVA = 1.0

# Default line capacity used when ieee33_branch.csv
# has no Smax_MVA column.
DEFAULT_LINE_SMAX_MVA = 4.0

# Apparent power limit of the main distribution transformer / substation
DEFAULT_TRANSFORMER_SMAX_MVA = 4.0

# ============================================================
# SHUNT CAPACITOR PARAMETERS
# ============================================================

# Reactive power of each capacitor bank step.
#
# Currently a model / scenario parameter.
# Should be calibrated against literature or real
# equipment values in the final thesis.
DEFAULT_SHUNT_STEP_MVAR = 0.05

# Maximum number of capacitor steps at each candidate bus
DEFAULT_SHUNT_MAX_STEPS = 6

# Number of weak buses selected automatically
# from the Base Grid analysis
DEFAULT_SHUNT_CANDIDATE_COUNT = 3

# ============================================================
# SHARED VOLTAGE SECURITY CONSTRAINTS
# ============================================================


def add_voltage_security_limits(scip_mdl, v):

    for i in sorted(v.keys()):

        scip_mdl.addCons(v[i] >= VOLTAGE_MIN_PU**2)

        scip_mdl.addCons(v[i] <= VOLTAGE_MAX_PU**2)


# ============================================================
# SOFT VOLTAGE SECURITY LIMITS
#
# USED ONLY IN THE FOUR-SCENARIO COMPARISON.
#
# The hard 0.955 - 1.05 pu security limits of the
# main optimisation are unchanged.
# ============================================================


def add_soft_voltage_security_limits(scip_mdl, v):
    """
    Uses slack variables instead of hard voltage constraints.

    Lower limit:
        v_i + s_low_i >= Vmin^2

    Upper limit:
        v_i - s_high_i <= Vmax^2

    s_low, s_high >= 0

    The power flow is therefore solved even when the voltage
    limit cannot be met, and the actual reachable voltage can be reported.
    """

    low_slack = {}
    high_slack = {}

    for i in sorted(v.keys()):

        low_slack[i] = scip_mdl.addVar(name=f"voltage_low_slack_{i}", vtype="C", lb=0.0)

        high_slack[i] = scip_mdl.addVar(
            name=f"voltage_high_slack_{i}", vtype="C", lb=0.0
        )

        # --------------------------------------------------------
        # LOWER VOLTAGE
        # --------------------------------------------------------

        scip_mdl.addCons(v[i] + low_slack[i] >= VOLTAGE_MIN_PU**2)

        # --------------------------------------------------------
        # UPPER VOLTAGE
        # --------------------------------------------------------

        scip_mdl.addCons(v[i] - high_slack[i] <= VOLTAGE_MAX_PU**2)

    total_violation_expr = quicksum(
        low_slack[i] + high_slack[i] for i in sorted(v.keys())
    )

    return {
        "low_slack": low_slack,
        "high_slack": high_slack,
        "total_violation_expr": total_violation_expr,
    }


def add_oltc_control(scip_mdl, v, oltc_active, enforce_voltage_limits=True):
    """
    The OLTC is modelled as the voltage set point of the
    transformer secondary / slack bus.

    tap_step = -4 ... +4
    Each step = 1.25%

    tau = 1 + 0.0125 * tap_step

    Since v[1] holds the squared voltage:

        v[1] = tau^2

    OLTC priorities:
    1) reduce undervoltages below 0.955 pu
    2) reduce overvoltages above 1.05 pu
    3) use the smallest possible tap movement
    """

    if not oltc_active:

        return {"tap_step": None, "tap_abs": None, "voltage_violation_expr": 0.0}

    # --------------------------------------------------------
    # Discrete OLTC tap decision
    # --------------------------------------------------------

    tap_step = scip_mdl.addVar(
        name="oltc_tap_step", vtype="I", lb=OLTC_MIN_STEP, ub=OLTC_MAX_STEP
    )

    # |tap_step|
    tap_abs = scip_mdl.addVar(
        name="oltc_tap_abs",
        vtype="C",
        lb=0.0,
        ub=max(abs(OLTC_MIN_STEP), abs(OLTC_MAX_STEP)),
    )

    scip_mdl.addCons(tap_abs >= tap_step)

    scip_mdl.addCons(tap_abs >= -tap_step)

    # --------------------------------------------------------
    # Slack / transformer secondary voltage
    #
    # v is the squared voltage, so tau^2 is used.
    # --------------------------------------------------------

    scip_mdl.addCons(v[1] == (1.0 + OLTC_STEP_SIZE * tap_step) ** 2)

    # ============================================================
    # VOLTAGE SECURITY LIMITS WITH OLTC
    # ============================================================

    if enforce_voltage_limits:

        add_voltage_security_limits(scip_mdl, v)

    return {"tap_step": tap_step, "tap_abs": tap_abs}


# ============================================================
# SHUNT CAPACITOR CONTROL
# ============================================================


def add_shunt_capacitor_control(
    scip_mdl,
    shunt_active,
    candidate_buses,
    shunt_step_mvar=DEFAULT_SHUNT_STEP_MVAR,
    shunt_max_steps=DEFAULT_SHUNT_MAX_STEPS,
    valid_bus_ids=None,
    base_mva=BASE_MVA,
):
    """
    Discrete shunt capacitor bank at each candidate bus.

    k_cap[i] = 0 ... shunt_max_steps

    Q_cap[i] =
        k_cap[i]
        *
        shunt_step_mvar

    Since the branch-flow model uses p.u.:

        Q_cap_pu =
        Q_cap_MVAr / base_mva

    In the reactive power equation the capacitor injection
    is subtracted from the load:

        q_ij - sum(q_jk)
        =
        Q_load_j
        - Q_cap_j
        + x_ij * I_sq_ij
    """

    if not shunt_active:

        return {
            "step_vars": {},
            "q_pu": {},
            "total_step_expr": 0.0,
            "candidate_buses": [],
        }

    if valid_bus_ids is not None:

        valid_bus_set = {int(bus) for bus in valid_bus_ids}

    else:

        valid_bus_set = None

    candidate_buses = sorted(
        {
            int(bus)
            for bus in (candidate_buses or [])
            if (int(bus) != 1 and (valid_bus_set is None or int(bus) in valid_bus_set))
        }
    )

    if len(candidate_buses) == 0:

        raise ValueError("Shunt capacitor active but " "no valid candidate bus found.")

    step_vars = {}

    q_pu = {}

    for bus in candidate_buses:

        step_var = scip_mdl.addVar(
            name=f"shunt_step_bus_{bus}", vtype="I", lb=0, ub=int(shunt_max_steps)
        )

        step_vars[bus] = step_var

        q_pu[bus] = step_var * (float(shunt_step_mvar) / base_mva)

    total_step_expr = quicksum(step_vars[bus] for bus in candidate_buses)

    return {
        "step_vars": step_vars,
        "q_pu": q_pu,
        "total_step_expr": total_step_expr,
        "candidate_buses": candidate_buses,
    }


# ============================================================
# SHUNT CANDIDATE BUS SELECTION
# ============================================================


def select_weak_buses(base_grid_result, candidate_count=DEFAULT_SHUNT_CANDIDATE_COUNT):
    """
    Selects the buses with the lowest minimum voltage
    from a Base Grid result without EVs and without
    voltage support.

    Slack Bus 1 is not a candidate.
    """

    slack_bus = int(base_grid_result.get("slack_bus", 1))

    bus_min_voltages = base_grid_result.get("bus_min_voltages", {})

    valid = [
        (int(bus), float(voltage))
        for bus, voltage in bus_min_voltages.items()
        if (int(bus) != slack_bus and not np.isnan(voltage))
    ]

    valid.sort(key=lambda item: item[1])

    candidate_count = max(1, int(candidate_count))

    selected = [bus for bus, voltage in valid[:candidate_count]]

    return selected


def calculate_base_grid_profile(
    strong_grid,
    oltc_active=False,
    representative_date=None,
    shunt_active=False,
    shunt_candidate_buses=None,
    shunt_step_mvar=DEFAULT_SHUNT_STEP_MVAR,
    shunt_max_steps=DEFAULT_SHUNT_MAX_STEPS,
    hourly_ev_bus_power_kw=None,
    soft_voltage_limits=False,
    # NETWORK CAPACITY LIMITS
    network_key="IEEE33",
    line_smax_mva=None,
    transformer_smax_mva=None,
):

    if hourly_ev_bus_power_kw is None:

        hourly_ev_bus_power_kw = [{} for _ in range(24)]

    if len(hourly_ev_bus_power_kw) != 24:

        raise ValueError("hourly_ev_bus_power_kw must contain " "exactly 24 hours.")

    if shunt_active:

        if shunt_candidate_buses is None or len(shunt_candidate_buses) == 0:

            raise ValueError(
                "shunt_candidate_buses must be given "
                "when shunt is active. "
                "Run the Base Grid without support first and "
                "use select_weak_buses()."
            )

    load_profiles = get_load_profile(representative_date=representative_date)

    # ============================================================
    # GENERIC NETWORK LOAD
    # ============================================================

    network = load_network(
        network_key=network_key,
        line_smax_mva=line_smax_mva,
        transformer_smax_mva=transformer_smax_mva,
    )

    network_name = network["name"]

    bus_ids = network["bus_ids"]

    bus_data = network["bus_data"]

    slack_bus = int(network["slack_bus"])

    base_mva = float(network["base_mva"])

    base_kv = float(network["base_kv"])

    line_smax = network["line_smax"]

    line_smax_mva = float(network["line_smax_mva"])

    transformer_smax_mva = float(network["transformer_smax_mva"])

    raw_lines = network["lines"]

    # ============================================================
    # STRENGTHENED GRID
    # r/x reduced by 50%.
    # ============================================================

    grid_multiplier = 0.5 if strong_grid else 1.0

    lines = [
        (i, j, r * grid_multiplier, x_line * grid_multiplier)
        for (i, j, r, x_line) in raw_lines
    ]

    hourly_voltage_violation_pu = []
    hourly_min_voltage = []
    hourly_loss = []
    hourly_total_active_load_kw = []
    hourly_oltc_tap_steps = []
    hourly_oltc_tap_ratios = []
    # ============================================================
    # SHUNT / BUS VOLTAGE REPORTING
    # ============================================================

    hourly_bus_voltages = []

    hourly_shunt_steps = []

    hourly_shunt_total_mvar = []
    hourly_max_line_loading_pct = []
    hourly_transformer_loading_pct = []

    failed_hours = []

    max_line_loading_pct = 0.0
    critical_line = None
    critical_line_hour = None

    max_transformer_loading_pct = 0.0
    max_transformer_s_mva = 0.0
    max_transformer_loading_hour = None

    # ========================================================
    # ALL 24 HOURS
    # ========================================================

    for t in range(24):

        P_load = {}
        Q_load = {}

        # ============================================================
        # BASE GRID HOURLY R/I/C LOADS
        # ============================================================

        P_load, Q_load = build_bus_loads(
            bus_data=bus_data,
            hour=t,
            load_profiles=load_profiles,
            network_key=network_key,
        )

        total_active_load_kw = sum(P_load.values()) * 1000.0
        hourly_total_active_load_kw.append(total_active_load_kw)

        # ====================================================
        # SCIP POWER FLOW
        # ====================================================

        scip_mdl = ScipModel(f"Base_Grid_Hour_{t}")

        scip_mdl.hideOutput(True)

        v = {}
        p = {}
        q = {}
        I_sq = {}

        # ----------------------------------------------------
        # Voltage variables
        # ----------------------------------------------------

        for i in bus_ids:

            if i == slack_bus:

                if oltc_active:

                    v[i] = scip_mdl.addVar(
                        name=f"v_{i}",
                        vtype="C",
                        lb=OLTC_MIN_RATIO**2,
                        ub=OLTC_MAX_RATIO**2,
                    )

                else:

                    v[i] = scip_mdl.addVar(name=f"v_{i}", vtype="C", lb=1.0, ub=1.0)

            else:

                v[i] = scip_mdl.addVar(name=f"v_{i}", vtype="C", lb=0.25, ub=1.50)

        oltc = add_oltc_control(
            scip_mdl, v, oltc_active, enforce_voltage_limits=(not soft_voltage_limits)
        )
        # ============================================================
        # SHUNT CAPACITOR
        # ============================================================

        shunt = add_shunt_capacitor_control(
            scip_mdl=scip_mdl,
            shunt_active=shunt_active,
            candidate_buses=(
                shunt_candidate_buses if shunt_candidate_buses is not None else []
            ),
            shunt_step_mvar=shunt_step_mvar,
            shunt_max_steps=shunt_max_steps,
            valid_bus_ids=bus_ids,
            base_mva=base_mva,
        )

        # If OLTC is off but shunt is active,
        # voltage security constraints have not been added yet.
        #
        # The shunt's role is to provide voltage support,
        # so hard voltage limits are applied.

        if shunt_active and not oltc_active and not soft_voltage_limits:

            add_voltage_security_limits(scip_mdl, v)

        # ============================================================
        # FOUR-SCENARIO SOFT VOLTAGE COMPARISON
        # ============================================================

        if soft_voltage_limits:

            soft_voltage = add_soft_voltage_security_limits(scip_mdl, v)

        else:

            soft_voltage = {
                "low_slack": {},
                "high_slack": {},
                "total_violation_expr": 0.0,
            }
        # ----------------------------------------------------
        # Line variables
        # ----------------------------------------------------

        for i, j, r, x in lines:

            p[i, j] = scip_mdl.addVar(vtype="C", lb=None)

            q[i, j] = scip_mdl.addVar(vtype="C", lb=None)

            I_sq[i, j] = scip_mdl.addVar(vtype="C", lb=0.0)

        # ----------------------------------------------------
        # Branch Flow equations
        # Conventional Load + Fixed EV Profile + Shunt
        # ----------------------------------------------------

        for i, j, r, x_line in lines:

            out_p = sum(p[j, k] for (u, k, _, _) in lines if u == j)

            out_q = sum(q[j, k] for (u, k, _, _) in lines if u == j)

            # ========================================================
            # FIXED EV POWER
            #
            # + : power drawn from the grid
            # - : V2G injection
            # ========================================================

            ev_power_kw = float(hourly_ev_bus_power_kw[t].get(j, 0.0))

            ev_power_pu = ev_power_kw / 1000.0 / base_mva

            # ========================================================
            # ACTIVE POWER BALANCE
            # ========================================================

            scip_mdl.addCons(
                p[i, j] - out_p == P_load[j] + ev_power_pu + r * I_sq[i, j]
            )

            # ========================================================
            # SHUNT REACTIVE SUPPORT
            # ========================================================

            q_cap_j = shunt["q_pu"].get(j, 0.0)

            # ========================================================
            # REACTIVE POWER BALANCE
            # ========================================================

            scip_mdl.addCons(
                q[i, j] - out_q == Q_load[j] - q_cap_j + x_line * I_sq[i, j]
            )

            # ========================================================
            # VOLTAGE DROP
            # ========================================================

            scip_mdl.addCons(
                v[j]
                == v[i]
                - 2 * (r * p[i, j] + x_line * q[i, j])
                + (r**2 + x_line**2) * I_sq[i, j]
            )

            # ========================================================
            # BRANCH-FLOW CURRENT RELATION
            # ========================================================

            scip_mdl.addCons(I_sq[i, j] * v[i] >= p[i, j] ** 2 + q[i, j] ** 2)

            # ========================================================
            # LINE THERMAL LIMIT
            # ========================================================

            smax_pu = line_smax[(i, j)] / base_mva

            scip_mdl.addCons(p[i, j] ** 2 + q[i, j] ** 2 <= smax_pu**2)
        slack_p = quicksum(p[i, j] for (i, j, _, _) in lines if i == slack_bus)

        slack_q = quicksum(q[i, j] for (i, j, _, _) in lines if i == slack_bus)

        transformer_smax_pu = transformer_smax_mva / base_mva

        scip_mdl.addCons(slack_p**2 + slack_q**2 <= transformer_smax_pu**2)
        loss_expr = quicksum(r * I_sq[i, j] for (i, j, r, x) in lines)

        # ============================================================
        # SOFT VOLTAGE PENALTY
        #
        # Voltage security has much higher priority than
        # tap/shunt usage and losses.
        # ============================================================

        SOFT_VOLTAGE_PENALTY = 1e5

        voltage_penalty_expr = (
            SOFT_VOLTAGE_PENALTY * soft_voltage["total_violation_expr"]
        )

        # ============================================================
        # VOLTAGE CONTROL OBJECTIVE
        # ============================================================

        if oltc_active and shunt_active:

            oltc_effort = oltc["tap_abs"] / max(abs(OLTC_MIN_STEP), abs(OLTC_MAX_STEP))

            shunt_denominator = max(
                len(shunt["candidate_buses"]) * int(shunt_max_steps), 1
            )

            shunt_effort = shunt["total_step_expr"] / shunt_denominator

            scip_mdl.setObjective(
                voltage_penalty_expr + oltc_effort + shunt_effort + 1e-3 * loss_expr,
                "minimize",
            )

        elif oltc_active:

            oltc_effort = oltc["tap_abs"] / max(abs(OLTC_MIN_STEP), abs(OLTC_MAX_STEP))

            scip_mdl.setObjective(
                voltage_penalty_expr + oltc_effort + 1e-3 * loss_expr, "minimize"
            )

        elif shunt_active:

            shunt_denominator = max(
                len(shunt["candidate_buses"]) * int(shunt_max_steps), 1
            )

            shunt_effort = shunt["total_step_expr"] / shunt_denominator

            scip_mdl.setObjective(
                voltage_penalty_expr + shunt_effort + 1e-3 * loss_expr, "minimize"
            )

        else:

            # --------------------------------------------------------
            # NO SUPPORT
            #
            # With no control variables the voltage penalty
            # does not change the physical solution. It only
            # makes the voltage violation measurable.
            # --------------------------------------------------------

            scip_mdl.setObjective(voltage_penalty_expr + 1e-3 * loss_expr, "minimize")

        scip_mdl.optimize()

        if scip_mdl.getStatus() != "optimal":

            hourly_min_voltage.append(np.nan)

            hourly_voltage_violation_pu.append(np.nan)

            hourly_loss.append(np.nan)

            hourly_oltc_tap_steps.append(np.nan)

            hourly_oltc_tap_ratios.append(np.nan)

            hourly_bus_voltages.append({i: np.nan for i in bus_ids})

            hourly_shunt_steps.append({})

            hourly_shunt_total_mvar.append(np.nan)

            hourly_max_line_loading_pct.append(np.nan)

            hourly_transformer_loading_pct.append(np.nan)

            failed_hours.append(t)

            continue

        # ============================================================
        # SELECTED OLTC TAP STEP
        # ============================================================

        if oltc_active:

            tap_step_value = int(round(scip_mdl.getVal(oltc["tap_step"])))

            tap_ratio_value = 1.0 + OLTC_STEP_SIZE * tap_step_value

        else:

            tap_step_value = 0
            tap_ratio_value = 1.0

        hourly_oltc_tap_steps.append(tap_step_value)

        hourly_oltc_tap_ratios.append(tap_ratio_value)

        # ====================================================
        # ALL 33 BUSES
        # ====================================================

        bus_voltage_map = {i: max(scip_mdl.getVal(v[i]), 0.0) ** 0.5 for i in bus_ids}

        voltages = list(bus_voltage_map.values())

        hourly_bus_voltages.append(bus_voltage_map)

        # ============================================================
        # MINIMUM VOLTAGE OF THIS HOUR
        # ============================================================

        hour_min_voltage = min(voltages)

        hourly_min_voltage.append(hour_min_voltage)

        # ============================================================
        # SOFT VOLTAGE COMPARISON
        # ACTUAL VOLTAGE VIOLATION IN pu
        # ============================================================

        hour_voltage_violation = max(0.0, VOLTAGE_MIN_PU - hour_min_voltage)

        hourly_voltage_violation_pu.append(hour_voltage_violation)

        if shunt_active:

            current_shunt_steps = {}

            for bus in shunt["candidate_buses"]:

                step_value = int(round(scip_mdl.getVal(shunt["step_vars"][bus])))

                current_shunt_steps[bus] = step_value

            current_total_shunt_mvar = sum(
                step * shunt_step_mvar for step in current_shunt_steps.values()
            )

        else:

            current_shunt_steps = {}

            current_total_shunt_mvar = 0.0

        hourly_shunt_steps.append(current_shunt_steps)

        hourly_shunt_total_mvar.append(current_total_shunt_mvar)

        loss_t = sum(r * scip_mdl.getVal(I_sq[i, j]) for (i, j, r, x) in lines)

        hourly_loss.append(loss_t)

        # ============================================================
        # FOUR-SCENARIO COMPARISON
        # LINE + TRANSFORMER LOADING
        # ============================================================

        line_loading_pct = {}

        for i, j, r, x_line in lines:

            p_val = scip_mdl.getVal(p[i, j])

            q_val = scip_mdl.getVal(q[i, j])

            s_mva = (p_val**2 + q_val**2) ** 0.5 * base_mva

            loading_pct = s_mva / line_smax[(i, j)] * 100.0

            line_loading_pct[(i, j)] = loading_pct

        current_critical_line = max(line_loading_pct, key=line_loading_pct.get)

        current_max_line_loading = line_loading_pct[current_critical_line]

        hourly_max_line_loading_pct.append(current_max_line_loading)

        if current_max_line_loading > max_line_loading_pct:

            max_line_loading_pct = current_max_line_loading

            critical_line = current_critical_line

            critical_line_hour = t

        # ============================================================
        # TRANSFORMER
        # ============================================================

        slack_p_value = sum(
            scip_mdl.getVal(p[i, j]) for (i, j, _, _) in lines if i == slack_bus
        )

        slack_q_value = sum(
            scip_mdl.getVal(q[i, j]) for (i, j, _, _) in lines if i == slack_bus
        )

        transformer_s_mva = (slack_p_value**2 + slack_q_value**2) ** 0.5 * base_mva

        transformer_loading_pct = transformer_s_mva / transformer_smax_mva * 100.0

        hourly_transformer_loading_pct.append(transformer_loading_pct)

        if transformer_loading_pct > max_transformer_loading_pct:

            max_transformer_loading_pct = transformer_loading_pct

            max_transformer_s_mva = transformer_s_mva

            max_transformer_loading_hour = t

    # ============================================================
    # VALID VOLTAGES FROM THE 24-HOUR SCIP RESULTS
    # ============================================================

    valid_voltages = [value for value in hourly_min_voltage if not np.isnan(value)]

    # If SCIP could not solve any of the 24 hours,
    # raise an explicit error here.
    if len(valid_voltages) == 0:

        raise RuntimeError("Base Grid SCIP analysis could not be solved for any hour.")

    # Lowest actual bus voltage over the 24 hours
    min_voltage = min(valid_voltages)
    peak_active_load_kw = max(hourly_total_active_load_kw)

    peak_active_load_hour = int(np.argmax(hourly_total_active_load_kw))

    critical_hour = int(np.nanargmin(hourly_min_voltage))

    # ============================================================
    # 24-HOUR MINIMUM VOLTAGES OF ALL BUSES
    # IEEE-33 / IEEE-69 GENERIC
    # ============================================================

    bus_min_voltages = {}

    for bus in bus_ids:

        bus_values = [
            hour_map[bus]
            for hour_map in hourly_bus_voltages
            if (bus in hour_map and not np.isnan(hour_map[bus]))
        ]

        if len(bus_values) > 0:

            bus_min_voltages[bus] = min(bus_values)

        else:

            bus_min_voltages[bus] = np.nan
    # ============================================================
    # OLTC 24-HOUR OPERATION COUNT
    # ============================================================

    valid_tap_steps = [int(step) for step in hourly_oltc_tap_steps if not pd.isna(step)]

    oltc_operation_count = 0

    for t in range(1, len(valid_tap_steps)):

        if valid_tap_steps[t] != valid_tap_steps[t - 1]:
            oltc_operation_count += 1

    # ============================================================
    # SHUNT SWITCHING / CONTROL SUMMARY
    # ============================================================

    shunt_operation_count = 0

    if shunt_active:

        for bus in shunt_candidate_buses or []:

            previous_step = None

            for hour_map in hourly_shunt_steps:

                current_step = hour_map.get(bus, 0)

                if previous_step is not None:

                    if current_step != previous_step:

                        shunt_operation_count += 1

                previous_step = current_step

    max_shunt_total_mvar = max(
        [value for value in hourly_shunt_total_mvar if not np.isnan(value)], default=0.0
    )
    return {
        "min_voltage": min_voltage,
        "critical_hour": critical_hour,
        "hourly_min_voltage": hourly_min_voltage,
        "hourly_loss": hourly_loss,
        "hourly_total_active_load_kw": hourly_total_active_load_kw,
        "peak_active_load_kw": peak_active_load_kw,
        "peak_active_load_hour": peak_active_load_hour,
        # ============================================================
        # OLTC
        # ============================================================
        "oltc_active": oltc_active,
        "hourly_oltc_tap_steps": hourly_oltc_tap_steps,
        "hourly_oltc_tap_ratios": hourly_oltc_tap_ratios,
        "oltc_operation_count": oltc_operation_count,
        # ============================================================
        # BUS VOLTAGE / SHUNT CAPACITOR
        # ============================================================
        "hourly_bus_voltages": hourly_bus_voltages,
        "bus_min_voltages": bus_min_voltages,
        "shunt_active": shunt_active,
        "shunt_candidate_buses": (
            list(shunt_candidate_buses) if shunt_candidate_buses is not None else []
        ),
        "shunt_step_mvar": shunt_step_mvar,
        "shunt_max_steps": shunt_max_steps,
        "hourly_shunt_steps": hourly_shunt_steps,
        "hourly_shunt_total_mvar": hourly_shunt_total_mvar,
        "max_shunt_total_mvar": max_shunt_total_mvar,
        "shunt_operation_count": shunt_operation_count,
        # ============================================================
        # FOUR-SCENARIO PHYSICAL COMPARISON
        # ============================================================
        "hourly_max_line_loading_pct": hourly_max_line_loading_pct,
        "hourly_transformer_loading_pct": hourly_transformer_loading_pct,
        "max_line_loading_pct": max_line_loading_pct,
        "critical_line": critical_line,
        "critical_line_hour": critical_line_hour,
        "max_transformer_loading_pct": max_transformer_loading_pct,
        "max_transformer_s_mva": max_transformer_s_mva,
        "max_transformer_loading_hour": max_transformer_loading_hour,
        "failed_hours": failed_hours,
        "solved_hour_count": 24 - len(failed_hours),
        "soft_voltage_limits": soft_voltage_limits,
        "hourly_voltage_violation_pu": hourly_voltage_violation_pu,
        "max_voltage_violation_pu": max(
            [value for value in hourly_voltage_violation_pu if not np.isnan(value)],
            default=0.0,
        ),
        "network_key": network_key,
        "network_name": network_name,
        "bus_count": len(bus_ids),
        "bus_ids": bus_ids,
        "slack_bus": slack_bus,
        "base_mva": base_mva,
        "base_kv": base_kv,
        "line_smax_mva": line_smax_mva,
        "transformer_smax_mva": transformer_smax_mva,
    }


# ============================================================
# EV PENETRATION RATE -> EV COUNT
# ============================================================


def calculate_ev_count_from_penetration(base_peak_load_kw, penetration_pct, P_max):

    if base_peak_load_kw <= 0:
        raise ValueError("Conventional system peak load must be greater than zero.")

    if penetration_pct <= 0:
        raise ValueError("EV penetration rate must be greater than zero.")

    if P_max <= 0:
        raise ValueError("P_max must be greater than zero.")

    # Target total installed / rated EV power
    target_ev_power_kw = base_peak_load_kw * penetration_pct / 100.0

    # Floor is used so the target is not exceeded
    N_auto = int(np.floor(target_ev_power_kw / P_max))

    # At least 1 EV
    N_auto = max(1, N_auto)

    installed_ev_power_kw = N_auto * P_max

    actual_installed_ratio_pct = installed_ev_power_kw / base_peak_load_kw * 100.0

    return {
        "N": N_auto,
        "target_penetration_pct": penetration_pct,
        "target_ev_power_kw": target_ev_power_kw,
        "installed_ev_power_kw": installed_ev_power_kw,
        "installed_penetration_pct": actual_installed_ratio_pct,
    }
