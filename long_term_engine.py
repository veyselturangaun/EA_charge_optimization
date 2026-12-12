import time
import numpy as np

from docplex.mp.model import Model as CplexModel

from optimization_engine import (
    build_station_fixed_costs,
    run_simulation,
    load_ev_dataset,
    select_representative_days,
)

from grid_engine import (
    DEFAULT_SHUNT_STEP_MVAR,
    DEFAULT_SHUNT_MAX_STEPS,
    DEFAULT_SHUNT_CANDIDATE_COUNT,
    VOLTAGE_MIN_PU,
    calculate_base_grid_profile,
    calculate_ev_count_from_penetration,
)

from network_engine import load_network

from finance_engine import calculate_lifecycle_finance


def solve_long_term_siting_master(
    screening_results,
    L,
    P_max,
    network_key="IEEE33",
    max_sockets_per_station=50,
    charger_unit_cost=100.0,
    capex_tolerance_pct=5.0,
    min_station_count=1,
    min_total_socket_count=None,
    excluded_station_sets=None,
    station_fixed_cost=None,
    allowed_station_buses=None,
):
    """
    Long-term common siting + sizing master problem.

    PHASE-1
        Minimum CAPEX.

    PHASE-2
        Keeps the Phase-1 station count fixed and
        maximizes the long-term support score.

    PHASE-3
        Minimizes CAPEX again under the same maximum support
        to avoid unnecessary socket growth.

    In addition, it receives long-term operational / physical
    feedback through:
        - min_station_count
        - min_total_socket_count
        - excluded_station_sets
    """
    # ============================================================
    # GENERIC NETWORK / STATION BUS MAPPING
    # ============================================================

    network = load_network(network_key)

    network_name = network["name"]

    bus_ids = list(network["bus_ids"])

    slack_bus = int(network["slack_bus"])

    bus_count = int(network["bus_count"])

    L = int(L)

    if L < 2 or L > bus_count:

        raise ValueError(
            f"Invalid candidate bus count L={L} "
            f"for {network_name}. "
            f"Physical bus count: {bus_count}"
        )

    candidate_station_buses = bus_ids[:L]

    candidate_station_bus_set = set(candidate_station_buses)

    station_bus_by_index = {l: int(candidate_station_buses[l]) for l in range(L)}

    station_index_by_bus = {bus: l for l, bus in station_bus_by_index.items()}

    if slack_bus not in station_index_by_bus:

        raise RuntimeError("Slack bus not found in " "the candidate station set.")

    slack_station_index = station_index_by_bus[slack_bus]

    non_slack_candidate_buses = [
        bus for bus in candidate_station_buses if bus != slack_bus
    ]

    # ============================================================
    # MODEL / SCENARIO INVESTMENT COSTS
    # ============================================================

    inv_cost = build_station_fixed_costs(L, station_fixed_cost)

    # ============================================================
    # 1) SOCKET REQUIREMENTS FROM SCREENING
    # ============================================================

    # Classic lower bound from the connected EV count
    screening_peak_connected_socket_count = max(
        int(r.get("peak_connected_ev_count", 0)) for r in screening_results
    )

    # ============================================================
    # SCREENING ASSIGNMENT-BASED SOCKET REQUIREMENT
    #
    # Raw K_socket is not used.
    # The minimum socket requirement derived from the actual
    # EV assignment / occupancy is used instead.
    # ============================================================

    screening_assignment_socket_count = max(
        int(
            r.get("minimum_required_total_sockets", r.get("peak_connected_ev_count", 0))
        )
        for r in screening_results
    )

    # ============================================================
    # 2) POWER-BASED SOCKET LOWER BOUND
    # ============================================================

    required_peak_power = max(max(r["dumb_loads"]) for r in screening_results)

    power_based_socket_count = int(
        np.ceil(required_peak_power / max(float(P_max), 1e-9))
    )

    # ============================================================
    # 3) SOCKET LOWER BOUND FROM FEEDBACK
    # ============================================================

    requested_min_total_socket_count = (
        0 if min_total_socket_count is None else max(0, int(min_total_socket_count))
    )

    effective_min_station_count = max(1, int(min_station_count))

    # ============================================================
    # FINAL COMMON SOCKET LOWER BOUND
    #
    # Maximum of the following values:
    #
    # 1. Peak connected EV count
    # 2. Power-based lower bound
    # 3. Socket floor raised by feedback
    #
    # It also cannot be smaller than the station count, since
    # every open station needs at least 1 socket.
    # ============================================================

    effective_min_total_socket_count = max(
        screening_peak_connected_socket_count,
        power_based_socket_count,
        requested_min_total_socket_count,
        effective_min_station_count,
    )

    # ============================================================
    # PHYSICAL MODEL SIZE CHECK
    # ============================================================

    max_available_station_count = len(non_slack_candidate_buses)

    if effective_min_station_count > max_available_station_count:

        raise RuntimeError(
            "Requested minimum station count " "exceeds the candidate bus count."
        )

    max_available_socket_count = max_available_station_count * max_sockets_per_station

    if effective_min_total_socket_count > max_available_socket_count:

        raise RuntimeError(
            "Requested minimum total socket count "
            "exceeds the available candidate station capacity."
        )

    # ============================================================
    # REPRESENTATIVE DAY WEIGHTS
    # ============================================================

    total_weight = sum(float(r["representative_weight"]) for r in screening_results)

    if total_weight <= 0:

        raise ValueError("Total representative day weight is zero.")

    # ============================================================
    # LONG-TERM BUS SUPPORT
    # ============================================================

    support = {bus: 0.0 for bus in candidate_station_buses}

    for result in screening_results:

        weight = float(result["representative_weight"])

        for bus in result["selected_stations"]:

            if bus in support:

                support[bus] += weight

    # ============================================================
    # BUDGET
    # ============================================================

    max_possible_capex = sum(inv_cost) + (
        L * max_sockets_per_station * charger_unit_cost
    )

    B_max = 0.60 * max_possible_capex

    # ============================================================
    # MASTER MODEL
    # ============================================================

    mdl = CplexModel(name="Long_Term_Siting_Master")

    Y = mdl.binary_var_list(L, name="Y_long")

    K = mdl.integer_var_list(L, lb=0, ub=max_sockets_per_station, name="K_long")

    # ============================================================
    # SLACK BUS 1
    # ============================================================

    mdl.add_constraint(Y[slack_station_index] == 0)

    mdl.add_constraint(K[slack_station_index] == 0)

    # Optional siting restriction (location-sensitivity studies)
    if allowed_station_buses is not None:

        allowed_set = {int(bus) for bus in allowed_station_buses}

        for l in range(L):

            if station_bus_by_index[l] not in allowed_set:

                mdl.add_constraint(Y[l] == 0)
                mdl.add_constraint(K[l] == 0)

    # ============================================================
    # SITING + SIZING LINK
    # ============================================================

    for l in range(L):

        mdl.add_constraint(K[l] <= max_sockets_per_station * Y[l])

        mdl.add_constraint(K[l] >= Y[l])

    # ============================================================
    # NO-GOOD SITING CUTS
    #
    # Prevents re-selecting combinations that previously
    # failed operationally / physically under the same
    # station count.
    # ============================================================

    if excluded_station_sets is None:

        excluded_station_sets = []

    normalized_excluded_sets = []

    for station_set in excluded_station_sets:

        valid_set = sorted(
            {
                int(bus)
                for bus in station_set
                if (int(bus) in candidate_station_bus_set and int(bus) != slack_bus)
            }
        )

        if len(valid_set) == 0:

            continue

        normalized_excluded_sets.append(valid_set)

        mdl.add_constraint(
            mdl.sum(Y[station_index_by_bus[bus]] for bus in valid_set)
            <= len(valid_set) - 1
        )

    # ============================================================
    # COMMON EXPRESSIONS
    # ============================================================

    total_station_count_expr = mdl.sum(Y[l] for l in range(L))

    total_socket_count_expr = mdl.sum(K[l] for l in range(L))

    total_capacity_expr = mdl.sum(K[l] * P_max for l in range(L))

    # ============================================================
    # FEEDBACK CONSTRAINTS
    # ============================================================

    mdl.add_constraint(total_station_count_expr >= effective_min_station_count)

    mdl.add_constraint(total_socket_count_expr >= effective_min_total_socket_count)

    # The peak power lower bound is also kept.
    mdl.add_constraint(total_capacity_expr >= required_peak_power)

    # ============================================================
    # CAPEX
    # ============================================================

    master_capex = mdl.sum(
        inv_cost[l] * Y[l] + charger_unit_cost * K[l] for l in range(L)
    )

    mdl.add_constraint(master_capex <= B_max)

    # ============================================================
    # LONG-TERM SUPPORT SCORE
    # ============================================================

    support_score_expr = mdl.sum(
        (support[station_bus_by_index[l]] / total_weight) * Y[l] for l in range(L)
    )

    # ============================================================
    # PHASE-1
    # MINIMUM CAPEX
    # ============================================================

    mdl.minimize(master_capex)

    phase1_solution = mdl.solve(log_output=False)

    if phase1_solution is None:

        raise RuntimeError(
            "Long-term master PHASE-1 " "found no minimum CAPEX solution."
        )

    minimum_capex = float(phase1_solution.get_value(master_capex))

    minimum_station_count = int(
        round(sum(phase1_solution.get_value(Y[l]) for l in range(L)))
    )

    # ============================================================
    # PHASE-2
    # SAME STATION COUNT + MAXIMUM SUPPORT
    # ============================================================

    capex_tolerance_pct = max(0.0, float(capex_tolerance_pct))

    phase2_capex_limit = minimum_capex * (1.0 + capex_tolerance_pct / 100.0)

    # The minimum station count found by Phase-1
    # can no longer increase.
    mdl.add_constraint(total_station_count_expr == minimum_station_count)

    mdl.add_constraint(master_capex <= phase2_capex_limit)

    mdl.maximize(support_score_expr)

    phase2_solution = mdl.solve(log_output=False)

    # ============================================================
    # PHASE-3
    # MINIMUM CAPEX UNDER THE SAME MAX SUPPORT
    #
    # Prevents Phase-2 from inflating the socket variables
    # unnecessarily.
    # ============================================================

    if phase2_solution is not None:

        best_support_score = float(phase2_solution.get_value(support_score_expr))

        mdl.add_constraint(support_score_expr >= best_support_score - 1e-9)

        mdl.minimize(master_capex)

        phase3_solution = mdl.solve(log_output=False)

        if phase3_solution is not None:

            sol = phase3_solution

        else:

            sol = phase2_solution

    else:

        sol = phase1_solution

    # ============================================================
    # RESULT
    # ============================================================

    selected = [station_bus_by_index[l] for l in range(L) if sol.get_value(Y[l]) > 0.5]

    station_socket_counts = {}

    station_capacities_kw = {}

    for l in range(L):

        socket_count = int(round(sol.get_value(K[l])))

        if socket_count > 0:

            bus = station_bus_by_index[l]

            station_socket_counts[bus] = socket_count

            station_capacities_kw[bus] = socket_count * P_max

    final_capex = float(sol.get_value(master_capex))

    final_support_score = float(sol.get_value(support_score_expr))

    final_total_socket_count = sum(station_socket_counts.values())

    return {
        "selected_stations": selected,
        "station_support": support,
        "station_count": len(selected),
        "investment_cost": final_capex,
        "minimum_capex": minimum_capex,
        "phase2_capex_limit": phase2_capex_limit,
        "capex_tolerance_pct": capex_tolerance_pct,
        "support_score": final_support_score,
        "required_peak_power": required_peak_power,
        "station_socket_counts": station_socket_counts,
        "station_capacities_kw": station_capacities_kw,
        "total_socket_count": final_total_socket_count,
        "total_station_capacity_kw": sum(station_capacities_kw.values()),
        # --------------------------------------------------------
        # SOCKET FLOOR DETAILS
        # --------------------------------------------------------
        "screening_peak_connected_socket_count": screening_peak_connected_socket_count,
        "screening_assignment_socket_count": screening_assignment_socket_count,
        "power_based_socket_count": power_based_socket_count,
        "requested_min_total_socket_count": requested_min_total_socket_count,
        "required_socket_count": effective_min_total_socket_count,
        "effective_min_total_socket_count": effective_min_total_socket_count,
        # --------------------------------------------------------
        # FEEDBACK
        # --------------------------------------------------------
        "requested_min_station_count": effective_min_station_count,
        "excluded_station_set_count": len(normalized_excluded_sets),
        "master_objective_value": final_support_score,
        "siting_method": (
            "CAPEX-first + long-term support tie-break "
            "+ sizing feedback + no-good siting cuts"
        ),
        "network_key": network_key,
        "network_name": network_name,
        "candidate_station_buses": candidate_station_buses,
        "slack_bus": slack_bus,
    }


def select_long_term_common_shunt_buses(
    screening_results,
    network_key="IEEE33",
    candidate_count=DEFAULT_SHUNT_CANDIDATE_COUNT,
):
    """
    Combines the weighted Base Grid voltage profiles (no EV,
    no support) of the representative days.

    Long-term voltage weakness score for each bus:

        W_i =
            sum_d [
                weight_d * (1 - V_min_i,d)
            ]
            /
            sum_d weight_d

    A larger W_i means the bus is weaker over the long term.

    The buses with the highest W_i are selected as common
    shunt capacitor locations.

    Slack Bus 1 is not a candidate.
    """

    network = load_network(network_key)

    bus_ids = list(network["bus_ids"])

    slack_bus = int(network["slack_bus"])

    shunt_candidate_buses = [int(bus) for bus in bus_ids if int(bus) != slack_bus]
    total_weight = sum(
        float(result["representative_weight"]) for result in screening_results
    )

    if total_weight <= 0:

        raise ValueError(
            "Long-term shunt selection: " "total representative day weight is zero."
        )

    weighted_weakness = {bus: 0.0 for bus in shunt_candidate_buses}

    valid_weight = {bus: 0.0 for bus in shunt_candidate_buses}

    # --------------------------------------------------------
    # REPRESENTATIVE-DAY WEIGHTED VOLTAGE WEAKNESS
    # --------------------------------------------------------

    for result in screening_results:

        weight = float(result["representative_weight"])

        bus_voltages = result.get("base_grid_no_support_bus_min_voltages", {})

        for bus in shunt_candidate_buses:

            voltage = bus_voltages.get(bus, np.nan)

            if np.isnan(voltage):

                continue

            # V=1 pu ideal.
            #
            # Weakness grows as the voltage drops.
            weakness = max(0.0, 1.0 - float(voltage))

            weighted_weakness[bus] += weight * weakness

            valid_weight[bus] += weight

    # --------------------------------------------------------
    # NORMALIZED SCORE
    # --------------------------------------------------------

    weakness_score = {}

    for bus in shunt_candidate_buses:

        if valid_weight[bus] > 0:

            weakness_score[bus] = weighted_weakness[bus] / valid_weight[bus]

        else:

            weakness_score[bus] = 0.0

    candidate_count = max(1, min(int(candidate_count), len(shunt_candidate_buses)))

    # Highest weakness score ->
    # weakest bus over the long term.
    ranked_buses = sorted(
        weakness_score.keys(), key=lambda bus: weakness_score[bus], reverse=True
    )

    selected_buses = ranked_buses[:candidate_count]

    return {
        "selected_buses": selected_buses,
        "weakness_score": weakness_score,
        "total_weight": total_weight,
    }


# ============================================================
# FOUR-SCENARIO VOLTAGE SUPPORT COMPARISON
# ============================================================


def evaluate_voltage_support_scenarios(
    final_results,
    strong_grid,
    shunt_candidate_buses,
    shunt_step_mvar,
    shunt_max_steps,
    line_smax_mva,
    transformer_smax_mva,
    network_key="IEEE33",
):
    """
    Compares four physical support cases while keeping fixed:
        - EV count
        - EV charging / V2G schedule
        - station siting
        - station sizing

        A) No Support
        B) OLTC
        C) Shunt
        D) OLTC + Shunt

    CPLEX is not re-optimized here.
    Only the SCIP physical power flow is solved.
    """

    scenarios = [
        {"name": "Destek Yok", "oltc": False, "shunt": False},
        {"name": "OLTC", "oltc": True, "shunt": False},
        {"name": "Shunt", "oltc": False, "shunt": True},
        {"name": "OLTC + Shunt", "oltc": True, "shunt": True},
    ]

    total_weight = sum(float(r["representative_weight"]) for r in final_results)

    comparison_results = []

    for scenario in scenarios:

        scenario_start = time.time()

        worst_voltage = float("inf")

        max_line_loading_pct = 0.0

        max_transformer_loading_pct = 0.0

        historical_loss_mwh = 0.0

        failed_hour_count = 0

        failed_rep_days = []

        solved_rep_day_count = 0

        scenario_total_failure = False

        max_oltc_tap_step = 0

        max_oltc_operation_count = 0

        max_oltc_active_hours = 0

        max_shunt_mvar = 0.0

        max_shunt_operation_count = 0

        max_shunt_active_hours = 0
        max_voltage_violation_pu = 0.0

        for result in final_results:

            weight = float(result["representative_weight"])

            rep_date = result["representative_date"]

            print(
                f"[COMPARISON] " f"Scenario: {scenario['name']} | " f"Date: {rep_date}"
            )

            try:

                physical_result = calculate_base_grid_profile(
                    network_key=network_key,
                    strong_grid=strong_grid,
                    oltc_active=scenario["oltc"],
                    shunt_active=scenario["shunt"],
                    shunt_candidate_buses=(
                        shunt_candidate_buses if scenario["shunt"] else None
                    ),
                    shunt_step_mvar=shunt_step_mvar,
                    shunt_max_steps=shunt_max_steps,
                    representative_date=rep_date,
                    hourly_ev_bus_power_kw=result["hourly_ev_bus_power_kw"],
                    soft_voltage_limits=True,
                    line_smax_mva=line_smax_mva,
                    transformer_smax_mva=transformer_smax_mva,
                )

            except RuntimeError as exc:

                # ========================================================
                # FOUR-SCENARIO COMPARISON:
                # SCIP FAILED TO SOLVE ALL 24 HOURS
                #
                # This must not crash the application.
                # The scenario is reported as physically failed.
                # ========================================================

                if "hiçbir saatte çözülemedi" not in str(exc):

                    # Do not hide any other, unexpected
                    # RuntimeError.
                    raise

                scenario_total_failure = True

                failed_hour_count += 24

                failed_rep_days.append(str(rep_date))

                print(
                    f"[COMPARISON FAIL] "
                    f"Scenario: {scenario['name']} | "
                    f"Date: {rep_date} | "
                    f"SCIP failed for 24/24 hours."
                )

                # Move on to the next representative day.
                continue

            solved_rep_day_count += 1

            max_voltage_violation_pu = max(
                max_voltage_violation_pu,
                physical_result.get("max_voltage_violation_pu", 0.0),
            )
            worst_voltage = min(worst_voltage, physical_result["min_voltage"])

            max_line_loading_pct = max(
                max_line_loading_pct, physical_result["max_line_loading_pct"]
            )

            max_transformer_loading_pct = max(
                max_transformer_loading_pct,
                physical_result["max_transformer_loading_pct"],
            )

            failed_hour_count += len(physical_result["failed_hours"])

            valid_losses = [
                value for value in physical_result["hourly_loss"] if not np.isnan(value)
            ]

            physical_base_mva = float(physical_result.get("base_mva", 1.0))

            historical_loss_mwh += weight * sum(valid_losses) * physical_base_mva

            # ====================================================
            # OLTC
            # ====================================================

            valid_taps = [
                int(step)
                for step in physical_result["hourly_oltc_tap_steps"]
                if not np.isnan(step)
            ]

            if valid_taps:

                max_oltc_tap_step = max(
                    max_oltc_tap_step, max(abs(step) for step in valid_taps)
                )

                max_oltc_active_hours = max(
                    max_oltc_active_hours, sum(1 for step in valid_taps if step != 0)
                )

            max_oltc_operation_count = max(
                max_oltc_operation_count, physical_result["oltc_operation_count"]
            )

            # ====================================================
            # SHUNT
            # ====================================================

            max_shunt_mvar = max(
                max_shunt_mvar, physical_result["max_shunt_total_mvar"]
            )

            max_shunt_operation_count = max(
                max_shunt_operation_count, physical_result["shunt_operation_count"]
            )

            valid_shunt = [
                value
                for value in physical_result["hourly_shunt_total_mvar"]
                if not np.isnan(value)
            ]

            max_shunt_active_hours = max(
                max_shunt_active_hours, sum(1 for value in valid_shunt if value > 1e-9)
            )

        # ============================================================
        # IF NO REPRESENTATIVE DAY WAS SOLVED IN THE SCENARIO,
        # DO NOT SHOW MISLEADING VALUES SUCH AS 0 OR INF.
        # ============================================================

        if solved_rep_day_count == 0:

            worst_voltage_result = np.nan

            max_line_loading_result = np.nan

            max_transformer_loading_result = np.nan

        else:

            worst_voltage_result = worst_voltage

            max_line_loading_result = max_line_loading_pct

            max_transformer_loading_result = max_transformer_loading_pct
        # ========================================================
        # SAFETY STATUS
        # ========================================================

        safe = (
            solved_rep_day_count > 0
            and failed_hour_count == 0
            and worst_voltage_result >= VOLTAGE_MIN_PU - 1e-6
            and max_line_loading_result <= 100.0 + 1e-6
            and max_transformer_loading_result <= 100.0 + 1e-6
        )

        # If some hours could not be solved physically,
        # do not report a loss comparison on incomplete data.
        if failed_hour_count > 0:

            historical_loss_result = np.nan

            average_daily_loss_result = np.nan

        else:

            historical_loss_result = historical_loss_mwh

            average_daily_loss_result = historical_loss_mwh / total_weight

        comparison_results.append(
            {
                "Senaryo": scenario["name"],
                "Min Gerilim (pu)": worst_voltage_result,
                "Güvenli": safe,
                "Tarihsel Kayıp (MWh)": historical_loss_result,
                "Ort. Günlük Kayıp (MWh)": average_daily_loss_result,
                "Maks Hat Yüklenmesi (%)": max_line_loading_result,
                "Maks Trafo Yüklenmesi (%)": max_transformer_loading_result,
                "Maks OLTC Tap": max_oltc_tap_step,
                "Maks OLTC Aktif Saat": max_oltc_active_hours,
                "Maks OLTC Switching": max_oltc_operation_count,
                "Maks Shunt (MVAr)": max_shunt_mvar,
                "Maks Shunt Aktif Saat": max_shunt_active_hours,
                "Maks Shunt Switching": max_shunt_operation_count,
                "SCIP Başarısız Saat": failed_hour_count,
                "CPU Süresi (sn)": (time.time() - scenario_start),
                "Başarısız Representative Day": ", ".join(failed_rep_days),
                "Çözülen Representative Day": solved_rep_day_count,
                "Tam Fiziksel Başarısızlık": scenario_total_failure,
                "Maks Gerilim İhlali (pu)": max_voltage_violation_pu,
            }
        )

    return comparison_results


def run_long_term_simulation(
    dataset_name,
    N,
    v2g_active,
    strong_grid,
    L,
    peak_price,
    off_peak_price,
    deg_cost,
    max_iterations,
    P_max=11.0,
    heterogeneous_charging=True,
    dso_weight=0.5,
    w_revenue=0.4,
    w_voltage=0.3,
    w_loss=0.3,
    n_typical=8,
    screening_time_limit=120,
    final_time_limit=300,
    ev_penetration_pct=20.0,
    oltc_active=False,
    v2g_participation_pct=50.0,
    v2g_peak_sell_price=0.30,
    v2g_offpeak_sell_price=0.08,
    v2g_min_net_incentive=0.05,
    v2g_reserve_soc=30.0,
    network_key="IEEE33",
    line_smax_mva=None,
    transformer_smax_mva=None,
    max_sockets_per_station=50,
    charger_unit_cost=100.0,
    project_lifetime_years=15,
    discount_rate_pct=8.0,
    annual_om_rate_pct=3.0,
    annual_opex_growth_pct=0.0,
    shunt_active=False,
    shunt_candidate_count=DEFAULT_SHUNT_CANDIDATE_COUNT,
    shunt_step_mvar=DEFAULT_SHUNT_STEP_MVAR,
    shunt_max_steps=DEFAULT_SHUNT_MAX_STEPS,
    voltage_support_comparison_active=False,
    station_fixed_cost=None,
    grid_aware_planning=False,
    headroom_margin_pct=1.0,
    dumb_efficiency_consistent=False,
    soc_target_tolerance=None,
    representative_selection="volume",
    allowed_station_buses=None,
):

    # Model options forwarded to every daily run_simulation call.
    model_options = dict(
        station_fixed_cost=station_fixed_cost,
        grid_aware_planning=grid_aware_planning,
        headroom_margin_pct=headroom_margin_pct,
        dumb_efficiency_consistent=dumb_efficiency_consistent,
        soc_target_tolerance=soc_target_tolerance,
        allowed_station_buses=allowed_station_buses,
    )

    long_start = time.time()
    # ============================================================
    # GENERIC NETWORK
    # ============================================================

    network = load_network(
        network_key=network_key,
        line_smax_mva=line_smax_mva,
        transformer_smax_mva=transformer_smax_mva,
    )

    network_name = network["name"]

    bus_count = int(network["bus_count"])

    bus_ids = list(network["bus_ids"])

    slack_bus = int(network["slack_bus"])

    L = int(L)

    if L < 2 or L > bus_count:

        raise ValueError(
            f"Invalid L={L} " f"for {network_name}. " f"Bus count={bus_count}"
        )

    candidate_station_buses = bus_ids[:L]

    non_slack_candidate_bus_count = sum(
        1 for bus in candidate_station_buses if bus != slack_bus
    )

    # Network default limits are finalized here.
    line_smax_mva = float(network["line_smax_mva"])

    transformer_smax_mva = float(network["transformer_smax_mva"])
    # ============================================================
    # REFERENCE BASE GRID WITHOUT OLTC
    # ============================================================

    base_grid_without_oltc = calculate_base_grid_profile(
        network_key=network_key,
        strong_grid=strong_grid,
        oltc_active=False,
        shunt_active=False,
        line_smax_mva=line_smax_mva,
        transformer_smax_mva=transformer_smax_mva,
    )

    # ============================================================
    # CONTROLLED BASE GRID IF OLTC IS ACTIVE
    # ============================================================

    if oltc_active:

        base_grid_result = calculate_base_grid_profile(
            network_key=network_key,
            strong_grid=strong_grid,
            oltc_active=True,
            shunt_active=False,
            line_smax_mva=line_smax_mva,
            transformer_smax_mva=transformer_smax_mva,
        )
    else:

        base_grid_result = base_grid_without_oltc

    # ============================================================
    # EV COUNT IS COMPUTED AS A PERCENTAGE OF THE CONVENTIONAL PEAK LOAD
    # ============================================================

    penetration_result = calculate_ev_count_from_penetration(
        base_peak_load_kw=base_grid_result["peak_active_load_kw"],
        penetration_pct=ev_penetration_pct,
        P_max=P_max,
    )

    # The automatically computed N replaces the user-supplied N
    N = penetration_result["N"]

    # ============================================================
    # 1. READ THE 5-YEAR DATA ONCE
    # ============================================================

    df = load_ev_dataset(dataset_name)

    representative_days = select_representative_days(
        df,
        dataset_name=dataset_name,
        n_typical=n_typical,
        selection_method=representative_selection,
    )

    long_logs = []
    long_logs.append(
        f"[EV CHARGING POWER] "
        f"Mod: "
        f"{'Heterojen' if heterogeneous_charging else 'Homojen'} | "
        f"Şarj noktası nominal gücü: "
        f"{P_max:.1f} kW"
    )

    long_logs.append(
        f"[MADDE 11] Geleneksel pik yük: "
        f"{base_grid_result['peak_active_load_kw']:.2f} kW | "
        f"Hedef EV penetrasyonu: %{ev_penetration_pct:.1f} | "
        f"Hedef EV gücü: "
        f"{penetration_result['target_ev_power_kw']:.2f} kW | "
        f"Otomatik EV sayısı: {N} | "
        f"Nominal EV gücü: "
        f"{penetration_result['installed_ev_power_kw']:.2f} kW"
    )
    long_logs.append(
        f"[NETWORK] "
        f"Şebeke: {network_name} | "
        f"Fiziksel Bara: {bus_count} | "
        f"Aday İstasyon Barası: {L} | "
        f"Hat Limiti: {line_smax_mva:.2f} MVA | "
        f"Trafo Limiti: "
        f"{transformer_smax_mva:.2f} MVA"
    )
    long_logs.append(
        f"Uzun dönem planlama başladı. "
        f"Representative day sayısı: "
        f"{len(representative_days)}"
    )

    if dataset_name == "Kaliforniya (ABD)":

        long_logs.append(
            "[MADDE 7 + MADDE 13] "
            "Representative-day seçimi: "
            "72 EV davranış özelliği + "
            "72 Residential/Industrial/Commercial yük özelliği + "
            "24 tarihsel/mevsimsel tarife özelliği "
            "= 168 joint feature."
        )

    else:

        long_logs.append(
            "[MADDE 7] "
            "Representative-day seçimi: "
            "72 EV davranış özelliği + "
            "72 Residential/Industrial/Commercial yük özelliği "
            "= 144 joint feature."
        )

    # ============================================================
    # Arguments shared by every daily run_simulation call
    # (screening and fixed-plan runs). None of these change after
    # this point.
    # ============================================================

    shared_daily_kwargs = dict(
        dataset_name=dataset_name,
        N=N,
        v2g_active=v2g_active,
        strong_grid=strong_grid,
        network_key=network_key,
        L=L,
        peak_price=peak_price,
        off_peak_price=off_peak_price,
        deg_cost=deg_cost,
        P_max=P_max,
        heterogeneous_charging=heterogeneous_charging,
        dso_weight=dso_weight,
        w_revenue=w_revenue,
        w_voltage=w_voltage,
        w_loss=w_loss,
        preloaded_df=df,
        precomputed_representative_days=representative_days,
        precomputed_base_grid=base_grid_result,
        oltc_active=oltc_active,
        v2g_participation_pct=v2g_participation_pct,
        v2g_peak_sell_price=v2g_peak_sell_price,
        v2g_offpeak_sell_price=v2g_offpeak_sell_price,
        v2g_min_net_incentive=v2g_min_net_incentive,
        v2g_reserve_soc=v2g_reserve_soc,
        line_smax_mva=line_smax_mva,
        transformer_smax_mva=transformer_smax_mva,
        max_sockets_per_station=max_sockets_per_station,
        charger_unit_cost=charger_unit_cost,
        shunt_active=shunt_active,
        shunt_candidate_count=shunt_candidate_count,
        shunt_step_mvar=shunt_step_mvar,
        shunt_max_steps=shunt_max_steps,
        **model_options,
    )

    # ============================================================
    # 2. STAGE-1:
    # REPRESENTATIVE DAY SITING SCREENING
    # ============================================================

    screening_results = []

    for _, row in representative_days.iterrows():

        rep_date = row["date"]

        long_logs.append(f"[SCREENING] {rep_date.date()}")

        result = run_simulation(
            **shared_daily_kwargs,
            # Single CPLEX pass only, free siting and sizing, no SCIP
            max_iterations=1,
            representative_date=rep_date,
            fixed_station_buses=None,
            physical_validation=False,
            cplex_time_limit=screening_time_limit,
            mip_gap=0.05,
            # In the screening stage each representative day finds
            # its own weak buses, and the common locations are derived later
            fixed_shunt_candidate_buses=None,
        )

        if result["solver_feasible"]:
            screening_results.append(result)

    if len(screening_results) == 0:
        raise RuntimeError(
            "No CPLEX screening solution found " "for any representative day."
        )

    # ============================================================
    # LONG-TERM COMMON SHUNT LOCATIONS
    # ============================================================

    if shunt_active:

        common_shunt_result = select_long_term_common_shunt_buses(
            screening_results=screening_results,
            network_key=network_key,
            candidate_count=shunt_candidate_count,
        )

        common_shunt_buses = common_shunt_result["selected_buses"]

        shunt_weakness_score = common_shunt_result["weakness_score"]

        long_logs.append(
            f"[MADDE 9 - LONG TERM SHUNT] "
            f"Ortak shunt baraları: "
            f"{common_shunt_buses} | "
            f"Kademe: "
            f"{shunt_step_mvar:.3f} MVAr | "
            f"Maks. kademe: "
            f"{shunt_max_steps}"
        )

        for bus in common_shunt_buses:

            long_logs.append(
                f"[MADDE 9 - SHUNT SCORE] "
                f"Bara {bus}: "
                f"{shunt_weakness_score[bus]:.6f}"
            )

    else:

        common_shunt_buses = []

        shunt_weakness_score = {}

    # ============================================================
    # 3 + 4
    # LONG-TERM ADAPTIVE SITING + SIZING REFINEMENT
    #
    # STRATEGY:
    #
    # 1) Start from the actual socket requirement shown by screening.
    #
    # 2) First run only the CPLEX operational pre-check.
    #    Do not run SCIP needlessly.
    #
    # 3) If CPLEX is infeasible:
    #       free the socket count with the same station buses
    #       and find how many sockets that representative day
    #       actually needs.
    #
    # 4) Raise the socket requirement directly to that value.
    #
    # 5) Run SCIP physical validation only AFTER all days
    #    pass operationally.
    #
    # 6) If there is a physical failure:
    #       try a different siting combination at the same station count.
    #
    # 7) If the alternatives also fail, increase the station count.
    # ============================================================

    # ============================================================
    # INITIAL SOCKET FLOOR
    # ============================================================

    screening_peak_connected_socket_count = max(
        int(r.get("peak_connected_ev_count", 0)) for r in screening_results
    )

    screening_assignment_socket_count = max(
        int(
            r.get("minimum_required_total_sockets", r.get("peak_connected_ev_count", 0))
        )
        for r in screening_results
    )

    screening_required_peak_power = max(max(r["dumb_loads"]) for r in screening_results)

    screening_power_based_socket_count = int(
        np.ceil(screening_required_peak_power / max(float(P_max), 1e-9))
    )

    initial_min_total_socket_count = max(
        screening_peak_connected_socket_count, screening_power_based_socket_count
    )

    # ============================================================
    # HARD SANITY LIMIT
    # ============================================================

    if initial_min_total_socket_count > N:

        raise RuntimeError(
            "Initial common socket requirement "
            f"exceeds the EV count: "
            f"{initial_min_total_socket_count} > {N}"
        )

    min_total_socket_count = initial_min_total_socket_count

    # ============================================================
    # UPPER LIMITS
    # ============================================================

    max_common_station_count = min(
        max(non_slack_candidate_bus_count, 1), max(int(N), 1)
    )

    # An EV uses at most one socket at a time, so searching
    # for more than N sockets via feedback is unnecessary.
    #
    # The physical station capacity is also taken into account.
    max_total_socket_count = min(
        int(N), max(non_slack_candidate_bus_count * max_sockets_per_station, 1)
    )
    min_common_station_count = 1

    # Maximum number of different siting combinations
    # to try under the same station count.
    MAX_SITING_ALTERNATIVES_PER_COUNT = 5

    final_results = None

    master_result = None

    common_stations = []

    common_station_sockets = {}

    refinement_attempt_count = 0

    socket_feedback_count = 0

    siting_alternative_count = 0

    long_logs.append(
        f"[LONG TERM INITIAL SIZING] "
        f"Peak-connected socket: "
        f"{screening_peak_connected_socket_count} | "
        f"Screening assignment-based socket: "
        f"{screening_assignment_socket_count} | "
        f"Power-based socket: "
        f"{screening_power_based_socket_count} | "
        f"Başlangıç ortak socket floor: "
        f"{min_total_socket_count}"
    )

    # ============================================================
    # COMMON run_simulation HELPER
    #
    # Avoids repeating the same long parameter list
    # in three separate places.
    # ============================================================

    def _run_common_long_term_case(
        rep_date,
        station_buses,
        station_sockets,
        do_physical_validation,
        iterations,
        objective_mode="normal",
    ):

        return run_simulation(
            **shared_daily_kwargs,
            max_iterations=iterations,
            representative_date=rep_date,
            # Common long-term siting and sizing
            fixed_station_buses=station_buses,
            fixed_station_sockets=station_sockets,
            physical_validation=do_physical_validation,
            # The final time limit is also used for the operational
            # pre-check, so a short screening time limit does not
            # lead to a false infeasible verdict.
            cplex_time_limit=final_time_limit,
            mip_gap=(0.02 if do_physical_validation else 0.03),
            fixed_shunt_candidate_buses=(common_shunt_buses if shunt_active else None),
            cplex_objective_mode=objective_mode,
        )

    # ============================================================
    # ADAPTIVE LONG-TERM REFINEMENT
    # ============================================================

    while min_common_station_count <= max_common_station_count:

        # Siting sets that previously failed physically /
        # operationally for the same station count.
        excluded_station_sets = []

        alternative_attempt = 0

        while alternative_attempt < MAX_SITING_ALTERNATIVES_PER_COUNT:

            refinement_attempt_count += 1

            # ========================================================
            # MASTER
            # ========================================================

            long_logs.append(
                f"[LONG TERM MASTER ATTEMPT] "
                f"Station floor: "
                f"{min_common_station_count} | "
                f"Socket floor: "
                f"{min_total_socket_count} | "
                f"Alternative: "
                f"{alternative_attempt + 1}/"
                f"{MAX_SITING_ALTERNATIVES_PER_COUNT}"
            )

            try:

                master_result = solve_long_term_siting_master(
                    screening_results=screening_results,
                    L=L,
                    P_max=P_max,
                    network_key=network_key,
                    max_sockets_per_station=max_sockets_per_station,
                    charger_unit_cost=charger_unit_cost,
                    min_station_count=min_common_station_count,
                    min_total_socket_count=min_total_socket_count,
                    excluded_station_sets=excluded_station_sets,
                    station_fixed_cost=station_fixed_cost,
                    allowed_station_buses=allowed_station_buses,
                )

            except RuntimeError as exc:

                long_logs.append(f"[LONG TERM MASTER FAIL] " f"{str(exc)}")

                break

            common_stations = master_result["selected_stations"]

            common_station_sockets = master_result["station_socket_counts"]

            current_total_sockets = int(master_result["total_socket_count"])

            long_logs.append(
                f"[LONG TERM MASTER RESULT] "
                f"İstasyon sayısı: "
                f"{len(common_stations)} | "
                f"İstasyonlar: "
                f"{common_stations} | "
                f"Soketler: "
                f"{common_station_sockets} | "
                f"Toplam socket: "
                f"{current_total_sockets} | "
                f"Toplam kapasite: "
                f"{master_result['total_station_capacity_kw']:.1f} kW | "
                f"CAPEX: "
                f"{master_result['investment_cost']:.2f}"
            )

            # ========================================================
            # STAGE-A
            # FAST CPLEX OPERATIONAL PRE-CHECK
            #
            # NO SCIP.
            # ========================================================

            operational_failed = False

            failed_operational_date = None

            failed_operational_result = None

            for _, row in representative_days.iterrows():

                rep_date = row["date"]

                long_logs.append(
                    f"[OPERATIONAL PRECHECK] "
                    f"{rep_date.date()} | "
                    f"Stations: {common_stations} | "
                    f"Total sockets: "
                    f"{current_total_sockets}"
                )

                precheck_result = _run_common_long_term_case(
                    rep_date=rep_date,
                    station_buses=common_stations,
                    station_sockets=common_station_sockets,
                    do_physical_validation=False,
                    iterations=1,
                    objective_mode="feasibility",
                )

                if not precheck_result.get("solver_feasible", False):

                    precheck_time_limit = precheck_result.get(
                        "cplex_time_limit_reached", False
                    )

                    precheck_infeasible = precheck_result.get(
                        "cplex_proven_infeasible", False
                    )

                    if precheck_time_limit and not precheck_infeasible:

                        raise RuntimeError(
                            f"{rep_date.date()} operational pre-check "
                            f"did not finish due to the CPLEX time limit. "
                            f"This result was not treated as infeasible."
                        )

                    operational_failed = True

                    failed_operational_date = rep_date

                    failed_operational_result = precheck_result

                    long_logs.append(
                        f"[OPERATIONAL FAIL] "
                        f"{rep_date.date()} | "
                        f"{current_total_sockets} socket ile "
                        f"CPLEX operasyonel çözüm bulunamadı."
                    )

                    break

            # ========================================================
            # CPLEX OPERATIONAL FAILURE
            #
            # Do not increase the station count yet.
            #
            # Free the K_socket values with the same station buses
            # and solve a diagnostic run to see how many sockets
            # CPLEX actually needs.
            # ========================================================

            if operational_failed:

                long_logs.append(
                    f"[SOCKET DIAGNOSTIC] "
                    f"{failed_operational_date.date()} için "
                    f"aynı station buses altında socket sizing "
                    f"serbest bırakılıyor."
                )

                sizing_diagnostic = _run_common_long_term_case(
                    rep_date=failed_operational_date,
                    station_buses=common_stations,
                    # =================================================
                    # IMPORTANT:
                    # None -> K_socket becomes a decision variable again
                    # =================================================
                    station_sockets=None,
                    do_physical_validation=False,
                    iterations=1,
                    objective_mode="min_capex",
                )

                diagnostic_total_sockets = None

                if sizing_diagnostic.get("solver_feasible", False):

                    diagnostic_total_sockets = int(
                        sizing_diagnostic.get(
                            "minimum_required_total_sockets",
                            sizing_diagnostic.get("peak_connected_ev_count", 0),
                        )
                    )

                    # --------------------------------------------------------
                    # If the diagnostic actually needs more sockets,
                    # raise the floor directly to that value.
                    # --------------------------------------------------------

                    if diagnostic_total_sockets > min_total_socket_count:

                        if diagnostic_total_sockets > max_total_socket_count:

                            raise RuntimeError(
                                f"{failed_operational_date.date()}: "
                                f"diagnostic socket requirement "
                                f"{diagnostic_total_sockets} exceeds "
                                f"the allowed maximum of "
                                f"{max_total_socket_count}."
                            )

                        new_socket_floor = diagnostic_total_sockets

                        socket_feedback_count += 1

                        long_logs.append(
                            f"[SOCKET FEEDBACK] "
                            f"{failed_operational_date.date()} | "
                            f"Eski floor: "
                            f"{min_total_socket_count} | "
                            f"Diagnostic ihtiyaç: "
                            f"{diagnostic_total_sockets} | "
                            f"Yeni floor: "
                            f"{new_socket_floor}"
                        )

                        min_total_socket_count = new_socket_floor

                        # The socket floor changed.
                        # Retry the same station count with the new sizing.
                        excluded_station_sets = []

                        alternative_attempt = 0

                        continue

                else:

                    # --------------------------------------------------------
                    # Do not confuse a time limit with true infeasibility.
                    # --------------------------------------------------------

                    diagnostic_time_limit = sizing_diagnostic.get(
                        "cplex_time_limit_reached", False
                    )

                    diagnostic_infeasible = sizing_diagnostic.get(
                        "cplex_proven_infeasible", False
                    )

                    if diagnostic_time_limit and not diagnostic_infeasible:

                        raise RuntimeError(
                            f"{failed_operational_date.date()} socket diagnostic "
                            f"did not finish due to the CPLEX time limit. "
                            f"This was not treated as sizing infeasibility."
                        )

                # ============================================================
                # The diagnostic did not ask for more sockets.
                #
                # The problem is then likely the current station
                # location combination, not the total socket count.
                # ============================================================

                excluded_station_sets.append(list(common_stations))

                siting_alternative_count += 1

                alternative_attempt += 1

                diagnostic_text = (
                    str(diagnostic_total_sockets)
                    if diagnostic_total_sockets is not None
                    else "çözüm yok"
                )

                long_logs.append(
                    f"[SITING FEEDBACK] "
                    f"Diagnostic socket ihtiyacı mevcut floor'u "
                    f"aşmadı ({diagnostic_text}). "
                    f"Mevcut siting kombinasyonu dışlandı: "
                    f"{common_stations}"
                )

                continue

            # ========================================================
            # STAGE-B
            # ALL DAYS PASSED THE CPLEX OPERATIONAL PRE-CHECK.
            #
            # NOW MOVE ON TO THE EXPENSIVE SCIP PHYSICAL VALIDATION.
            # ========================================================

            long_logs.append(
                f"[OPERATIONAL SUCCESS] "
                f"Tüm representative day'ler "
                f"{len(common_stations)} istasyon / "
                f"{current_total_sockets} socket ile "
                f"CPLEX operasyonel pre-check'i geçti."
            )

            physical_results = []

            physical_failed = False

            physical_failed_date = None

            physical_fail_reason = None

            for _, row in representative_days.iterrows():

                rep_date = row["date"]

                long_logs.append(
                    f"[PHYSICAL FINAL TEST] "
                    f"{rep_date.date()} | "
                    f"Stations: {common_stations} | "
                    f"Sockets: {current_total_sockets}"
                )

                result = _run_common_long_term_case(
                    rep_date=rep_date,
                    station_buses=common_stations,
                    station_sockets=common_station_sockets,
                    do_physical_validation=True,
                    iterations=max_iterations,
                    objective_mode="normal",
                )

                solver_ok = result.get("solver_feasible", False)

                physical_ok = result.get("physical_feasible", False)

                if not solver_ok:

                    physical_failed = True

                    physical_failed_date = rep_date

                    physical_fail_reason = (
                        "CPLEX operasyonel çözüm final " "aşamasında bulunamadı"
                    )

                    break

                if not physical_ok:

                    physical_failed = True

                    physical_failed_date = rep_date

                    physical_fail_reason = "SCIP fiziksel doğrulaması geçilemedi"

                    break

                physical_results.append(result)

            # ========================================================
            # SUCCESS
            # ========================================================

            if not physical_failed and len(physical_results) == len(
                representative_days
            ):

                final_results = physical_results

                long_logs.append(
                    f"[LONG TERM FINAL SUCCESS] "
                    f"Tüm representative day'ler "
                    f"{len(common_stations)} ortak istasyon / "
                    f"{current_total_sockets} ortak socket ile "
                    f"CPLEX + SCIP doğrulamasını geçti."
                )

                break

            # ========================================================
            # FINAL CPLEX FAILURE
            #
            # In the rare case of an operational failure between
            # pre-check and final, increase the sizing first.
            # ========================================================

            if physical_failed and physical_fail_reason.startswith("CPLEX"):

                if min_total_socket_count < max_total_socket_count:

                    min_total_socket_count += 1

                    socket_feedback_count += 1

                    long_logs.append(
                        f"[FINAL SOCKET FEEDBACK] "
                        f"{physical_failed_date.date()} | "
                        f"Yeni socket floor: "
                        f"{min_total_socket_count}"
                    )

                    excluded_station_sets = []

                    alternative_attempt = 0

                    continue

            # ========================================================
            # SCIP PHYSICAL FAILURE
            #
            # Sockets are sufficient.
            # First try a different location at the same station count.
            # ========================================================

            excluded_station_sets.append(list(common_stations))

            siting_alternative_count += 1

            alternative_attempt += 1

            long_logs.append(
                f"[PHYSICAL SITING FEEDBACK] "
                f"{physical_failed_date.date()} | "
                f"Neden: {physical_fail_reason} | "
                f"Mevcut siting dışlandı: "
                f"{common_stations}"
            )

        # ============================================================
        # ALTERNATIVES FOR THIS STATION COUNT ARE EXHAUSTED
        # ============================================================

        if final_results is not None:

            break

        min_common_station_count += 1

        long_logs.append(
            f"[STATION COUNT FEEDBACK] "
            f"Aynı istasyon sayısındaki alternatifler "
            f"başarısız. Yeni minimum istasyon sayısı: "
            f"{min_common_station_count} | "
            f"Socket floor korunuyor: "
            f"{min_total_socket_count}"
        )

    if final_results is None:

        raise RuntimeError(
            "The long-term common siting+sizing plan "
            "failed the CPLEX operational and SCIP physical "
            "validations."
        )

    # ============================================================
    # FOUR VOLTAGE SUPPORT SCENARIOS
    #
    # IMPORTANT:
    # CPLEX is not solved again.
    # The final EV schedule is kept fixed.
    # ============================================================

    if voltage_support_comparison_active:

        # Even if shunt is off in the main scenario, the comparison
        # still needs the common weak-bus locations.

        if len(common_shunt_buses) > 0:

            comparison_shunt_buses = common_shunt_buses

        else:

            comparison_shunt_result = select_long_term_common_shunt_buses(
                screening_results=screening_results,
                network_key=network_key,
                candidate_count=shunt_candidate_count,
            )

            comparison_shunt_buses = comparison_shunt_result["selected_buses"]

        voltage_support_comparison = evaluate_voltage_support_scenarios(
            final_results=final_results,
            strong_grid=strong_grid,
            network_key=network_key,
            shunt_candidate_buses=comparison_shunt_buses,
            shunt_step_mvar=shunt_step_mvar,
            shunt_max_steps=shunt_max_steps,
            line_smax_mva=line_smax_mva,
            transformer_smax_mva=transformer_smax_mva,
        )

        long_logs.append(
            "[MADDE 9 - COMPARISON] "
            "Destek Yok / OLTC / Shunt / "
            "OLTC+Shunt fiziksel karşılaştırması tamamlandı."
        )

        for row in voltage_support_comparison:

            long_logs.append(
                f"[MADDE 9 - {row['Senaryo']}] "
                f"Vmin="
                f"{row['Min Gerilim (pu)']:.4f} pu | "
                f"Hat="
                f"%{row['Maks Hat Yüklenmesi (%)']:.2f} | "
                f"Trafo="
                f"%{row['Maks Trafo Yüklenmesi (%)']:.2f} | "
                f"OLTC="
                f"{row['Maks OLTC Tap']} | "
                f"Shunt="
                f"{row['Maks Shunt (MVAr)']:.3f} MVAr | "
                f"Güvenli="
                f"{row['Güvenli']}"
            )

    else:

        voltage_support_comparison = []

    total_weight = sum(r["representative_weight"] for r in final_results)

    weighted_v2g_energy_kwh = sum(
        r["representative_weight"] * r["v2g_discharge_energy_kwh"]
        for r in final_results
    )

    weighted_v2g_revenue = sum(
        r["representative_weight"] * r["v2g_revenue"] for r in final_results
    )

    weighted_v2g_degradation_cost = sum(
        r["representative_weight"] * r["v2g_degradation_cost"] for r in final_results
    )

    weighted_v2g_net_reward = weighted_v2g_revenue - weighted_v2g_degradation_cost

    weighted_dumb_cost = sum(
        r["representative_weight"] * r["dumb_cost"] for r in final_results
    )

    weighted_smart_cost = sum(
        r["representative_weight"] * r["smart_cost"] for r in final_results
    )

    historical_years = total_weight / 365.25

    initial_capex = float(master_result["investment_cost"])

    smart_finance = calculate_lifecycle_finance(
        initial_capex=initial_capex,
        historical_operational_cost=weighted_smart_cost,
        historical_years=historical_years,
        project_lifetime_years=project_lifetime_years,
        discount_rate_pct=discount_rate_pct,
        annual_om_rate_pct=annual_om_rate_pct,
        annual_opex_growth_pct=annual_opex_growth_pct,
    )

    dumb_finance = calculate_lifecycle_finance(
        initial_capex=initial_capex,
        historical_operational_cost=weighted_dumb_cost,
        historical_years=historical_years,
        project_lifetime_years=project_lifetime_years,
        discount_rate_pct=discount_rate_pct,
        annual_om_rate_pct=annual_om_rate_pct,
        annual_opex_growth_pct=annual_opex_growth_pct,
    )

    lifecycle_npc_difference = (
        dumb_finance["net_present_cost"] - smart_finance["net_present_cost"]
    )

    if dumb_finance["net_present_cost"] > 0:

        lifecycle_npc_saving_pct = (
            lifecycle_npc_difference / dumb_finance["net_present_cost"] * 100.0
        )

    else:

        lifecycle_npc_saving_pct = 0.0

    # 5-year savings
    if weighted_dumb_cost > 0:

        tasarruf = (
            (weighted_dumb_cost - weighted_smart_cost) / weighted_dumb_cost
        ) * 100.0

    else:
        tasarruf = 0.0

    long_logs.append(
        f"[FINANCE] "
        f"Tarihsel dönem: {historical_years:.2f} yıl | "
        f"Proje ömrü: {project_lifetime_years} yıl | "
        f"İskonto: %{discount_rate_pct:.2f} | "
        f"O&M: CAPEX'in %{annual_om_rate_pct:.2f}'si | "
        f"Initial CAPEX: {initial_capex:.2f} | "
        f"Annual Smart OPEX: "
        f"{smart_finance['annual_operational_cost']:.2f} | "
        f"NPC: {smart_finance['net_present_cost']:.2f}"
    )
    # ============================================================
    # 6. WEIGHTED AVERAGE 24-HOUR PROFILE
    # ============================================================

    weighted_dumb_loads = []

    weighted_smart_loads = []

    for t in range(24):

        dumb_t = (
            sum(r["representative_weight"] * r["dumb_loads"][t] for r in final_results)
            / total_weight
        )

        smart_t = (
            sum(r["representative_weight"] * r["smart_loads"][t] for r in final_results)
            / total_weight
        )

        weighted_dumb_loads.append(dumb_t)

        weighted_smart_loads.append(smart_t)

    # ============================================================
    # 7. WORST PHYSICAL STATE
    # ============================================================

    min_voltage = min(r["min_voltage"] for r in final_results)
    # ============================================================
    # LONG-TERM THERMAL / TRANSFORMER SUMMARY
    # ============================================================

    worst_line_result = max(final_results, key=lambda r: r["max_line_loading_pct"])

    max_line_loading_pct = worst_line_result["max_line_loading_pct"]

    critical_line = worst_line_result["critical_line"]

    critical_line_hour = worst_line_result["critical_line_hour"]

    worst_transformer_result = max(
        final_results, key=lambda r: r["max_transformer_loading_pct"]
    )

    max_transformer_loading_pct = worst_transformer_result[
        "max_transformer_loading_pct"
    ]

    max_transformer_s_mva = worst_transformer_result["max_transformer_s_mva"]

    max_transformer_loading_hour = worst_transformer_result[
        "max_transformer_loading_hour"
    ]

    # ============================================================
    # BASE GRID / EV COMPARISON
    # FOR THE WORST REPRESENTATIVE DAY
    # ============================================================

    worst_voltage_result = min(final_results, key=lambda r: r["min_voltage"])

    worst_rep_base_voltage = worst_voltage_result["base_grid_min_voltage"]

    worst_rep_ev_voltage = worst_voltage_result["min_voltage"]

    worst_rep_ev_impact = worst_voltage_result["voltage_impact_ev"]

    any_base_grid_unsafe = any(
        r["base_grid_min_voltage"] < 0.955 for r in final_results
    )

    # ============================================================
    # ACTUAL OPERATIONAL EV PENETRATION
    # ============================================================

    base_peak_load_kw = base_grid_result["peak_active_load_kw"]

    max_smart_ev_power_kw = max(max(0.0, max(r["smart_loads"])) for r in final_results)

    max_dumb_ev_power_kw = max(max(r["dumb_loads"]) for r in final_results)

    smart_peak_penetration_pct = max_smart_ev_power_kw / base_peak_load_kw * 100.0

    dumb_peak_penetration_pct = max_dumb_ev_power_kw / base_peak_load_kw * 100.0

    all_safe = all(r["status"] == "Güvenli" for r in final_results)

    max_iteration_used = max(r["iteration"] for r in final_results)

    # ============================================================
    # LONG-TERM OLTC SUMMARY
    # ============================================================

    max_oltc_tap_step = max(r["oltc_max_abs_tap_step"] for r in final_results)

    max_oltc_operation_count = max(r["oltc_operation_count"] for r in final_results)

    max_oltc_active_hours = max(r["oltc_active_hour_count"] for r in final_results)

    oltc_voltage_improvement = (
        base_grid_result["min_voltage"] - base_grid_without_oltc["min_voltage"]
    )
    representative_report = []

    # ============================================================
    # LONG-TERM SHUNT CAPACITOR SUMMARY
    # ============================================================

    if shunt_active:

        # --------------------------------------------------------
        # Highest instantaneous total reactive support
        # across the representative days.
        # --------------------------------------------------------

        max_shunt_total_mvar = max(
            result["max_shunt_total_mvar"] for result in final_results
        )

        # --------------------------------------------------------
        # Representative day with the most switching operations
        # --------------------------------------------------------

        max_shunt_operation_count = max(
            result["shunt_operation_count"] for result in final_results
        )

        # --------------------------------------------------------
        # Active hour count of the most active day
        # --------------------------------------------------------

        max_shunt_active_hours = max(
            result["shunt_active_hour_count"] for result in final_results
        )

        # --------------------------------------------------------
        # Representative-day weighted average
        # reactive support.
        #
        # Each day is first averaged over 24 hours,
        # then weight_days is applied.
        # --------------------------------------------------------

        weighted_average_shunt_mvar = (
            sum(
                result["representative_weight"]
                * (sum(result["shunt_hourly_total_mvar"]) / 24.0)
                for result in final_results
            )
            / total_weight
        )

        # --------------------------------------------------------
        # Find the representative day with the worst unsupported
        # voltage and compare it with the supported voltage on the SAME DAY.
        # --------------------------------------------------------

        worst_no_support_result = min(
            final_results, key=lambda result: result["base_grid_no_support_min_voltage"]
        )

        worst_no_support_voltage = worst_no_support_result[
            "base_grid_no_support_min_voltage"
        ]

        supported_voltage_same_day = worst_no_support_result["base_grid_min_voltage"]

        combined_voltage_support_improvement = (
            supported_voltage_same_day - worst_no_support_voltage
        )

    else:

        max_shunt_total_mvar = 0.0

        max_shunt_operation_count = 0

        max_shunt_active_hours = 0

        weighted_average_shunt_mvar = 0.0

        worst_no_support_voltage = min(
            result["base_grid_no_support_min_voltage"] for result in final_results
        )

        supported_voltage_same_day = worst_no_support_voltage

        combined_voltage_support_improvement = 0.0

    for r in final_results:

        w = r["representative_weight"]

        representative_report.append(
            {
                "Tarih": r["representative_date"],
                "Tip": r["representative_type"],
                "Ağırlık (Gün)": w,
                "Günlük Dumb Cost": r["dumb_cost"],
                "Günlük Smart Cost": r["smart_cost"],
                "Ağırlıklı Smart Cost": (w * r["smart_cost"]),
                "Min Voltage": r["min_voltage"],
                "Durum": r["status"],
                "Base Grid Min Voltage": r["base_grid_min_voltage"],
                "Base + EV Min Voltage": r["min_voltage"],
                "EV Voltage Impact": r["voltage_impact_ev"],
                "OLTC Aktif": r["oltc_active"],
                "OLTC Max Tap": r["oltc_max_abs_tap_step"],
                "OLTC Tap Değişimi": r["oltc_operation_count"],
                "OLTC Aktif Saat": r["oltc_active_hour_count"],
                "Shunt Aktif": r["shunt_active"],
                "Shunt Baraları": ", ".join(
                    str(bus) for bus in r["shunt_candidate_buses"]
                ),
                "Max Shunt (MVAr)": r["max_shunt_total_mvar"],
                "Shunt Aktif Saat": r["shunt_active_hour_count"],
                "Shunt Switching": r["shunt_operation_count"],
                "Desteksiz Min Voltage": r["base_grid_no_support_min_voltage"],
                "V2G Enerji (kWh)": r["v2g_discharge_energy_kwh"],
                "V2G Geliri ($)": r["v2g_revenue"],
                "V2G Net Ödül ($)": r["v2g_net_reward"],
                "Max Hat Yüklenmesi (%)": r["max_line_loading_pct"],
                "Kritik Hat": (
                    f"{r['critical_line'][0]}-" f"{r['critical_line'][1]}"
                    if r["critical_line"]
                    else "-"
                ),
                "Kritik Hat Saati": r["critical_line_hour"],
                "Trafo Yüklenmesi (%)": r["max_transformer_loading_pct"],
                "Trafo Gücü (MVA)": r["max_transformer_s_mva"],
            }
        )

    total_solve_time = time.time() - long_start

    # ============================================================
    # 9. RETURN COMPATIBLE WITH THE EXISTING STREAMLIT UI
    # ============================================================

    return {
        "N": N,
        # These are now 5-year weighted values
        "dumb_cost": weighted_dumb_cost,
        "smart_cost": weighted_smart_cost,
        "tasarruf": tasarruf,
        "iteration": max_iteration_used,
        # Worst value across all representative days
        "min_voltage": min_voltage,
        "status": (
            "Base Grid Limit Aşıldı"
            if any_base_grid_unsafe
            else ("Güvenli" if all_safe else "Limit Aşıldı")
        ),
        "cpu_time": total_solve_time,
        "logs": (long_logs + [line for r in final_results for line in r["logs"]]),
        # The chart now uses the weighted-average representative profile
        "dumb_loads": weighted_dumb_loads,
        "smart_loads": weighted_smart_loads,
        "grid_limit": master_result["total_station_capacity_kw"],
        # REPRESENTATIVE-DAY REPORTING
        "selected_stations": common_stations,
        "representative_day_count": len(final_results),
        "historical_days_represented": total_weight,
        "representative_results": representative_report,
        "long_term_investment_cost": (master_result["investment_cost"]),
        "station_support": (master_result["station_support"]),
        "base_grid_min_voltage": worst_rep_base_voltage,
        "base_grid_critical_hour": base_grid_result["critical_hour"],
        "voltage_impact_ev": worst_rep_ev_impact,
        "base_peak_load_kw": base_peak_load_kw,
        "base_peak_load_hour": base_grid_result["peak_active_load_hour"],
        "target_ev_penetration_pct": ev_penetration_pct,
        "target_ev_power_kw": penetration_result["target_ev_power_kw"],
        "auto_ev_count": N,
        "installed_ev_power_kw": penetration_result["installed_ev_power_kw"],
        "installed_ev_penetration_pct": penetration_result["installed_penetration_pct"],
        "smart_peak_ev_power_kw": max_smart_ev_power_kw,
        "smart_peak_penetration_pct": smart_peak_penetration_pct,
        "dumb_peak_ev_power_kw": max_dumb_ev_power_kw,
        "dumb_peak_penetration_pct": dumb_peak_penetration_pct,
        # ============================================================
        # LONG-TERM THERMAL / TRANSFORMER REPORT
        # ============================================================
        "max_line_loading_pct": max_line_loading_pct,
        "critical_line": critical_line,
        "critical_line_hour": critical_line_hour,
        "max_transformer_loading_pct": max_transformer_loading_pct,
        "max_transformer_s_mva": max_transformer_s_mva,
        "max_transformer_loading_hour": max_transformer_loading_hour,
        "line_smax_mva": line_smax_mva,
        "transformer_smax_mva": transformer_smax_mva,
        "oltc_active": oltc_active,
        # ============================================================
        # LONG-TERM SHUNT CAPACITOR
        # ============================================================
        "shunt_active": shunt_active,
        "common_shunt_buses": common_shunt_buses,
        "shunt_candidate_count": shunt_candidate_count,
        "shunt_step_mvar": shunt_step_mvar,
        "shunt_max_steps": shunt_max_steps,
        "shunt_weakness_score": shunt_weakness_score,
        # ------------------------------------------------------------
        # LONG-TERM OPERATION SUMMARY
        # ------------------------------------------------------------
        "max_shunt_total_mvar": max_shunt_total_mvar,
        "max_shunt_operation_count": max_shunt_operation_count,
        "max_shunt_active_hours": max_shunt_active_hours,
        "weighted_average_shunt_mvar": weighted_average_shunt_mvar,
        # ------------------------------------------------------------
        # VOLTAGE SUPPORT
        # ------------------------------------------------------------
        "base_grid_no_support_min_voltage": worst_no_support_voltage,
        "base_grid_with_voltage_support_min_voltage": supported_voltage_same_day,
        "combined_voltage_support_improvement": combined_voltage_support_improvement,
        # Actual reference network without OLTC
        "base_grid_no_oltc_min_voltage": base_grid_without_oltc["min_voltage"],
        # Base Grid in use
        # With OLTC if OLTC is on, otherwise the normal Base Grid
        "base_grid_oltc_min_voltage": base_grid_result["min_voltage"],
        "oltc_voltage_improvement": oltc_voltage_improvement,
        "base_grid_oltc_operation_count": base_grid_result["oltc_operation_count"],
        "base_grid_oltc_tap_steps": base_grid_result["hourly_oltc_tap_steps"],
        "base_grid_oltc_tap_ratios": base_grid_result["hourly_oltc_tap_ratios"],
        # Heaviest OLTC usage across all representative days
        "max_oltc_tap_step": max_oltc_tap_step,
        "max_oltc_operation_count": max_oltc_operation_count,
        "max_oltc_active_hours": max_oltc_active_hours,
        # ============================================================
        # LONG-TERM V2G REPORT
        # ============================================================
        "v2g_participation_pct": v2g_participation_pct,
        "v2g_participant_count": (
            final_results[0]["v2g_participant_count"] if final_results else 0
        ),
        "v2g_eligible_hours": (
            final_results[0]["v2g_eligible_hours"] if final_results else []
        ),
        "v2g_peak_sell_price": v2g_peak_sell_price,
        "v2g_offpeak_sell_price": v2g_offpeak_sell_price,
        "v2g_min_net_incentive": v2g_min_net_incentive,
        "v2g_reserve_soc": v2g_reserve_soc,
        "weighted_v2g_energy_kwh": weighted_v2g_energy_kwh,
        "weighted_v2g_revenue": weighted_v2g_revenue,
        "weighted_v2g_degradation_cost": weighted_v2g_degradation_cost,
        "weighted_v2g_net_reward": weighted_v2g_net_reward,
        "station_socket_counts": master_result["station_socket_counts"],
        "station_capacities_kw": master_result["station_capacities_kw"],
        "total_installed_sockets": master_result["total_socket_count"],
        "total_installed_station_capacity_kw": master_result[
            "total_station_capacity_kw"
        ],
        "required_socket_count": master_result["required_socket_count"],
        # ============================================================
        # LIFECYCLE FINANCE
        # ============================================================
        "project_lifetime_years": project_lifetime_years,
        "discount_rate_pct": discount_rate_pct,
        "annual_om_rate_pct": annual_om_rate_pct,
        "annual_opex_growth_pct": annual_opex_growth_pct,
        "finance_historical_years": historical_years,
        # ------------------------------------------------------------
        # CAPEX
        # ------------------------------------------------------------
        "initial_capex": smart_finance["initial_capex"],
        "capital_recovery_factor": smart_finance["crf"],
        "annualized_capex": smart_finance["annualized_capex"],
        # ------------------------------------------------------------
        # SMART / HYBRID OPEX
        # ------------------------------------------------------------
        "annual_smart_operational_cost": smart_finance["annual_operational_cost"],
        "annual_om_cost": smart_finance["annual_om_cost"],
        "year_1_total_opex": smart_finance["year_1_total_opex"],
        "discounted_smart_opex": smart_finance["discounted_opex"],
        # ------------------------------------------------------------
        # SMART LIFECYCLE
        # ------------------------------------------------------------
        "smart_net_present_cost": smart_finance["net_present_cost"],
        "smart_equivalent_annual_cost": smart_finance["equivalent_annual_cost"],
        # ------------------------------------------------------------
        # DUMB BASELINE LIFECYCLE
        # ------------------------------------------------------------
        "annual_dumb_operational_cost": dumb_finance["annual_operational_cost"],
        "dumb_net_present_cost": dumb_finance["net_present_cost"],
        "dumb_equivalent_annual_cost": dumb_finance["equivalent_annual_cost"],
        # ------------------------------------------------------------
        # LIFECYCLE COMPARISON
        # ------------------------------------------------------------
        "lifecycle_npc_difference": lifecycle_npc_difference,
        "lifecycle_npc_saving_pct": lifecycle_npc_saving_pct,
        # ------------------------------------------------------------
        # DETAILED LIFECYCLE CASH FLOW
        # ------------------------------------------------------------
        "finance_cash_flow": smart_finance["cash_flow"],
        # ============================================================
        # LONG-TERM ADAPTIVE SITING / SIZING DIAGNOSTICS
        # ============================================================
        "initial_min_total_socket_count": initial_min_total_socket_count,
        "final_min_total_socket_count": min_total_socket_count,
        "long_term_refinement_attempt_count": refinement_attempt_count,
        "socket_feedback_count": socket_feedback_count,
        "siting_alternative_count": siting_alternative_count,
        "final_common_station_count": len(common_stations),
        "final_common_socket_count": master_result["total_socket_count"],
        "voltage_support_comparison": voltage_support_comparison,
        "network_key": network_key,
        "network_name": network_name,
        "network_bus_count": bus_count,
        "candidate_station_bus_count": L,
        "candidate_station_buses": candidate_station_buses,
        "slack_bus": slack_bus,
        "heterogeneous_charging": bool(heterogeneous_charging),
        "station_socket_power_kw": float(P_max),
        # MODEL OPTIONS (result set v2)
        **model_options,
        "representative_selection": representative_selection,
        "min_feeder_headroom_kw": min(
            (
                r.get("min_feeder_headroom_kw")
                for r in final_results
                if r.get("min_feeder_headroom_kw") is not None
            ),
            default=None,
        ),
    }
