import argparse
import csv
import sys
import time
import traceback

from pathlib import Path

from long_term_engine import run_long_term_simulation

from network_engine import get_network_config, load_network

from experiment_logger import save_experiment_result


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

# Result set v2 (grid-aware planning, uniform station costs,
# efficiency-consistent benchmark). The first result set stays
# untouched in results/.
RESULTS_DIR = PROJECT_DIR / "results_v2"

CSV_PATH = RESULTS_DIR / "experiment_results.csv"

FAILURE_LOG_PATH = RESULTS_DIR / "experiment_failures.log"


# ============================================================
# FIXED THESIS PARAMETERS
# ============================================================

DEFAULTS = {
    # --------------------------------------------------------
    # SOLVER
    # --------------------------------------------------------
    "max_iterations": 10,
    "screening_time_limit": 120,
    "final_time_limit": 300,
    # --------------------------------------------------------
    # REPRESENTATIVE DAYS
    # --------------------------------------------------------
    # Thesis run:
    # 8 typical + explicit extreme days
    "n_typical": 8,
    # --------------------------------------------------------
    # EV
    # --------------------------------------------------------
    "P_max": 11.0,
    # --------------------------------------------------------
    # OBJECTIVE
    # --------------------------------------------------------
    "dso_weight": 0.50,
    # --------------------------------------------------------
    # V2G
    # --------------------------------------------------------
    "v2g_participation_pct": 50.0,
    "v2g_peak_sell_price": 0.30,
    "v2g_offpeak_sell_price": 0.08,
    "v2g_min_net_incentive": 0.05,
    "v2g_reserve_soc": 30.0,
    # --------------------------------------------------------
    # TARIFF INPUTS
    #
    # The California historical tariff engine uses its own
    # annual retail + seasonal TOU model.
    # Colorado uses the existing dashboard assumptions.
    # --------------------------------------------------------
    "peak_price": 0.55,
    "off_peak_price": 0.15,
    "deg_cost": 0.02,
    # --------------------------------------------------------
    # VOLTAGE SUPPORT
    # --------------------------------------------------------
    "oltc_active": True,
    "shunt_active": True,
    "shunt_candidate_count": 3,
    "shunt_step_mvar": 0.05,
    "shunt_max_steps": 6,
    "voltage_support_comparison_active": True,
    # --------------------------------------------------------
    # FINANCE
    # --------------------------------------------------------
    "project_lifetime_years": 15,
    "discount_rate_pct": 8.0,
    "annual_om_rate_pct": 3.0,
    "annual_opex_growth_pct": 0.0,
    # --------------------------------------------------------
    # MODEL OPTIONS (RESULT SET v2)
    # --------------------------------------------------------
    # Uniform fixed cost per station (site preparation + grid
    # connection) and cost per 11 kW socket (hardware + installation).
    # TODO: replace with values from a citable cost study
    # (e.g. NREL / ICCT Level-2 charger cost reports) before publishing.
    "station_fixed_cost": 5000.0,
    "charger_unit_cost": 4000.0,
    "max_sockets_per_station": 50,
    # Base load and feeder-head headroom inside CPLEX
    "grid_aware_planning": True,
    "headroom_margin_pct": 1.0,
    # Benchmark buys E / eta like the optimized schedule
    "dumb_efficiency_consistent": True,
    # Departure SoC must stay within target + 1 percentage point
    "soc_target_tolerance": 1.0,
    # Representative days clustered on per-session distributions;
    # near-empty days cannot represent a cluster (see
    # optimization_engine.select_representative_days)
    "representative_selection": "session_profile",
}

MODEL_OPTION_KEYS = [
    "station_fixed_cost",
    "charger_unit_cost",
    "max_sockets_per_station",
    "grid_aware_planning",
    "headroom_margin_pct",
    "dumb_efficiency_consistent",
    "soc_target_tolerance",
    "representative_selection",
]


def option_value(experiment, key):
    """Per-experiment override (experiment["overrides"]) or the default."""
    return experiment.get("overrides", {}).get(key, DEFAULTS[key])


# ============================================================
# EXPERIMENT CREATOR
# ============================================================


def make_experiment(
    run_label,
    group,
    network_key,
    dataset_name,
    penetration_pct,
    *,
    v2g_active=True,
    strong_grid=False,
    dso_weight=0.50,
    heterogeneous_charging=False,
    notes="",
):

    return {
        "run_label": run_label,
        "experiment_group": group,
        "network_key": network_key,
        "dataset_name": dataset_name,
        "ev_penetration_pct": penetration_pct,
        "v2g_active": v2g_active,
        "strong_grid": strong_grid,
        "dso_weight": dso_weight,
        "heterogeneous_charging": heterogeneous_charging,
        "notes": notes,
    }


# ============================================================
# BUILD FINAL THESIS MATRIX
# ============================================================


def build_experiment_matrix():

    experiments = []

    # ========================================================
    # A. MAIN MATRIX
    #
    # 2 network
    # x 2 dataset
    # x 5 EV penetration
    # = 20 experiments
    # ========================================================

    networks = ["IEEE33", "IEEE69"]

    datasets = [("CA", "Kaliforniya (ABD)"), ("CO", "Colorado (ABD)")]

    penetration_levels = [10, 20, 30, 40, 50]

    for network_key in networks:

        for dataset_code, dataset_name in datasets:

            for penetration in penetration_levels:

                run_label = (
                    f"MAIN_" f"{network_key}_" f"{dataset_code}_" f"EV{penetration}"
                )

                experiments.append(
                    make_experiment(
                        run_label=run_label,
                        group="MAIN",
                        network_key=network_key,
                        dataset_name=dataset_name,
                        penetration_pct=penetration,
                        v2g_active=True,
                        strong_grid=False,
                        dso_weight=0.50,
                        notes=(
                            "Ana tez matrisi | "
                            "Standard grid | "
                            "V2G ON | "
                            "OLTC+Shunt ON | "
                            "DSO=0.50"
                        ),
                    )
                )

    # ========================================================
    # B. V2G ABLATION
    #
    # California
    # 2 network
    # x EV20 / EV40
    # = 4 experiments
    # ========================================================

    for network_key in networks:

        for penetration in [20, 40]:

            run_label = f"V2G_OFF_" f"{network_key}_" f"CA_" f"EV{penetration}"

            experiments.append(
                make_experiment(
                    run_label=run_label,
                    group="V2G_ABLATION",
                    network_key=network_key,
                    dataset_name="Kaliforniya (ABD)",
                    penetration_pct=penetration,
                    v2g_active=False,
                    strong_grid=False,
                    dso_weight=0.50,
                    notes=(
                        "V2G ablation | "
                        "Standard grid | "
                        "V2G OFF | "
                        "OLTC+Shunt ON"
                    ),
                )
            )

    # ========================================================
    # C. GRID REINFORCEMENT
    #
    # California
    # 2 network
    # x EV20 / EV40
    # = 4 experiments
    # ========================================================

    for network_key in networks:

        for penetration in [20, 40]:

            run_label = f"GRID_STRONG_" f"{network_key}_" f"CA_" f"EV{penetration}"

            experiments.append(
                make_experiment(
                    run_label=run_label,
                    group="GRID_REINFORCEMENT",
                    network_key=network_key,
                    dataset_name="Kaliforniya (ABD)",
                    penetration_pct=penetration,
                    v2g_active=True,
                    strong_grid=True,
                    dso_weight=0.50,
                    notes=(
                        "Grid reinforcement sensitivity | "
                        "Reinforced grid | "
                        "V2G ON | "
                        "OLTC+Shunt ON"
                    ),
                )
            )

    # ========================================================
    # D. OBJECTIVE WEIGHT SENSITIVITY
    #
    # IEEE33
    # California
    # EV20
    #
    # DSO=0.25 / EV=0.75
    # DSO=0.75 / EV=0.25
    #
    # = 2 experiments
    # ========================================================

    weight_cases = [("DSO025", 0.25), ("DSO075", 0.75)]

    for weight_code, dso_weight in weight_cases:

        run_label = f"WEIGHT_" f"IEEE33_" f"CA_" f"EV20_" f"{weight_code}"

        experiments.append(
            make_experiment(
                run_label=run_label,
                group="WEIGHT_SENSITIVITY",
                network_key="IEEE33",
                dataset_name="Kaliforniya (ABD)",
                penetration_pct=20,
                v2g_active=True,
                strong_grid=False,
                dso_weight=dso_weight,
                notes=(
                    "Objective weight sensitivity | "
                    f"DSO={dso_weight:.2f} | "
                    f"EV={1.0 - dso_weight:.2f}"
                ),
            )
        )

    # ========================================================
    # E. HETEROGENEOUS CHARGING POWER MATRIX
    #
    # The 30 experiments above are kept unchanged.
    # A second copy of the same matrix is created that uses
    # heterogeneous EV charging power.
    #
    # Homogeneous baseline:
    #     heterogeneous_charging = False
    #
    # Final model:
    #     heterogeneous_charging = True
    #
    # Total for groups A-E:
    #     30 baseline + 30 heterogeneous = 60 experiments
    # ========================================================

    baseline_experiments = list(experiments)

    for baseline_exp in baseline_experiments:

        hetero_exp = dict(baseline_exp)

        hetero_exp["run_label"] = "HET_" + baseline_exp["run_label"]

        hetero_exp["experiment_group"] = "HET_" + baseline_exp["experiment_group"]

        hetero_exp["heterogeneous_charging"] = True

        hetero_exp["notes"] = (
            baseline_exp.get("notes", "") + " | Heterogeneous EV charging power"
            " | Data-driven classes: "
            "1.9 / 3.7 / 7.4 / 11 kW"
            " | Socket nominal power: 11 kW"
        )

        experiments.append(hetero_exp)

    # ========================================================
    # F. LOCATION SENSITIVITY (heterogeneous power only)
    #
    # The station may only be built inside one customer zone of
    # the scenario-based zoning (network_engine.NETWORK_CONFIGS):
    #   industrial  : IEEE33 buses 13-24, IEEE69 buses 26-50
    #   residential : IEEE33 buses 25-33, IEEE69 buses 51-69
    # California, EV20 / EV40, both networks = 8 experiments.
    # Quantifies the network cost of placing the station where
    # the demand is instead of next to the substation.
    # ========================================================

    for network_key in networks:

        for penetration in [20, 40]:

            for zone in ["industrial", "residential"]:

                exp = make_experiment(
                    run_label=(
                        f"HET_LOCATION_{network_key}_CA_"
                        f"EV{penetration}_{zone.upper()}"
                    ),
                    group="HET_LOCATION",
                    network_key=network_key,
                    dataset_name="Kaliforniya (ABD)",
                    penetration_pct=penetration,
                    v2g_active=True,
                    strong_grid=False,
                    dso_weight=0.50,
                    heterogeneous_charging=True,
                    notes=(
                        "Location sensitivity | "
                        f"stations restricted to the {zone} zone"
                    ),
                )

                exp["allowed_zone"] = zone

                experiments.append(exp)

    # ========================================================
    # G. LOCATION WORST CASE (heterogeneous power only)
    #
    # The station is fixed to the electrically most remote bus
    # (largest path resistance) of the industrial and residential
    # zone: IEEE33 buses 18 / 33, IEEE69 buses 27 / 65.
    # California, EV40 = 4 experiments.
    # ========================================================

    zone_end_buses = {
        "IEEE33": {"industrial": 18, "residential": 33},
        "IEEE69": {"industrial": 27, "residential": 65},
    }

    for network_key in networks:

        for zone in ["industrial", "residential"]:

            end_bus = zone_end_buses[network_key][zone]

            exp = make_experiment(
                run_label=(
                    f"HET_LOCATION_{network_key}_CA_" f"EV40_{zone.upper()}_END"
                ),
                group="HET_LOCATION_END",
                network_key=network_key,
                dataset_name="Kaliforniya (ABD)",
                penetration_pct=40,
                v2g_active=True,
                strong_grid=False,
                dso_weight=0.50,
                heterogeneous_charging=True,
                notes=(
                    "Location worst case | "
                    f"station fixed to bus {end_bus} "
                    f"(remote end of the {zone} zone)"
                ),
            )

            exp["allowed_buses"] = [end_bus]

            experiments.append(exp)

    # ========================================================
    # H. GRID-AWARENESS ABLATION (heterogeneous power only)
    #
    # Same model without the feeder-head headroom constraint and
    # with time-independent voltage / loss surrogates
    # (grid_aware_planning = False). EV40, both networks, both
    # datasets = 4 experiments. Quantifies what the planning
    # model gains from seeing the base load.
    # ========================================================

    for network_key in networks:

        for dataset_name, ds in [("Kaliforniya (ABD)", "CA"), ("Colorado (ABD)", "CO")]:

            exp = make_experiment(
                run_label=(f"HET_ABLATION_NOGRID_{network_key}_{ds}_EV40"),
                group="HET_ABLATION",
                network_key=network_key,
                dataset_name=dataset_name,
                penetration_pct=40,
                v2g_active=True,
                strong_grid=False,
                dso_weight=0.50,
                heterogeneous_charging=True,
                notes=(
                    "Ablation | grid_aware_planning = False "
                    "(no headroom constraint, time-independent surrogates)"
                ),
            )

            exp["overrides"] = {"grid_aware_planning": False}

            experiments.append(exp)

    # ========================================================
    # I. DEGRADATION-COST SENSITIVITY (heterogeneous power only)
    #
    # Throughput degradation cost 0.05 and 0.10 $/kWh instead of
    # 0.02 $/kWh. IEEE33, California, EV20 / EV40 = 4 experiments.
    # ========================================================

    for penetration in [20, 40]:

        for deg_cost, tag in [(0.05, "005"), (0.10, "010")]:

            exp = make_experiment(
                run_label=(f"HET_DEG_IEEE33_CA_EV{penetration}_C{tag}"),
                group="HET_DEG_SENSITIVITY",
                network_key="IEEE33",
                dataset_name="Kaliforniya (ABD)",
                penetration_pct=penetration,
                v2g_active=True,
                strong_grid=False,
                dso_weight=0.50,
                heterogeneous_charging=True,
                notes=(
                    "Degradation-cost sensitivity | " f"c_deg = {deg_cost:.2f} $/kWh"
                ),
            )

            exp["overrides"] = {"deg_cost": deg_cost}

            experiments.append(exp)

    return experiments


# ============================================================
# COMPLETED RUNS
# ============================================================


def get_completed_run_labels():

    if not CSV_PATH.exists():

        return set()

    completed = set()

    try:

        with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:

            reader = csv.DictReader(f)

            for row in reader:

                run_label = (row.get("run_label", "") or "").strip()

                experiment_group = (row.get("experiment_group", "") or "").strip()

                status = (row.get("status", "") or "").strip()

                # Smoke tests do not count as completed
                # runs of the final matrix.
                if experiment_group == "SMOKE_TEST":
                    continue

                # A real experiment that reached the CSV.
                #
                # Safe and limit-violated results are both
                # scientifically valid experiment outputs.
                #
                # A run that raised a solver exception is
                # never written to the CSV as a final result.
                if run_label and status:

                    completed.add(run_label)

    except Exception as exc:

        print(f"[WARNING] Could not read existing CSV: {exc}")

    return completed


# ============================================================
# FAILURE LOG
# ============================================================


def save_failure(experiment, exception):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with FAILURE_LOG_PATH.open("a", encoding="utf-8") as f:

        f.write("\n" + "=" * 80 + "\n")

        f.write(f"RUN: " f"{experiment['run_label']}\n")

        f.write(f"GROUP: " f"{experiment['experiment_group']}\n")

        f.write(f"ERROR: " f"{repr(exception)}\n\n")

        f.write(traceback.format_exc())

        f.write("\n")


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================


def run_one_experiment(experiment):

    network_key = experiment["network_key"]

    network = load_network(network_key)

    network_name = network["name"]

    bus_count = int(network["bus_count"])

    line_smax_mva = float(network["line_smax_mva"])

    transformer_smax_mva = float(network["transformer_smax_mva"])

    run_label = experiment["run_label"]

    print()
    print("=" * 80)
    print(f"STARTING: {run_label}")
    print("=" * 80)

    print(f"Group            : " f"{experiment['experiment_group']}")

    print(f"Network          : " f"{network_name}")

    print(f"Dataset          : " f"{experiment['dataset_name']}")

    print(f"EV penetration   : " f"{experiment['ev_penetration_pct']}%")

    print(f"V2G              : " f"{experiment['v2g_active']}")

    print(f"Reinforced grid  : " f"{experiment['strong_grid']}")

    print(
        f"DSO / EV         : "
        f"{experiment['dso_weight']:.2f} / "
        f"{1.0 - experiment['dso_weight']:.2f}"
    )

    print(
        f"Charging power   : "
        f"{'HETEROGENEOUS' if experiment['heterogeneous_charging'] else 'HOMOGENEOUS'}"
    )

    print(f"Socket power     : " f"{DEFAULTS['P_max']:.1f} kW")

    print(f"Representative   : " f"8 typical + extremes")

    print("=" * 80)
    print()

    start_time = time.time()

    # ========================================================
    # V2G PARAMETERS
    #
    # In V2G OFF runs the operational V2G parameters are set
    # to zero, consistent with the UI behaviour.
    # ========================================================

    # Location-sensitivity runs: restrict siting to one customer zone
    allowed_zone = experiment.get("allowed_zone")

    if experiment.get("allowed_buses"):

        allowed_station_buses = list(experiment["allowed_buses"])

    elif allowed_zone:

        allowed_station_buses = list(
            get_network_config(network_key)["zones"][allowed_zone]
        )

    else:

        allowed_station_buses = None

    if experiment["v2g_active"]:

        v2g_participation_pct = DEFAULTS["v2g_participation_pct"]

        v2g_peak_sell_price = DEFAULTS["v2g_peak_sell_price"]

        v2g_offpeak_sell_price = DEFAULTS["v2g_offpeak_sell_price"]

        v2g_min_net_incentive = DEFAULTS["v2g_min_net_incentive"]

    else:

        v2g_participation_pct = 0.0
        v2g_peak_sell_price = 0.0
        v2g_offpeak_sell_price = 0.0
        v2g_min_net_incentive = 0.0

    # ========================================================
    # SOLVE
    # ========================================================

    result = run_long_term_simulation(
        dataset_name=experiment["dataset_name"],
        N=None,
        v2g_active=experiment["v2g_active"],
        strong_grid=experiment["strong_grid"],
        network_key=network_key,
        # In the main thesis experiments all physical
        # buses are in the candidate set.
        L=bus_count,
        peak_price=DEFAULTS["peak_price"],
        off_peak_price=DEFAULTS["off_peak_price"],
        deg_cost=option_value(experiment, "deg_cost"),
        max_iterations=DEFAULTS["max_iterations"],
        P_max=DEFAULTS["P_max"],
        heterogeneous_charging=experiment["heterogeneous_charging"],
        dso_weight=experiment["dso_weight"],
        n_typical=DEFAULTS["n_typical"],
        screening_time_limit=DEFAULTS["screening_time_limit"],
        final_time_limit=DEFAULTS["final_time_limit"],
        ev_penetration_pct=experiment["ev_penetration_pct"],
        oltc_active=DEFAULTS["oltc_active"],
        shunt_active=DEFAULTS["shunt_active"],
        shunt_candidate_count=DEFAULTS["shunt_candidate_count"],
        shunt_step_mvar=DEFAULTS["shunt_step_mvar"],
        shunt_max_steps=DEFAULTS["shunt_max_steps"],
        v2g_participation_pct=v2g_participation_pct,
        v2g_peak_sell_price=v2g_peak_sell_price,
        v2g_offpeak_sell_price=v2g_offpeak_sell_price,
        v2g_min_net_incentive=v2g_min_net_incentive,
        v2g_reserve_soc=DEFAULTS["v2g_reserve_soc"],
        project_lifetime_years=DEFAULTS["project_lifetime_years"],
        discount_rate_pct=DEFAULTS["discount_rate_pct"],
        annual_om_rate_pct=DEFAULTS["annual_om_rate_pct"],
        annual_opex_growth_pct=DEFAULTS["annual_opex_growth_pct"],
        voltage_support_comparison_active=DEFAULTS["voltage_support_comparison_active"],
        **{key: option_value(experiment, key) for key in MODEL_OPTION_KEYS},
        allowed_station_buses=allowed_station_buses,
    )

    elapsed = time.time() - start_time

    # ========================================================
    # LOGGER CONTEXT
    # ========================================================

    context = {
        "experiment_group": experiment["experiment_group"],
        "run_label": run_label,
        "notes": experiment.get("notes", ""),
        "planning_mode": "Tez Koşusu",
        "n_typical": DEFAULTS["n_typical"],
        "dataset_name": experiment["dataset_name"],
        "network_key": network_key,
        "L": bus_count,
        "line_smax_mva": line_smax_mva,
        "transformer_smax_mva": transformer_smax_mva,
        "ev_penetration_pct": experiment["ev_penetration_pct"],
        "P_max": DEFAULTS["P_max"],
        "strong_grid": experiment["strong_grid"],
        "dso_weight": experiment["dso_weight"],
        "v2g_active": experiment["v2g_active"],
        "v2g_participation_pct": v2g_participation_pct,
        "v2g_peak_sell_price": v2g_peak_sell_price,
        "v2g_offpeak_sell_price": v2g_offpeak_sell_price,
        "v2g_min_net_incentive": v2g_min_net_incentive,
        "v2g_reserve_soc": DEFAULTS["v2g_reserve_soc"],
        "oltc_active": DEFAULTS["oltc_active"],
        "shunt_active": DEFAULTS["shunt_active"],
        "shunt_candidate_count": DEFAULTS["shunt_candidate_count"],
        "shunt_step_mvar": DEFAULTS["shunt_step_mvar"],
        "shunt_max_steps": DEFAULTS["shunt_max_steps"],
        "voltage_support_comparison_active": DEFAULTS[
            "voltage_support_comparison_active"
        ],
        "project_lifetime_years": DEFAULTS["project_lifetime_years"],
        "discount_rate_pct": DEFAULTS["discount_rate_pct"],
        "annual_om_rate_pct": DEFAULTS["annual_om_rate_pct"],
        "annual_opex_growth_pct": DEFAULTS["annual_opex_growth_pct"],
        "max_iterations": DEFAULTS["max_iterations"],
        "screening_time_limit": DEFAULTS["screening_time_limit"],
        "final_time_limit": DEFAULTS["final_time_limit"],
        **{key: option_value(experiment, key) for key in MODEL_OPTION_KEYS},
    }

    saved = save_experiment_result(
        result=result, context=context, output_dir=str(RESULTS_DIR)
    )

    print()
    print("=" * 80)

    print(f"COMPLETED: {run_label}")

    print(f"Status           : " f"{result.get('status')}")

    print(f"Stations         : " f"{result.get('selected_stations')}")

    print(f"Socket           : " f"{result.get('station_socket_counts')}")

    print(f"Min Voltage      : " f"{result.get('min_voltage')}")

    print(f"Smart Cost       : " f"{result.get('smart_cost')}")

    print(f"CPU (backend)    : " f"{result.get('cpu_time')} s")

    print(f"Wall Time        : " f"{elapsed:.2f} s")

    print(f"Run ID           : " f"{saved['run_id']}")

    print("=" * 80)
    print()

    return result


# ============================================================
# LIST EXPERIMENTS
# ============================================================


def print_experiments(experiments):

    completed = get_completed_run_labels()

    print()
    print(f"Total experiments: " f"{len(experiments)}")

    print()

    for index, exp in enumerate(experiments, start=1):

        marker = "✅" if exp["run_label"] in completed else "⬜"

        print(
            f"{index:02d}. "
            f"{marker} "
            f"{exp['run_label']:<35} "
            f"| {exp['experiment_group']}"
        )

    print()


# ============================================================
# MAIN
# ============================================================


def main():

    parser = argparse.ArgumentParser(
        description=("EV charging thesis final " "experiment runner")
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Re-run the experiment even if the same "
            "run_label is already completed in the CSV."
        ),
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help=(
            "List the full experiment matrix "
            "and its completion status "
            "without running the solver."
        ),
    )

    parser.add_argument(
        "--all", action="store_true", help=("Run the full experiment matrix in order.")
    )

    parser.add_argument(
        "--heterogeneous",
        action="store_true",
        help=("Run only the heterogeneous-power " "experiment matrix."),
    )

    parser.add_argument(
        "--group",
        choices=[
            "MAIN",
            "V2G_ABLATION",
            "GRID_REINFORCEMENT",
            "WEIGHT_SENSITIVITY",
            "HET_MAIN",
            "HET_V2G_ABLATION",
            "HET_GRID_REINFORCEMENT",
            "HET_WEIGHT_SENSITIVITY",
            "HET_LOCATION",
            "HET_LOCATION_END",
            "HET_ABLATION",
            "HET_DEG_SENSITIVITY",
        ],
        help=("Run only the selected experiment group."),
    )

    parser.add_argument(
        "--only", type=str, help=("Run only the experiment with the given run_label.")
    )

    parser.add_argument(
        "--resume", action="store_true", help=("Skip experiments already in the CSV.")
    )

    args = parser.parse_args()

    experiments = build_experiment_matrix()

    # ========================================================
    # LIST ONLY
    # ========================================================

    if args.list:

        print_experiments(experiments)

        return

    # ========================================================
    # SAFETY
    #
    # Running
    #
    # python3 run_experiments.py
    #
    # by accident must not start the long runs.
    # ========================================================

    if not (args.all or args.heterogeneous or args.group or args.only):

        print("No experiment was started.")

        print()

        print("To view the matrix first:")

        print("  python3 run_experiments.py --list")

        print()

        print("Single experiment:")

        print("  python3 run_experiments.py " "--only MAIN_IEEE33_CA_EV10")

        print()

        print("One group:")

        print("  python3 run_experiments.py " "--group MAIN --resume")

        print()

        print("All experiments:")

        print("  python3 run_experiments.py " "--all --resume")

        return

    # ========================================================
    # FILTER
    # ========================================================

    selected = experiments
    if args.heterogeneous:

        selected = [exp for exp in selected if exp["heterogeneous_charging"]]

    if args.group:

        selected = [exp for exp in selected if exp["experiment_group"] == args.group]

    if args.only:

        selected = [exp for exp in selected if exp["run_label"] == args.only]

        if not selected:

            print(f"Run label not found: " f"{args.only}")

            sys.exit(1)

    # ========================================================
    # DUPLICATE PROTECTION
    #
    # By default a run_label of the final thesis experiments
    # is not run a second time.
    #
    # For an intentional re-run use:
    #     --force
    # ========================================================

    completed = get_completed_run_labels()

    if not args.force:

        selected = [exp for exp in selected if exp["run_label"] not in completed]

    if not selected:

        print("No new experiments to run.")

        return

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 80)

    print(f"Experiments to run: " f"{len(selected)}")

    print("=" * 80)

    for exp in selected:

        print(f" - {exp['run_label']}")

    print("=" * 80)
    print()

    # ========================================================
    # EXECUTION
    # ========================================================

    success_count = 0
    failure_count = 0

    for index, experiment in enumerate(selected, start=1):

        print(f"[{index}/{len(selected)}] " f"{experiment['run_label']}")

        try:

            run_one_experiment(experiment)

            success_count += 1

        except KeyboardInterrupt:

            print()
            print("Stopped by user.")

            print("Completed experiments are kept in the CSV.")

            raise

        except Exception as exc:

            failure_count += 1

            print()
            print(f"[ERROR] " f"{experiment['run_label']}")

            print(repr(exc))

            save_failure(experiment, exc)

            print("Error logged. " "Moving on to the next experiment.")

            print()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 80)

    print("EXPERIMENT RUN COMPLETED")

    print(f"Succeeded : " f"{success_count}")

    print(f"Failed    : " f"{failure_count}")

    print(f"CSV       : " f"{CSV_PATH}")

    print(f"Error log : " f"{FAILURE_LOG_PATH}")

    print("=" * 80)
    print()


if __name__ == "__main__":

    main()
