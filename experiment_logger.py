import csv
import json
import math
import platform
import subprocess

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


# ============================================================
# EXPERIMENT RESULT COLUMNS
# ============================================================

EXPERIMENT_COLUMNS = [
    # --------------------------------------------------------
    # RUN METADATA
    # --------------------------------------------------------
    "run_id",
    "timestamp",
    "experiment_group",
    "run_label",
    "notes",
    "git_commit",
    "python_version",
    # --------------------------------------------------------
    # DATA / NETWORK
    # --------------------------------------------------------
    "dataset",
    "network_key",
    "network_name",
    "network_bus_count",
    "candidate_station_bus_count",
    "planning_mode",
    "representative_day_count",
    "historical_days_represented",
    "strong_grid",
    "line_smax_mva",
    "transformer_smax_mva",
    # --------------------------------------------------------
    # EV PENETRATION
    # --------------------------------------------------------
    "target_ev_penetration_pct",
    "N",
    "P_max_kw",
    "installed_ev_power_kw",
    "installed_ev_penetration_pct",
    "smart_peak_ev_power_kw",
    "smart_peak_ev_load_ratio_pct",
    "dumb_peak_ev_power_kw",
    "dumb_peak_ev_load_ratio_pct",
    "base_peak_load_kw",
    # --------------------------------------------------------
    # V2G
    # --------------------------------------------------------
    "v2g_active",
    "v2g_participation_pct",
    "v2g_participant_count",
    "v2g_peak_sell_price",
    "v2g_offpeak_sell_price",
    "v2g_min_net_incentive",
    "v2g_reserve_soc",
    "v2g_eligible_hours",
    "v2g_eligible_hour_count",
    "weighted_v2g_energy_kwh",
    "weighted_v2g_net_reward",
    # --------------------------------------------------------
    # OBJECTIVE WEIGHTS
    # --------------------------------------------------------
    "dso_weight",
    "ev_weight",
    # --------------------------------------------------------
    # SITING / SIZING
    # --------------------------------------------------------
    "selected_stations",
    "station_count",
    "station_socket_counts",
    "total_socket_count",
    "installed_station_capacity_kw",
    # --------------------------------------------------------
    # OPERATIONAL COST
    # --------------------------------------------------------
    "historical_dumb_cost",
    "historical_smart_cost",
    "saving_pct",
    # --------------------------------------------------------
    # FINANCE
    # --------------------------------------------------------
    "initial_capex",
    "finance_historical_years",
    "project_lifetime_years",
    "discount_rate_pct",
    "annual_om_rate_pct",
    "annual_opex_growth_pct",
    "annual_smart_operational_cost",
    "annual_om_cost",
    "discounted_smart_opex",
    "smart_net_present_cost",
    "smart_equivalent_annual_cost",
    # --------------------------------------------------------
    # MAIN PHYSICAL RESULTS
    # --------------------------------------------------------
    "base_grid_no_support_min_voltage",
    "base_grid_with_voltage_support_min_voltage",
    "min_voltage",
    "voltage_impact_ev",
    "max_line_loading_pct",
    "max_transformer_loading_pct",
    # --------------------------------------------------------
    # OLTC
    # --------------------------------------------------------
    "oltc_active",
    "max_oltc_tap_step",
    "max_oltc_operation_count",
    "max_oltc_active_hours",
    # --------------------------------------------------------
    # SHUNT
    # --------------------------------------------------------
    "shunt_active",
    "common_shunt_buses",
    "shunt_step_mvar",
    "shunt_max_steps",
    "max_shunt_total_mvar",
    "weighted_average_shunt_mvar",
    "max_shunt_operation_count",
    "max_shunt_active_hours",
    # --------------------------------------------------------
    # 4-SCENARIO VOLTAGE SUPPORT
    # --------------------------------------------------------
    "no_support_vmin",
    "no_support_safe",
    "no_support_loss_mwh",
    "no_support_line_loading_pct",
    "no_support_transformer_loading_pct",
    "oltc_only_vmin",
    "oltc_only_safe",
    "oltc_only_loss_mwh",
    "oltc_only_line_loading_pct",
    "oltc_only_transformer_loading_pct",
    "shunt_only_vmin",
    "shunt_only_safe",
    "shunt_only_loss_mwh",
    "shunt_only_line_loading_pct",
    "shunt_only_transformer_loading_pct",
    "oltc_shunt_vmin",
    "oltc_shunt_safe",
    "oltc_shunt_loss_mwh",
    "oltc_shunt_line_loading_pct",
    "oltc_shunt_transformer_loading_pct",
    # --------------------------------------------------------
    # SOLVER
    # --------------------------------------------------------
    "max_iterations_requested",
    "iteration_used",
    "screening_time_limit_sec",
    "final_time_limit_sec",
    "cpu_time_sec",
    "status",
    # --------------------------------------------------------
    # MODEL OPTIONS (RESULT SET v2)
    # --------------------------------------------------------
    "heterogeneous_charging",
    "station_fixed_cost",
    "charger_unit_cost",
    "grid_aware_planning",
    "headroom_margin_pct",
    "dumb_efficiency_consistent",
    "soc_target_tolerance",
    "representative_selection",
    "min_feeder_headroom_kw",
    "dumb_equivalent_annual_cost",
    # --------------------------------------------------------
    # DETAIL FILE
    # --------------------------------------------------------
    "json_snapshot",
]


# ============================================================
# INTERNAL HELPERS
# ============================================================


def _json_safe(value: Any) -> Any:
    """
    Makes values such as numpy / pandas / datetime
    JSON serializable.
    """

    if value is None:
        return None

    if isinstance(value, (str, int, bool)):
        return value

    if isinstance(value, float):

        if math.isnan(value) or math.isinf(value):
            return None

        return value

    if isinstance(value, dict):

        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):

        return [_json_safe(v) for v in value]

    # numpy scalar
    if hasattr(value, "item"):

        try:

            return _json_safe(value.item())

        except Exception:
            pass

    # numpy array / pandas object
    if hasattr(value, "tolist"):

        try:

            return _json_safe(value.tolist())

        except Exception:
            pass

    if hasattr(value, "isoformat"):

        try:

            return value.isoformat()

        except Exception:
            pass

    return str(value)


def _csv_value(value: Any) -> Any:
    """
    Produces the value written to a CSV cell.
    List/dict fields are stored as JSON strings.
    """

    value = _json_safe(value)

    if value is None:
        return ""

    if isinstance(value, (list, dict)):

        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    return value


def _git_commit(project_dir: Path) -> str:
    """
    Records the code commit that produced the experiment.
    Returns an empty string outside a git repository.
    """

    try:

        result = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        )

        return result.strip()

    except Exception:

        return ""


def _scenario(result: Dict[str, Any], scenario_name: str) -> Dict[str, Any]:

    comparison = result.get("voltage_support_comparison", []) or []

    target = scenario_name.strip().lower()

    for row in comparison:

        current_name = str(row.get("Senaryo", "")).strip().lower()

        if current_name == target:

            return row

    return {}


def _scenario_value(scenario: Dict[str, Any], key: str) -> Any:

    return scenario.get(key, "")


# ============================================================
# MAIN SAVE FUNCTION
# ============================================================


def save_experiment_result(
    result: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, str]:
    """
    Saves a simulation result as a one-row summary in:

        results_v2/experiment_results.csv  (first result set: results/)

    and as a detailed snapshot in:

        results_v2/runs/<run_id>.json
    """

    if context is None:

        context = {}

    # ========================================================
    # PATHS
    # ========================================================

    project_dir = Path(__file__).resolve().parent

    if output_dir is None:

        results_dir = project_dir / "results_v2"

    else:

        results_dir = Path(output_dir)

    runs_dir = results_dir / "runs"

    results_dir.mkdir(parents=True, exist_ok=True)

    runs_dir.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # RUN ID
    # ========================================================

    now = datetime.now().astimezone()

    run_id = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]

    timestamp = now.isoformat(timespec="seconds")

    # ========================================================
    # SITING / SOCKET
    # ========================================================

    selected_stations = result.get("selected_stations", []) or []

    station_socket_counts = result.get("station_socket_counts", {}) or {}

    total_socket_count = sum(int(v) for v in station_socket_counts.values())

    p_max_kw = result.get("P_max", context.get("P_max", ""))

    installed_station_capacity_kw = result.get("grid_limit")

    if installed_station_capacity_kw is None and p_max_kw != "":

        try:

            installed_station_capacity_kw = float(p_max_kw) * total_socket_count

        except Exception:

            installed_station_capacity_kw = ""

    # ========================================================
    # FOUR SCENARIOS
    # ========================================================

    no_support = _scenario(result, "Destek Yok")

    oltc_only = _scenario(result, "OLTC")

    shunt_only = _scenario(result, "Shunt")

    oltc_shunt = _scenario(result, "OLTC + Shunt")

    # ========================================================
    # WEIGHTS
    # ========================================================

    dso_weight = result.get("dso_weight", context.get("dso_weight", ""))

    try:

        ev_weight = 1.0 - float(dso_weight)

    except Exception:

        ev_weight = ""

    # ========================================================
    # BUILD SUMMARY ROW
    # ========================================================

    row = {
        "run_id": run_id,
        "timestamp": timestamp,
        "experiment_group": context.get("experiment_group", ""),
        "run_label": context.get("run_label", ""),
        "notes": context.get("notes", ""),
        "git_commit": _git_commit(project_dir),
        "python_version": platform.python_version(),
        # ----------------------------------------------------
        # NETWORK / DATA
        # ----------------------------------------------------
        "dataset": result.get("dataset_name", context.get("dataset_name", "")),
        "network_key": result.get("network_key", context.get("network_key", "")),
        "network_name": result.get("network_name", ""),
        "network_bus_count": result.get("network_bus_count", ""),
        "candidate_station_bus_count": result.get(
            "candidate_station_bus_count", context.get("L", "")
        ),
        "planning_mode": context.get("planning_mode", ""),
        "representative_day_count": result.get("representative_day_count", ""),
        "historical_days_represented": result.get("historical_days_represented", ""),
        "strong_grid": result.get("strong_grid", context.get("strong_grid", "")),
        "line_smax_mva": result.get("line_smax_mva", context.get("line_smax_mva", "")),
        "transformer_smax_mva": result.get(
            "transformer_smax_mva", context.get("transformer_smax_mva", "")
        ),
        # ----------------------------------------------------
        # EV
        # ----------------------------------------------------
        "target_ev_penetration_pct": result.get(
            "target_ev_penetration_pct", context.get("ev_penetration_pct", "")
        ),
        "N": result.get("auto_ev_count", result.get("N", "")),
        "P_max_kw": p_max_kw,
        "installed_ev_power_kw": result.get("installed_ev_power_kw", ""),
        "installed_ev_penetration_pct": result.get("installed_ev_penetration_pct", ""),
        "smart_peak_ev_power_kw": result.get("smart_peak_ev_power_kw", ""),
        "smart_peak_ev_load_ratio_pct": result.get("smart_peak_penetration_pct", ""),
        "dumb_peak_ev_power_kw": result.get("dumb_peak_ev_power_kw", ""),
        "dumb_peak_ev_load_ratio_pct": result.get("dumb_peak_penetration_pct", ""),
        "base_peak_load_kw": result.get("base_peak_load_kw", ""),
        # ----------------------------------------------------
        # V2G
        # ----------------------------------------------------
        "v2g_active": result.get("v2g_active", context.get("v2g_active", "")),
        "v2g_participation_pct": result.get(
            "v2g_participation_pct", context.get("v2g_participation_pct", "")
        ),
        "v2g_participant_count": result.get("v2g_participant_count", ""),
        "v2g_peak_sell_price": result.get(
            "v2g_peak_sell_price", context.get("v2g_peak_sell_price", "")
        ),
        "v2g_offpeak_sell_price": result.get(
            "v2g_offpeak_sell_price", context.get("v2g_offpeak_sell_price", "")
        ),
        "v2g_min_net_incentive": result.get(
            "v2g_min_net_incentive", context.get("v2g_min_net_incentive", "")
        ),
        "v2g_reserve_soc": result.get(
            "v2g_reserve_soc", context.get("v2g_reserve_soc", "")
        ),
        "v2g_eligible_hours": result.get("v2g_eligible_hours", []),
        "v2g_eligible_hour_count": len(result.get("v2g_eligible_hours", []) or []),
        "weighted_v2g_energy_kwh": result.get("weighted_v2g_energy_kwh", ""),
        "weighted_v2g_net_reward": result.get("weighted_v2g_net_reward", ""),
        # ----------------------------------------------------
        # WEIGHTS
        # ----------------------------------------------------
        "dso_weight": dso_weight,
        "ev_weight": ev_weight,
        # ----------------------------------------------------
        # SITING / SIZING
        # ----------------------------------------------------
        "selected_stations": selected_stations,
        "station_count": len(selected_stations),
        "station_socket_counts": station_socket_counts,
        "total_socket_count": total_socket_count,
        "installed_station_capacity_kw": installed_station_capacity_kw,
        # ----------------------------------------------------
        # COST
        # ----------------------------------------------------
        "historical_dumb_cost": result.get("dumb_cost", ""),
        "historical_smart_cost": result.get("smart_cost", ""),
        "saving_pct": result.get("tasarruf", ""),
        # ----------------------------------------------------
        # FINANCE
        # ----------------------------------------------------
        "initial_capex": result.get("initial_capex", ""),
        "finance_historical_years": result.get("finance_historical_years", ""),
        "project_lifetime_years": result.get(
            "project_lifetime_years", context.get("project_lifetime_years", "")
        ),
        "discount_rate_pct": result.get(
            "discount_rate_pct", context.get("discount_rate_pct", "")
        ),
        "annual_om_rate_pct": result.get(
            "annual_om_rate_pct", context.get("annual_om_rate_pct", "")
        ),
        "annual_opex_growth_pct": result.get(
            "annual_opex_growth_pct", context.get("annual_opex_growth_pct", "")
        ),
        "annual_smart_operational_cost": result.get(
            "annual_smart_operational_cost", ""
        ),
        "annual_om_cost": result.get("annual_om_cost", ""),
        "discounted_smart_opex": result.get("discounted_smart_opex", ""),
        "smart_net_present_cost": result.get("smart_net_present_cost", ""),
        "smart_equivalent_annual_cost": result.get("smart_equivalent_annual_cost", ""),
        # ----------------------------------------------------
        # PHYSICAL
        # ----------------------------------------------------
        "base_grid_no_support_min_voltage": result.get(
            "base_grid_no_support_min_voltage", ""
        ),
        "base_grid_with_voltage_support_min_voltage": result.get(
            "base_grid_with_voltage_support_min_voltage", ""
        ),
        "min_voltage": result.get("min_voltage", ""),
        "voltage_impact_ev": result.get("voltage_impact_ev", ""),
        "max_line_loading_pct": result.get("max_line_loading_pct", ""),
        "max_transformer_loading_pct": result.get("max_transformer_loading_pct", ""),
        # ----------------------------------------------------
        # OLTC
        # ----------------------------------------------------
        "oltc_active": result.get("oltc_active", context.get("oltc_active", "")),
        "max_oltc_tap_step": result.get("max_oltc_tap_step", ""),
        "max_oltc_operation_count": result.get("max_oltc_operation_count", ""),
        "max_oltc_active_hours": result.get("max_oltc_active_hours", ""),
        # ----------------------------------------------------
        # SHUNT
        # ----------------------------------------------------
        "shunt_active": result.get("shunt_active", context.get("shunt_active", "")),
        "common_shunt_buses": result.get("common_shunt_buses", []),
        "shunt_step_mvar": result.get(
            "shunt_step_mvar", context.get("shunt_step_mvar", "")
        ),
        "shunt_max_steps": result.get(
            "shunt_max_steps", context.get("shunt_max_steps", "")
        ),
        "max_shunt_total_mvar": result.get("max_shunt_total_mvar", ""),
        "weighted_average_shunt_mvar": result.get("weighted_average_shunt_mvar", ""),
        "max_shunt_operation_count": result.get("max_shunt_operation_count", ""),
        "max_shunt_active_hours": result.get("max_shunt_active_hours", ""),
        # ----------------------------------------------------
        # 4 SCENARIOS
        # ----------------------------------------------------
        "no_support_vmin": _scenario_value(no_support, "Min Gerilim (pu)"),
        "no_support_safe": _scenario_value(no_support, "Güvenli"),
        "no_support_loss_mwh": _scenario_value(no_support, "Tarihsel Kayıp (MWh)"),
        "no_support_line_loading_pct": _scenario_value(
            no_support, "Maks Hat Yüklenmesi (%)"
        ),
        "no_support_transformer_loading_pct": _scenario_value(
            no_support, "Maks Trafo Yüklenmesi (%)"
        ),
        "oltc_only_vmin": _scenario_value(oltc_only, "Min Gerilim (pu)"),
        "oltc_only_safe": _scenario_value(oltc_only, "Güvenli"),
        "oltc_only_loss_mwh": _scenario_value(oltc_only, "Tarihsel Kayıp (MWh)"),
        "oltc_only_line_loading_pct": _scenario_value(
            oltc_only, "Maks Hat Yüklenmesi (%)"
        ),
        "oltc_only_transformer_loading_pct": _scenario_value(
            oltc_only, "Maks Trafo Yüklenmesi (%)"
        ),
        "shunt_only_vmin": _scenario_value(shunt_only, "Min Gerilim (pu)"),
        "shunt_only_safe": _scenario_value(shunt_only, "Güvenli"),
        "shunt_only_loss_mwh": _scenario_value(shunt_only, "Tarihsel Kayıp (MWh)"),
        "shunt_only_line_loading_pct": _scenario_value(
            shunt_only, "Maks Hat Yüklenmesi (%)"
        ),
        "shunt_only_transformer_loading_pct": _scenario_value(
            shunt_only, "Maks Trafo Yüklenmesi (%)"
        ),
        "oltc_shunt_vmin": _scenario_value(oltc_shunt, "Min Gerilim (pu)"),
        "oltc_shunt_safe": _scenario_value(oltc_shunt, "Güvenli"),
        "oltc_shunt_loss_mwh": _scenario_value(oltc_shunt, "Tarihsel Kayıp (MWh)"),
        "oltc_shunt_line_loading_pct": _scenario_value(
            oltc_shunt, "Maks Hat Yüklenmesi (%)"
        ),
        "oltc_shunt_transformer_loading_pct": _scenario_value(
            oltc_shunt, "Maks Trafo Yüklenmesi (%)"
        ),
        # ----------------------------------------------------
        # SOLVER
        # ----------------------------------------------------
        "max_iterations_requested": context.get("max_iterations", ""),
        "iteration_used": result.get("iteration", ""),
        "screening_time_limit_sec": context.get("screening_time_limit", ""),
        "final_time_limit_sec": context.get("final_time_limit", ""),
        "cpu_time_sec": result.get("cpu_time", ""),
        "status": result.get("status", ""),
        "heterogeneous_charging": result.get("heterogeneous_charging", ""),
        "station_fixed_cost": context.get("station_fixed_cost", ""),
        "charger_unit_cost": context.get("charger_unit_cost", ""),
        "grid_aware_planning": result.get("grid_aware_planning", ""),
        "headroom_margin_pct": context.get("headroom_margin_pct", ""),
        "dumb_efficiency_consistent": result.get("dumb_efficiency_consistent", ""),
        "soc_target_tolerance": result.get("soc_target_tolerance", ""),
        "representative_selection": context.get("representative_selection", ""),
        "min_feeder_headroom_kw": result.get("min_feeder_headroom_kw", ""),
        "dumb_equivalent_annual_cost": result.get("dumb_equivalent_annual_cost", ""),
        "json_snapshot": ("runs/" + run_id + ".json"),
    }

    # ========================================================
    # FULL JSON SNAPSHOT
    # ========================================================

    json_path = runs_dir / f"{run_id}.json"

    snapshot = {
        "run_id": run_id,
        "timestamp": timestamp,
        "git_commit": row["git_commit"],
        "python_version": row["python_version"],
        "context": _json_safe(context),
        "summary": _json_safe(row),
        "result": _json_safe(result),
    }

    with json_path.open("w", encoding="utf-8") as f:

        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    # ========================================================
    # CSV SUMMARY
    # ========================================================

    csv_path = results_dir / "experiment_results.csv"

    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    if file_exists:

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:

            reader = csv.reader(f)

            existing_header = next(reader, [])

        if existing_header != EXPERIMENT_COLUMNS:

            raise RuntimeError(
                "experiment_results.csv columns "
                "do not match experiment_logger.py. "
                "Check the CSV schema before starting "
                "the final experiments."
            )

    with csv_path.open("a", encoding="utf-8-sig", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_COLUMNS)

        if not file_exists:

            writer.writeheader()

        writer.writerow(
            {column: _csv_value(row.get(column, "")) for column in EXPERIMENT_COLUMNS}
        )

    return {"run_id": run_id, "csv_path": str(csv_path), "json_path": str(json_path)}
