import sys
import time
import pandas as pd
import numpy as np

# NOTE: CPLEX path
sys.path.append("/opt/ibm/ILOG/CPLEX_Studio2211/cplex/python/3.10/x86-64_linux")
from docplex.mp.model import Model as CplexModel
from pyscipopt import Model as ScipModel, quicksum
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from load_profile_engine import (
    get_load_profile,
    build_bus_loads,
    build_load_feature_vector,
)

from grid_engine import (
    VOLTAGE_MIN_PU,
    calculate_base_grid_profile,
    add_oltc_control,
    add_shunt_capacitor_control,
    add_voltage_security_limits,
    select_weak_buses,
    OLTC_STEP_SIZE,
    OLTC_MIN_RATIO,
    OLTC_MAX_RATIO,
    BASE_MVA,
    DEFAULT_SHUNT_STEP_MVAR,
    DEFAULT_SHUNT_MAX_STEPS,
    DEFAULT_SHUNT_CANDIDATE_COUNT,
    OLTC_MIN_STEP,
    OLTC_MAX_STEP,
)

from tariff_engine import get_tariff_profile, build_tariff_feature_vector

from network_engine import load_network

STUDY_WINDOWS = {"Kaliforniya (ABD)": (2016, 2019), "Colorado (ABD)": (2018, 2022)}

# Charging and discharging efficiency used in the SoC dynamics.
# The uncoordinated benchmark uses the same value when
# dumb_efficiency_consistent=True.
CHARGE_EFFICIENCY = 0.95


def build_station_fixed_costs(L, station_fixed_cost=None):
    """
    Fixed (site + grid-connection) cost of opening a station at each
    candidate index l.

    station_fixed_cost=None:
        legacy synthetic pattern 300 + (l % 5) * 100 $ (kept only for
        reproducing the first result set). This pattern repeats every
        five buses and strongly biases siting towards buses 1, 6, 11, ...

    station_fixed_cost=<float>:
        the same fixed cost for every candidate bus, so that siting is
        decided by network and operational terms, not by an artificial
        cost pattern.
    """

    if station_fixed_cost is None:
        return [300.0 + (l % 5) * 100.0 for l in range(L)]

    return [float(station_fixed_cost) for _ in range(L)]


def compute_feeder_headroom_kw(
    base_grid_result, transformer_smax_mva, base_mva=1.0, margin_pct=1.0
):
    """
    Hourly active-power headroom (kW) at the feeder head that EV load can
    still use without exceeding the substation/feeder-head rating.

    For hour t, the base-grid power flow (without EVs) gives the loading
    S_t and the active power P_t = conventional load + losses. Holding the
    reactive power constant, the additional active power that keeps the
    apparent power at the rating S_max is

        H_t = sqrt(S_max^2 - Q_t^2) - P_t,   Q_t = sqrt(S_t^2 - P_t^2)

    A margin (percentage of S_max) is subtracted to account for the extra
    losses caused by the EV load. Hours without a valid base-grid solution
    return None (no constraint; SCIP still validates them).
    """

    smax_kw = float(transformer_smax_mva) * 1000.0
    loading = base_grid_result.get("hourly_transformer_loading_pct", [])
    line_loading = base_grid_result.get("hourly_max_line_loading_pct", [])
    load_kw = base_grid_result.get("hourly_total_active_load_kw", [])
    loss = base_grid_result.get("hourly_loss", [])

    headroom = []

    for t in range(24):

        try:
            lt = max(float(loading[t]), float(line_loading[t]))
            pt = float(load_kw[t]) + float(loss[t]) * float(base_mva) * 1000.0
        except (IndexError, TypeError, ValueError):
            headroom.append(None)
            continue

        if np.isnan(lt) or np.isnan(pt):
            headroom.append(None)
            continue

        st = lt / 100.0 * smax_kw
        qt = max(st * st - pt * pt, 0.0) ** 0.5
        h = max(smax_kw * smax_kw - qt * qt, 0.0) ** 0.5 - pt
        h -= smax_kw * float(margin_pct) / 100.0
        headroom.append(max(h, 0.0))

    return headroom


def load_ev_dataset(dataset_name, start_year=None, end_year=None):

    if dataset_name == "Kaliforniya (ABD)":
        df = pd.read_csv("California_dataset.csv", low_memory=False)

        # California already uses these column names
        df = df.rename(
            columns={
                "Start Date": "Start Date",
                "End Date": "End Date",
                "Energy (kWh)": "Energy (kWh)",
                "Charging Time (hh:mm:ss)": "Charging Time",
            }
        )

    elif dataset_name == "Colorado (ABD)":
        df = pd.read_csv("Colorado_dataset.csv", low_memory=False)

        df = df.rename(
            columns={
                "Start_Date___Time": "Start Date",
                "End_Date___Time": "End Date",
                "Energy__kWh_": "Energy (kWh)",
                "Charging_Time__hh_mm_ss_": "Charging Time",
            }
        )

    else:
        raise ValueError(
            f"Representative-day model is not defined for dataset {dataset_name}."
        )

    # ------------------------------
    # Common data cleaning
    # ------------------------------

    df["Start Date"] = pd.to_datetime(df["Start Date"], errors="coerce", format="mixed")

    df["End Date"] = pd.to_datetime(df["End Date"], errors="coerce", format="mixed")

    df["Energy (kWh)"] = pd.to_numeric(df["Energy (kWh)"], errors="coerce")

    df = df.dropna(subset=["Start Date", "End Date", "Energy (kWh)"])

    df = df[(df["Energy (kWh)"] > 1.0) & (df["End Date"] > df["Start Date"])].copy()

    # If no years are given, use the default study window
    if start_year is None or end_year is None:
        start_year, end_year = STUDY_WINDOWS[dataset_name]

    df = df[
        (df["Start Date"].dt.year >= start_year)
        & (df["Start Date"].dt.year <= end_year)
    ].copy()

    return df


def derive_ev_charge_power_limits(
    df_sample, station_socket_power_kw=11.0, heterogeneous_charging=True
):
    """
    Build the maximum charging power of each EV.

    homogeneous:
        All EVs use station_socket_power_kw.

    heterogeneous:
        A data-driven power class is derived from the
        Energy / Charging Time of the real session.

        Level 1 -> 1.9 kW

        Level 2 / other:
            <= 3.7 kW  -> 3.7 kW
            <= 7.4 kW  -> 7.4 kW
            >  7.4 kW  -> 11.0 kW

    No EV may exceed the station socket power.
    """

    N_local = len(df_sample)

    if not heterogeneous_charging:
        return [float(station_socket_power_kw) for _ in range(N_local)]

    # --------------------------------------------------------
    # Charging Time -> hours
    # --------------------------------------------------------

    if "Charging Time" in df_sample.columns:

        charging_duration_h = (
            pd.to_timedelta(
                df_sample["Charging Time"].astype(str), errors="coerce"
            ).dt.total_seconds()
            / 3600.0
        )

    else:

        # Safe fallback if Charging Time is missing:
        # connection duration
        charging_duration_h = (
            df_sample["End Date"] - df_sample["Start Date"]
        ).dt.total_seconds() / 3600.0

    energy_kwh = pd.to_numeric(df_sample["Energy (kWh)"], errors="coerce")

    average_power_kw = energy_kwh / charging_duration_h.replace(0.0, np.nan)

    # California: Port Type
    # Colorado: Port_Type
    if "Port Type" in df_sample.columns:

        port_type = df_sample["Port Type"].astype(str).str.strip().str.lower()

    elif "Port_Type" in df_sample.columns:

        port_type = df_sample["Port_Type"].astype(str).str.strip().str.lower()

    else:

        port_type = pd.Series([""] * N_local, index=df_sample.index)

    ev_power_limits = []

    for idx in range(N_local):

        avg_kw = average_power_kw.iloc[idx]

        port = port_type.iloc[idx]

        # ----------------------------------------------------
        # LEVEL 1
        # ----------------------------------------------------

        if port == "level 1":

            ev_pmax = 1.9

        # ----------------------------------------------------
        # Invalid / missing power estimate
        # ----------------------------------------------------

        elif pd.isna(avg_kw) or avg_kw <= 0.0:

            ev_pmax = 3.7

        # ----------------------------------------------------
        # DATA-DRIVEN AC CHARGING CLASSES
        # ----------------------------------------------------

        elif avg_kw <= 3.7:

            ev_pmax = 3.7

        elif avg_kw <= 7.4:

            ev_pmax = 7.4

        else:

            # The very few >7.4 kW observations are not
            # raised to 22 kW.
            #
            # Dataset analysis shows that many of them are
            # outliers caused by short charging times.
            ev_pmax = 11.0

        # The station socket rating is the final upper bound.
        ev_pmax = min(float(ev_pmax), float(station_socket_power_kw))

        ev_power_limits.append(ev_pmax)

    return ev_power_limits


def build_daily_features(df):

    data = df.copy()

    # Calendar day
    data["day"] = data["Start Date"].dt.normalize()

    # Hour at which the vehicle connects
    data["start_hour"] = data["Start Date"].dt.hour

    # Actual connection duration
    data["duration_h"] = (
        data["End Date"] - data["Start Date"]
    ).dt.total_seconds() / 3600.0

    # ------------------------------------------------
    # 1) Hourly energy demand
    # ------------------------------------------------
    energy = data.pivot_table(
        index="day",
        columns="start_hour",
        values="Energy (kWh)",
        aggfunc="sum",
        fill_value=0.0,
    )

    energy = energy.reindex(columns=range(24), fill_value=0.0)

    energy.columns = [f"energy_{h:02d}" for h in range(24)]

    # ------------------------------------------------
    # 2) Hourly number of vehicle arrivals
    # ------------------------------------------------
    data["session"] = 1

    arrivals = data.pivot_table(
        index="day", columns="start_hour", values="session", aggfunc="sum", fill_value=0
    )

    arrivals = arrivals.reindex(columns=range(24), fill_value=0)

    arrivals.columns = [f"arrivals_{h:02d}" for h in range(24)]

    # ------------------------------------------------
    # 3) Hourly total connection duration
    # ------------------------------------------------
    duration = data.pivot_table(
        index="day",
        columns="start_hour",
        values="duration_h",
        aggfunc="sum",
        fill_value=0.0,
    )

    duration = duration.reindex(columns=range(24), fill_value=0.0)

    duration.columns = [f"duration_{h:02d}" for h in range(24)]

    # 72-dimensional feature vector
    features = pd.concat([energy, arrivals, duration], axis=1)

    # Daily summary values
    summary = pd.DataFrame(index=features.index)

    summary["total_energy"] = energy.sum(axis=1)
    summary["total_sessions"] = arrivals.sum(axis=1)
    summary["total_connection_hours"] = duration.sum(axis=1)

    # Evening 16:00-21:00 load
    evening_cols = [f"energy_{h:02d}" for h in range(16, 21)]

    summary["evening_energy"] = energy[evening_cols].sum(axis=1)

    # Maximum energy seen in a single hour
    summary["max_hour_energy"] = energy.max(axis=1)

    return features, summary


def build_joint_daily_features(df, dataset_name):

    ev_features, summary = build_daily_features(df)

    load_columns = []

    for zone in ["commercial", "industrial", "residential"]:

        for hour in range(24):

            load_columns.append(f"load_{zone}_{hour:02d}")

    load_rows = []

    for day in ev_features.index:

        load_vector = build_load_feature_vector(representative_date=day)

        load_rows.append(load_vector)

    load_features = pd.DataFrame(
        load_rows, index=ev_features.index, columns=load_columns
    )

    tariff_features = None

    if dataset_name == "Kaliforniya (ABD)":

        tariff_columns = [f"tariff_{hour:02d}" for hour in range(24)]

        tariff_rows = []

        for day in ev_features.index:

            tariff_vector = build_tariff_feature_vector(
                representative_date=day, sector="commercial"
            )

            tariff_rows.append(tariff_vector)

        tariff_features = pd.DataFrame(
            tariff_rows, index=ev_features.index, columns=tariff_columns
        )

    feature_blocks = [ev_features, load_features]

    if tariff_features is not None:

        feature_blocks.append(tariff_features)

    joint_features = pd.concat(feature_blocks, axis=1)

    if dataset_name == "Kaliforniya (ABD)":

        expected_feature_count = 168

    else:

        expected_feature_count = 144

    if joint_features.shape[1] != expected_feature_count:

        raise RuntimeError(
            f"Joint representative-day feature count is "
            f"{joint_features.shape[1]}. "
            f"Expected: {expected_feature_count}."
        )

    commercial_cols = [f"load_commercial_{h:02d}" for h in range(24)]

    industrial_cols = [f"load_industrial_{h:02d}" for h in range(24)]

    residential_cols = [f"load_residential_{h:02d}" for h in range(24)]

    summary["commercial_load_index"] = load_features[commercial_cols].sum(axis=1)

    summary["industrial_load_index"] = load_features[industrial_cols].sum(axis=1)

    summary["residential_load_index"] = load_features[residential_cols].sum(axis=1)

    summary["conventional_load_index"] = (
        summary["commercial_load_index"]
        + summary["industrial_load_index"]
        + summary["residential_load_index"]
    )

    if tariff_features is not None:

        summary["tariff_daily_average"] = tariff_features.mean(axis=1)

        summary["tariff_peak_price"] = tariff_features.max(axis=1)

    return (joint_features, summary)


def build_session_profile_features(df):
    """
    Intensive (per-session) daily EV features used by the
    "session_profile" representative-day selection:

        - share of sessions arriving in each hour        (24)
        - share of sessions in 7 connection-time bins     (7)
        - share of sessions in 6 delivered-energy bins    (6)

    Unlike daily totals, these features do not scale with the number of
    sessions. This matters because the optimization samples a fixed
    number of vehicles N from the representative day, so the distribution
    of the sessions, not the daily volume, is what the model uses.
    """

    data = df.copy()
    data["day"] = data["Start Date"].dt.normalize()
    data["hour"] = data["Start Date"].dt.hour
    data["duration_h"] = (
        data["End Date"] - data["Start Date"]
    ).dt.total_seconds() / 3600.0

    sessions = data.groupby("day").size()

    arrivals = data.pivot_table(
        index="day", columns="hour", values="duration_h", aggfunc="size", fill_value=0
    ).reindex(columns=range(24), fill_value=0)
    arrivals = arrivals.div(sessions, axis=0)
    arrivals.columns = [f"arrival_share_{h:02d}" for h in range(24)]

    duration_bins = [0, 1, 2, 3, 5, 8, 12, np.inf]
    durations = pd.crosstab(
        data["day"], pd.cut(data["duration_h"], duration_bins, right=False)
    ).div(sessions, axis=0)
    durations.columns = [f"duration_share_{i}" for i in range(durations.shape[1])]

    energy_bins = [0, 3, 6, 9, 15, 25, np.inf]
    energies = pd.crosstab(
        data["day"], pd.cut(data["Energy (kWh)"], energy_bins, right=False)
    ).div(sessions, axis=0)
    energies.columns = [f"energy_share_{i}" for i in range(energies.shape[1])]

    profile = pd.concat([arrivals, durations, energies], axis=1).fillna(0.0)

    return profile, sessions


def select_representative_days(
    df,
    dataset_name,
    n_typical=8,
    random_state=42,
    selection_method="volume",
    min_session_share=0.5,
    return_assignment=False,
):
    """
    selection_method="volume" (legacy):
        clustering on daily totals (hourly EV energy, arrivals and
        connection hours) + R/I/C load (+ tariff); the real day nearest to
        each centroid is the representative.

    selection_method="session_profile":
        clustering on per-session distributions (arrival hour, connection
        time, energy) + R/I/C load (+ tariff), with the EV block given the
        same total weight as the 72-feature load block. Only days with at
        least min_session_share x median sessions/day can represent a
        cluster, which prevents near-empty days (e.g. holidays) from
        representing hundreds of days.

    Extreme days are selected identically in both methods.

    return_assignment=True additionally returns a Series that maps every
    historical day to the representative day standing for it (used by the
    representative-day validation).
    """

    features, summary = build_joint_daily_features(df=df, dataset_name=dataset_name)

    eligible_days = None

    if selection_method == "session_profile":

        profile, sessions = build_session_profile_features(df)

        context_columns = [
            column
            for column in features.columns
            if column.startswith("load_") or column.startswith("tariff_")
        ]

        features = pd.concat(
            [profile.reindex(features.index).fillna(0.0), features[context_columns]],
            axis=1,
        )

        eligible_days = set(
            sessions[sessions >= min_session_share * sessions.median()].index
        )

    elif selection_method != "volume":

        raise ValueError(f"Unknown representative-day selection: {selection_method}")

    if dataset_name == "Kaliforniya (ABD)":
        print(
            "[REP-DAYS] "
            "Joint Representative-Day Clustering | "
            f"Days: {len(features)} | "
            f"Features: {features.shape[1]} "
            "(72 EV + 72 R/I/C + 24 Tariff)"
        )

    else:
        print(
            "[REP-DAYS] "
            "Joint Representative-Day Clustering | "
            f"Days: {len(features)} | "
            f"Features: {features.shape[1]} "
            "(72 EV + 72 R/I/C)"
        )

    extreme_candidates = [
        ("Max Energy", summary["total_energy"].idxmax()),
        ("Max Sessions", summary["total_sessions"].idxmax()),
        ("Max Connection", summary["total_connection_hours"].idxmax()),
        ("Max Evening Demand", summary["evening_energy"].idxmax()),
        ("Max Conventional Load", summary["conventional_load_index"].idxmax()),
        ("Max Residential Load", summary["residential_load_index"].idxmax()),
        ("Max Commercial Load", summary["commercial_load_index"].idxmax()),
        ("Max Industrial Load", summary["industrial_load_index"].idxmax()),
    ]

    if dataset_name == "Kaliforniya (ABD)":

        extreme_candidates.extend(
            [
                ("Max Daily Tariff", summary["tariff_daily_average"].idxmax()),
                ("Max Peak Tariff", summary["tariff_peak_price"].idxmax()),
            ]
        )

    extreme_days = {}

    for name, day in extreme_candidates:
        if day not in extreme_days:
            extreme_days[day] = name

    extreme_dates = list(extreme_days.keys())

    # Exclude extreme days from clustering
    normal_features = features.drop(index=extreme_dates, errors="ignore")

    # =====================================================
    # Standardization
    # =====================================================

    scaler = StandardScaler()

    X = scaler.fit_transform(normal_features)

    if dataset_name == "Kaliforniya (ABD)":

        tariff_columns = [f"tariff_{h:02d}" for h in range(24)]

        tariff_indices = [
            normal_features.columns.get_loc(column) for column in tariff_columns
        ]

        tariff_block_weight = np.sqrt(72.0 / 24.0)

        X[:, tariff_indices] *= tariff_block_weight

    if selection_method == "session_profile":

        # Give the EV-profile block the same total weight as the
        # 72-feature R/I/C load block.
        ev_indices = [
            normal_features.columns.get_loc(column)
            for column in normal_features.columns
            if not (column.startswith("load_") or column.startswith("tariff_"))
        ]

        X[:, ev_indices] *= np.sqrt(72.0 / len(ev_indices))

    n_clusters = min(n_typical, len(normal_features))

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)

    labels = kmeans.fit_predict(X)

    representatives = []

    assignment = {}

    # =====================================================
    # Select the REAL day closest to each cluster centroid
    # =====================================================

    for cluster_id in range(n_clusters):

        member_positions = np.where(labels == cluster_id)[0]

        cluster_weight = len(member_positions)

        cluster_days = normal_features.index[member_positions]

        # Only sufficiently active days may represent the cluster
        if eligible_days is not None:

            eligible_positions = np.array(
                [
                    position
                    for position in member_positions
                    if normal_features.index[position] in eligible_days
                ]
            )

            if len(eligible_positions) > 0:
                member_positions = eligible_positions

        center = kmeans.cluster_centers_[cluster_id]

        member_vectors = X[member_positions]

        distances = np.linalg.norm(member_vectors - center, axis=1)

        nearest_position = member_positions[np.argmin(distances)]

        representative_date = normal_features.index[nearest_position]

        for day in cluster_days:
            assignment[day] = representative_date

        representatives.append(
            {
                "date": representative_date,
                "type": "Typical",
                "cluster": cluster_id,
                "weight_days": cluster_weight,
            }
        )

    for day, extreme_type in extreme_days.items():

        representatives.append(
            {"date": day, "type": extreme_type, "cluster": -1, "weight_days": 1}
        )

    result = pd.DataFrame(representatives)

    result = result.sort_values(["type", "date"]).reset_index(drop=True)

    if return_assignment:

        for day in extreme_days:
            assignment[day] = day

        return result, pd.Series(assignment).reindex(features.index)

    return result


def run_simulation(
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
    representative_date=None,
    fixed_station_buses=None,
    preloaded_df=None,
    precomputed_representative_days=None,
    physical_validation=True,
    cplex_time_limit=None,
    mip_gap=0.02,
    precomputed_base_grid=None,
    oltc_active=False,
    v2g_participation_pct=50.0,
    v2g_peak_sell_price=0.30,
    v2g_offpeak_sell_price=0.08,
    v2g_min_net_incentive=0.05,
    v2g_reserve_soc=30.0,
    network_key="IEEE33",
    line_smax_mva=None,
    transformer_smax_mva=None,
    fixed_station_sockets=None,
    max_sockets_per_station=50,
    charger_unit_cost=100.0,
    shunt_active=False,
    shunt_candidate_count=DEFAULT_SHUNT_CANDIDATE_COUNT,
    shunt_step_mvar=DEFAULT_SHUNT_STEP_MVAR,
    shunt_max_steps=DEFAULT_SHUNT_MAX_STEPS,
    fixed_shunt_candidate_buses=None,
    cplex_objective_mode="normal",
    station_fixed_cost=None,
    grid_aware_planning=False,
    headroom_margin_pct=1.0,
    dumb_efficiency_consistent=False,
    soc_target_tolerance=None,
    allowed_station_buses=None,
):

    start_time = time.time()

    w_dso = max(0.0, min(1.0, dso_weight))
    w_user = 1.0 - w_dso

    w_component_sum = w_revenue + w_voltage + w_loss
    if w_component_sum <= 0:
        w_revenue, w_voltage, w_loss = 0.4, 0.3, 0.3
        w_component_sum = 1.0

    w_revenue = w_revenue / w_component_sum
    w_voltage = w_voltage / w_component_sum
    w_loss = w_loss / w_component_sum

    # ============================================================
    # GENERIC NETWORK
    # IEEE-33 / IEEE-69
    # ============================================================

    network = load_network(
        network_key=network_key,
        line_smax_mva=line_smax_mva,
        transformer_smax_mva=transformer_smax_mva,
    )

    network_name = network["name"]

    bus_ids = list(network["bus_ids"])

    bus_set = set(bus_ids)

    bus_count = int(network["bus_count"])

    slack_bus = int(network["slack_bus"])

    base_mva = float(network["base_mva"])

    base_kv = float(network["base_kv"])

    bus_data = network["bus_data"]

    raw_lines = network["lines"]

    line_smax = network["line_smax"]

    # If None was passed, the IEEE33 / IEEE69 defaults from
    # network_engine are resolved here.
    line_smax_mva = float(network["line_smax_mva"])

    transformer_smax_mva = float(network["transformer_smax_mva"])

    # ============================================================
    # CANDIDATE EV STATION BUSES
    #
    # The existing L design is kept.
    #
    # IEEE33 -> L=33
    # IEEE69 -> L=69
    # ============================================================

    L = int(L)

    if L < 2:

        raise ValueError("L must be at least 2.")

    if L > bus_count:

        raise ValueError(
            f"{network_name} has only "
            f"{bus_count} buses. "
            f"L={L} cannot be used for this network."
        )

    candidate_station_buses = bus_ids[:L]

    candidate_station_bus_set = set(candidate_station_buses)

    # CPLEX index l -> physical bus number
    station_bus_by_index = {l: int(candidate_station_buses[l]) for l in range(L)}

    # Physical bus number -> CPLEX index l
    station_index_by_bus = {bus: l for l, bus in station_bus_by_index.items()}

    if slack_bus not in station_index_by_bus:

        raise RuntimeError("Slack bus not found in the candidate bus set.")

    slack_station_index = station_index_by_bus[slack_bus]

    # ============================================================
    # SURROGATE PATH RESISTANCE
    # ============================================================

    parent = {}

    branch_r = {}

    for u, v, r, x_line in raw_lines:

        parent[v] = u

        branch_r[(u, v)] = r

    def calculate_path_resistance(bus):

        total_r = 0.0

        current = int(bus)

        while current != slack_bus:

            if current not in parent:

                raise RuntimeError(
                    f"No radial path from bus {bus} " f"to the slack bus was found."
                )

            parent_bus = parent[current]

            total_r += branch_r[(parent_bus, current)]

            current = parent_bus

        return total_r

    grid_multiplier = 0.5 if strong_grid else 1.0

    path_resistance = {
        bus: calculate_path_resistance(bus) * grid_multiplier
        for bus in candidate_station_buses
    }
    logs = []

    def add_log(msg):
        logs.append(msg)
        print(msg)

    add_log(
        f"Simulation started: "
        f"{N} EVs | "
        f"Region: {dataset_name} | "
        f"Network: {network_name} | "
        f"Physical buses: {bus_count} | "
        f"Candidate station buses: {L} | "
        f"V2G: {v2g_active} | "
        f"Infrastructure: "
        f"{'Strong' if strong_grid else 'Standard'}"
    )

    if preloaded_df is not None:
        df = preloaded_df
    else:
        df = load_ev_dataset(dataset_name)

    if precomputed_representative_days is not None:
        representative_days = precomputed_representative_days
    else:
        representative_days = select_representative_days(
            df, dataset_name=dataset_name, n_typical=8
        )

    if representative_date is None:

        typical_days = representative_days[representative_days["type"] == "Typical"]
        selected_row = typical_days.sort_values("weight_days", ascending=False).iloc[0]

    else:

        selected_date = pd.to_datetime(representative_date).normalize()

        matches = representative_days[representative_days["date"] == selected_date]

        if len(matches) == 0:
            raise ValueError(
                f"{representative_date} not found in the representative-day list."
            )

        selected_row = matches.iloc[0]

    selected_date = pd.to_datetime(selected_row["date"]).normalize()

    selected_weight = int(selected_row["weight_days"])

    selected_type = selected_row["type"]

    base_grid_no_support = calculate_base_grid_profile(
        network_key=network_key,
        strong_grid=strong_grid,
        oltc_active=False,
        shunt_active=False,
        representative_date=selected_date,
        line_smax_mva=line_smax_mva,
        transformer_smax_mva=transformer_smax_mva,
    )

    if shunt_active:

        if fixed_shunt_candidate_buses is not None:

            shunt_candidate_buses = sorted(
                {int(bus) for bus in fixed_shunt_candidate_buses}
            )

            invalid_shunt_buses = [
                bus
                for bus in shunt_candidate_buses
                if (bus not in bus_set or bus == slack_bus)
            ]

            if invalid_shunt_buses:

                raise ValueError(
                    "Invalid fixed shunt capacitor " f"buses: {invalid_shunt_buses}"
                )

            if len(shunt_candidate_buses) == 0:

                raise ValueError(
                    "Shunt is active but " "fixed_shunt_candidate_buses is empty."
                )

            shunt_location_mode = "Long-Term Common"

        else:

            shunt_candidate_buses = select_weak_buses(
                base_grid_no_support, candidate_count=shunt_candidate_count
            )

            shunt_location_mode = "Representative-Day Automatic"

    else:

        shunt_candidate_buses = []

        shunt_location_mode = "Disabled"

    base_grid_result = calculate_base_grid_profile(
        network_key=network_key,
        strong_grid=strong_grid,
        oltc_active=oltc_active,
        shunt_active=shunt_active,
        shunt_candidate_buses=(shunt_candidate_buses if shunt_active else None),
        shunt_step_mvar=shunt_step_mvar,
        shunt_max_steps=shunt_max_steps,
        representative_date=selected_date,
        line_smax_mva=line_smax_mva,
        transformer_smax_mva=transformer_smax_mva,
    )

    if shunt_active:

        add_log(
            f"[SHUNT] "
            f"Mode: {shunt_location_mode} | "
            f"Candidate buses: "
            f"{shunt_candidate_buses} | "
            f"Step: "
            f"{shunt_step_mvar:.3f} MVAr | "
            f"Max. steps: "
            f"{shunt_max_steps}"
        )

    load_profiles = get_load_profile(representative_date=selected_date)

    if dataset_name == "Kaliforniya (ABD)":

        tariff_result = get_tariff_profile(
            representative_date=selected_date, sector="commercial"
        )
        electricity_price = tariff_result["hourly_prices"]
        historical_tariff_active = True

    else:
        electricity_price = (
            [off_peak_price] * 16 + [peak_price] * 5 + [off_peak_price] * 3
        )

        tariff_result = {
            "date": str(selected_date.date()),
            "year": int(selected_date.year),
            "month": int(selected_date.month),
            "season": "manual",
            "annual_base_price": None,
            "season_factor": None,
            "seasonal_base_price": None,
            "off_peak_price": off_peak_price,
            "normal_price": off_peak_price,
            "peak_price": peak_price,
            "hourly_prices": electricity_price,
            "daily_average_price": (sum(electricity_price) / 24.0),
        }

        historical_tariff_active = False

    if historical_tariff_active:

        add_log(
            f"[TARIFF] "
            f"Date: {selected_date.date()} | "
            f"Model: Historical Retail + Seasonal TOU | "
            f"Optimization time step: "
            f"{tariff_result['optimization_time_step_minutes']} min | "
            f"Spot/LMP: No | "
            f"Annual base price: "
            f"{tariff_result['annual_base_price']:.4f} $/kWh | "
            f"Season: "
            f"{tariff_result['season']} | "
            f"Season factor: "
            f"{tariff_result['season_factor']:.2f} | "
            f"Off-Peak: "
            f"{tariff_result['off_peak_price']:.4f} | "
            f"Normal: "
            f"{tariff_result['normal_price']:.4f} | "
            f"Peak: "
            f"{tariff_result['peak_price']:.4f} $/kWh"
        )

    add_log(
        f"Representative Day: "
        f"{selected_date.date()} | "
        f"Type: {selected_type} | "
        f"Days represented: {selected_weight}"
    )

    day_df = df[df["Start Date"].dt.normalize() == selected_date].copy()

    if len(day_df) == 0:
        raise ValueError(f"No EV sessions found on {selected_date.date()}.")

    replace_sampling = len(day_df) < N

    df_sample = day_df.sample(
        n=N, replace=replace_sampling, random_state=42
    ).reset_index(drop=True)

    if replace_sampling:
        add_log(
            f"The representative day has {len(day_df)} real sessions. "
            f"Empirical bootstrap used for N={N}."
        )

    T_arr = df_sample["Start Date"].dt.hour.tolist()
    T_dep = df_sample["End Date"].dt.hour.tolist()
    E_net = df_sample["Energy (kWh)"].tolist()

    # ============================================================
    # HETEROGENEOUS EV CHARGING POWER
    #
    # P_max:
    #     nominal power of a station socket
    #
    # P_ev_max[n]:
    #     data-driven power limit of the n-th EV
    # ============================================================

    P_ev_max = derive_ev_charge_power_limits(
        df_sample=df_sample,
        station_socket_power_kw=P_max,
        heterogeneous_charging=heterogeneous_charging,
    )

    power_class_summary = {}

    for power_kw in sorted(set(P_ev_max)):

        power_class_summary[float(power_kw)] = P_ev_max.count(power_kw)

    add_log(
        "[EV CHARGING POWER] "
        f"Mode: "
        f"{'Heterogeneous' if heterogeneous_charging else 'Homogeneous'} | "
        f"Socket Rating: {P_max:.1f} kW | "
        f"EV power distribution: {power_class_summary}"
    )

    v2g_participation_pct = max(0.0, min(100.0, float(v2g_participation_pct)))

    if v2g_active:

        v2g_participant_count = int(round(N * v2g_participation_pct / 100.0))

        v2g_participant_count = max(0, min(N, v2g_participant_count))

        # Fixed seed for reproducible results
        rng = np.random.default_rng(42)

        if v2g_participant_count > 0:

            participant_indices = set(
                rng.choice(N, size=v2g_participant_count, replace=False).tolist()
            )

        else:

            participant_indices = set()

    else:

        v2g_participant_count = 0
        participant_indices = set()

    v2g_participant = [n in participant_indices for n in range(N)]

    # --- PHYSICAL FILTERING (DATA SANITY CHECK) ---
    C_bat, SoC_target, SoC_init = [], [], []
    for i in range(N):
        # Compute the hour difference and the active duration
        if T_arr[i] == T_dep[i]:
            T_dep[i] = (T_dep[i] + 1) % 24

        active_hours = 0
        curr = T_arr[i]
        while curr != T_dep[i]:
            active_hours += 1
            curr = (curr + 1) % 24

        # Physical feasibility check (maximum energy the charger can deliver)
        max_possible_energy = active_hours * P_ev_max[i] * CHARGE_EFFICIENCY

        if E_net[i] > max_possible_energy:
            # If the recorded energy is physically impossible, clip it to the maximum
            E_net[i] = max_possible_energy - 0.1

        # Size the battery so that the session fits within the SoC limits
        bat_cap = max(60.0, E_net[i] / 0.75)
        C_bat.append(bat_cap)

        target = 85.0
        init_val = target - (E_net[i] / bat_cap * 100)

        if init_val < 10.0:
            init_val = 10.0
            target = init_val + (E_net[i] / bat_cap * 100)

        SoC_init.append(init_val)
        SoC_target.append(target)

    active_hours_by_ev = []

    for n in range(N):

        hours = []

        curr = T_arr[n]

        while curr != T_dep[n]:

            hours.append(curr)

            curr = (curr + 1) % 24

        active_hours_by_ev.append(hours)

    hourly_connected_ev_count = [
        sum(1 for n in range(N) if t in active_hours_by_ev[n]) for t in range(24)
    ]

    peak_connected_ev_count = max(hourly_connected_ev_count)
    T = 24
    # Station investment costs are generated dynamically from L

    # Fixed station installation CAPEX component
    inv_cost = build_station_fixed_costs(L, station_fixed_cost)

    max_possible_capex = sum(inv_cost) + (
        L * max_sockets_per_station * charger_unit_cost
    )

    B_max = 0.60 * max_possible_capex

    v2g_sell_price = (
        [v2g_offpeak_sell_price] * 16
        + [v2g_peak_sell_price] * 5
        + [v2g_offpeak_sell_price] * 3
    )

    if v2g_active:

        v2g_price_eligible = [
            (v2g_sell_price[t] - deg_cost) >= v2g_min_net_incentive for t in range(24)
        ]

        v2g_eligible_hours = [t for t in range(24) if v2g_price_eligible[t]]

    else:

        # If V2G is disabled, the economic eligibility analysis
        # is not applied.
        v2g_price_eligible = [False for _ in range(24)]

        v2g_eligible_hours = []
    # --- 2. HYBRID LOOP (MASTER PROBLEM - CPLEX) ---
    iteration = 1
    is_physically_feasible = False
    lowest_voltage_recorded = 1.0
    final_min_voltage = 1.0
    final_oltc_tap_steps = [0] * 24
    final_oltc_tap_ratios = [1.0] * 24

    # ============================================================
    # SHUNT RESULTS
    # ============================================================

    final_shunt_steps = [{} for _ in range(24)]

    final_shunt_total_mvar = [0.0 for _ in range(24)]

    max_line_loading_pct = 0.0
    critical_line = None
    critical_line_hour = None

    max_transformer_loading_pct = 0.0
    max_transformer_s_mva = 0.0
    max_transformer_loading_hour = None

    if v2g_active:

        add_log(
            f"[V2G] Participation: "
            f"{v2g_participant_count}/{N} EV "
            f"(%{v2g_participation_pct:.1f}) | "
            f"Reserve SoC: %{v2g_reserve_soc:.1f} | "
            f"Economically eligible V2G hours: "
            f"{v2g_eligible_hours}"
        )

    else:

        add_log(
            "[V2G] Disabled | "
            "Participating EVs: 0 | "
            "Economic V2G eligibility analysis not applied."
        )

    voltage_calib_factor = 1.0
    loss_calib_factor = 1.0
    last_actual_voltage_deviation = None
    last_actual_technical_loss = None

    # ============================================================
    # GRID-AWARE PLANNING INPUTS (base load seen by CPLEX)
    #
    # headroom_kw[t]       : feeder-head active-power headroom
    # voltage_weight[t]    : relative base-grid voltage stress of hour t
    # base_head_power_kw[t]: base active power at the feeder head
    # ============================================================

    if grid_aware_planning:

        headroom_kw = compute_feeder_headroom_kw(
            base_grid_result=base_grid_result,
            transformer_smax_mva=transformer_smax_mva,
            base_mva=base_mva,
            margin_pct=headroom_margin_pct,
        )

        no_support_vmin = base_grid_no_support.get("hourly_min_voltage", [np.nan] * 24)

        voltage_drop = [
            max(0.0, 1.0 - float(v)) if v is not None and not np.isnan(v) else np.nan
            for v in no_support_vmin
        ]

        valid_drop = [d for d in voltage_drop if not np.isnan(d)]
        max_drop = max(valid_drop) if valid_drop else 0.0

        voltage_weight = [
            (d / max_drop) if (max_drop > 0 and not np.isnan(d)) else 1.0
            for d in voltage_drop
        ]

        base_head_power_kw = []

        for t in range(24):
            try:
                value = (
                    float(base_grid_result["hourly_total_active_load_kw"][t])
                    + float(base_grid_result["hourly_loss"][t]) * base_mva * 1000.0
                )
                if np.isnan(value):
                    value = 0.0
            except (KeyError, IndexError, TypeError, ValueError):
                value = 0.0
            base_head_power_kw.append(value)

        valid_headroom = [h for h in headroom_kw if h is not None]

        add_log(
            "[GRID-AWARE] Feeder-head headroom (kW): min "
            f"{min(valid_headroom) if valid_headroom else float('nan'):.1f} | "
            f"hours without base solution: {headroom_kw.count(None)} | "
            "voltage weights from no-support base grid"
        )

    else:

        headroom_kw = [None] * 24
        voltage_weight = [1.0] * 24
        base_head_power_kw = [0.0] * 24

    cplex_mdl = CplexModel(name="Master_CPLEX")
    # ============================================================
    # CPLEX COMPUTATION LIMITS
    # ============================================================

    if cplex_time_limit is not None:
        cplex_mdl.parameters.timelimit = float(cplex_time_limit)

    if mip_gap is not None:
        cplex_mdl.parameters.mip.tolerances.mipgap = float(mip_gap)

    y = cplex_mdl.binary_var_list(L, name="y")
    x = cplex_mdl.binary_var_matrix(keys1=range(N), keys2=range(L), name="x")
    # ============================================================
    # STATION SIZING DECISION VARIABLE
    #
    # K_socket[l] =
    # number of physical charging points / sockets at station l
    # ============================================================

    K_socket = cplex_mdl.integer_var_list(
        L, lb=0, ub=max_sockets_per_station, name="K_socket"
    )

    # ============================================================
    # NO EV STATION AT THE SLACK BUS
    # ============================================================

    cplex_mdl.add_constraint(y[slack_station_index] == 0)

    cplex_mdl.add_constraint(K_socket[slack_station_index] == 0)

    for n in range(N):

        cplex_mdl.add_constraint(x[n, slack_station_index] == 0)

    # ============================================================
    # OPTIONAL SITING RESTRICTION (location-sensitivity studies)
    #
    # allowed_station_buses: physical bus numbers where a station may
    # be built (e.g. one customer zone). None = all non-slack buses.
    # ============================================================

    if allowed_station_buses is not None:

        allowed_set = {int(bus) for bus in allowed_station_buses}

        if not (allowed_set & candidate_station_bus_set) - {slack_bus}:
            raise ValueError(
                "allowed_station_buses contains no valid candidate bus: "
                f"{sorted(allowed_set)}"
            )

        for l in range(L):

            if station_bus_by_index[l] not in allowed_set:

                cplex_mdl.add_constraint(y[l] == 0)
                cplex_mdl.add_constraint(K_socket[l] == 0)

    for l in range(L):

        # Closed station has 0 sockets
        cplex_mdl.add_constraint(K_socket[l] <= max_sockets_per_station * y[l])

        # Open station has at least 1 socket
        cplex_mdl.add_constraint(K_socket[l] >= y[l])

    P_ch = cplex_mdl.continuous_var_cube(
        keys1=range(N), keys2=range(L), keys3=range(T), lb=0, ub=P_max, name="P_ch"
    )

    P_net = cplex_mdl.continuous_var_matrix(
        keys1=range(L), keys2=range(T), lb=-P_max * N, ub=P_max * N, name="P_net"
    )

    if v2g_active:

        P_dis = cplex_mdl.continuous_var_cube(
            keys1=range(N), keys2=range(L), keys3=range(T), lb=0, ub=P_max, name="P_dis"
        )

        z_v2g = cplex_mdl.binary_var_matrix(
            keys1=range(N), keys2=range(T), name="z_v2g"
        )

    # SoC upper bound set to 100.0 as a safety margin
    SoC = cplex_mdl.continuous_var_matrix(
        keys1=range(N), keys2=range(T), lb=10.0, ub=100.0, name="SoC"
    )

    total_capex_expr = cplex_mdl.sum(
        inv_cost[l] * y[l] + charger_unit_cost * K_socket[l] for l in range(L)
    )

    cplex_mdl.add_constraint(total_capex_expr <= B_max)

    # ============================================================
    # COMMON STATION SIZING
    # ============================================================

    fixed_socket_map = {}

    if fixed_station_sockets is not None:

        fixed_socket_map = {
            int(bus): int(count) for (bus, count) in fixed_station_sockets.items()
        }

        for bus, count in fixed_socket_map.items():

            if bus not in candidate_station_bus_set or bus == slack_bus:

                raise ValueError(
                    f"Invalid sizing bus number: "
                    f"{bus} | "
                    f"Network: {network_name}"
                )

            if count < 0 or count > max_sockets_per_station:

                raise ValueError(f"Invalid socket count for " f"bus {bus}: {count}")

        for l in range(L):

            bus_number = station_bus_by_index[l]

            fixed_count = fixed_socket_map.get(bus_number, 0)

            cplex_mdl.add_constraint(K_socket[l] == fixed_count)
    for n in range(N):
        cplex_mdl.add_constraint(cplex_mdl.sum(x[n, l] for l in range(L)) == 1)
        for l in range(L):
            cplex_mdl.add_constraint(x[n, l] <= y[l])

        active_hours = active_hours_by_ev[n]

        for t in range(T):

            if t not in active_hours:

                for l in range(L):
                    cplex_mdl.add_constraint(P_ch[n, l, t] == 0)

                    if v2g_active:
                        cplex_mdl.add_constraint(P_dis[n, l, t] == 0)

                if v2g_active:
                    cplex_mdl.add_constraint(z_v2g[n, t] == 0)

                continue

            for l in range(L):
                cplex_mdl.add_constraint(P_ch[n, l, t] <= x[n, l] * P_ev_max[n])

                if v2g_active:
                    cplex_mdl.add_constraint(P_dis[n, l, t] <= x[n, l] * P_ev_max[n])

            if v2g_active:

                total_ch_mode = cplex_mdl.sum(P_ch[n, l, t] for l in range(L))

                total_dis_mode = cplex_mdl.sum(P_dis[n, l, t] for l in range(L))

                # ----------------------------------------------------
                # z = 0 -> charging allowed, discharging forbidden
                # z = 1 -> discharging allowed, charging forbidden
                # ----------------------------------------------------

                cplex_mdl.add_constraint(
                    total_ch_mode <= P_ev_max[n] * (1 - z_v2g[n, t])
                )

                cplex_mdl.add_constraint(total_dis_mode <= P_ev_max[n] * z_v2g[n, t])

                # ----------------------------------------------------
                # EV OWNER DOES NOT JOIN THE V2G PROGRAM
                # ----------------------------------------------------

                if not v2g_participant[n]:
                    cplex_mdl.add_constraint(z_v2g[n, t] == 0)

                # ----------------------------------------------------
                # SELL PRICE IS NOT ECONOMIC
                # ----------------------------------------------------

                elif not v2g_price_eligible[t]:
                    cplex_mdl.add_constraint(z_v2g[n, t] == 0)

                # ----------------------------------------------------
                # V2G IS ALLOWED
                # ----------------------------------------------------

                else:

                    M_SOC = 100.0

                    next_t_mode = (t + 1) % T

                    # Reserve SoC BEFORE discharging starts
                    cplex_mdl.add_constraint(
                        SoC[n, t] >= v2g_reserve_soc - M_SOC * (1 - z_v2g[n, t])
                    )

                    # SoC cannot drop below the reserve AFTER discharging
                    cplex_mdl.add_constraint(
                        SoC[n, next_t_mode]
                        >= v2g_reserve_soc - M_SOC * (1 - z_v2g[n, t])
                    )

        cplex_mdl.add_constraint(SoC[n, T_arr[n]] == SoC_init[n])
        for t in active_hours:
            next_t = (t + 1) % 24
            total_ch_t = cplex_mdl.sum(P_ch[n, l, t] for l in range(L))
            if v2g_active:
                total_dis_t = cplex_mdl.sum(P_dis[n, l, t] for l in range(L))
                cplex_mdl.add_constraint(
                    SoC[n, next_t]
                    == SoC[n, t]
                    + (total_ch_t * CHARGE_EFFICIENCY / C_bat[n]) * 100
                    - (total_dis_t / (CHARGE_EFFICIENCY * C_bat[n])) * 100
                )
            else:
                cplex_mdl.add_constraint(
                    SoC[n, next_t]
                    == SoC[n, t] + (total_ch_t * CHARGE_EFFICIENCY / C_bat[n]) * 100
                )
        cplex_mdl.add_constraint(SoC[n, T_dep[n]] >= SoC_target[n])

        # Optional upper bound: the vehicle leaves with (almost) exactly the
        # requested energy. Prevents artificial over-charging when the
        # objective rewards purchased energy (gamma_econ < 0).
        if soc_target_tolerance is not None:
            cplex_mdl.add_constraint(
                SoC[n, T_dep[n]]
                <= min(100.0, SoC_target[n] + float(soc_target_tolerance))
            )

    # ============================================================
    # PHYSICAL SOCKET OCCUPANCY
    #
    # The number of vehicles connected to a station in an hour
    # cannot exceed the installed socket count.
    # ============================================================

    for l in range(L):

        for t in range(T):

            connected_at_station = cplex_mdl.sum(
                x[n, l] for n in range(N) if t in active_hours_by_ev[n]
            )

            cplex_mdl.add_constraint(connected_at_station <= K_socket[l])

    # ============================================================
    # OPTIMIZED STATION POWER CAPACITY
    #
    # Station Capacity:
    # S_l = K_socket[l] * P_max
    # ============================================================

    for l in range(L):

        for t in range(T):

            if v2g_active:

                # Some EVs at a station may charge while others
                # discharge, so the gross throughput is limited
                # instead of the net power.
                station_gross_power = cplex_mdl.sum(
                    P_ch[n, l, t] + P_dis[n, l, t] for n in range(N)
                )

                cplex_mdl.add_constraint(station_gross_power <= K_socket[l] * P_max)

            else:

                cplex_mdl.add_constraint(
                    cplex_mdl.sum(P_ch[n, l, t] for n in range(N))
                    <= K_socket[l] * P_max
                )
    for l in range(L):
        for t in range(T):
            if v2g_active:
                cplex_mdl.add_constraint(
                    P_net[l, t]
                    == cplex_mdl.sum(P_ch[n, l, t] - P_dis[n, l, t] for n in range(N))
                )
            else:
                cplex_mdl.add_constraint(
                    P_net[l, t] == cplex_mdl.sum(P_ch[n, l, t] for n in range(N))
                )

    # ============================================================
    # GRID-AWARE: FEEDER-HEAD THERMAL HEADROOM
    #
    # All EV power flows through the feeder head (branch 1-2 and the
    # substation transformer), which is the most loaded element.
    # ============================================================

    # The constraint is soft: on extreme days the base load alone can use
    # almost all of the rating, while connected EVs must still receive
    # their energy. Exceeding the estimated headroom is allowed at a high
    # penalty; the exact thermal limits are enforced by the SCIP
    # validation.
    headroom_slack = {}

    if grid_aware_planning:

        for t in range(T):

            if headroom_kw[t] is None:
                continue

            headroom_slack[t] = cplex_mdl.continuous_var(
                lb=0.0, name=f"headroom_slack_{t}"
            )

            cplex_mdl.add_constraint(
                cplex_mdl.sum(P_net[l, t] for l in range(L))
                <= headroom_kw[t] + headroom_slack[t],
                ctname=f"feeder_headroom_{t}",
            )

    headroom_slack_sum = cplex_mdl.sum(headroom_slack.values()) if headroom_slack else 0

    investment_cost = total_capex_expr

    charging_cost = cplex_mdl.sum(
        P_ch[n, l, t] * electricity_price[t]
        for n in range(N)
        for l in range(L)
        for t in range(T)
    )

    if v2g_active:
        discharging_revenue = cplex_mdl.sum(
            P_dis[n, l, t] * v2g_sell_price[t]
            for n in range(N)
            for l in range(L)
            for t in range(T)
        )
        degradation_cost = cplex_mdl.sum(
            P_dis[n, l, t] * deg_cost
            for n in range(N)
            for l in range(L)
            for t in range(T)
        )
    else:
        discharging_revenue = 0
        degradation_cost = 0

    F_user_raw = charging_cost - discharging_revenue + degradation_cost
    sales_revenue_raw = charging_cost - discharging_revenue
    # ------------------------------------------------------------
    # NETWORK SURROGATES
    #
    # Legacy (grid_aware_planning=False):
    #   F_V = sum R_l P_net        (time-independent)
    #   F_L = sum R_l P_net^2
    #
    # Grid-aware:
    #   F_V = sum w_t R_l P_net                  (w_t: base voltage stress)
    #   F_L = sum R_l (P_net^2 + 2 P_base,t P_net)  (incremental loss with
    #                                                base flow cross term)
    # ------------------------------------------------------------

    voltage_dev_surrogate_raw = cplex_mdl.sum(
        voltage_weight[t] * P_net[l, t] * path_resistance[station_bus_by_index[l]]
        for l in range(L)
        for t in range(T)
    )

    loss_surrogate_raw = cplex_mdl.sum(
        path_resistance[station_bus_by_index[l]]
        * (P_net[l, t] * P_net[l, t] + 2.0 * base_head_power_kw[t] * P_net[l, t])
        for l in range(L)
        for t in range(T)
    )

    EPS = 1e-6

    max_market_price = max(
        max(electricity_price), v2g_peak_sell_price, v2g_offpeak_sell_price
    )

    baseline_user = max(N * P_max * T * max_market_price, EPS)

    baseline_revenue = baseline_user

    max_path_r = max(path_resistance.values()) if path_resistance else EPS
    baseline_voltage = max(N * P_max * T * max_path_r, EPS)
    baseline_loss = max(
        (N * P_max) * (N * P_max + 2.0 * max(base_head_power_kw)) * T * max_path_r, EPS
    )
    F_user_norm = F_user_raw / baseline_user
    sales_revenue_norm = sales_revenue_raw / baseline_revenue
    voltage_dev_norm = voltage_dev_surrogate_raw / baseline_voltage
    loss_norm = loss_surrogate_raw / baseline_loss

    # -sales_revenue_norm: DSO net revenue is a BENEFIT, so it enters the minimization with a minus sign
    F_dso_norm = (
        (w_revenue * (-sales_revenue_norm))
        + (w_voltage * voltage_dev_norm)
        + (w_loss * loss_norm)
    )

    # Investment (siting/sizing CAPEX) cost is kept separately with a small fixed weight (w_capex).
    # It is neither DSO sales revenue nor EV payment but a separate siting/sizing cost.
    baseline_investment = max(B_max, EPS)
    w_capex = 0.1
    investment_norm = investment_cost / baseline_investment

    # Penalty of the soft feeder-headroom constraint (dominates the other
    # normalized terms, so the headroom is exceeded only if unavoidable).
    HEADROOM_PENALTY = 10.0
    headroom_penalty_norm = HEADROOM_PENALTY * headroom_slack_sum / max(N * P_max, EPS)

    total_objective = (
        (w_user * F_user_norm)
        + (w_dso * F_dso_norm)
        + (w_capex * investment_norm)
        + headroom_penalty_norm
    )
    # ============================================================
    # CPLEX OBJECTIVE MODE
    # ============================================================

    if cplex_objective_mode == "feasibility":

        cplex_mdl.parameters.emphasis.mip = 1
        cplex_mdl.parameters.mip.limits.solutions = 1
        cplex_mdl.minimize(0)

    elif cplex_objective_mode == "min_capex":

        cplex_mdl.parameters.emphasis.mip = 1

        cplex_mdl.minimize(total_capex_expr)

    else:

        cplex_mdl.minimize(total_objective)

    cplex_sol = None

    while iteration <= max_iterations and not is_physically_feasible:
        iteration_min_voltage = 1.0
        add_log(f"[ITERATION {iteration}] Solving CPLEX...")
        cplex_sol = cplex_mdl.solve(log_output=False)

        # ============================================================
        # CPLEX SOLVE STATUS
        # ============================================================

        cplex_solve_status = str(cplex_mdl.solve_details.status)

        cplex_solve_status_lower = cplex_solve_status.lower()

        cplex_has_solution = cplex_sol is not None

        cplex_time_limit_reached = "time limit" in cplex_solve_status_lower

        cplex_proven_infeasible = (
            "infeasible" in cplex_solve_status_lower
        ) and not cplex_has_solution

        if not cplex_sol:
            add_log("CPLEX found no solution (Infeasible)!")
            break

        if v2g_active:
            hourly_loads = [
                sum(
                    P_ch[n, l, t].solution_value - P_dis[n, l, t].solution_value
                    for n in range(N)
                    for l in range(L)
                )
                for t in range(T)
            ]
        else:
            hourly_loads = [
                sum(P_ch[n, l, t].solution_value for n in range(N) for l in range(L))
                for t in range(T)
            ]

        if not physical_validation:

            add_log(
                "Long-term siting screening: "
                "SCIP physical validation skipped at this stage."
            )

            is_physically_feasible = True
            break

        if physical_validation:
            candidate_hours = list(range(24))
        else:
            candidate_hours = list(np.argsort(hourly_loads)[::-1][:3])
        add_log(
            f"SCIP validation (checked hours: {[f'{h}:00' for h in candidate_hours]})..."
        )

        grid_multiplier = 0.5 if strong_grid else 1.0
        lines = [
            (u, v, r * grid_multiplier, x_line * grid_multiplier)
            for (u, v, r, x_line) in raw_lines
        ]
        violation_found = False
        scip_validation_failed = False

        for check_t in candidate_hours:
            base_hour_min_voltage = base_grid_result["hourly_min_voltage"][check_t]

            base_hour_already_unsafe = (
                not np.isnan(base_hour_min_voltage) and base_hour_min_voltage < 0.955
            )
            P_EV = {}
            for l in range(L):

                bus_number = station_bus_by_index[l]

                if v2g_active:

                    ev_power_kw = sum(
                        P_ch[n, l, check_t].solution_value
                        - P_dis[n, l, check_t].solution_value
                        for n in range(N)
                    )

                else:

                    ev_power_kw = sum(
                        P_ch[n, l, check_t].solution_value for n in range(N)
                    )

                P_EV[bus_number] = ev_power_kw / 1000.0 / base_mva
            P_load, Q_load = {}, {}

            P_load, Q_load = build_bus_loads(
                bus_data=bus_data,
                hour=check_t,
                load_profiles=load_profiles,
                network_key=network_key,
            )

            scip_mdl = ScipModel("SCIP_Physical_Check")
            scip_mdl.hideOutput(True)
            v, p, q, I_sq = {}, {}, {}, {}

            # Bus 1 is the slack bus (substation transformer).
            for i in bus_ids:

                if i == 1:

                    if oltc_active:

                        v[i] = scip_mdl.addVar(
                            name="v_1",
                            vtype="C",
                            lb=OLTC_MIN_RATIO**2,
                            ub=OLTC_MAX_RATIO**2,
                        )

                    else:

                        v[i] = scip_mdl.addVar(name="v_1", vtype="C", lb=1.0, ub=1.0)

                else:

                    v[i] = scip_mdl.addVar(name=f"v_{i}", vtype="C", lb=0.25, ub=1.50)

            # ============================================================
            # OLTC CONTROL
            # ============================================================

            oltc = add_oltc_control(scip_mdl, v, oltc_active)
            # ============================================================
            # SHUNT CAPACITOR
            # EV + GRID PHYSICAL VALIDATION
            # ============================================================

            shunt = add_shunt_capacitor_control(
                scip_mdl=scip_mdl,
                shunt_active=shunt_active,
                candidate_buses=shunt_candidate_buses,
                shunt_step_mvar=shunt_step_mvar,
                shunt_max_steps=shunt_max_steps,
                valid_bus_ids=bus_ids,
                base_mva=base_mva,
            )

            if shunt_active and not oltc_active:

                add_voltage_security_limits(scip_mdl, v)

            for i, j, r, x_line in lines:

                p[i, j] = scip_mdl.addVar(vtype="C", lb=None)

                q[i, j] = scip_mdl.addVar(vtype="C", lb=None)

                I_sq[i, j] = scip_mdl.addVar(vtype="C", lb=0.0)

            for i, j, r, x_line in lines:

                out_p = sum(p[j, k] for (u, k, _, _) in lines if u == j)

                out_q = sum(q[j, k] for (u, k, _, _) in lines if u == j)

                scip_mdl.addCons(
                    p[i, j] - out_p == P_load[j] + P_EV.get(j, 0.0) + r * I_sq[i, j]
                )

                q_cap_j = shunt["q_pu"].get(j, 0.0)

                scip_mdl.addCons(
                    q[i, j] - out_q == Q_load[j] - q_cap_j + x_line * I_sq[i, j]
                )

                scip_mdl.addCons(
                    q[i, j] - out_q == Q_load[j] - q_cap_j + x_line * I_sq[i, j]
                )

                scip_mdl.addCons(
                    v[j]
                    == v[i]
                    - 2 * (r * p[i, j] + x_line * q[i, j])
                    + (r**2 + x_line**2) * I_sq[i, j]
                )

                scip_mdl.addCons(I_sq[i, j] * v[i] >= p[i, j] ** 2 + q[i, j] ** 2)

                smax_pu = line_smax[(i, j)] / base_mva

                scip_mdl.addCons(p[i, j] ** 2 + q[i, j] ** 2 <= smax_pu**2)

            # ============================================================
            # MAIN TRANSFORMER / SUBSTATION LIMIT
            # ============================================================

            slack_p = quicksum(p[i, j] for (i, j, _, _) in lines if i == slack_bus)

            slack_q = quicksum(q[i, j] for (i, j, _, _) in lines if i == slack_bus)

            transformer_smax_pu = transformer_smax_mva / base_mva

            scip_mdl.addCons(slack_p**2 + slack_q**2 <= transformer_smax_pu**2)

            loss_expr = quicksum(r * I_sq[i, j] for (i, j, r, _) in lines)

            if oltc_active and shunt_active:

                oltc_effort = oltc["tap_abs"] / max(
                    abs(OLTC_MIN_STEP), abs(OLTC_MAX_STEP)
                )

                shunt_denominator = max(len(shunt_candidate_buses) * shunt_max_steps, 1)

                shunt_effort = shunt["total_step_expr"] / shunt_denominator

                scip_mdl.setObjective(
                    oltc_effort + shunt_effort + 1e-3 * loss_expr, "minimize"
                )

            elif oltc_active:

                scip_mdl.setObjective(10.0 * oltc["tap_abs"] + loss_expr, "minimize")

            elif shunt_active:

                shunt_denominator = max(len(shunt_candidate_buses) * shunt_max_steps, 1)

                shunt_effort = shunt["total_step_expr"] / shunt_denominator

                scip_mdl.setObjective(shunt_effort + 1e-3 * loss_expr, "minimize")

            else:

                scip_mdl.setObjective(loss_expr, "minimize")

            scip_mdl.optimize()

            if scip_mdl.getStatus() != "optimal":

                scip_validation_failed = True

                add_log(
                    f"SCIP physical validation failed! "
                    f"Hour: {check_t}:00 | "
                    f"SCIP Status: {scip_mdl.getStatus()}"
                )

                break

            # ============================================================
            # LINE THERMAL LOADING
            # ============================================================

            line_loading_pct = {}

            for i, j, r, x_line in lines:

                p_val = scip_mdl.getVal(p[i, j])

                q_val = scip_mdl.getVal(q[i, j])

                s_val_pu = (p_val**2 + q_val**2) ** 0.5

                smax_pu = line_smax[(i, j)] / BASE_MVA

                line_loading_pct[(i, j)] = s_val_pu / smax_pu * 100.0

            # ------------------------------------------------------------
            # MOST LOADED LINE IN THIS HOUR
            # ------------------------------------------------------------

            current_critical_line = max(line_loading_pct, key=line_loading_pct.get)

            current_max_line_loading = line_loading_pct[current_critical_line]

            # ------------------------------------------------------------
            # KEEP THE WORST VALUE OVER ALL 24 HOURS
            # ------------------------------------------------------------

            if current_max_line_loading > max_line_loading_pct:

                max_line_loading_pct = current_max_line_loading

                critical_line = current_critical_line

                critical_line_hour = check_t

                # ============================================================
                # MAIN TRANSFORMER / SUBSTATION LOADING
                # ============================================================

                slack_p_value = sum(
                    scip_mdl.getVal(p[i, j]) for (i, j, _, _) in lines if i == 1
                )

                slack_q_value = sum(
                    scip_mdl.getVal(q[i, j]) for (i, j, _, _) in lines if i == 1
                )

                # Apparent power [MVA]
                transformer_s_mva = (
                    slack_p_value**2 + slack_q_value**2
                ) ** 0.5 * BASE_MVA

                transformer_loading_pct = (
                    transformer_s_mva / transformer_smax_mva * 100.0
                )

                if transformer_loading_pct > max_transformer_loading_pct:

                    max_transformer_loading_pct = transformer_loading_pct

                    max_transformer_s_mva = transformer_s_mva

                    max_transformer_loading_hour = check_t

                    add_log(
                        f"[THERMAL - Hour {check_t:02d}:00] "
                        f"Most loaded line: "
                        f"{current_critical_line[0]}-"
                        f"{current_critical_line[1]} | "
                        f"Line loading: "
                        f"%{current_max_line_loading:.2f} | "
                        f"Transformer: "
                        f"{transformer_s_mva:.3f} / "
                        f"{transformer_smax_mva:.3f} MVA "
                        f"(%{transformer_loading_pct:.2f})"
                    )

            # ============================================================
            # OLTC RESULT FOR THIS HOUR
            # ============================================================

            if oltc_active:

                tap_step_value = int(round(scip_mdl.getVal(oltc["tap_step"])))

                tap_ratio_value = 1.0 + OLTC_STEP_SIZE * tap_step_value

            else:

                tap_step_value = 0
                tap_ratio_value = 1.0

            final_oltc_tap_steps[check_t] = tap_step_value

            final_oltc_tap_ratios[check_t] = tap_ratio_value

            # ============================================================
            # HOURLY SHUNT RESULT
            # ============================================================

            if shunt_active:

                current_shunt_steps = {}

                for bus in shunt_candidate_buses:

                    current_step = int(round(scip_mdl.getVal(shunt["step_vars"][bus])))

                    current_shunt_steps[bus] = current_step

                current_shunt_mvar = sum(
                    step * shunt_step_mvar for step in current_shunt_steps.values()
                )

            else:
                current_shunt_steps = {}

                current_shunt_mvar = 0.0

            final_shunt_steps[check_t] = current_shunt_steps

            final_shunt_total_mvar[check_t] = current_shunt_mvar

            if oltc_active:
                add_log(
                    f"[OLTC - Hour {check_t}:00] "
                    f"Tap step: "
                    f"{tap_step_value:+d} | "
                    f"Tap Ratio: "
                    f"{tap_ratio_value:.4f}"
                )

            # ============================================================
            # ACTUAL PHYSICAL VALUES (from SCIP)
            # ------------------------------------------------------------
            # These two values are the ACTUAL counterparts of the surrogates
            # (voltage_dev_surrogate_raw, loss_surrogate_raw) in the CPLEX objective.
            # They are NOT only reported. They also update the surrogate
            # calibration factors for the next CPLEX iteration.
            # ============================================================
            actual_technical_loss_t = sum(
                r * scip_mdl.getVal(I_sq[i, j]) for (i, j, r, _) in lines
            )
            actual_voltage_deviation_t = sum(
                (max(scip_mdl.getVal(v[i]), 0.0) ** 0.5 - 1.0) ** 2 for i in bus_ids
            )
            last_actual_technical_loss = actual_technical_loss_t
            last_actual_voltage_deviation = actual_voltage_deviation_t
            add_log(
                f"[Physical measurement - Hour {check_t}:00] Actual technical loss (SCIP, sum r*I^2) = "
                f"{actual_technical_loss_t:.6f} | Actual voltage deviation (sum (V-1)^2) = "
                f"{actual_voltage_deviation_t:.6f}"
            )

            # ============================================================
            # VOLTAGE CHECK OF ALL NETWORK BUSES
            # ============================================================

            for i in bus_ids:

                voltage_pu = max(scip_mdl.getVal(v[i]), 0.0) ** 0.5

                # Minimum voltage of this iteration
                iteration_min_voltage = min(iteration_min_voltage, voltage_pu)

                # Lowest voltage seen over the whole algorithm
                lowest_voltage_recorded = min(lowest_voltage_recorded, voltage_pu)

                if voltage_pu < 0.955:
                    add_log(
                        f"VIOLATION: bus {i} voltage "
                        f"{voltage_pu:.4f} pu "
                        f"(hour {check_t}:00). "
                        f"Base grid hourly minimum: "
                        f"{base_hour_min_voltage:.4f} pu."
                    )

                    if base_hour_already_unsafe:
                        add_log(
                            f"[BASE GRID VIOLATION] At hour {check_t}:00 "
                            f"the grid is already at "
                            f"{base_hour_min_voltage:.4f} pu without EVs. "
                            f"No EV cut added for this violation."
                        )

                        continue

                    violation_found = True
                    severity_ratio = max(0.5, min(0.95, voltage_pu / 0.955))

                    # ====================================================
                    # VIOLATION AT A CANDIDATE STATION BUS
                    # Local cut
                    # ====================================================

                    if i in station_index_by_bus and i != slack_bus:
                        station_l = station_index_by_bus[i]

                        if v2g_active:

                            current_net_load = sum(
                                P_ch[n, station_l, check_t].solution_value
                                - P_dis[n, station_l, check_t].solution_value
                                for n in range(N)
                            )

                            if current_net_load > 0:

                                cplex_mdl.add_constraint(
                                    cplex_mdl.sum(
                                        P_ch[n, station_l, check_t]
                                        - P_dis[n, station_l, check_t]
                                        for n in range(N)
                                    )
                                    <= current_net_load * severity_ratio
                                )

                        else:

                            current_load = sum(
                                P_ch[n, station_l, check_t].solution_value
                                for n in range(N)
                            )

                            if current_load > 0:

                                cplex_mdl.add_constraint(
                                    cplex_mdl.sum(
                                        P_ch[n, station_l, check_t] for n in range(N)
                                    )
                                    <= current_load * severity_ratio
                                )

                    # ====================================================
                    # VIOLATION AT A BUS BEYOND L
                    #
                    # That bus has no direct EV decision variable.
                    # The cut is therefore applied to the hourly total EV load.
                    # ====================================================

                    else:

                        if v2g_active:

                            current_total_net = sum(
                                P_ch[n, l, check_t].solution_value
                                - P_dis[n, l, check_t].solution_value
                                for n in range(N)
                                for l in range(L)
                            )

                            if current_total_net > 0:

                                cplex_mdl.add_constraint(
                                    cplex_mdl.sum(
                                        P_ch[n, l, check_t] - P_dis[n, l, check_t]
                                        for n in range(N)
                                        for l in range(L)
                                    )
                                    <= current_total_net * severity_ratio
                                )

                        else:

                            current_total_load = sum(
                                P_ch[n, l, check_t].solution_value
                                for n in range(N)
                                for l in range(L)
                            )

                            if current_total_load > 0:

                                cplex_mdl.add_constraint(
                                    cplex_mdl.sum(
                                        P_ch[n, l, check_t]
                                        for n in range(N)
                                        for l in range(L)
                                    )
                                    <= current_total_load * severity_ratio
                                )

        if scip_validation_failed:

            final_min_voltage = iteration_min_voltage

            is_physically_feasible = False

            add_log(
                "Physical solution not confirmed because "
                "SCIP could not validate all "
                "required hours."
            )

            break

        final_min_voltage = iteration_min_voltage
        if (
            last_actual_technical_loss is not None
            and last_actual_voltage_deviation is not None
        ):
            surrogate_loss_value = (
                loss_surrogate_raw.solution_value if cplex_sol else None
            )
            surrogate_voltage_value = (
                voltage_dev_surrogate_raw.solution_value if cplex_sol else None
            )

            if surrogate_loss_value and surrogate_loss_value > 1e-9:
                new_loss_calib = last_actual_technical_loss / surrogate_loss_value
                # The calibration ratio is clipped to avoid sudden jumps
                new_loss_calib = max(0.1, min(10.0, new_loss_calib))
                loss_calib_factor = new_loss_calib

            if surrogate_voltage_value and surrogate_voltage_value > 1e-9:
                new_voltage_calib = (
                    last_actual_voltage_deviation / surrogate_voltage_value
                )
                new_voltage_calib = max(0.1, min(10.0, new_voltage_calib))
                voltage_calib_factor = new_voltage_calib

            add_log(
                f"[Calibration] loss_calib_factor={loss_calib_factor:.4f}, "
                f"voltage_calib_factor={voltage_calib_factor:.4f} updated. "
                f"The objective will be rebuilt with these factors in the next CPLEX iteration."
            )

            # The objective is REBUILT with the updated calibration factors.
            # (The surrogate expression still depends on the CPLEX variables,
            # only the scale factor changes.)
            F_dso_norm_calibrated = (
                (w_revenue * (-sales_revenue_norm))
                + (w_voltage * voltage_calib_factor * voltage_dev_norm)
                + (w_loss * loss_calib_factor * loss_norm)
            )
            total_objective_calibrated = (
                (w_user * F_user_norm)
                + (w_dso * F_dso_norm_calibrated)
                + (w_capex * investment_norm)
                + headroom_penalty_norm
            )
            cplex_mdl.minimize(total_objective_calibrated)

        if violation_found:
            iteration += 1
        else:
            add_log("Confirmed! Hybrid optimum found.")
            is_physically_feasible = True

    solve_time = time.time() - start_time

    # Uncoordinated (dumb) charging calculation
    dumb_hourly_loads, dumb_total_cost = [0.0] * T, 0.0
    for n in range(N):
        # Grid energy needed to deliver E_net to the battery. With
        # dumb_efficiency_consistent=True the benchmark buys the same
        # conversion losses as the optimized schedule (SoC dynamics).
        req_energy = (
            E_net[n] / CHARGE_EFFICIENCY if dumb_efficiency_consistent else E_net[n]
        )
        t = T_arr[n]
        while req_energy > 1e-9:
            charge_amt = min(P_ev_max[n], req_energy)
            dumb_hourly_loads[t] += charge_amt
            dumb_total_cost += charge_amt * electricity_price[t]
            req_energy -= charge_amt
            t = (t + 1) % 24

    smart_opex_cost = 0.0
    smart_hourly_loads = []
    hourly_ev_bus_power_kw = [{} for _ in range(T)]

    if cplex_sol:
        if v2g_active:
            smart_hourly_loads = [
                sum(
                    P_ch[n, l, t].solution_value - P_dis[n, l, t].solution_value
                    for n in range(N)
                    for l in range(L)
                )
                for t in range(T)
            ]
            c_cost = sum(
                P_ch[n, l, t].solution_value * electricity_price[t]
                for n in range(N)
                for l in range(L)
                for t in range(T)
            )
            d_rev = sum(
                P_dis[n, l, t].solution_value * v2g_sell_price[t]
                for n in range(N)
                for l in range(L)
                for t in range(T)
            )
            deg_cost_total = sum(
                P_dis[n, l, t].solution_value * deg_cost
                for n in range(N)
                for l in range(L)
                for t in range(T)
            )
            smart_opex_cost = c_cost - d_rev + deg_cost_total
        else:
            smart_hourly_loads = [
                sum(P_ch[n, l, t].solution_value for n in range(N) for l in range(L))
                for t in range(T)
            ]
            smart_opex_cost = sum(
                P_ch[n, l, t].solution_value * electricity_price[t]
                for n in range(N)
                for l in range(L)
                for t in range(T)
            )

    v2g_discharge_energy_kwh = 0.0
    v2g_revenue_total = 0.0
    v2g_degradation_total = 0.0
    v2g_net_reward = 0.0

    if cplex_sol and v2g_active:

        v2g_discharge_energy_kwh = sum(
            P_dis[n, l, t].solution_value
            for n in range(N)
            for l in range(L)
            for t in range(T)
        )

        v2g_revenue_total = sum(
            P_dis[n, l, t].solution_value * v2g_sell_price[t]
            for n in range(N)
            for l in range(L)
            for t in range(T)
        )

        v2g_degradation_total = v2g_discharge_energy_kwh * deg_cost

        # This value is not the charging cost,
        # only V2G revenue minus battery degradation.
        v2g_net_reward = v2g_revenue_total - v2g_degradation_total

    tasarruf = (
        ((dumb_total_cost - smart_opex_cost) / dumb_total_cost) * 100
        if dumb_total_cost > 0
        else 0
    )

    selected_stations = []

    station_socket_counts = {}
    station_capacities_kw = {}

    total_installed_sockets = 0
    total_installed_station_capacity_kw = 0.0

    # ============================================================
    # Return fields must stay defined even if CPLEX is infeasible.
    # ============================================================

    minimum_required_station_socket_counts = {}

    minimum_required_total_sockets = 0

    if cplex_sol:

        selected_stations = [
            station_bus_by_index[l] for l in range(L) if (y[l].solution_value > 0.5)
        ]

        for l in range(L):

            socket_count = int(round(K_socket[l].solution_value))

            if socket_count > 0:

                bus_number = station_bus_by_index[l]
                bus = station_bus_by_index[l]

                station_socket_counts[bus_number] = socket_count

                # ============================================================
                # HOUR x BUS NET EV POWER
                #
                # + value = power drawn from the grid
                # - value = power fed to the grid by V2G
                # ============================================================

                for t in range(T):

                    for l in range(L):

                        if v2g_active:

                            ev_power_kw = sum(
                                P_ch[n, l, t].solution_value
                                - P_dis[n, l, t].solution_value
                                for n in range(N)
                            )

                        else:

                            ev_power_kw = sum(
                                P_ch[n, l, t].solution_value for n in range(N)
                            )

                        hourly_ev_bus_power_kw[t][station_bus_by_index[l]] = float(
                            ev_power_kw
                        )

                station_capacities_kw[bus_number] = socket_count * P_max

        total_installed_sockets = sum(station_socket_counts.values())

        if cplex_sol is not None:

            for l in range(L):

                assigned_evs = [n for n in range(N) if (x[n, l].solution_value > 0.5)]

                if len(assigned_evs) == 0:
                    continue

                station_peak_connected = 0

                for t in range(T):

                    connected_count = sum(
                        1 for n in assigned_evs if t in active_hours_by_ev[n]
                    )

                    station_peak_connected = max(
                        station_peak_connected, connected_count
                    )

                if station_peak_connected > 0:

                    bus = station_bus_by_index[l]

                    minimum_required_station_socket_counts[bus] = station_peak_connected

            minimum_required_total_sockets = sum(
                minimum_required_station_socket_counts.values()
            )

        # ------------------------------------------------------------
        # SANITY CHECK
        #
        # Each EV can be assigned to only one station, so the
        # assignment-based minimum total socket count cannot
        # exceed N.
        # ------------------------------------------------------------

        if minimum_required_total_sockets > N:

            raise RuntimeError(
                "Assignment-based minimum socket count "
                f"exceeds N: "
                f"{minimum_required_total_sockets} > {N}"
            )

        total_installed_station_capacity_kw = sum(station_capacities_kw.values())

    oltc_operation_count = 0

    for t in range(1, 24):

        if final_oltc_tap_steps[t] != final_oltc_tap_steps[t - 1]:
            oltc_operation_count += 1

    oltc_max_abs_tap_step = max(abs(step) for step in final_oltc_tap_steps)

    oltc_active_hour_count = sum(1 for step in final_oltc_tap_steps if step != 0)

    shunt_operation_count = 0

    if shunt_active:

        for bus in shunt_candidate_buses:

            previous_step = None

            for hour in range(24):

                current_step = final_shunt_steps[hour].get(bus, 0)

                if previous_step is not None and current_step != previous_step:

                    shunt_operation_count += 1

                previous_step = current_step

    max_shunt_total_mvar = max(final_shunt_total_mvar, default=0.0)

    shunt_active_hour_count = sum(1 for value in final_shunt_total_mvar if value > 1e-9)

    # ============================================================
    # OPERATIONAL vs PHYSICAL FEASIBILITY
    # ============================================================

    solver_feasible = cplex_sol is not None

    if not physical_validation:
        physical_feasible = solver_feasible

    else:

        physical_feasible = (
            solver_feasible
            and is_physically_feasible
            and final_min_voltage >= VOLTAGE_MIN_PU - 1e-6
            and max_line_loading_pct <= 100.0 + 1e-6
            and max_transformer_loading_pct <= 100.0 + 1e-6
        )

    return {
        "N": N,
        "dumb_cost": dumb_total_cost,
        "smart_cost": smart_opex_cost,
        "tasarruf": tasarruf,
        "iteration": (iteration if is_physically_feasible else max_iterations),
        # Worst value over all representative days
        "min_voltage": final_min_voltage,
        "worst_voltage_seen": lowest_voltage_recorded,
        "base_grid_min_voltage": base_grid_result["min_voltage"],
        "base_grid_critical_hour": base_grid_result["critical_hour"],
        "voltage_impact_ev": final_min_voltage - base_grid_result["min_voltage"],
        "status": (
            "Screening"
            if not physical_validation and cplex_sol
            else (
                "Çözümsüz"
                if cplex_sol is None
                else (
                    "Base Grid Limit Aşıldı"
                    if base_grid_result["min_voltage"] < 0.955
                    else ("Limit Aşıldı" if final_min_voltage < 0.955 else "Güvenli")
                )
            )
        ),
        "solver_feasible": solver_feasible,
        "physical_feasible": physical_feasible,
        "cpu_time": solve_time,
        "logs": logs,
        "dumb_loads": dumb_hourly_loads,
        "smart_loads": smart_hourly_loads,
        "grid_limit": total_installed_station_capacity_kw,
        "representative_date": str(selected_date.date()),
        "representative_type": selected_type,
        "representative_weight": selected_weight,
        "selected_stations": selected_stations,
        "objective_value": (cplex_sol.objective_value if cplex_sol else None),
        "max_line_loading_pct": max_line_loading_pct,
        "critical_line": critical_line,
        "critical_line_hour": critical_line_hour,
        "max_transformer_loading_pct": max_transformer_loading_pct,
        "max_transformer_s_mva": max_transformer_s_mva,
        "max_transformer_loading_hour": max_transformer_loading_hour,
        "line_smax_mva": line_smax_mva,
        "transformer_smax_mva": transformer_smax_mva,
        "oltc_active": oltc_active,
        "oltc_tap_steps": final_oltc_tap_steps,
        "oltc_tap_ratios": final_oltc_tap_ratios,
        "oltc_operation_count": oltc_operation_count,
        "oltc_max_abs_tap_step": oltc_max_abs_tap_step,
        "oltc_active_hour_count": oltc_active_hour_count,
        "v2g_participation_pct": v2g_participation_pct,
        "v2g_participant_count": v2g_participant_count,
        "v2g_eligible_hours": v2g_eligible_hours,
        "v2g_peak_sell_price": v2g_peak_sell_price,
        "v2g_offpeak_sell_price": v2g_offpeak_sell_price,
        "v2g_min_net_incentive": v2g_min_net_incentive,
        "v2g_reserve_soc": v2g_reserve_soc,
        "v2g_discharge_energy_kwh": v2g_discharge_energy_kwh,
        "v2g_revenue": v2g_revenue_total,
        "v2g_degradation_cost": v2g_degradation_total,
        "v2g_net_reward": v2g_net_reward,
        "station_socket_counts": station_socket_counts,
        "station_capacities_kw": station_capacities_kw,
        "total_installed_sockets": total_installed_sockets,
        "total_installed_station_capacity_kw": total_installed_station_capacity_kw,
        "peak_connected_ev_count": peak_connected_ev_count,
        "max_sockets_per_station": max_sockets_per_station,
        "charger_unit_cost": charger_unit_cost,
        "historical_tariff_active": historical_tariff_active,
        "tariff_date": tariff_result["date"],
        "tariff_year": tariff_result["year"],
        "tariff_month": tariff_result["month"],
        "tariff_season": tariff_result["season"],
        "tariff_annual_base_price": tariff_result["annual_base_price"],
        "tariff_season_factor": tariff_result["season_factor"],
        "tariff_off_peak_price": tariff_result["off_peak_price"],
        "tariff_normal_price": tariff_result["normal_price"],
        "tariff_peak_price": tariff_result["peak_price"],
        "hourly_electricity_prices": electricity_price,
        "tariff_daily_average_price": tariff_result["daily_average_price"],
        "shunt_active": shunt_active,
        "shunt_location_mode": shunt_location_mode,
        "shunt_candidate_buses": shunt_candidate_buses,
        "shunt_step_mvar": shunt_step_mvar,
        "shunt_max_steps": shunt_max_steps,
        "shunt_hourly_steps": final_shunt_steps,
        "shunt_hourly_total_mvar": final_shunt_total_mvar,
        "max_shunt_total_mvar": max_shunt_total_mvar,
        "shunt_operation_count": shunt_operation_count,
        "shunt_active_hour_count": shunt_active_hour_count,
        "base_grid_no_support_min_voltage": base_grid_no_support["min_voltage"],
        "base_grid_no_support_bus_min_voltages": base_grid_no_support[
            "bus_min_voltages"
        ],
        "minimum_required_station_socket_counts": minimum_required_station_socket_counts,
        "minimum_required_total_sockets": minimum_required_total_sockets,
        "cplex_solve_status": cplex_solve_status,
        "cplex_time_limit_reached": cplex_time_limit_reached,
        "cplex_proven_infeasible": cplex_proven_infeasible,
        "hourly_ev_bus_power_kw": hourly_ev_bus_power_kw,
        "network_key": network_key,
        "network_name": network_name,
        "network_bus_count": bus_count,
        "candidate_station_bus_count": L,
        "candidate_station_buses": candidate_station_buses,
        "slack_bus": slack_bus,
        "base_mva": base_mva,
        "base_kv": base_kv,
        "line_smax_mva": line_smax_mva,
        "transformer_smax_mva": transformer_smax_mva,
        "is_safe": (
            solver_feasible
            and final_min_voltage >= VOLTAGE_MIN_PU
            and max_line_loading_pct <= 100.0
            and max_transformer_loading_pct <= 100.0
        ),
        "heterogeneous_charging": heterogeneous_charging,
        "station_socket_power_kw": float(P_max),
        "station_fixed_cost": station_fixed_cost,
        "grid_aware_planning": bool(grid_aware_planning),
        "feeder_headroom_kw": headroom_kw,
        "max_headroom_exceedance_kw": (
            max((v.solution_value for v in headroom_slack.values()), default=0.0)
            if cplex_sol is not None
            else None
        ),
        "min_feeder_headroom_kw": (
            min(h for h in headroom_kw if h is not None)
            if any(h is not None for h in headroom_kw)
            else None
        ),
        "dumb_efficiency_consistent": bool(dumb_efficiency_consistent),
        "soc_target_tolerance": soc_target_tolerance,
        "allowed_station_buses": (
            sorted(int(bus) for bus in allowed_station_buses)
            if allowed_station_buses is not None
            else None
        ),
        "ev_charge_power_limits_kw": P_ev_max,
        "ev_charge_power_class_counts": power_class_summary,
        "mean_ev_charge_power_limit_kw": float(np.mean(P_ev_max)),
        "min_ev_charge_power_limit_kw": float(np.min(P_ev_max)),
        "max_ev_charge_power_limit_kw": float(np.max(P_ev_max)),
    }
