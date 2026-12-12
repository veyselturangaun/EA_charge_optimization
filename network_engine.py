from pathlib import Path

import pandas as pd


# ============================================================
# GENERIC DISTRIBUTION NETWORK CONFIGURATION
# IEEE 33-BUS + IEEE 69-BUS
# ============================================================

SOLVER_BASE_MVA = 1.0


NETWORK_CONFIGS = {
    "IEEE33": {
        "key": "IEEE33",
        "name": "IEEE 33-Bus",
        "bus_count": 33,
        "slack_bus": 1,
        # Source system data
        "source_base_mva": 1.0,
        "base_kv": 12.66,
        "bus_file": "ieee33_bus.csv",
        "branch_file": "ieee33_branch.csv",
        # Values from the current thesis model
        "default_line_smax_mva": 4.0,
        "default_transformer_smax_mva": 4.0,
        # ----------------------------------------------------
        # Current IEEE-33 R/I/C scenario zoning
        # ----------------------------------------------------
        "zones": {
            "commercial": list(range(1, 13)),
            "industrial": list(range(13, 25)),
            "residential": list(range(25, 34)),
        },
    },
    "IEEE69": {
        "key": "IEEE69",
        "name": "IEEE 69-Bus",
        "bus_count": 69,
        "slack_bus": 1,
        # Base used in the MATLAB source
        "source_base_mva": 10.0,
        "base_kv": 12.7,
        "bus_file": "ieee69_bus.csv",
        "branch_file": "ieee69_branch.csv",
        # ----------------------------------------------------
        # Initial thermal limits for IEEE-69
        #
        # Scaled to keep roughly the same base-grid
        # headroom as in IEEE-33.
        #
        # A sensitivity test can be run later.
        # ----------------------------------------------------
        "default_line_smax_mva": 4.5,
        "default_transformer_smax_mva": 4.5,
        # ----------------------------------------------------
        # R/I/C SCENARIO ZONING
        #
        # Keeps roughly the same zone proportions as IEEE-33.
        #
        # This is not real utility zoning.
        # It is described as scenario-based zoning in the thesis.
        # ----------------------------------------------------
        "zones": {
            "commercial": list(range(1, 26)),
            "industrial": list(range(26, 51)),
            "residential": list(range(51, 70)),
        },
    },
}


# ============================================================
# NETWORK CONFIG
# ============================================================


def get_network_config(network_key):

    network_key = str(network_key).upper()

    if network_key not in NETWORK_CONFIGS:

        raise ValueError(
            f"Unknown network: "
            f"{network_key}. "
            f"Valid options: "
            f"{list(NETWORK_CONFIGS.keys())}"
        )

    return NETWORK_CONFIGS[network_key]


# ============================================================
# BUS -> R/I/C ZONE
# ============================================================


def get_network_bus_zone(network_key, bus_number):

    config = get_network_config(network_key)

    bus_number = int(bus_number)

    for zone, buses in config["zones"].items():

        if bus_number in buses:

            return zone

    raise ValueError(f"{config['name']}: " f"no zone defined for Bus {bus_number}.")


# ============================================================
# NETWORK DATA LOADER
# ============================================================


def load_network(network_key, line_smax_mva=None, transformer_smax_mva=None):

    config = get_network_config(network_key)

    project_dir = Path(__file__).resolve().parent

    bus_path = project_dir / config["bus_file"]

    branch_path = project_dir / config["branch_file"]

    if not bus_path.exists():

        raise FileNotFoundError(f"Bus file not found: " f"{bus_path}")

    if not branch_path.exists():

        raise FileNotFoundError(f"Branch file not found: " f"{branch_path}")

    df_bus = pd.read_csv(bus_path)

    df_branch = pd.read_csv(branch_path)

    # ========================================================
    # DATA VALIDATION
    # ========================================================

    expected_bus_columns = {"bus", "Pd_kW", "Qd_kVAr"}

    if not expected_bus_columns.issubset(df_bus.columns):

        raise ValueError(
            f"{bus_path.name} is missing "
            f"required columns: "
            f"{expected_bus_columns}"
        )

    expected_branch_columns = {"fbus", "tbus", "r_ohm", "x_ohm"}

    if not expected_branch_columns.issubset(df_branch.columns):

        raise ValueError(
            f"{branch_path.name} is missing "
            f"required columns: "
            f"{expected_branch_columns}"
        )

    bus_ids = sorted(int(value) for value in df_bus["bus"].tolist())

    if len(bus_ids) != int(config["bus_count"]):

        raise ValueError(
            f"{config['name']} bus count mismatch. "
            f"Expected: {config['bus_count']} | "
            f"CSV: {len(bus_ids)}"
        )

    # For a radial system:
    #
    # branch count = bus count - 1

    expected_branch_count = int(config["bus_count"]) - 1

    if len(df_branch) != expected_branch_count:

        raise ValueError(
            f"{config['name']} branch count mismatch. "
            f"Expected: {expected_branch_count} | "
            f"CSV: {len(df_branch)}"
        )

    # ========================================================
    # SOLVER BASE
    #
    # The CSVs are stored in physical units, so
    # IEEE33 and IEEE69 can run on the same solver base.
    # ========================================================

    base_mva = SOLVER_BASE_MVA

    base_kv = float(config["base_kv"])

    base_z_ohm = base_kv**2 / base_mva

    # ========================================================
    # BUS LOADS
    #
    # kW -> MW -> pu
    # kVAr -> MVAr -> pu
    # ========================================================

    bus_data = {}

    for _, row in df_bus.iterrows():

        bus = int(row["bus"])

        p_pu = float(row["Pd_kW"]) / 1000.0 / base_mva

        q_pu = float(row["Qd_kVAr"]) / 1000.0 / base_mva

        bus_data[bus] = (p_pu, q_pu)

    # ========================================================
    # BRANCHES
    #
    # ohm -> pu
    # ========================================================

    lines = []

    for _, row in df_branch.iterrows():

        fbus = int(row["fbus"])

        tbus = int(row["tbus"])

        r_pu = float(row["r_ohm"]) / base_z_ohm

        x_pu = float(row["x_ohm"]) / base_z_ohm

        lines.append((fbus, tbus, r_pu, x_pu))

    # ========================================================
    # THERMAL LIMITS
    # ========================================================

    if line_smax_mva is None:

        line_smax_mva = float(config["default_line_smax_mva"])

    if transformer_smax_mva is None:

        transformer_smax_mva = float(config["default_transformer_smax_mva"])

    line_smax = {}

    for _, row in df_branch.iterrows():

        fbus = int(row["fbus"])

        tbus = int(row["tbus"])

        # Use the real branch rating
        # if the CSV provides one.
        if "Smax_MVA" in df_branch.columns and not pd.isna(row["Smax_MVA"]):

            smax = float(row["Smax_MVA"])

        else:

            smax = float(line_smax_mva)

        line_smax[(fbus, tbus)] = smax

    zone_map = {}

    for bus in bus_ids:

        zone_map[bus] = get_network_bus_zone(network_key=network_key, bus_number=bus)

    total_base_p_mw = sum(float(value) for value in df_bus["Pd_kW"]) / 1000.0

    total_base_q_mvar = sum(float(value) for value in df_bus["Qd_kVAr"]) / 1000.0

    return {
        "key": config["key"],
        "name": config["name"],
        "bus_count": config["bus_count"],
        "bus_ids": bus_ids,
        "slack_bus": config["slack_bus"],
        "base_mva": base_mva,
        "source_base_mva": config["source_base_mva"],
        "base_kv": base_kv,
        "base_z_ohm": base_z_ohm,
        "bus_data": bus_data,
        "lines": lines,
        "line_smax": line_smax,
        "line_smax_mva": float(line_smax_mva),
        "transformer_smax_mva": float(transformer_smax_mva),
        "zone_map": zone_map,
        "total_base_p_mw": total_base_p_mw,
        "total_base_q_mvar": total_base_q_mvar,
    }
