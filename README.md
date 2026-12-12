# Grid-aware long-term planning of EV charging stations

Code and processed results of the article

> V. Turan, A. M. Vural, *Grid-Aware Long-Term Planning of Electric Vehicle Charging Stations with Heterogeneous Charging Powers and Vehicle-to-Grid*, submitted to Electric Power Systems Research.

The framework plans the locations and socket counts of EV charging stations on a radial distribution feeder together with the hourly grid-to-vehicle and vehicle-to-grid schedules. Multi-year operation is represented by weighted representative days selected from real charging sessions. Every schedule is validated by a nonlinear branch-flow (DistFlow) model with OLTC and shunt-capacitor control, and a CAPEX-first master problem gives one plan that is feasible on every representative day.

## Repository layout

| File / folder | Content |
|---|---|
| `run_experiments.py` | Experiment matrix of the article and command-line runner |
| `long_term_engine.py` | Long-term planning loop: representative days, screening, master problem, final daily runs, reporting |
| `optimization_engine.py` | EV data handling, representative-day selection, daily CPLEX scheduling model, SCIP physical validation |
| `grid_engine.py` | Base-grid DistFlow analysis, voltage limits, OLTC and shunt-capacitor control, EV count from penetration |
| `network_engine.py` | IEEE 33- and 69-bus feeder data and load zoning |
| `load_profile_engine.py` | Hourly residential, commercial and industrial load profiles |
| `tariff_engine.py` | Seasonal three-level TOU tariff (California) and two-level TOU tariff (Colorado) |
| `finance_engine.py` | Lifecycle cost (CAPEX, OPEX, net present cost, equivalent annual cost) |
| `experiment_logger.py` | Writes one CSV row and one JSON snapshot per experiment |
| `ieee33_*.csv`, `ieee69_*.csv` | Bus and branch data of the test feeders |
| `California_Annual_Electricity_Prices.csv` | Annual average retail electricity prices of California by sector, from the U.S. Energy Information Administration (EIA), used by the tariff model |
| `paper_results/` | Results of the 70 experiments reported in the article (`experiment_results.csv` and one JSON snapshot per run) |
| `tools/make_results.py` | Rebuilds the result tables, number macros and figures of the article from a results folder |
| `tools/repday_validation.py` | Validation of the representative-day reduction against the full chronological data |

## Requirements

* Python 3.8 (the results were produced with Python 3.8.10 on Ubuntu)
* IBM ILOG CPLEX 22.1 with its Python API. The CPLEX Community Edition installed by `pip install cplex` is limited to 1000 variables and 1000 constraints, which is too small for these models. The full version is free for academic use through the IBM Academic Initiative.
* SCIP through PySCIPOpt (the results were produced with PySCIPOpt 6.2.1 and SCIP 10.0)
* The Python packages in `requirements.txt`

```bash
python3.8 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
# then install the CPLEX Python API from your CPLEX installation, e.g.
# python <CPLEX_DIR>/python/setup.py install
```

## Data

The raw charging-session data are not redistributed here. They are published as open data by the two cities and can be downloaded free of charge:

| File expected by the code | Source |
|---|---|
| `California_dataset.csv` | City of Palo Alto, *Electric Vehicle Charging Station Usage (July 2011 – Dec 2020)*: https://data.paloalto.gov/dataviews/257812/ELECT-VEHIC-CHARG-STATI-83602/ |
| `Colorado_dataset.csv` | City of Boulder, *Electric Vehicle Charging Station Data*: https://open-data.bouldercolorado.gov/maps/95992b3938be4622b07f0b05eba95d4c_0/explore |

Download the full tables as CSV, rename them as shown above and place them in the repository root. The code uses the original column names of the two portals (`Start Date`, `End Date`, `Energy (kWh)`, `Charging Time (hh:mm:ss)` for Palo Alto and `Start_Date___Time`, `End_Date___Time`, `Energy__kWh_`, `Charging_Time__hh_mm_ss_` for Boulder) and does all cleaning itself.

The annual average retail electricity prices of California by sector (2016-2019) are taken from the U.S. Energy Information Administration (EIA) Electricity Data Browser: https://www.eia.gov/electricity/data/browser/

The bus and branch data of the IEEE 33-bus and 69-bus feeders follow Baran and Wu (IEEE Trans. Power Delivery, 1989).

## Running the experiments

All commands are run from the repository root.

```bash
# list the experiment matrix
python3.8 run_experiments.py --list

# one experiment (about 15-20 min on a laptop)
python3.8 run_experiments.py --only HET_MAIN_IEEE33_CA_EV10

# one group, skipping experiments that are already in the results file
python3.8 run_experiments.py --group HET_MAIN --resume

# the full matrix
python3.8 run_experiments.py --all --resume
```

New results are written to `results_v2/` (one row per experiment in `experiment_results.csv` and a JSON snapshot in `results_v2/runs/`). The 70 experiments of the article took about 66 CPU hours in total on an Intel Core i5-1235U laptop with 16 GB RAM, between 14 and 107 minutes per experiment.

The experiment groups used in the article are `HET_MAIN`, `MAIN` (homogeneous-power benchmark), `HET_V2G_ABLATION`, `HET_GRID_REINFORCEMENT`, `HET_WEIGHT_SENSITIVITY`, `HET_ABLATION`, `HET_DEG_SENSITIVITY`, `HET_LOCATION` and `HET_LOCATION_END`. The remaining homogeneous groups of the matrix are preliminary runs that are not reported.

With the same software versions the runs are deterministic: repeating `HET_MAIN_IEEE33_CA_EV10` reproduces every field of the stored result. Other CPLEX or SCIP versions or other hardware may find a different solution of equal quality when a time limit or a MIP gap stops the solver.

## Rebuilding the tables and figures of the article

```bash
# from the stored results of the article
python3.8 tools/make_results.py

# from a new run
python3.8 tools/make_results.py --results results_v2

# representative-day validation (needs the raw datasets)
python3.8 tools/repday_validation.py
```

The outputs are written to `paper_outputs/generated/` (LaTeX tables and number macros) and `paper_outputs/figures/` (PDF figures).

## Notes

* Some labels stored in the results are in Turkish because they are used as keys by the code and by the table scripts: dataset names (`Kaliforniya (ABD)` = California, `Colorado (ABD)` = Colorado), voltage status (`Güvenli` = safe, `Limit Aşıldı` = limit exceeded, `Çözümsüz` = infeasible), voltage-support scenarios (`Destek Yok` = no support) and the long-term log lines in the JSON snapshots.
* The time limits, MIP gaps and all model parameters used in the article are set in `run_experiments.py` (`DEFAULTS` and `build_experiment_matrix`).

## Citation

If you use this code, please cite the article above and the archived code:

> V. Turan, A. M. Vural, *Code and results of grid-aware long-term planning of electric vehicle charging stations with heterogeneous charging powers and vehicle-to-grid*, Zenodo, 2026. https://doi.org/10.5281/zenodo.25127029 (all versions; the version used in the article is v1.0.0, https://doi.org/10.5281/zenodo.25127030)

## License

MIT License, see `LICENSE`.
