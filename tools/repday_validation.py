#!/usr/bin/env python3
"""
Validation of the representative-day reduction (no optimization needed).

Every historical day is mapped to the representative day that stands for
it, using the selection of optimization_engine.py itself
(select_representative_days(..., return_assignment=True)). The weighted
representative days are then compared with the full chronological data.

Because the optimization samples a fixed number of vehicles N from each
representative day, the relevant quantities are the *distributions of the
sessions* (arrival hour, connection time, energy, power class), weighted
day by day, together with the conventional load and the tariff. Daily
session volume is not used by the model (N is set by the penetration level).

Usage (from the repository root, with the raw datasets in place):
    python3.8 tools/repday_validation.py

Outputs (under paper_outputs/):
    generated/tables/tab_repdays.tex      accuracy of both selection methods (k = 8)
    generated/tables/tab_repdays_k.tex    sensitivity to the number of clusters
    generated/repday_macros.tex           \\newcommand macros
    figures/fig_repdays.pdf               arrival profile and connection-time distribution
"""
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT
OUT = ROOT / "paper_outputs"
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)  # the engine reads the CSV files relative to the project folder

from optimization_engine import (  # noqa: E402
    load_ev_dataset,
    build_joint_daily_features,
    derive_ev_charge_power_limits,
    select_representative_days,
)

DATASETS = [("CA", "Kaliforniya (ABD)", "California"), ("CO", "Colorado (ABD)", "Colorado")]
METHODS = [("volume", "Daily totals"), ("session_profile", "Session profile")]
K_VALUES = [4, 6, 8, 12, 16]


def session_table(df):
    d = df.copy()
    d["day"] = d["Start Date"].dt.normalize()
    d["hour"] = d["Start Date"].dt.hour
    d["dur"] = (d["End Date"] - d["Start Date"]).dt.total_seconds() / 3600.0
    d["pclass"] = derive_ev_charge_power_limits(d.reset_index(drop=True), 11.0, True)
    d = d.rename(columns={"Energy (kWh)": "energy"})
    d["n_day"] = d.groupby("day")["dur"].transform("size")
    return d


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w) / w.sum()
    return float(np.interp(q, cw, v))


def distribution(sess, day_weights):
    """Day-weighted session distribution: every day counts with its weight,
    split equally over its sessions (as N vehicles are sampled per day)."""
    w = sess["day"].map(day_weights).fillna(0.0).values / sess["n_day"].values
    keep = w > 0
    s = sess[keep]
    w = w[keep]
    out = {}
    out["arrival"] = np.array([w[s["hour"].values == h].sum() for h in range(24)]) / w.sum()
    out["energy_mean"] = float(np.average(s["energy"], weights=w))
    out["dur_mean"] = float(np.average(s["dur"], weights=w))
    out["dur_q"] = [weighted_quantile(s["dur"].values, w, q) for q in (0.5, 0.9)]
    out["share_74"] = float(w[s["pclass"].values >= 7.4].sum() / w.sum())
    out["dur_sorted"] = (s["dur"].values, w)
    return out


def evaluate(sess, summary, mapping):
    truth_w = pd.Series(1.0, index=mapping.index)
    approx_w = mapping.value_counts().astype(float)
    t = distribution(sess, truth_w)
    a = distribution(sess, approx_w)
    approx_sum = summary.loc[mapping.values].set_index(mapping.index)
    r = {
        "arrival_r": float(np.corrcoef(t["arrival"], a["arrival"])[0, 1]),
        "arrival_nrmse": float(np.sqrt(np.mean((a["arrival"] - t["arrival"]) ** 2)) / t["arrival"].max() * 100),
        "energy_err": (a["energy_mean"] - t["energy_mean"]) / t["energy_mean"] * 100,
        "dur_mean_err": (a["dur_mean"] - t["dur_mean"]) / t["dur_mean"] * 100,
        "dur_p50_err": (a["dur_q"][0] - t["dur_q"][0]) / t["dur_q"][0] * 100,
        "dur_p90_err": (a["dur_q"][1] - t["dur_q"][1]) / t["dur_q"][1] * 100,
        "share74_err": (a["share_74"] - t["share_74"]) * 100,
        "load_err": (approx_sum["conventional_load_index"].mean() - summary["conventional_load_index"].mean()) / summary["conventional_load_index"].mean() * 100,
        "load_peak_err": (approx_sum["conventional_load_index"].max() - summary["conventional_load_index"].max()) / summary["conventional_load_index"].max() * 100,
        "tariff_err": ((approx_sum["tariff_daily_average"].mean() - summary["tariff_daily_average"].mean()) / summary["tariff_daily_average"].mean() * 100) if "tariff_daily_average" in summary else float("nan"),
        "min_sessions": int(sess.groupby("day").size().reindex(mapping.unique()).min()),
        "n_rep": int(mapping.nunique()),
        "truth": t,
        "approx": a,
    }
    return r


def fmt(x, d=2, sign=True):
    if x != x:
        return "--"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def main():
    res, kres = {}, {}
    for code, name, label in DATASETS:
        print(f"[{code}] loading data ...")
        df = load_ev_dataset(name)
        sess = session_table(df)
        with contextlib.redirect_stdout(io.StringIO()):
            _, summary = build_joint_daily_features(df, name)
        res[code] = {}
        for method, _ in METHODS:
            with contextlib.redirect_stdout(io.StringIO()):
                _, mapping = select_representative_days(df, name, 8, selection_method=method, return_assignment=True)
            res[code][method] = evaluate(sess, summary, mapping)
            r = res[code][method]
            print(f"   {method:16s} days {r['n_rep']:2d} | arrival r {r['arrival_r']:.3f} NRMSE {r['arrival_nrmse']:.1f}% | "
                  f"energy {r['energy_err']:+.1f}% | dur mean {r['dur_mean_err']:+.1f}% P50 {r['dur_p50_err']:+.1f}% "
                  f"P90 {r['dur_p90_err']:+.1f}% | 7.4kW share {r['share74_err']:+.1f} pp | load {r['load_err']:+.2f}% | "
                  f"tariff {r['tariff_err']:+.2f}% | min sessions {r['min_sessions']}")
        kres[code] = {}
        for k in K_VALUES:
            with contextlib.redirect_stdout(io.StringIO()):
                _, mapping = select_representative_days(df, name, k, selection_method="session_profile", return_assignment=True)
            kres[code][k] = evaluate(sess, summary, mapping)
            r = kres[code][k]
            print(f"   k={k:2d}: arrival NRMSE {r['arrival_nrmse']:.1f}%, energy {r['energy_err']:+.1f}%, dur P50 {r['dur_p50_err']:+.1f}%, P90 {r['dur_p90_err']:+.1f}%")

    gen = OUT / "generated"
    (gen / "tables").mkdir(parents=True, exist_ok=True)

    rows = [
        ("Representative days (typical + extreme)", lambda r: str(r["n_rep"]), False),
        ("Arrival-hour profile: correlation", lambda r: fmt(r["arrival_r"], 3, False), False),
        ("Arrival-hour profile: NRMSE (\\%)", lambda r: fmt(r["arrival_nrmse"], 1, False), False),
        ("Mean session energy (\\%)", lambda r: fmt(r["energy_err"], 1), False),
        ("Connection time: mean (\\%)", lambda r: fmt(r["dur_mean_err"], 1), False),
        ("Connection time: median / P90 (\\%)", lambda r: f"{fmt(r['dur_p50_err'],1)} / {fmt(r['dur_p90_err'],1)}", False),
        ("Share of 7.4~kW class (pp)", lambda r: fmt(r["share74_err"], 1), False),
        ("Conventional load: mean / peak (\\%)", lambda r: f"{fmt(r['load_err'],2)} / {fmt(r['load_peak_err'],2)}", False),
        ("Mean tariff (\\%)", lambda r: fmt(r["tariff_err"], 2), False),
        ("Min.\\ sessions of a representative day", lambda r: str(r["min_sessions"]), False),
    ]
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Accuracy of the representative days ($k=8$ plus extreme days): deviation of the day-weighted session distributions, load and tariff from the full chronological data}",
        r"\label{tab:repdays}",
        r"\footnotesize",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{California} & \multicolumn{2}{c}{Colorado}\\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Indicator & Totals & Profile & Totals & Profile\\",
        r"\midrule",
    ]
    for lab, fn, _ in rows:
        cells = [fn(res[c][m]) for c in ("CA", "CO") for m in ("volume", "session_profile")]
        lines.append(lab + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule",
              r"\multicolumn{5}{@{}p{1.15\columnwidth}@{}}{\footnotesize Totals: clustering on daily totals with the medoid nearest to the centroid. Profile: clustering on per-session distributions; only days with at least half the median number of sessions may represent a cluster (proposed).}\\",
              r"\end{tabular}%", r"}", r"\end{table}"]
    (gen / "tables" / "tab_repdays.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Sensitivity of the representative-day accuracy to the number of clusters $k$ (session-profile selection)}",
        r"\label{tab:repdays_k}",
        r"\footnotesize",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}r" + "rrrr" * 2 + r"@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{California} & \multicolumn{4}{c}{Colorado}\\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        r"$k$ & Days & Arr.\ NRMSE & Energy & Dur.\ P50 & Days & Arr.\ NRMSE & Energy & Dur.\ P50\\",
        r"\midrule",
    ]
    for k in K_VALUES:
        cells = []
        for code in ("CA", "CO"):
            r = kres[code][k]
            cells += [str(r["n_rep"]), f"{r['arrival_nrmse']:.1f}\\%", f"{r['energy_err']:+.1f}\\%", f"{r['dur_p50_err']:+.1f}\\%"]
        lines.append(f"{k} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (gen / "tables" / "tab_repdays_k.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    p = {c: res[c]["session_profile"] for c in ("CA", "CO")}
    v = {c: res[c]["volume"] for c in ("CA", "CO")}
    mac = {
        "RepCAArrR": fmt(p["CA"]["arrival_r"], 3, False), "RepCOArrR": fmt(p["CO"]["arrival_r"], 3, False),
        "RepCAEnergyErr": fmt(p["CA"]["energy_err"], 1), "RepCOEnergyErr": fmt(p["CO"]["energy_err"], 1),
        "RepCADurMedErr": fmt(p["CA"]["dur_p50_err"], 1), "RepCODurMedErr": fmt(p["CO"]["dur_p50_err"], 1),
        "RepCOVolEnergyErr": fmt(v["CO"]["energy_err"], 1), "RepCOVolMinSessions": str(v["CO"]["min_sessions"]),
        "RepCOProfMinSessions": str(p["CO"]["min_sessions"]),
    }
    text = "% AUTO-GENERATED by tools/repday_validation.py -- do not edit\n"
    text += "".join(f"\\newcommand{{\\{k}}}{{{val}}}\n" for k, val in mac.items())
    (gen / "repday_macros.tex").write_text(text, encoding="utf-8")

    # Figure: arrival-hour profile and connection-time CDF (full data vs. both methods)
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.4))
    for col, (code, _, label) in enumerate(DATASETS):
        t = res[code]["session_profile"]["truth"]
        ax = axes[0, col]
        ax.plot(range(24), t["arrival"] * 100, "k-", lw=1.3, label="Full data")
        ax.plot(range(24), res[code]["volume"]["approx"]["arrival"] * 100, ":", color="tab:gray", lw=1.2, label="Totals")
        ax.plot(range(24), res[code]["session_profile"]["approx"]["arrival"] * 100, "--", color="tab:red", lw=1.2, label="Profile")
        ax.set_title(label, fontsize=8)
        ax.set_xlabel("Arrival hour")
        ax.set_xticks([0, 6, 12, 18, 23])
        if col == 0:
            ax.set_ylabel("Arrivals (%)")
            ax.legend(fontsize=6, frameon=False)
        ax.grid(alpha=0.3)
        ax = axes[1, col]
        for key, style, colr in (("truth", "-", "k"),):
            vals, w = t["dur_sorted"]
            o = np.argsort(vals)
            ax.plot(vals[o], np.cumsum(w[o]) / w.sum(), style, color=colr, lw=1.3)
        for m, style, colr in (("volume", ":", "tab:gray"), ("session_profile", "--", "tab:red")):
            vals, w = res[code][m]["approx"]["dur_sorted"]
            o = np.argsort(vals)
            ax.plot(vals[o], np.cumsum(w[o]) / w.sum(), style, color=colr, lw=1.2)
        ax.set_xlim(0, 12)
        ax.set_xlabel("Connection time (h)")
        if col == 0:
            ax.set_ylabel("Cumulative share")
        ax.grid(alpha=0.3)
    fig.tight_layout(pad=0.4)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "fig_repdays.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
