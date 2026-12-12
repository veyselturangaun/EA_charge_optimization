#!/usr/bin/env python3
"""
Generate all result tables, figures and number macros of the article
directly from the experiment CSV, so that the manuscript always matches
the stored results.

Usage (from the repository root):
    python3.8 tools/make_results.py                          # stored results of the paper
    python3.8 tools/make_results.py --results results_v2     # results of a new run

Outputs (under paper_outputs/):
    generated/tables/*.tex    LaTeX tables
    generated/results_macros.tex  \\newcommand macros with key numbers
    figures/*.pdf             figures (matplotlib)
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper_outputs"
DEFAULT_RESULTS = ROOT / "paper_results"

NETWORKS = ["IEEE33", "IEEE69"]
DATASETS = ["CA", "CO"]
LEVELS = [10, 20, 30, 40, 50]


def num(x, d=2):
    """Format a number with thin-space thousands separators."""
    return f"{x:,.{d}f}".replace(",", "\\,")


def load(results_dir):
    path = Path(results_dir) / "experiment_results.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    return {r["run_label"]: r for r in rows}, path


def f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else float("nan")


def stations(r):
    s = json.loads(r["selected_stations"])
    return ", ".join(str(b) for b in s)


def sockets(r):
    d = json.loads(r["station_socket_counts"])
    return "+".join(str(v) for v in d.values())


def main_label(net, ds, ev, prefix="HET_MAIN_"):
    return f"{prefix}{net}_{ds}_EV{ev}"


def write(path, text):
    """Write a table; the tabular is scaled to the column (or page) width."""
    width = r"\textwidth" if "table*" in text else r"\columnwidth"
    if r"\begin{tabular}" in text:
        text = text.replace(r"\begin{tabular}", r"\resizebox{" + width + r"}{!}{%" + "\n" + r"\begin{tabular}", 1)
        text = text.replace(r"\end{tabular}", r"\end{tabular}%" + "\n}", 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def table_main(R, out):
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Planning, technical and economic results of the 20 main scenarios}",
        r"\label{tab:main}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}llrrlrrrrrrrr@{}}",
        r"\toprule",
        r"Net. & Data & EV & $N$ & Bus(es) & Sockets & Smart pk & Dumb pk & $V_{\min}$ & Max load. & $\Delta C$ & CAPEX & EAC\\",
        r" & & (\%) & & & & (kW) & (kW) & (p.u.) & (\%) & (\%) & (k\$) & (k\$/yr)\\",
        r"\midrule",
    ]
    for net in NETWORKS:
        for ds in DATASETS:
            for ev in LEVELS:
                r = R.get(main_label(net, ds, ev))
                if r is None:
                    lines.append(f"{net} & {ds} & {ev} & \\multicolumn{{10}}{{c}}{{not available}}\\\\")
                    continue
                dc = -f(r, "saving_pct")
                lines.append(
                    f"{net} & {ds} & {ev} & {r['N']} & {stations(r)} & {sockets(r)} & "
                    f"{f(r,'smart_peak_ev_power_kw'):.1f} & {f(r,'dumb_peak_ev_power_kw'):.1f} & "
                    f"{f(r,'min_voltage'):.4f} & {f(r,'max_line_loading_pct'):.2f} & {dc:+.2f} & "
                    f"{f(r,'initial_capex')/1000:.1f} & {f(r,'smart_equivalent_annual_cost')/1000:.2f}\\\\"
                )
        if net != NETWORKS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write(out / "tab_main.tex", "\n".join(lines) + "\n")


def table_vsupport(R, out):
    cfg = [("no_support", "None"), ("oltc_only", "OLTC"), ("shunt_only", "Shunt"), ("oltc_shunt", "OLTC+Shunt")]
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Voltage-support comparison on the final schedules: number of safe scenarios and range of minimum voltage}",
        r"\label{tab:vsupport}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Case & " + " & ".join(c for _, c in cfg) + r"\\",
        r"\midrule",
    ]
    totals = {k: 0 for k, _ in cfg}
    count = 0
    for net in NETWORKS:
        for ds in DATASETS:
            cells = []
            for key, _ in cfg:
                safe = 0
                vmins = []
                for ev in LEVELS:
                    r = R.get(main_label(net, ds, ev))
                    if r is None:
                        continue
                    safe += r[f"{key}_safe"] == "True"
                    vmins.append(f(r, f"{key}_vmin"))
                n = len(vmins)
                totals[key] += safe
                cells.append(f"{safe}/{n} ({min(vmins):.3f}--{max(vmins):.3f})" if n else "--")
            count += sum(1 for ev in LEVELS if main_label(net, ds, ev) in R)
            lines.append(f"{net}--{ds} & " + " & ".join(cells) + r"\\")
    lines.append(r"\midrule")
    lines.append(r"Total safe & " + " & ".join(f"{totals[k]}/{count}" for k, _ in cfg) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(out / "tab_vsupport.tex", "\n".join(lines) + "\n")
    return totals, count


def table_sensitivity(R, out):
    """V2G ablation, grid reinforcement and weight sensitivity in one table."""
    rows = []
    for net in NETWORKS:
        for ev in (20, 40):
            base = R.get(main_label(net, "CA", ev))
            off = R.get(f"HET_V2G_OFF_{net}_CA_EV{ev}")
            strong = R.get(f"HET_GRID_STRONG_{net}_CA_EV{ev}")
            if base is None:
                continue
            rows.append((f"{net}--CA--EV{ev}", base, off, strong))
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Effect of V2G and grid reinforcement (California)}",
        r"\label{tab:sensitivity}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{EAC (k\$/yr)} & \multicolumn{2}{c}{Max.\ loading (\%)}\\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
        r"Case & V2G on & V2G off & Change & Std. & Reinf.\\",
        r"\midrule",
    ]
    for name, base, off, strong in rows:
        eac_on = f(base, "smart_equivalent_annual_cost")
        eac_off = f(off, "smart_equivalent_annual_cost") if off else float("nan")
        ch = (eac_on - eac_off) / eac_off * 100 if off else float("nan")
        lr = f(strong, "max_line_loading_pct") if strong else float("nan")
        lines.append(
            f"{name} & {eac_on/1000:.2f} & {eac_off/1000:.2f} & {ch:+.2f}\\% & "
            f"{f(base,'max_line_loading_pct'):.2f} & {lr:.2f}\\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(out / "tab_sensitivity.tex", "\n".join(lines) + "\n")


def table_weights(R, out):
    cases = [("0.25", R.get("HET_WEIGHT_IEEE33_CA_EV20_DSO025")),
             ("0.50", R.get(main_label("IEEE33", "CA", 20))),
             ("0.75", R.get("HET_WEIGHT_IEEE33_CA_EV20_DSO075"))]
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Objective-weight sensitivity (IEEE33--CA--EV20)}",
        r"\label{tab:weights}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"$w_{\mathrm{DSO}}$ & " + " & ".join(c for c, _ in cases) + r"\\",
        r"\midrule",
    ]
    def row(label, key, fmt, scale=1.0, neg=False):
        vals = []
        for _, r in cases:
            if r is None:
                vals.append("--")
            else:
                v = f(r, key) * scale * (-1 if neg else 1)
                vals.append(fmt.format(v))
        lines.append(label + " & " + " & ".join(vals) + r"\\")
    row(r"Cost difference $\Delta C$ (\%)", "saving_pct", "{:+.2f}", neg=True)
    row(r"Smart peak EV power (kW)", "smart_peak_ev_power_kw", "{:.1f}")
    row(r"V2G energy (MWh)", "weighted_v2g_energy_kwh", "{:.2f}", 1e-3)
    row(r"EAC (k\$/yr)", "smart_equivalent_annual_cost", "{:.2f}", 1e-3)
    row(r"Max.\ loading (\%)", "max_line_loading_pct", "{:.2f}")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(out / "tab_weights.tex", "\n".join(lines) + "\n")


def table_homhet(R, out):
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Homogeneous versus heterogeneous charging power (main scenarios solved by both models)}",
        r"\label{tab:homhet}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrcc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Smart peak (kW)} & \multicolumn{2}{c}{Station bus(es)}\\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
        r"Case & Hom. & Het. & Change & Hom. & Het.\\",
        r"\midrule",
    ]
    changes, changed_sites, n = [], 0, 0
    gaps, same_sockets = [], 0
    for net in NETWORKS:
        for ds in DATASETS:
            for ev in LEVELS:
                hom = R.get(main_label(net, ds, ev, prefix="MAIN_"))
                het = R.get(main_label(net, ds, ev))
                if hom is None or het is None:
                    continue
                a, b = f(hom, "smart_peak_ev_power_kw"), f(het, "smart_peak_ev_power_kw")
                c = (b - a) / a * 100
                changes.append(c)
                changed_sites += stations(hom) != stations(het)
                gaps.append(f(hom, "saving_pct") - f(het, "saving_pct"))
                same_sockets += int(f(hom, "total_socket_count")) == int(f(het, "total_socket_count"))
                n += 1
                lines.append(f"{net}--{ds}--EV{ev} & {a:.1f} & {b:.1f} & {c:+.1f}\\% & {stations(hom)} & {stations(het)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(out / "tab_homhet.tex", "\n".join(lines) + "\n")
    return changes, changed_sites, n, gaps, same_sockets


ZONES = [("SUB", "Substation (free)"), ("INDUSTRIAL", "Industrial"), ("RESIDENTIAL", "Residential"),
         ("INDUSTRIAL_END", "Industrial end"), ("RESIDENTIAL_END", "Residential end")]
SUPPORT = [("no_support", "N"), ("oltc_only", "O"), ("shunt_only", "S"), ("oltc_shunt", "B")]


def location_runs(R):
    """(case, zone key, zone name, row) for every location run and its
    unrestricted reference (main run, free siting)."""
    out = []
    for net in NETWORKS:
        for ev in (20, 40):
            base = R.get(main_label(net, "CA", ev))
            zone_rows = [(z, R.get(f"HET_LOCATION_{net}_CA_EV{ev}_{z}")) for z, _ in ZONES[1:]]
            if base is None or not any(r for _, r in zone_rows):
                continue
            # zone-end (worst-case) runs exist only for some cases
            zone_rows = [(z, r) for z, r in zone_rows if r is not None or not z.endswith("_END")]
            out.append((f"{net}--CA--EV{ev}", [("SUB", base)] + zone_rows))
    return out


def table_location(R, out):
    """Location sensitivity: free siting versus siting restricted to a zone."""
    names = dict(ZONES)
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Location sensitivity: free siting versus stations restricted to the industrial or residential zone or fixed to the remote end of the zone (California, final schedules)}",
        r"\label{tab:location}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}llrrrrrrcrrr@{}}",
        r"\toprule",
        r"Case & Siting & Bus & Sockets & No-supp.\ $V_{\min}$ & $V_{\min}$ (O+S) & Max load. & Loss (O+S) & Safe & $\Delta C$ & EAC & $\Delta$EAC\\",
        r" & & & & (p.u.) & (p.u.) & (\%) & (MWh) & configs & (\%) & (k\$/yr) & (\%)\\",
        r"\midrule",
    ]
    cases = location_runs(R)
    for i, (case, rows) in enumerate(cases):
        eac0 = f(rows[0][1], "smart_equivalent_annual_cost")
        for j, (z, r) in enumerate(rows):
            c = case if j == 0 else ""
            if r is None:
                lines.append(f"{c} & {names[z]} & \\multicolumn{{10}}{{c}}{{pending}}\\\\")
                continue
            safe = "".join(k for key, k in SUPPORT if r.get(f"{key}_safe") == "True") or "--"
            eac = f(r, "smart_equivalent_annual_cost")
            d_eac = "--" if j == 0 else f"{(eac - eac0) / eac0 * 100:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00")
            lines.append(
                f"{c} & {names[z]} & {stations(r)} & {sockets(r)} & {f(r,'no_support_vmin'):.4f} & "
                f"{f(r,'oltc_shunt_vmin'):.4f} & {f(r,'max_line_loading_pct'):.2f} & {f(r,'oltc_shunt_loss_mwh'):.1f} & "
                f"{safe} & {-f(r,'saving_pct'):+.2f} & {eac/1000:.2f} & {d_eac}\\\\"
            )
        if i != len(cases) - 1:
            lines.append(r"\midrule")
    if not cases:
        lines.append(r"\multicolumn{12}{c}{location runs not yet available}\\")
    lines += [r"\bottomrule",
              r"\multicolumn{12}{@{}l}{\scriptsize Safe configs: N = no support, O = OLTC only, S = shunt only, B = OLTC + shunt. $\Delta$EAC relative to free siting.}\\",
              r"\end{tabular}", r"\end{table*}"]
    write(out / "tab_location.tex", "\n".join(lines) + "\n")
    return cases


def figure_location(cases, figdir):
    if not cases:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    x = range(len(cases))
    w = 0.16
    colors = {"SUB": "0.55", "INDUSTRIAL": "tab:orange", "RESIDENTIAL": "tab:blue",
              "INDUSTRIAL_END": "#a04000", "RESIDENTIAL_END": "#08306b"}
    for k, (z, name) in enumerate(ZONES):
        vmin, loss = [], []
        for _, rows in cases:
            r = dict(rows).get(z)
            e0 = f(rows[0][1], "smart_equivalent_annual_cost")
            vmin.append((f(r, "smart_equivalent_annual_cost") - e0) / e0 * 100 if r else float("nan"))
            base = f(rows[0][1], "oltc_shunt_loss_mwh")
            loss.append((f(r, "oltc_shunt_loss_mwh") - base) / base * 100 if r else float("nan"))
        pos = [i + (k - 2) * w for i in x]
        axes[0].bar(pos, vmin, w, label=name, color=colors[z])
        axes[1].bar(pos, loss, w, label=name, color=colors[z])
    labels = [c.replace("--CA--", "\n") for c, _ in cases]
    for ax in axes:
        ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=7)
        ax.tick_params(axis="y", labelsize=7); ax.grid(axis="y", lw=0.3)
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel("EAC change vs. free siting (%)", fontsize=7)
    axes[1].set_ylabel("Loss change vs. free siting (%)", fontsize=7)
    axes[0].set_title("(a)", fontsize=8); axes[1].set_title("(b)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(figdir / "fig_location.pdf"); plt.close(fig)


def location_macros(cases):
    m = {"ResLocCount": str(sum(1 for _, rows in cases for z, r in rows[1:] if r))}
    for tag, end in (("", False), ("End", True)):
        d_eac, d_loss, d_v = [], [], []
        for _, rows in cases:
            b = rows[0][1]
            for z, r in rows[1:]:
                if r is None or z.endswith("_END") != end:
                    continue
                d_eac.append((f(r, "smart_equivalent_annual_cost") / f(b, "smart_equivalent_annual_cost") - 1) * 100)
                d_loss.append((f(r, "oltc_shunt_loss_mwh") / f(b, "oltc_shunt_loss_mwh") - 1) * 100)
                d_v.append(f(b, "no_support_vmin") - f(r, "no_support_vmin"))
        keys = {f"ResLoc{tag}EacIncMin": (min, d_eac, "{:+.2f}"), f"ResLoc{tag}EacIncMax": (max, d_eac, "{:+.2f}"),
                f"ResLoc{tag}LossIncMin": (min, d_loss, "{:+.1f}"), f"ResLoc{tag}LossIncMax": (max, d_loss, "{:+.1f}"),
                f"ResLoc{tag}VdropMax": (max, d_v, "{:.4f}")}
        for k, (fn, vals, fmt) in keys.items():
            m[k] = fmt.format(round(fn(vals), 4) + 0.0).replace("-0.00", "0.00").replace("+0.00", "0.00") if vals else "--"
    return m


def snapshot(results_dir, r):
    p = Path(results_dir) / r["json_snapshot"]
    return json.loads(p.read_text())["result"] if p.exists() else None


def table_ablation(R, results_dir, out):
    """Grid-aware planning versus the same model without base-load information."""
    rows, m = [], {}
    peak_red, load_red, save_diff = [], [], []
    for net in NETWORKS:
        for ds in DATASETS:
            a = R.get(main_label(net, ds, 40))
            b = R.get(f"HET_ABLATION_NOGRID_{net}_{ds}_EV40")
            if a is None or b is None:
                continue
            ja, jb = snapshot(results_dir, a), snapshot(results_dir, b)
            h = int(ja["base_peak_load_hour"])
            ev_a, ev_b = ja["smart_loads"][h], jb["smart_loads"][h]
            peak_red.append((1 - ev_a / ev_b) * 100)
            load_red.append(f(b, "max_line_loading_pct") - f(a, "max_line_loading_pct"))
            save_diff.append(f(b, "saving_pct") - f(a, "saving_pct"))
            rows.append(f"{net}--{ds}--EV40 & {h:02d}:00 & {ev_b:.1f} & {ev_a:.1f} & "
                        f"{f(b,'max_line_loading_pct'):.2f} & {f(a,'max_line_loading_pct'):.2f} & "
                        f"{f(b,'smart_peak_ev_power_kw'):.1f} & {f(a,'smart_peak_ev_power_kw'):.1f} & "
                        f"{f(b,'saving_pct'):.2f} & {f(a,'saving_pct'):.2f}\\\\")
    lines = [
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Ablation of the grid-aware planning terms (EV40): without (w/o) and with (w/) headroom constraint and time-dependent surrogates}",
        r"\label{tab:ablation}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}lcrrrrrrrr@{}}", r"\toprule",
        r" & Base & \multicolumn{2}{c}{EV load at} & \multicolumn{2}{c}{Max.\ load.} & \multicolumn{2}{c}{EV peak} & \multicolumn{2}{c}{Saving}\\",
        r" & peak & \multicolumn{2}{c}{base peak (kW)} & \multicolumn{2}{c}{(\%)} & \multicolumn{2}{c}{(kW)} & \multicolumn{2}{c}{(\%)}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
        r"Case & hour & w/o & w/ & w/o & w/ & w/o & w/ & w/o & w/\\", r"\midrule"]
    lines += rows or [r"\multicolumn{10}{c}{ablation runs not yet available}\\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(out / "tab_ablation.tex", "\n".join(lines) + "\n")
    if rows:
        m.update({"ResAblPeakRedMin": f"{min(peak_red):.0f}", "ResAblPeakRedMax": f"{max(peak_red):.0f}",
                  "ResAblLoadRedMin": f"{min(load_red):.2f}", "ResAblLoadRedMax": f"{max(load_red):.2f}",
                  "ResAblSaveDiffMax": f"{max(save_diff):.2f}"})
    else:
        m.update({k: "--" for k in ("ResAblPeakRedMin", "ResAblPeakRedMax", "ResAblLoadRedMin",
                                    "ResAblLoadRedMax", "ResAblSaveDiffMax")})
    return m


def table_degradation(R, out):
    """Throughput degradation-cost sensitivity (IEEE33, California)."""
    costs = [("0.02", None), ("0.05", "005"), ("0.10", "010")]
    lines = [
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Degradation-cost sensitivity (IEEE33, California)}",
        r"\label{tab:degradation}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
        r"Case & $c^{\mathrm{deg}}$ (\$/kWh) & Sockets & V2G (MWh) & Saving (\%) & EAC (k\$/yr)\\", r"\midrule"]
    m, same = {}, True
    for ev in (20, 40):
        base = R.get(main_label("IEEE33", "CA", ev))
        for k, (c, tag) in enumerate(costs):
            r = base if tag is None else R.get(f"HET_DEG_IEEE33_CA_EV{ev}_C{tag}")
            name = f"IEEE33--CA--EV{ev}" if k == 0 else ""
            if r is None:
                lines.append(f"{name} & {c} & \\multicolumn{{4}}{{c}}{{pending}}\\\\")
                continue
            same &= (sockets(r) == sockets(base)) and (stations(r) == stations(base))
            lines.append(f"{name} & {c} & {sockets(r)} & {f(r,'weighted_v2g_energy_kwh')/1000:.1f} & "
                         f"{f(r,'saving_pct'):.2f} & {f(r,'smart_equivalent_annual_cost')/1000:.2f}\\\\")
        if ev == 20:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(out / "tab_degradation.tex", "\n".join(lines) + "\n")
    m["ResDegPlanUnchanged"] = "yes" if same else "no"
    return m


def figures(R, figdir):
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "figure.dpi": 300})
    styles = {("IEEE33", "CA"): ("tab:blue", "o"), ("IEEE33", "CO"): ("tab:orange", "s"),
              ("IEEE69", "CA"): ("tab:green", "^"), ("IEEE69", "CO"): ("tab:red", "D")}

    def series(key, scale=1.0):
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        for (net, ds), (c, m) in styles.items():
            xs, ys = [], []
            for ev in LEVELS:
                r = R.get(main_label(net, ds, ev))
                if r is not None:
                    xs.append(ev)
                    ys.append(f(r, key) * scale)
            ax.plot(xs, ys, color=c, marker=m, ms=3.5, lw=1.2, label=f"{net}-{ds}")
        ax.set_xlabel("EV penetration (%)")
        ax.grid(alpha=0.3)
        return fig, ax

    fig, ax = series("total_socket_count")
    ax.set_ylabel("Total sockets")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(figdir / "fig_sockets.pdf"); plt.close(fig)

    fig, ax = series("max_line_loading_pct")
    ax.axhline(100, ls="--", color="k", lw=0.8)
    ax.set_ylabel("Max. feeder-head loading (%)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(figdir / "fig_loading.pdf"); plt.close(fig)

    fig, ax = series("smart_equivalent_annual_cost", 1e-3)
    ax.set_ylabel("EAC (k\\$/yr)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(figdir / "fig_eac.pdf"); plt.close(fig)

    # voltage support bars for California EV20/EV40
    cases = [(net, ev) for net in NETWORKS for ev in (20, 40)]
    cfg = [("no_support", "None"), ("oltc_only", "OLTC"), ("shunt_only", "Shunt"), ("oltc_shunt", "OLTC+Shunt")]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.2
    for i, (key, lab) in enumerate(cfg):
        vals = [f(R[main_label(net, "CA", ev)], f"{key}_vmin") if main_label(net, "CA", ev) in R else 0 for net, ev in cases]
        ax.bar([j + (i - 1.5) * w for j in range(len(cases))], vals, w, label=lab)
    ax.axhline(0.955, ls="--", color="k", lw=0.8)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels([f"{n[4:]}-EV{e}" for n, e in cases])
    ax.set_ylim(0.87, 0.965)
    ax.set_ylabel("Min. voltage (p.u.)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, ncol=4, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(figdir / "fig_vsupport.pdf"); plt.close(fig)


def macros(R, totals, count, homhet, out, source, loc=None, extra=None):
    main = [R[main_label(n, d, e)] for n in NETWORKS for d in DATASETS for e in LEVELS if main_label(n, d, e) in R]
    prem = [-f(r, "saving_pct") for r in main]
    load = [f(r, "max_line_loading_pct") for r in main]
    sock = [int(f(r, "total_socket_count")) for r in main]
    changes, changed_sites, n, gaps, same_sockets = homhet
    m = {
        "ResSource": source,
        "ResMainCount": str(len(main)),
        "ResCostDiffMin": f"{min(prem):+.2f}",
        "ResCostDiffMax": f"{max(prem):+.2f}",
        "ResCostDiffMean": f"{sum(prem)/len(prem):+.2f}",
        "ResLoadMin": f"{min(load):.2f}",
        "ResLoadMax": f"{max(load):.2f}",
        "ResSocketMin": str(min(sock)),
        "ResSocketMax": str(max(sock)),
        "ResSafeNone": f"{totals['no_support']}/{count}",
        "ResSafeOLTC": f"{totals['oltc_only']}/{count}",
        "ResSafeShunt": f"{totals['shunt_only']}/{count}",
        "ResSafeBoth": f"{totals['oltc_shunt']}/{count}",
        "ResHomHetN": str(n),
        "ResHomHetMeanChange": f"{sum(changes)/len(changes):+.2f}" if changes else "--",
        "ResHomHetSiteChanged": str(changed_sites),
        "ResHomHetChangeMin": f"{min(changes):+.1f}" if changes else "--",
        "ResHomHetChangeMax": f"{max(changes):+.1f}" if changes else "--",
        "ResHomHetSavingGapMin": f"{min(gaps):.1f}" if gaps else "--",
        "ResHomHetSavingGapMax": f"{max(gaps):.1f}" if gaps else "--",
        "ResHomHetSameSockets": str(same_sockets),
    }
    # utilization of the installed socket capacity and coincidence of the EV peak
    util = [f(r, "smart_peak_ev_power_kw") / (11.0 * f(r, "total_socket_count")) * 100 for r in main]
    ratio = [f(r, "smart_peak_ev_power_kw") / f(r, "dumb_peak_ev_power_kw") for r in main]
    cpu = [f(r, "cpu_time_sec") / 60 for r in main]
    m.update({"ResUtilMin": f"{min(util):.0f}", "ResUtilMax": f"{max(util):.0f}",
              "ResPeakRatioMin": f"{min(ratio):.2f}", "ResPeakRatioMax": f"{max(ratio):.2f}",
              "ResCpuMin": f"{min(cpu):.0f}", "ResCpuMax": f"{max(cpu):.0f}",
              "ResCapexShareMin": f"{min((f(r,'initial_capex')*0.11683+f(r,'annual_om_cost'))/f(r,'smart_equivalent_annual_cost')*100 for r in main):.0f}",
              "ResCapexShareMax": f"{max((f(r,'initial_capex')*0.11683+f(r,'annual_om_cost'))/f(r,'smart_equivalent_annual_cost')*100 for r in main):.0f}"})
    for ds in DATASETS:
        dd = [-f(r, "saving_pct") for r in main if r["run_label"].split("_")[3] == ds]
        if dd:
            m[f"ResCostDiff{ds}Min"] = f"{min(dd):+.2f}"
            m[f"ResCostDiff{ds}Max"] = f"{max(dd):+.2f}"
    # V2G ablation: EAC change when V2G is enabled, and loss change OLTC+shunt vs. no support (CA)
    v2g = []
    for net in NETWORKS:
        for ev in (20, 40):
            on, off = R.get(main_label(net, "CA", ev)), R.get(f"HET_V2G_OFF_{net}_CA_EV{ev}")
            if on and off:
                v2g.append((f(on, "smart_equivalent_annual_cost") / f(off, "smart_equivalent_annual_cost") - 1) * 100)
    if v2g:
        m.update({"ResVtwoGEacMin": f"{min(v2g):+.2f}", "ResVtwoGEacMax": f"{max(v2g):+.2f}"})
    lossred = [(f(r, "oltc_shunt_loss_mwh") / f(r, "no_support_loss_mwh") - 1) * 100 for r in main
               if r["run_label"].split("_")[3] == "CA"]
    if lossred:
        m.update({"ResLossBothMin": f"{min(lossred):+.1f}", "ResLossBothMax": f"{max(lossred):+.1f}"})
    # magnitudes of reductions (positive numbers for the text)
    sav = [f(r, "saving_pct") for r in main]
    m.update({"ResSavingMin": f"{min(sav):.1f}", "ResSavingMax": f"{max(sav):.1f}"})
    if v2g:
        m.update({"ResVtwoGEacRedMin": f"{-max(v2g):.2f}", "ResVtwoGEacRedMax": f"{-min(v2g):.2f}"})
    if lossred:
        m.update({"ResLossBothRedMin": f"{-max(lossred):.1f}", "ResLossBothRedMax": f"{-min(lossred):.1f}"})
    if changes:
        m.update({"ResHomHetPeakRedMin": f"{-max(changes):.1f}", "ResHomHetPeakRedMax": f"{-min(changes):.1f}"})
    for ds in DATASETS:
        dd = [f(r, "saving_pct") for r in main if r["run_label"].split("_")[3] == ds]
        if dd:
            m[f"ResSaving{ds}Min"] = f"{min(dd):.2f}"
            m[f"ResSaving{ds}Max"] = f"{max(dd):.2f}"
    m.update(location_macros(loc or []))
    m.update(extra or {})
    text = "% AUTO-GENERATED by tools/make_results.py -- do not edit\n"
    text += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
    write(out / "results_macros.tex", text)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    args = ap.parse_args()
    R, path = load(args.results)
    gen = OUT / "generated"
    table_main(R, gen / "tables")
    totals, count = table_vsupport(R, gen / "tables")
    table_sensitivity(R, gen / "tables")
    table_weights(R, gen / "tables")
    homhet = table_homhet(R, gen / "tables")
    loc = table_location(R, gen / "tables")
    figures(R, OUT / "figures")
    figure_location(loc, OUT / "figures")
    extra = table_ablation(R, args.results, gen / "tables")
    extra.update(table_degradation(R, gen / "tables"))
    m = macros(R, totals, count, homhet, gen, Path(args.results).name, loc, extra)
    print(f"Read {len(R)} runs from {path}")
    for k, v in m.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
