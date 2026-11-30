"""Render the three Seed43 comparison figures from checked evaluation records."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report_t5 import BLACKBOX, DIFF, DIRECT, GROUP, LABELS, ZERO
from summarize_cross_layer import terminal
from t5_wiring import HERE


PLOTS = HERE / "plots"
COLORS = {GROUP: "#11796b", DIRECT: "#6263a6", ZERO: "#bb6d27", DIFF: "#3676b4", BLACKBOX: "#76828d"}
SHORT = {GROUP: "T5-Diff", DIRECT: "T5-Direct", ZERO: "T5-ZeroShot-Lat", DIFF: "T3-Diff", BLACKBOX: "T3-Blackbox"}
TICKS = {"ALL": "All", "A_forest": "A Forest", "A_aperture": "A Opening", "B": "B 55 trees", "C": "C Corridor",
         "D1": "D1 Beam", "D2": "D2 Window", "D3": "D3 Cave", "D4": "D4 Mine"}
SEALED = tuple(TICKS)


def setup():
    PLOTS.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "#f8fafb",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#abb4bd",
                         "axes.titleweight": "semibold", "axes.labelcolor": "#25394a",
                         "xtick.color": "#354a5b", "ytick.color": "#354a5b", "font.size": 10,
                         "legend.frameon": False, "grid.color": "#dce3e8", "grid.linewidth": .7,
                         "savefig.facecolor": "white"})


def decorated(axis, title, ylabel=None):
    axis.set_title(title, loc="left", color="#162b3b", pad=10)
    if ylabel:
        axis.set_ylabel(ylabel)
    axis.set_axisbelow(True)
    axis.grid(axis="y")


def save(fig, name, title, note=None):
    fig.suptitle(title, x=.04, ha="left", weight="bold", size=17, color="#162b3b")
    if note:
        fig.text(.04, .016, note, ha="left", va="bottom", fontsize=9, color="#465968")
    path = PLOTS / name
    temp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(temp, dpi=165)
    temp.replace(path)
    plt.close(fig)


def trace_line(axis, records, key, label, color, **kwargs):
    points = [(row["step"] / 1000, row[key]) for row in records if row.get(key) is not None]
    if points:
        axis.plot(*zip(*points), label=label, color=color, linewidth=1.65, **kwargs)


def training(report):
    fig, grid = plt.subplots(3, 2, figsize=(14.4, 9.7), layout="constrained")
    fig.get_layout_engine().set(rect=(0, .05, 1, .95))
    a, b, c, d, e, f = grid.flat
    for group in (GROUP, DIFF):
        rows, color = report["training"][group]["telemetry"], COLORS[group]
        progression = report["training"][group]["promotions"]
        steps = [0, *(row["step"]/1000 for row in progression), 240]
        for index, (style, label) in enumerate((("-", "RV1 level"), ("--", "Obstacle stage"))):
            levels = [0, *(row["after"][index] for row in progression), rows[-1][("start_level", "obstacle_stage")[index]]]
            a.step(steps, levels, where="post", color=color, linestyle=style, linewidth=1.55,
                   label=f"{SHORT[group]} {label}")
        trace_line(b, rows, "critic_loss", SHORT[group], color)
        trace_line(c, rows, "actor_saturation", SHORT[group], color)
        trace_line(d, rows, "behavior_conflict", SHORT[group], color)
        trace_line(d, rows, "behavior_conflict_p95", f"{SHORT[group]} P95", color, linestyle=":")
        trace_line(e, rows, "near_over_far", SHORT[group], color)
    rows = report["training"][GROUP]["telemetry"]
    steps = [row["step"]/1000 for row in rows]
    for field, name, color in (("alpha_t", "α  near-branch weight", "#20689a"), ("s_t", "s  feature scale", "#11796b")):
        values = [row["modulation"][field] for row in rows]
        f.plot(steps, [r["mean"] for r in values], color=color, linewidth=1.7, label=name)
        f.fill_between(steps, [r["p05"] for r in values], [r["p95"] for r in values], color=color, alpha=.14)
    decorated(a, "Curriculum progression", "Level / stage")
    decorated(b, "Twin critic loss", "MSE sum")
    decorated(c, "Actor saturation", "Fraction |a| ≥ 0.99")
    decorated(d, "Behavior intent–execution conflict", "Normalized L2")
    decorated(e, "Near-to-far branch gradient ratio", "Norm ratio")
    decorated(f, "T5 modulation during training", "Mean and P05–P95")
    b.set_yscale("log")
    e.set_yscale("log")
    e.axhspan(.25, 4, color="#a8b7c4", alpha=.15)
    for axis in grid.flat:
        axis.set(xlim=(0, 240), xlabel="Training transitions (k)")
        axis.legend(loc="best", fontsize=8, ncols=2)
    save(fig, "fig1_t5_vs_t3_training_240k.png", "T5 and T3 training through 240k transitions",
         "Seed43 · 2,000-transition windows · dotted lines show the P95 intent–execution conflict.")


def bars(axis, data, labels, suites, key, *, scale=1., partial=False):
    x = np.arange(len(suites))
    width = .78 / len(labels)
    for index, label in enumerate(labels):
        centers = x + (index-(len(labels)-1)/2)*width
        for slot, suite in enumerate(suites):
            stats = data[label][suite]
            value = stats.get(key)
            is_partial = False
            if value is None and partial:
                value = stats.get(key+"_available_only")
                is_partial = value is not None
            if value is None:
                axis.plot(centers[slot], 0, marker="_", color=COLORS[label], alpha=.55, clip_on=False)
                continue
            axis.bar(centers[slot], value*scale, width*.90, color="white" if is_partial else COLORS[label],
                     edgecolor=COLORS[label], hatch="///" if is_partial else None, linewidth=.95)
            if is_partial:
                axis.annotate(f"{stats[key+'_coverage']}/{stats['episodes']}", (centers[slot], value*scale),
                              xytext=(0, 3), textcoords="offset points", ha="center", size=7, color=COLORS[label])
    axis.set_xticks(x, [TICKS[s] for s in suites], rotation=32 if len(suites)>5 else 0, ha="right" if len(suites)>5 else "center")


def overview(report):
    fig, grid = plt.subplots(3, 2, figsize=(16.2, 11.3), layout="constrained")
    fig.get_layout_engine().set(rect=(0, .06, 1, .91))
    a, b, c, d, e, f = grid.flat
    data = report["sealed224"][240000]
    for label in (GROUP, DIRECT, DIFF, BLACKBOX):
        fixed = report["fixed80"]
        a.plot([node/1000 for node in fixed], [100*arms[label]["ALL"]["arrival_rate"] for arms in fixed.values()],
               marker="o", linewidth=1.8, color=COLORS[label])
    a.set(xlabel="Training transitions (k)", ylim=(0, 104), xticks=(80,120,160,200,240))
    decorated(a, "Fixed forest · five checkpoints, 80 cases each", "Arrival rate (%)")
    for axis, key, title, unit, scale, subsets in (
        (b, "arrival_rate", "Sealed scenarios · arrivals", "Arrival rate (%)", 100, SEALED),
        (c, "collisions", "Sealed scenarios · collisions", "Episodes", 1, SEALED),
        (d, "true_openings", "Physical opening and window crossings", "Episodes", 1, ("A_aperture", "D2")),
        (e, "minimum_clearance_p10_m", "Minimum-clearance distribution", "P10 (m)", 1, SEALED),
        (f, "jerk_pre_contact", "First-contact-truncated flight jerk", "Pooled RMS (m/s³)", 1, SEALED),
    ):
        bars(axis, data, LABELS, subsets, key, scale=scale, partial=key == "jerk_pre_contact")
        decorated(axis, title, unit)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLORS[name], label=SHORT[name]) for name in LABELS],
               loc="upper center", bbox_to_anchor=(.5, .967), ncols=5)
    save(fig, "fig2_fixed80_and_sealed224_overview.png", "Seed43 fixed forest and sealed 224-case results",
         "Sealed bars use the 240k endpoint. Hatched jerk bars cover the annotated number of archived cases. "
         "Baseline dashes mark missing samples.")


def choose_timeline(rows, archived):
    by_id = {row["navigation"]["id"]: row for row in archived}
    recovered = [row for row in rows if terminal(row) == "success" and
                 terminal(by_id[row["navigation"]["id"]]) != "success"]
    cohort = sorted(recovered or rows, key=lambda r: (r["navigation"]["duration_s"], r["navigation"]["id"]))
    return cohort[len(cohort)//2], bool(recovered)


def modulation(report, candidate, sealed):
    fig, grid = plt.subplots(3, 2, figsize=(15.2, 11.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, .06, 1, .925))
    focus = ("C", "B", "D3", "D4")
    for axis, suite in zip(grid.flat, focus):
        row, recovered = choose_timeline(candidate[240000,suite], sealed[240000][ZERO][suite])
        matrix = np.asarray(row["modulation_timeline"], dtype=float)
        seconds = matrix[:, 0] / 240
        axis.plot(seconds, matrix[:, 8], color="#20689a", linewidth=1.6, label="α near weight")
        axis.plot(seconds, matrix[:, 9], color="#11796b", linewidth=1.6, label="s scale")
        if suite == "C":
            dense = (matrix[:, 1] >= -4) & (matrix[:, 1] <= 4)
            axis.fill_between(seconds, .23, 1.04, where=dense, color="#cda06a", alpha=.22, label="Dense segment")
        if row["first_contact_tick"] is not None:
            axis.axvline(row["first_contact_tick"]/240, color="#a13f4b", linestyle=":", label="First contact")
        tag = "recovered case" if recovered else f"{terminal(row)} case"
        axis.set(xlabel="Simulation time (s)", ylim=(.23, 1.04))
        decorated(axis, f"{TICKS[suite]} · {row['navigation']['id']} · {tag}", "Weight / scale")
        axis.legend(loc="best", fontsize=8)
    labels = (GROUP, ZERO, DIFF, BLACKBOX, DIRECT)
    data = report["sealed224"][240000]
    a, b = grid[-1]
    bars(a, data, labels, focus, "arrival_rate", scale=100)
    bars(b, data, labels, focus, "e03_stall_window_fraction", scale=100)
    decorated(a, "Focused suites · arrival rate", "%")
    decorated(b, "Focused suites · E03 stall windows", "% of eligible windows")
    from matplotlib.patches import Patch
    for axis in (a, b):
        axis.legend(handles=[Patch(color=COLORS[name], label=SHORT[name]) for name in labels],
                    loc="best", ncols=2, fontsize=8)
    save(fig, "fig3_t5_modulation_and_suite_c_d.png", "Closed-loop T5 modulation and difficult-suite outcomes",
         "Representative traces use the median duration recovered case against ZeroShot-Lat when available, "
         "or the median duration case in the suite.")


def build_plots(report, candidate, sealed):
    setup()
    training(report)
    overview(report)
    modulation(report, candidate, sealed)
