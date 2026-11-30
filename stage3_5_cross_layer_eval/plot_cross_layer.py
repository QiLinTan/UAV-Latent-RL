"""Publication-sized comparisons for navigation, timing, and matched failure events."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

LABELS = {
    "A_forest": "A · Forest", "A_aperture": "A · Opening", "B": "B · 55 trees",
    "C": "C · Density transition", "D1": "D1 · Beam", "D2": "D2 · Window",
    "D3": "D3 · Cave", "D4": "D4 · T-mine",
    "A_Stage0": "A · Forest 0", "A_Stage1": "A · Forest 1",
    "A_Stage2": "A · Forest 2", "A_Stage3": "A · Forest 3",
}
CHAIN_COLORS = ("#6b7a93", "#d39027", "#147768")
ENDINGS = (
    ("collision_rate", "Collision", "#bd4041"), ("xy_exit_rate", "XY exit", "#7a5cc4"),
    ("low_z_exit_rate", "Low-Z exit", "#384f8b"), ("high_z_exit_rate", "High-Z exit", "#8098db"),
    ("timeout_rate", "Timeout", "#d7a452"), ("other_terminal_rate", "Other", "#8995a0"),
)
FAILURES = (
    ("F1_rate", "F1", "#a73345"), ("F2_rate", "F2", "#d87746"),
    ("F3_rate", "F3", "#ddb453"), ("F4_rate", "F4", "#468f8a"),
    ("F5_rate", "F5", "#425e98"), ("unclassified_rate", "Unclassified", "#a2a6ae"),
)
HATCHES = ("", "//", "..")


def figure(rows, cols, width, height, title, footer, top=.91):
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    fig.patch.set_facecolor("#fbfcfd")
    fig.subplots_adjust(left=.10, right=.97, bottom=.10, top=top, wspace=.31, hspace=.53)
    fig.suptitle(title, fontsize=18, fontweight="semibold", x=.10, ha="left", y=.98)
    fig.text(.1, .021, footer, fontsize=9, color="#415263", ha="left", va="bottom", linespacing=1.4)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.15)
        ax.tick_params(labelsize=9)
    return fig, axes


def save_figure(fig, folder, name):
    target = folder / name
    temp = target.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=175)
    temp.replace(target)
    plt.close(fig)


def stats(grouped, model, chain, suite, key):
    return grouped[model][chain][suite]["across_seeds"][key]


def use_rates(axis):
    lower, upper = axis.get_ylim()
    axis.set_ylim(min(-.02, lower), max(1.12, upper))
    axis.set_yticks((0, .25, .5, .75, 1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))


def group_bars(ax, run, grouped, suite, key, rate=True):
    width = .23
    for index, (chain, color) in enumerate(zip(run.CHAINS, CHAIN_COLORS, strict=True)):
        for x, model in enumerate(run.MODELS):
            value = stats(grouped, model, chain, suite, key)
            if value["mean"] is None:
                continue
            ax.bar(x + (index - 1) * width, value["mean"], width,
                   yerr=value["sd"], capsize=2, color=color, error_kw={"elinewidth": .8})
    ax.set_xticks(range(len(run.MODELS)), run.MODELS)
    if rate:
        use_rates(ax)


def stack_bars(ax, run, grouped, suite, parts):
    width = .23
    for x, model in enumerate(run.MODELS):
        for index, (chain, hatch) in enumerate(zip(run.CHAINS, HATCHES, strict=True)):
            total = 0.
            for key, _, color in parts:
                height = stats(grouped, model, chain, suite, key)["mean"]
                if height:
                    ax.bar(x + (index - 1) * width, height, width, bottom=total, color=color,
                           hatch=hatch, edgecolor="#ffffff", linewidth=.45)
                    total += height
    ax.set_xticks(range(len(run.MODELS)), run.MODELS)
    use_rates(ax)


def legend(fig, handles, y):
    fig.legend(handles=handles, fontsize=8.5, frameon=False, loc="upper left",
               bbox_to_anchor=(.092, y), ncol=len(handles), borderaxespad=0)


def navigation_abc(run, grouped, folder):
    fig, axes = figure(
        4, 3, 13, 13.5, "Sealed A–C suites · navigation and obstacle clearance",
        "Bars show three-seed means. Whiskers show sample SD. Failure stacks use all episodes.\n"
        "Clearance P10 is computed from the minimum obstacle clearance of each episode.",
        top=.87,
    )
    legend(fig, [Patch(facecolor=color, label=chain) for chain, color in zip(run.CHAINS, CHAIN_COLORS)], .948)
    legend(fig, [Patch(facecolor=color, label=label) for _, label, color in ENDINGS], .921)
    for idx, suite in enumerate(run.SUITES[:4]):
        group_bars(axes[idx, 0], run, grouped, suite, "arrival_rate")
        stack_bars(axes[idx, 1], run, grouped, suite, ENDINGS)
        group_bars(axes[idx, 2], run, grouped, suite, "minimum_clearance_p10_m", rate=False)
        axes[idx, 0].set_ylabel(LABELS[suite], fontweight="semibold")
    for ax, title in zip(axes[0], ("Arrival rate", "Failure composition · chain order as left",
                                   "Minimum clearance P10 (m)"), strict=True):
        ax.set_title(title, loc="left", fontsize=11)
    save_figure(fig, folder, "fig1_suite_abc_overview.png")


def navigation_d(run, grouped, folder):
    fig, axes = figure(
        4, 3, 13, 13.5, "Suite D · topology milestones and failure attribution",
        "Progress is final geodesic progress on the frozen route. Milestones are beam-plane clearance, true window passage,\n"
        "first bend and junction entry, respectively. F1–F5 stacks use all episodes. Whiskers show sample SD.",
        top=.86,
    )
    legend(fig, [Patch(facecolor=color, label=chain) for chain, color in zip(run.CHAINS, CHAIN_COLORS)], .950)
    legend(fig, [Patch(facecolor=color, label=label) for _, label, color in FAILURES], .924)
    for idx, suite in enumerate(run.SUITES[4:]):
        group_bars(axes[idx, 0], run, grouped, suite, "arrival_rate")
        ax = axes[idx, 1]
        for i, (chain, color) in enumerate(zip(run.CHAINS, CHAIN_COLORS, strict=True)):
            for x, model in enumerate(run.MODELS):
                for marker, field, shift in (("o", "geodesic_progress_ratio", -.04), ("D", "key_milestone_rate", .04)):
                    result = stats(grouped, model, chain, suite, field)
                    ax.errorbar(x + (i - 1) * .24 + shift, result["mean"], yerr=result["sd"],
                                fmt=marker, ms=4, color=color, capsize=1.5, elinewidth=.75)
        ax.set_xticks(range(len(run.MODELS)), run.MODELS)
        use_rates(ax)
        stack_bars(axes[idx, 2], run, grouped, suite, FAILURES)
        axes[idx, 0].set_ylabel(LABELS[suite], fontweight="semibold")
    for ax, title in zip(axes[0], ("Arrival rate", "● Geodesic progress   ◆ Milestone",
                                   "Failure buckets · chain order as left"), strict=True):
        ax.set_title(title, loc="left", fontsize=11)
    save_figure(fig, folder, "fig2_suite_d_topology_and_failures.png")


def motion(run, grouped, folder, all_rows):
    fig, axes = figure(
        3, 3, 15, 13, "Motion quality · arrival, tracking and solver latency",
        "Direct A–C control-rate telemetry and Direct tracking/timing were not collected; missing series are omitted.\n"
        "Direct Suite D jerk uses archived 120 Hz velocity. Boxes summarize individual episode P99 values across three seeds.",
        top=.89,
    )
    legend(fig, [Patch(facecolor=color, label=chain) for chain, color in zip(run.CHAINS, CHAIN_COLORS)], .95)
    markers = ("o", "s", "^", "v", "P", "X", "d", "*")
    suite_codes = ("AF", "AO", "B", "C", "D1", "D2", "D3", "D4")
    legend(fig, [Line2D([0], [0], marker=m, color="#44576b", lw=0, label=s)
                 for m, s in zip(markers, suite_codes)], .926)
    for idx, model in enumerate(run.MODELS):
        jerk, track, timing = axes[idx]
        for chain_index, (chain, color) in enumerate(zip(run.CHAINS, CHAIN_COLORS, strict=True)):
            for x, (suite, marker) in enumerate(zip(run.SUITES, markers, strict=True)):
                y = stats(grouped, model, chain, suite, "arrival_rate")
                x_jerk = stats(grouped, model, chain, suite, "actual_jerk_rms_mps3")
                if x_jerk["mean"] is not None:
                    jerk.scatter(x_jerk["mean"], y["mean"], color=color, marker=marker, s=32, alpha=.9)
                rmse = stats(grouped, model, chain, suite, "tracking_rmse_mps")
                if rmse["mean"] is not None:
                    track.errorbar(x + (chain_index - 1.5) * .26, rmse["mean"], yerr=rmse["sd"],
                                   fmt=marker, ms=4, color=color, capsize=2)
                walls = [np.percentile(samples, 99)
                         for seed in run.SEEDS for episode in all_rows[model, seed, chain][suite]
                         if (samples := (episode["execution"] or {}).get("solver_wall_ms"))]
                if walls:
                    boxes = timing.boxplot(walls, positions=[x + (chain_index - 1.5) * .30], widths=.25,
                                           showfliers=False, patch_artist=True, manage_ticks=False)
                    boxes["boxes"][0].set(facecolor=color, alpha=.67, edgecolor=color)
                    boxes["medians"][0].set(color="#202b35")
        jerk.set_xscale("log")
        jerk.set_xlabel("Actual jerk RMS (m/s³, log scale)")
        jerk.set_ylabel(f"{model} · arrival rate", fontweight="semibold")
        use_rates(jerk)
        track.set_ylabel("Tracking RMSE (m/s)")
        timing.set_ylabel("Per-episode solver P99 (ms)")
        for ax in (track, timing):
            ax.set_xticks(range(8), suite_codes)
            ax.set_xlim(-.5, 7.5)
    for ax, title in zip(axes[0], ("Jerk vs. arrival rate", "Tracking by suite", "Solver P99 distribution"), strict=True):
        ax.set_title(title, loc="left", fontsize=11)
    save_figure(fig, folder, "fig3_motion_quality_pareto.png")


def painpoints(run, pairs, folder):
    fig, axes = figure(
        2, 3, 14, 12, "Zero-shot pain points · newly affected matched episodes",
        "Cells count episodes pooled over Seeds 43–45. A new event appears under Lat and is absent under the reference.\n"
        "Passage applies to true opening/window passage. A dot indicates no applicable passage check.\n"
        "Stall uses at least one frozen E03-style window in a previously stall-free episode.",
        top=.86,
    )
    fig.subplots_adjust(left=.19, hspace=.55)
    groups = (*("A_Stage" + str(i) for i in range(4)), *run.SUITES[1:])
    metrics = (("new_timeout", "New timeout"), ("lost_opening", "Lost passage"),
               ("new_stall_window", "New stall window"))
    panels = []
    for row, reference in enumerate(run.CHAINS[:2]):
        for col, (key, heading) in enumerate(metrics):
            panel = np.full((len(groups), len(run.MODELS)), np.nan)
            for i, group in enumerate(groups):
                for j, model in enumerate(run.MODELS):
                    cases = [pair[key] for pair in pairs if pair["reference"] == reference and pair["model"] == model
                             and (pair["suite"] == group or
                                  pair["suite"] == "A_forest" and group == f"A_Stage{pair['forest_stage']}")]
                    observed = [value for value in cases if value is not None]
                    if observed:
                        panel[i, j] = sum(observed)
            panels.append((row, col, heading, reference, panel))
    vmax = max(1, *(np.nanmax(panel) for _, _, _, _, panel in panels))
    for row, col, heading, reference, panel in panels:
        ax = axes[row, col]
        ax.grid(False)
        ax.imshow(panel, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
        ax.set_title(heading, fontsize=11, loc="left")
        ax.set_xticks(range(len(run.MODELS)), run.MODELS)
        ax.set_yticks(range(len(groups)), [LABELS[g] for g in groups] if col == 0 else [])
        if col == 0:
            bounds = ax.get_position()
            fig.text(bounds.x0, bounds.y1 + .035, f"Lat vs. {reference}", fontsize=12,
                     fontweight="semibold", ha="left", va="bottom")
        for (i, j), value in np.ndenumerate(panel):
            ax.text(j, i, "·" if np.isnan(value) else f"{value:.0f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if value >= .62 * vmax else "#28323e")
    save_figure(fig, folder, "fig4_zero_shot_painpoints.png")


def make_plots(run, grouped, pairs, all_rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#1b2d3c",
                         "axes.labelcolor": "#1b2d3c", "axes.titlecolor": "#1b2d3c"})
    folder = run.HERE / "plots"
    folder.mkdir(exist_ok=True)
    navigation_abc(run, grouped, folder)
    navigation_d(run, grouped, folder)
    motion(run, grouped, folder, all_rows)
    painpoints(run, pairs, folder)
