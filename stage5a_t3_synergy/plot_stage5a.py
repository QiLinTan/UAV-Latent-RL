"""Render Stage 5A fixed-cohort and matched-case diagnostics."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from report_stage5a import PAIN
from stage5_paths import ARM_ORDER, BLACKBOX, DIFF, HERE, RUNS


COLORS = dict(zip(ARM_ORDER, ("#157d72", "#c97534", "#345677", "#7963a1", "#9a5260"), strict=True))
LABELS = dict(zip(ARM_ORDER, ("Diff UK-QP", "Blackbox UK-QP", "Direct", "ZeroShot FF", "ZeroShot Lat"), strict=True))
SUITES = ("A_forest", "A_aperture", "B", "C", "D1", "D2", "D3", "D4")
SUITE_LABEL = dict(zip(SUITES, ("A forest", "A opening", "B 55 trees", "C corridor", "D1 beam", "D2 window", "D3 cave", "D4 mine"), strict=True))


def frame(rows, cols, size, title, subtitle, note):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.patch.set_facecolor("#f7fafb")
    fig.subplots_adjust(left=.075, right=.974, bottom=.145, top=.79, wspace=.43, hspace=.64)
    fig.text(.075, .957, title, fontsize=20, weight="semibold", color="#1a3041", va="top")
    fig.text(.075, .91, subtitle, fontsize=10, color="#40586a", va="top")
    fig.text(.075, .035, note, fontsize=8.3, color="#40586a", va="bottom")
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.17)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    return fig, axes


def group_legend(fig, groups):
    fig.legend([Patch(color=COLORS[group]) for group in groups], [LABELS[group] for group in groups],
               loc="upper left", bbox_to_anchor=(.068, .89), frameon=False, fontsize=9, ncol=len(groups))


def save(fig, name):
    target = HERE / "plots" / name
    target.parent.mkdir(exist_ok=True)
    temp = target.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=165)
    temp.replace(target)
    plt.close(fig)


def series(ax, x, values, group, **style):
    ax.plot(x, np.array(values, dtype=float), color=COLORS[group], lw=1.7, **style)


def minute_subtitle(report):
    return " · ".join(f"{LABELS[group]} {report['training'][group]['result']['wall_seconds']/3600:.2f} h"
                      for group in RUNS)


def training(report):
    fig, axes = frame(3, 3, (15, 11.3), "240k training dynamics", f"Seed43 · {minute_subtitle(report)}",
                      "Each point summarizes 2,000 transitions. Curriculum steps use the exact promotion transition.\n"
                      "The shaded region in the branch panel marks the earlier 0.25–4.0 smoke band. Pullback is applied to Diff only.")
    group_legend(fig, RUNS)
    level, stage, loss, q, saturation, branch, conflict, pull, active = axes.ravel()
    for group, data in report["training"].items():
        records = data["telemetry"]
        x = [row["step"]/1000 for row in records]
        promotions = data["promotions"]
        for idx, ax in enumerate((level, stage)):
            xs = [0] + [p["step"]/1000 for p in promotions] + [240]
            ys = [0] + [p["after"][idx] for p in promotions]
            ax.step(xs, ys + [ys[-1]], where="post", color=COLORS[group], lw=1.8,
                    ls="--" if group == BLACKBOX else "-")
        for ax, key in ((loss, "critic_loss"), (q, "q1_mean"), (saturation, "actor_saturation"),
                        (branch, "near_over_far"), (conflict, "behavior_conflict"), (active, "active_fraction")):
            series(ax, x, [row.get(key) for row in records], group)
        series(q, x, [row.get("q2_mean") for row in records], group, ls="--")
        series(conflict, x, [row["behavior_conflict_p95"] for row in records], group, ls="--", alpha=.65)
        if group == DIFF:
            share = [r["actor_pull"]/(abs(r["actor_negative_q"])+r["actor_pull"])
                     if "actor_pull" in r and abs(r["actor_negative_q"])+r["actor_pull"] > 0 else None for r in records]
            series(pull, x, share, group, ls="--", label="Absolute loss share")
            series(pull, x, [r.get("pull_over_q_gradient") for r in records], group, label="Gradient ratio")
    for ax, title in zip(axes.ravel(), ("RV1 start level", "Obstacle stage", "Critic loss", "Twin Q mean · Q2 dashed",
                        "Actor saturation", "Actor near/far gradient", "Behavior conflict · P95 dashed",
                        "Pullback contribution", "Active constraints in Replay batch"), strict=True):
        ax.set(title=title, xlim=(0, 240), xlabel="Transitions (thousands)")
    level.set(yticks=range(5), ylim=(-.25, 4.25))
    stage.set(yticks=range(4), ylim=(-.25, 3.25))
    for ax in (loss, branch, pull):
        ax.set_yscale("log")
    branch.axhspan(.25, 4, color="#a6d1c6", alpha=.20)
    pull.axhline(1, color="#9a5260", lw=1., ls=":")
    pull.legend(loc="upper right", frameon=False, fontsize=7)
    for ax in (saturation, active):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "fig1_training_dynamics_240k.png")


def fixed_curves(report):
    fixed = report["fixed80"]
    fig, axes = frame(2, 4, (16.4, 8.5), "Fixed forest learning curves", "Seed43 · 80 fixed maps at each of five checkpoints",
                      "Each forest stage has 20 paired maps. Jerk and tracking pool 120 Hz samples.\n"
                      "Direct motion samples for fixed forests were not collected in the archive and are omitted.")
    groups = ARM_ORDER[:3]
    group_legend(fig, groups)
    x = [int(node)//1000 for node in fixed]
    panels = [(key, "arrival_rate", "Overall arrival" if key == "ALL" else f"{key} arrival", True)
              for key in ("ALL", "Stage0", "Stage1", "Stage2", "Stage3")]
    panels += [("ALL", "actual_jerk_rms_mps3", "Actual jerk RMS (m/s³)", False),
               ("ALL", "tracking_rmse_mps", "Tracking RMSE (m/s)", False),
               ("ALL", "minimum_clearance_p10_m", "Minimum clearance P10 (m)", False)]
    for ax, (subset, key, title, rate) in zip(axes.ravel(), panels, strict=True):
        for group in groups:
            y = [rows[group][subset][key] for rows in fixed.values()]
            if any(value is not None for value in y):
                series(ax, x, y, group, marker="o", ms=3.5)
        ax.set(title=title, xlabel="Checkpoint (thousands)", xticks=x)
        if rate:
            ax.set_ylim(-.025, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "fig2_fixed80_learning_curves.png")


def sealed_comparison(report):
    fig, axes = frame(2, 5, (20, 11.5), "Sealed 224-map comparison", "Seed43 · 200k and 240k checkpoints against frozen T4 and Stage 3.5 archives",
                      "Stage 3.5 ZeroShot references reuse the 240k T3 policy in both rows. Uncollected Direct A/B/C motion is omitted.\n"
                      "Milestones are true A opening crossing, D1 beam clearance, D2 window crossing, D3 first bend and D4 junction entry.")
    fig.subplots_adjust(top=.80, bottom=.133, hspace=.49, wspace=.46)
    group_legend(fig, ARM_ORDER)
    panels = (("arrival_rate", "Arrival", True, SUITES), ("minimum_clearance_p10_m", "Min. clearance P10 (m)", False, SUITES),
              ("actual_jerk_rms_mps3", "Actual jerk RMS (m/s³)", False, SUITES),
              ("geodesic_progress_ratio", "Geodesic progress", True, SUITES[4:]),
              ("key_milestone_rate", "Milestone reached", True, ("A_aperture", *SUITES[4:])))
    for axis_row, (node, scores) in zip(axes, report["sealed224"].items(), strict=True):
        for ax, (field, title, rate, suites) in zip(axis_row, panels, strict=True):
            positions = np.arange(len(suites), dtype=float)
            width = .15
            for i, group in enumerate(ARM_ORDER):
                values = [scores[group][suite]["opening_pass_rate" if suite == "A_aperture" and field == "key_milestone_rate" else field]
                          for suite in suites]
                ax.barh(positions + (i-2)*width, np.asarray(values, dtype=float), height=width*.9, color=COLORS[group])
            ax.set(title=f"{int(node)//1000}k · {title}", yticks=positions,
                   yticklabels=[SUITE_LABEL[suite] for suite in suites])
            ax.invert_yaxis()
            if rate:
                ax.set_xlim(0, 1.035)
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(fig, "fig3_sealed_224_master_comparison.png")


def recovery(report):
    measures = ("Net arrivals", "Net timeout\nrepairs", "Net opening\nrepairs", "Net E03 episode\nrepairs")
    comparison = report["sealed_paired_deltas"]
    baseline = ARM_ORDER[-1]
    references = (baseline, BLACKBOX)
    values = {}
    for node, pair in comparison.items():
        for ref in references:
            values[node, ref] = np.array([[pair[ref][suite]["paired"]["arrival_delta"],
                                          pair[ref][suite]["net_timeout_repairs"],
                                          pair[ref][suite]["net_opening_repairs"],
                                          pair[ref][suite]["net_e03_episode_repairs"]] for suite in PAIN], dtype=float)
    limit = max(1., max(float(np.nanmax(np.abs(matrix))) for matrix in values.values()))
    fig, axes = frame(2, 2, (13, 9.5), "Paired recovery on difficult scenarios",
                      "Seed43 · T3 Diff UK-QP against ZeroShot Lat and Blackbox UK-QP",
                      "Cells count net repaired episodes across paired cases. Positive is favorable to Diff.\n"
                      "E03 marks episodes with at least one frozen stall window. Opening crossings apply to A Opening and D2 Window.")
    fig.subplots_adjust(top=.81, bottom=.19, hspace=.63, wspace=.35, right=.89)
    for axis_row, node in zip(axes, comparison, strict=True):
        for ax, ref in zip(axis_row, references, strict=True):
            matrix = values[node, ref]
            heat = ax.imshow(matrix, cmap="RdYlGn", vmin=-limit, vmax=limit, aspect="auto")
            ax.set(title=f"{int(node)//1000}k vs {LABELS[ref]}", xticks=range(len(measures)),
                   xticklabels=measures, yticks=range(len(PAIN)), yticklabels=[SUITE_LABEL[key] for key in PAIN])
            ax.grid(False)
            for (y, x), value in np.ndenumerate(matrix):
                if np.isnan(value):
                    ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor="#e7eaed", edgecolor="#c1c8ce", hatch="//"))
                label = f"{int(value):+d}" if np.isfinite(value) else "—"
                ax.text(x, y, label, ha="center", va="center", fontsize=10, color="#18262d")
    fig.colorbar(heat, cax=fig.add_axes([.92, .24, .017, .50]), label="Net episodes")
    save(fig, "fig4_painpoint_recovery_heatmap.png")


def generate(report):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    training(report)
    fixed_curves(report)
    sealed_comparison(report)
    recovery(report)
