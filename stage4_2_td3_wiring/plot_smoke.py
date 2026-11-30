"""Render the frozen-seed training and evaluation comparisons."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
COLORS = {"Smoke-Diff": "#17786b", "Smoke-Blackbox": "#ad6b32"}


def figure(title, note):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.7))
    fig.subplots_adjust(left=.085, right=.975, bottom=.15, top=.85, hspace=.55, wspace=.33)
    fig.patch.set_facecolor("#f8fafb")
    fig.suptitle(title, x=.085, y=.98, ha="left", fontsize=17, fontweight="semibold", color="#1a3041")
    fig.text(.085, .034, note, ha="left", va="bottom", fontsize=8.5, color="#40586a")
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.17)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8.5)
    return fig, axes


def line(ax, rows, key, color, label=None, style="-"):
    x = np.asarray([row["step"]/1000 for row in rows])
    y = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
    ax.plot(x, y, style, color=color, lw=1.75, label=label)


def save(fig, name):
    dest = HERE / "plots" / name
    dest.parent.mkdir(exist_ok=True)
    temp = dest.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=175)
    temp.replace(dest)
    plt.close(fig)


def health(report):
    fig, axes = figure(
        "Training health · Seed 43, 20k transitions per group",
        "Curves summarize 1,000-transition windows. The first 5,000 decisions use frozen random exploration.\n"
        "Gradient norms are measured before clipping. Near/far norms refer to the Actor branches.",
    )
    loss, q, actor, critic, branches, course = axes.ravel()
    for group, rows in report["telemetry"].items():
        color = COLORS[group]
        line(loss, rows, "critic_loss", color, group)
        line(q, rows, "q1_mean", color)
        line(q, rows, "q2_mean", color, style="--")
        line(actor, rows, "actor_gradient", color)
        line(critic, rows, "critic_gradient", color)
        line(branches, rows, "near_over_far", color)
        x = [row["step"]/1000 for row in rows]
        course.step(x, [row["start_level"] for row in rows], color=color, lw=1.65, where="post")
        course.step(x, [row["obstacle_stage"] for row in rows], color=color, ls="--", lw=1.65, where="post")
    handles, labels = loss.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.08,.925), frameon=False, ncol=2)
    titles = ("Critic loss", "Twin Q means · Q2 dashed", "Actor gradient norm", "Critic gradient norm",
              "Actor near/far gradient", "Curriculum · obstacle stage dashed")
    for ax, title in zip(axes.ravel(), titles, strict=True):
        ax.set(title=title, xlabel="Transitions (thousands)", xlim=(0, 20))
    for ax in (loss, actor, critic, branches):
        ax.set_yscale("log")
    branches.axhspan(.25,4, color="#a6d1c6", alpha=.20)
    branches.set_yticks([.25, 1, 4], ["0.25", "1", "4"])
    course.set(ylim=(-.25, 4.25), yticks=range(5))
    if all(row["start_level"] == row["obstacle_stage"] == 0
           for rows in report["telemetry"].values() for row in rows):
        course.text(.5, .22, "Both groups stayed at Level0 / Stage0", ha="center", transform=course.transAxes,
                    fontsize=8, color="#40586a")
    save(fig, "fig1_smoke_training_health.png")


def synergy(report):
    fig, axes = figure(
        "Intent–execution conflict, update cost and paired evaluation",
        "Evaluation uses the same 20 Stage0 and 20 Stage1 validation maps at each checkpoint.\n"
        "Behavior conflict uses actual CPU Clarabel terminal actions. GPU update time includes policy-delay averaging.",
    )
    conflict, pull, timing, stages0, stages1, constraint = axes.ravel()
    for group, rows in report["telemetry"].items():
        color = COLORS[group]
        line(conflict, rows, "behavior_conflict", color, group)
        line(constraint, rows, "behavior_active_fraction", color)
        if group == "Smoke-Diff":
            line(pull, rows, "pull_over_q_gradient", color, "Gradient ratio")
            share = []
            for row in rows:
                if "actor_pull" in row:
                    weight = row["actor_pull"]
                    total = abs(row["actor_negative_q"]) + weight
                    if total > 0:
                        share.append(dict(step=row["step"], loss_share=weight / total))
            line(pull, share, "loss_share", "#62778f", "Absolute loss share", style="--")
    handles, labels = conflict.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.08,.925), frameon=False, ncol=2)
    conflict.set(title="Behavior intent–execution L2", xlabel="Transitions (thousands)")
    pull.set(title="Actor pullback contribution", xlabel="Transitions (thousands)", yscale="log")
    pull.axhline(1, color="#ae4a50", lw=1., ls="--")
    pull.legend(frameon=False, fontsize=7.5)
    constraint.set(title="Active safety constraints", xlabel="Transitions (thousands)")
    constraint.yaxis.set_major_formatter(PercentFormatter(1))
    groups = list(report["telemetry"])
    for index, group in enumerate(groups):
        rows = report["telemetry"][group][5:]
        cpu = np.mean([r["interaction_ms"] for r in rows])
        gpu = np.mean([r["gpu_update_ms_per_transition"] for r in rows])
        total = np.mean([1000*r["seconds"]/r["transitions_in_window"] for r in rows])
        timing.bar(index, cpu, color="#62778f", width=.55, label="Interaction" if index==0 else None)
        timing.bar(index, gpu, bottom=cpu, color="#cc9243", width=.55, label="GPU updates" if index==0 else None)
        timing.bar(index, total-cpu-gpu, bottom=cpu+gpu, color="#bfc7ce", width=.55,
                   label="Replay and host overhead" if index==0 else None)
    timing.set(title="Wall time per transition", ylabel="Mean ms after warmup")
    timing.set_xticks(range(2), ("Diff", "Blackbox"))
    timing.legend(loc="lower center", bbox_to_anchor=(.5, .02), fontsize=7.5,
                  framealpha=.94, facecolor="white", edgecolor="none")
    outcomes = (("success", "Arrival", "#178371"), ("collision", "Collision", "#bd4b53"),
                ("timeout", "Timeout", "#d29a45"), ("bounds", "Bounds", "#687bb1"),
                ("other", "Other", "#9ea9ad"))
    for stage, ax in enumerate((stages0, stages1)):
        for slot, (node, group) in enumerate((x,g) for x in ("10000", "20000") for g in groups):
            values = report["evaluation"][group][node]["totals"][f"stage{stage}"]["terminals"]
            values = dict(values)
            values["bounds"] = sum(values.get(reason, 0) for reason in ("xy_bound","low_height_bound","high_height_bound"))
            values["other"] = 20 - sum(values.get(k,0) for k in ("success","collision","timeout","bounds"))
            bottom = 0
            for name, label, shade in outcomes:
                height = values.get(name,0)/20
                ax.bar(slot, height, bottom=bottom, width=.65, color=shade, label=label if slot==0 else None)
                bottom += height
        ax.set(title=f"Stage{stage} fixed evaluation", ylim=(0, 1.04))
        ax.set_xticks(range(4), ("10k\nDiff", "10k\nBlackbox", "20k\nDiff", "20k\nBlackbox"))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = stages0.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=5, fontsize=8, loc="upper left",
               bbox_to_anchor=(.08, .101))
    save(fig, "fig2_smoke_synergy_and_eval.png")


def generate(report):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    health(report)
    synergy(report)


if __name__ == "__main__":
    import json

    generate(json.loads((HERE / "stage4_2_smoke_report.json").read_text(encoding="utf-8")))
