"""Latency and numerical-retention comparisons using the fixed Stage 4.1 fixture."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
COLORS = ("#627892", "#c78631", "#168579")
TRACK_NAMES = {"track_a": "ALM–SSN", "track_b": "Fused CUDA"}


def export(fig, name):
    output = HERE / "plots"
    output.mkdir(exist_ok=True)
    dest = output / name
    temp = dest.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=175, facecolor="#f8fafb")
    temp.replace(dest)
    plt.close(fig)


def title(fig, heading, foot):
    fig.suptitle(heading, x=.09, y=.98, ha="left", fontweight="semibold", fontsize=17, color="#203444")
    fig.text(.09, .025, foot, ha="left", va="bottom", fontsize=8.5, color="#425668")


def latency(report, baseline):
    ref = baseline["gate_results"]["gate3"]["modes"]["implicit_fp"]
    bars = [("Stage 4.1\nGraph · Mixed", ref)]
    for key, track in report["tracks"].items():
        for mode, rows in track.get("gate3", {}).get("timings", {}).items():
            for workload, entry in rows.items():
                if "total_ms" in entry:
                    label = f"{TRACK_NAMES[key]}\n{'Graph' if mode == 'cuda_graph' else 'Eager'} · {workload.title()}"
                    bars.append((label, entry))
    fig, (ax, ratio_ax) = plt.subplots(2, 1, figsize=(max(11, 1.30 * len(bars)), 8))
    fig.subplots_adjust(left=.09, right=.97, top=.86, bottom=.17, hspace=.46)
    title(fig, "GPU forward speedup · 256 frames, 36 slots",
          "Bars show 200 synchronized forward/backward passes per workload and mode. "
          "Speedup uses the Stage 4.1 mixed-batch CUDA Graph baseline.")
    positions = np.arange(len(bars))
    forward = np.array([row["forward_ms"]["mean"] for _, row in bars])
    backward = np.array([row["backward_ms"]["mean"] for _, row in bars])
    total = forward + backward
    ax.bar(positions, forward, color=COLORS[0], label="Forward")
    ax.bar(positions, backward, bottom=forward, color=COLORS[1], label="Backward")
    ax.axhline(8, color="#b2444e", ls="--", lw=1.1, label="8 ms gate")
    ax.set(yscale="log", ylim=(max(.1, total.min() / 2), total.max() * 1.7), ylabel="Mean latency (ms, log scale)")
    ax.legend(frameon=False, fontsize=8)
    for x, ms in enumerate(total):
        ax.text(x, ms * 1.08, f"{ms:.2f}", ha="center", fontsize=8)
    ratios = ref["total_ms"]["mean"] / total
    ratio_ax.bar(positions, ratios, color=COLORS[2])
    ratio_ax.set(ylabel="Speedup (×)", ylim=(0, ratios.max() * 1.25))
    for x, rate in enumerate(ratios):
        ratio_ax.text(x, rate + ratios.max() * .025, f"{rate:.1f}×", ha="center", fontsize=8)
    for axis in (ax, ratio_ax):
        axis.set_xticks(positions, [label for label, _ in bars], fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.16)
        axis.set_axisbelow(True)
    export(fig, "fig1_speedup_and_breakdown.png")


def accuracy(report):
    datasets = {}
    with np.load(BASE / "bench_measurements.npz") as initial:
        datasets["Stage 4.1"] = {key: initial[key] for key in initial.files}
    for track in report["tracks"]:
        path = HERE / f"{track}_measurements.npz"
        if path.is_file():
            with np.load(path) as current:
                datasets[TRACK_NAMES[track]] = {key: current[key] for key in current.files}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(left=.09, right=.97, top=.86, bottom=.13, hspace=.47, wspace=.35)
    title(fig, "Accuracy and implicit gradient retention",
          "Forward errors use the same 1,000 real frames. Gradient distributions use the same 200 active frames "
          "and CPU Clarabel finite differences.\n"
          "Gradient boxplot whiskers show P10 and P90.")
    for index, action in enumerate(("v₁", "v̄", "vH")):
        ax = axes[0, index]
        for color, (name, values) in zip(COLORS, datasets.items()):
            if "forward_errors" not in values:
                continue
            ordered = np.sort(np.maximum(values["forward_errors"][:, index] * 1000, 1e-6))
            ax.plot(ordered, np.arange(1, len(ordered)+1) / len(ordered), color=color, label=name)
        ax.axvline(5., ls="--", color="#a44650", lw=.9)
        ax.set(xscale="log", title=action, xlabel="L2 error (mm/s)", ylabel="Cumulative fraction")
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8)
    for ax, (key, name) in zip(axes[1], (("frob", "Frobenius cosine"),
                                        ("vjp", "Random VJP cosine"), ("ratio", "Jacobian norm ratio"))):
        values = [(label, data[f"implicit_fp_v_H_{key}"].ravel()) for label, data in datasets.items()
                  if f"implicit_fp_v_H_{key}" in data]
        if not values:
            continue
        boxes = ax.boxplot([measure for _, measure in values], patch_artist=True, showfliers=False, whis=(10, 90))
        for color, box in zip(COLORS, boxes["boxes"]):
            box.set(facecolor=color, alpha=.75)
        ax.set_xticks(range(1, len(values)+1), [label for label, _ in values], fontsize=8)
        ax.set(title=f"vH · {name}")
        if key == "ratio":
            ax.axhspan(.85, 1.15, color="#c3dbd5", alpha=.25)
        else:
            ax.axhline(.90, color="#a44650", ls="--", lw=.9)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    export(fig, "fig2_accuracy_and_grad_retention.png")


def generate(report, baseline):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    latency(report, baseline)
    accuracy(report)
