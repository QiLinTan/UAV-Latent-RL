"""Reuse the Stage 1 plot layout for the feedforward comparisons."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

import plot_results as original


HERE = Path(__file__).resolve().parent
OLD = original.RESULTS
LOCAL = ("Baseline", "Baseline-FF-0.8", "Baseline-FF-1.0", "V0", "V0-FF-0.8", "V0-FF-1.0")
COLORS = ("#20242b", "#4270a3", "#137d97", "#884b28", "#b65355", "#7c5b92")


def narrow(report):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7.6), gridspec_kw={"height_ratios": (1, 1.35)})
    handles = []
    for name, color in zip(("No-P", *LOCAL), ("#9d9d9d", *COLORS)):
        if name == "No-P":
            data = np.genfromtxt(OLD / "level2" / "No-P_narrow.csv", delimiter=",", names=True)
        else:
            data = original.load_trace("level2", name, "narrow")
        style = "--" if name == "No-P" else "-"
        line, = top.plot(data["p_x"], data["p_y"], color=color, linestyle=style, label=name)
        top.scatter(data["p_x"][-1], data["p_y"][-1], color=color, s=19, zorder=5)
        bottom.plot(data["time_s"], data["p_x"], color=color, linestyle=style)
        bottom.scatter(data["time_s"][-1], data["p_x"][-1], color=color, s=19)
        handles.append(line)
    for y in (-.32, .32):
        top.add_patch(Circle((1., y), .14, facecolor="#d0d7dc", edgecolor="#53606e", linewidth=1))
    top.axvline(.8, color="#808080", linestyle=":", linewidth=1)
    top.set(xlim=(-.08, 2.86), ylim=(-.51, .51), xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    bottom.set(xlabel="Time (s)", ylabel="Forward X progress (m)", xlim=(0, 4.05))
    for axis in (top, bottom):
        axis.grid(alpha=.2)
    bottom.axhline(.8, color="#808080", linestyle=":", linewidth=1)
    bottom.axhline(report["historical"]["narrow_no_p_m"], color="#9d9d9d", linestyle=":", linewidth=.8)
    bottom.axhline(report["historical"]["narrow_baseline_m"], color="#20242b", linestyle=":", linewidth=.8)
    fig.suptitle("Level 2 · Four-second fixed-command narrow passage", fontsize=15)
    fig.tight_layout(rect=(0, .095, 1, .95))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.savefig(original.PLOTS / "level2_narrow_trajectory.png", dpi=165)
    plt.close(fig)


def main():
    report = json.loads((HERE / "summary_report.json").read_text(encoding="utf-8"))
    original.RESULTS = HERE / "results"
    original.PLOTS = HERE / "plots"
    original.VARIANTS = LOCAL
    original.COLORS = COLORS
    original.PLOTS.mkdir(exist_ok=True)
    original.pulses()
    narrow(report)
    if report["status"] == "complete":
        gain = report["selection"]["selected_k_ff"]
        original.VARIANTS = ("Baseline-FF", "V0-FF")
        original.fixed40(report)
        print(f"Three comparison plots saved for selected k_ff={gain:.1f}")


if __name__ == "__main__":
    main()
