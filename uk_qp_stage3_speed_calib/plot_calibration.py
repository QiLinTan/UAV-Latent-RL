"""Render two measured speed ladders and the inferred adaptive envelope."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from derive_envelope import ARMS, DELAY, UK, invert, requirement, speed_cmd


HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
COLORS = ("#117b65", "#315e98", "#555765")


def plot_curve(ax, rows, value, color, arm, *, scale=1, dashed=False):
    points = [(speed_cmd(row), v * scale) for row in rows if (v := value(row)) is not None]
    if points:
        x, y = np.array(points).T
        ax.plot(x, y, "o--" if dashed else "o-", linewidth=1.6, markersize=4, label=arm, color=color)


def tidy(ax, title, ylabel, xlabel="Commanded speed (m/s)"):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.22)


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=200, facecolor="white")
    plt.close(fig)


def horizontal(rows):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    specs = (
        ("Steady mean velocity error", "Error (m/s)", lambda r: r["warmup"]["steady_mean_speed_error_mps"], "brake"),
        ("Measured brake travel", "Distance (m)", lambda r: r["brake"]["stopping_distance_m"], "brake"),
        ("Peak rebound after braking", "Reverse speed (m/s)", lambda r: r["brake"]["maximum_reverse_mps"], "brake"),
        ("90° turn forward excursion", "Forward travel (m)", lambda r: r["turn"]["turn_radius_x_m"], "turn"),
    )
    for ax, (title, unit, metric, mode) in zip(axes.ravel(), specs):
        for arm, color in zip(ARMS, COLORS):
            series = sorted([r for r in rows if r["suite"] == "X" and r["arm"] == arm and r["mode"] == mode],
                            key=speed_cmd)
            plot_curve(ax, series, metric, color, arm)
        tidy(ax, title, unit)
    for ax, limits in zip(axes.ravel(), [(.10,), (1.4,), (.03,), (1., 1.2)]):
        for limit in limits:
            ax.axhline(limit, color="#9b4b38", alpha=.6, linestyle=":", linewidth=1.2)
    axes[0, 0].legend(frameon=False)
    axes[0, 1].text(.98, .02, "Dotted line: near-field range 1.4 m", transform=axes[0, 1].transAxes,
                    ha="right", va="bottom", fontsize=8, color="#7a362b")
    fig.suptitle("Horizontal physical speed ladder", fontsize=17)
    save(fig, "x_axis_speed_ladder.png")


def vertical(rows):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.4), layout="constrained")
    specs = (
        ("Steady velocity error", "Error (m/s)", lambda r: r["warmup"]["steady_mean_speed_error_mps"]),
        ("Measured brake travel", "Distance (m)", lambda r: r["brake"]["stopping_distance_m"]),
        ("Peak brake rebound", "Reverse speed (m/s)", lambda r: r["brake"]["maximum_reverse_mps"]),
        ("Thrust / low throttle", "Saturated ticks", lambda r: r["all_phase_saturation"]["force_limited"]),
    )
    for suite, line in zip(("Z+", "Z-"), axes):
        for i, (ax, (title, unit, metric)) in enumerate(zip(line, specs)):
            for arm, color in zip(ARMS, COLORS):
                series = sorted([r for r in rows if r["suite"] == suite and r["arm"] == arm], key=speed_cmd)
                plot_curve(ax, series, metric, color, arm)
                if i == 3:
                    auxiliary = ("max_vertical_force_limited",) if suite == "Z+" else ("min_vertical_force_limited", "low_pwm_saturated")
                    plot_curve(ax, series, lambda r: max(r["all_phase_saturation"][k] for k in auxiliary),
                               color, "_nolegend_", dashed=True)
            tidy(ax, f"{suite} · {title}", unit, "Absolute vertical command (m/s)")
        for ax, limit in ((line[0], .1), (line[2], .03)):
            ax.axhline(limit, color="#9b4b38", alpha=.6, linestyle=":", linewidth=1.2)
        line[3].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        line[3].set_ylim(-.002, max(.05, line[3].get_ylim()[1]))
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 3].text(.98, .94, "Dashed: min thrust or low PWM", ha="right", va="top",
                    transform=axes[1, 3].transAxes, fontsize=8)
    axes[0, 3].text(.98, .94, "Dashed: max vertical thrust", ha="right", va="top",
                    transform=axes[0, 3].transAxes, fontsize=8)
    fig.suptitle("Vertical ascent and descent ladders", fontsize=17)
    save(fig, "z_axis_ascent_descent.png")


def draw_polygon(ax, row, *, label, color, fill, line):
    xy = row["v_xy_max_mps"]
    x = np.linspace(0., xy, 200)
    up = np.minimum(row["fov_slope"] * x, row["up_axis_ceiling_mps"])
    down = -np.minimum(row["fov_slope"] * x, row["down_axis_ceiling_mps"])
    xx, yy = np.r_[x, x[::-1], 0.], np.r_[up, down[::-1], 0.]
    ax.plot(xx, yy, linewidth=1.5, linestyle=line, color=color, label=label)
    if fill:
        ax.fill(xx, yy, color=color, alpha=.12)


def adaptive(report):
    fig = plt.figure(figsize=(14, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.1, 1))
    left = fig.add_subplot(grid[0, 0])
    inverse_axis = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[:, 1])
    for arm, color in zip(ARMS, COLORS):
        fit = report["models"][arm]["braking_fits"]["X"]
        low, high = fit["actual_speed_fit_range_mps"]
        for label, delay in DELAY.items():
            speed = np.linspace(low, high, 180)
            left.plot(speed, requirement(fit, delay, speed), color=color, linewidth=1.7,
                      linestyle="-" if label == "A" else "--", label=f"{arm} · {label}")
            clearance = np.linspace(.3, 5., 100)
            inverse = [invert(fit, delay, float(d)) for d in clearance]
            inverse_axis.plot(clearance, inverse, color=color, lw=1.45, linestyle="-" if label == "A" else "--")
    left.axhline(1.4, color="#9b4b38", linestyle=":", linewidth=1.15)
    left.axhline(4., color="#9b4b38", linestyle=":", linewidth=1.15)
    left.set_ylim(bottom=0)
    tidy(left, "Braking-distance demand", "Required clearance (m)", "Measured brake-entry speed (m/s)")
    left.legend(fontsize=7.5, loc="upper left", frameon=False, ncol=2)
    tidy(inverse_axis, "Analytical inverse", "Speed (m/s)", "Clearance (m)")
    inverse_axis.text(.98, .04, "End regions extend beyond measured fit intervals.",
                      transform=inverse_axis.transAxes, ha="right", fontsize=8, color="#58606b")

    envelope = report["models"][UK]["redline4_joint_envelope"]["A"]
    coincident = envelope["near"]["1.2"] == envelope["far"]["1.2"]
    regions = (("near", "#117b65"),) if coincident else (("far", "#3878a8"), ("near", "#117b65"))
    for region, color in regions:
        for eta, line in (("0.75", "-"), ("0.65", "--")):
            draw_polygon(right, envelope[region]["1.2"][eta],
                         label=f"{'Near and far' if coincident else region.title()} · η={eta}",
                         color=color, fill=eta == "0.75", line=line)
    x_seen = max(.8, envelope["far"]["1.2"]["0.75"]["v_xy_max_mps"])
    right.scatter([.8], [.3], marker="x", s=64, color="#a6503d", label="Historical command limits")
    right.set_xlim(0., x_seen * 1.11)
    right.axhline(0., color="#777d86", linewidth=.7)
    tidy(right, "UK-QP axis-derived caps · delay A · 1.2 m turn space",
         "Signed vertical speed (m/s)", "Horizontal speed (m/s)")
    right.legend(fontsize=8, loc="lower left", frameon=False)
    fig.suptitle("Clearance-adaptive velocity envelope", fontsize=17)
    save(fig, "adaptive_velocity_envelope.png")


def main():
    PLOTS.mkdir(exist_ok=True)
    summary = json.loads((HERE / "summary_report.json").read_text(encoding="utf-8"))
    envelope = json.loads((HERE / "envelope_derivation.json").read_text(encoding="utf-8"))
    horizontal(summary["runs"])
    vertical(summary["runs"])
    adaptive(envelope)
    print("Rendered all three calibration comparisons.")


if __name__ == "__main__":
    main()
