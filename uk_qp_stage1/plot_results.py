"""Render comparison plots from the saved Stage 1 CPU data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PLOTS = HERE / "plots"
VARIANTS = ("Baseline", "UK-QP-V0", "UK-QP-V1", "UK-QP-V2", "UK-QP-V3")
COLORS = ("#20242b", "#137d97", "#be552e", "#8660af", "#288457")


def load_trace(level, variant, case):
    return np.genfromtxt(RESULTS / level / f"{variant}_{case}.csv", delimiter=",", names=True)


def legend(fig, handles):
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)


def pulses():
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharex=True, constrained_layout=False)
    handles = []
    for i, (name, description) in enumerate((("brake", "Brake to zero"),
                                                ("turn90", "90° left turn"),
                                                ("reverse180", "180° reversal"))):
        axes[0, i].set_title(description)
        for variant, color in zip(VARIANTS, COLORS):
            data = load_trace("level1", variant, name)
            t = data["time_s"] - 2.
            in_window = (t >= -.3) & (t <= 2.)
            t = t[in_window]
            x, y, z = (data[f"v_{axis}"][in_window] for axis in "xyz")
            rx, ry, rz = (data[f"ref_{axis}"][in_window] for axis in "xyz")
            a = np.linalg.norm([data[f"a_ref_{axis}"][in_window] for axis in "xyz"], axis=0)
            v_actual = np.column_stack([data[f"v_{axis}"] for axis in "xyz"])
            a_actual = 120 * np.diff(v_actual, axis=0, prepend=v_actual[:1])
            speed_line, = axes[0, i].plot(t, np.linalg.norm([x, y, z], axis=0), color=color, label=variant)
            axes[0, i].plot(t, np.linalg.norm([rx, ry, rz], axis=0), color=color, alpha=.55, linestyle="--")
            axes[1, i].plot(t, x, color=color)
            axes[1, i].plot(t, y, color=color, alpha=.65, linestyle=":")
            axes[2, i].plot(t, a, color=color)
            axes[2, i].plot(t, np.linalg.norm(a_actual[in_window], axis=1),
                            color=color, alpha=.5, linestyle="--")
            if i == 0:
                handles.append(speed_line)
        axes[2, i].axhline(3.20420094515735, color="#8b8b8b", linestyle=":", linewidth=1)
        axes[2, i].set_xlabel("Time from command change (s)")
        for ax in axes[:, i]:
            ax.axvline(0, color="#858585", alpha=.6, linewidth=1)
            ax.grid(alpha=.18)
    axes[0, 0].set_ylabel("Speed (m/s)\nactual / dashed reference")
    axes[1, 0].set_ylabel("Actual velocity (m/s)\nX / dotted Y")
    axes[2, 0].set_ylabel("Acceleration norm (m/s²)\nreference / dashed actual")
    fig.suptitle("Level 1 · Matched 0.811 m/s physical probes", fontsize=16)
    fig.tight_layout(rect=(0, .05, 1, .96))
    legend(fig, handles)
    fig.savefig(PLOTS / "level1_brake_turn.png", dpi=165)
    plt.close(fig)


def narrow(report):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": (1, 1.35)})
    handles = []
    for variant, color in zip(("No-P", *VARIANTS), ("#9d9d9d", *COLORS)):
        data = load_trace("level2", variant, "narrow")
        style = "--" if variant == "No-P" else "-"
        line, = top.plot(data["p_x"], data["p_y"], color=color, linestyle=style, label=variant)
        top.scatter(data["p_x"][-1], data["p_y"][-1], color=color, s=18, zorder=5)
        bottom.plot(data["time_s"], data["p_x"], color=color, linestyle=style)
        bottom.scatter(data["time_s"][-1], data["p_x"][-1], color=color, s=18)
        handles.append(line)
    for y in (-.32, .32):
        top.add_patch(Circle((1., y), .14, facecolor="#d0d7dc", edgecolor="#53606e", linewidth=1))
    top.set(xlim=(-.08, 2.86), ylim=(-.51, .51), xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    bottom.set(xlabel="Time (s)", ylabel="Forward X progress (m)", xlim=(0, 4.05))
    for ax in (top, bottom):
        ax.grid(alpha=.2)
    hist = report["historical"]
    bottom.axhline(hist["narrow_no_p_m"], color="#9d9d9d", linewidth=.8, linestyle=":")
    bottom.axhline(hist["narrow_baseline_m"], color="#20242b", linewidth=.8, linestyle=":")
    fig.suptitle("Level 2 · Four-second fixed-command narrow passage", fontsize=15)
    fig.tight_layout(rect=(0, .065, 1, .95))
    legend(fig, handles)
    fig.savefig(PLOTS / "level2_narrow_trajectory.png", dpi=165)
    plt.close(fig)


def fixed40(report):
    columns = ("Mode", "Arrivals", "Collision", "Timeout", "Bounds", "Common",
               "Time (s)", "Path (m)", "Jerk RMS", "Track RMSE", "Intent gap",
               "P50", "P95", "P99", "Max")
    fig, axes = plt.subplots(2, 1, figsize=(18, 5.9))
    keys = ("arrivals", "collisions", "timeouts", "out_of_bounds", "common_arrivals",
            "common_mean_seconds_variant", "common_mean_path_m_variant",
            "actual_jerk_rms", "tracking_rmse", "command_ref_mean")
    for ax, (actor, stats) in zip(axes, report["level3"].items()):
        rows = []
        for variant in VARIANTS:
            entry = stats[variant]
            timing = entry["solver_wall_ms"]
            values = [entry[key] for key in keys] + [timing[key] for key in ("p50", "p95", "p99", "max")]
            rows.append([variant, *["—" if x is None else f"{x:.3f}" if isinstance(x, float) else x for x in values]])
        ax.set_title("RV1 Actor" if actor == "RV1" else "P-T 240k", loc="left", fontsize=13, pad=7)
        ax.axis("off")
        table = ax.table(cellText=rows, colLabels=columns, cellLoc="center", bbox=(0, .08, 1, .88))
        table.auto_set_font_size(False)
        table.set_fontsize(9.3)
        for (r, _), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#25374a" if r == 0 else ("#eef3f7" if r % 2 else "#f7f9fa"))
            if r == 0:
                cell.get_text().set_color("white")
    fig.suptitle("Level 3 · Forty fixed maps per frozen actor and configuration", fontsize=16)
    fig.text(.5, .025, "Time and path use paired arrivals. Jerk is in m/s³. Velocity errors are in m/s. "
             "Solver wall times are in ms.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .94))
    fig.savefig(PLOTS / "level3_fixed40_metrics.png", dpi=165)
    plt.close(fig)


def main():
    report = json.loads((HERE / "summary_report.json").read_text(encoding="utf-8"))
    PLOTS.mkdir(exist_ok=True)
    pulses()
    narrow(report)
    if report["status"] == "complete":
        fixed40(report)


if __name__ == "__main__":
    main()
