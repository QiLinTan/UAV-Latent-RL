"""Render the accuracy, gradient, real geometry and throughput diagnostics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_bench_gates import ACTIONS, MODES, gpu_inputs

HERE = Path(__file__).resolve().parent
COLORS = ("#3d648c", "#c37a2b", "#23877a")
MODE_COLORS = dict(zip(MODES, COLORS))


def figure(rows, columns, size, title, caption):
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
    fig.patch.set_facecolor("#f8fafb")
    fig.subplots_adjust(left=.09, right=.97, top=.86, bottom=.16, wspace=.34, hspace=.52)
    fig.suptitle(title, x=.09, y=.98, ha="left", fontweight="semibold", fontsize=16, color="#182e3b")
    fig.text(.09, .037, caption, ha="left", va="bottom", fontsize=8.5, color="#3d5160")
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    folder = HERE / "plots"
    folder.mkdir(exist_ok=True)
    path = folder / name
    temp = path.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=175)
    temp.replace(path)
    plt.close(fig)


def empty(ax, label="Measurement unavailable"):
    ax.text(.5, .5, label, ha="center", va="center", transform=ax.transAxes)


def forward(data, raw):
    fig, axes = figure(2, 3, (13, 8), "Forward accuracy against frozen Clarabel solutions",
                       "Each point is a real closed-loop frame. The dashed line marks the 0.005 m/s P99 acceptance limit.")
    errors = raw.get("forward_errors")
    if errors is None:
        for ax in axes.ravel():
            empty(ax)
    else:
        m = data["M_raw"]
        groups = [m == 0, (m > 0) & (m <= 10), m > 10]
        for index, key in enumerate(ACTIONS):
            cdf, scatter = axes[:, index]
            for mask, color, label in zip(groups, COLORS, ("M = 0", "M = 1–10", "M > 10"), strict=True):
                error = np.maximum(errors[mask, index] * 1000, 1e-5)
                cdf.plot(np.sort(error), np.arange(1, len(error)+1) / len(error), color=color, label=label)
                scatter.scatter(m[mask], error, s=8, alpha=.40, color=color)
            cdf.set(xscale="log", title=key, ylabel="Cumulative fraction", xlabel="L2 error (mm/s)")
            scatter.set(yscale="log", ylabel="L2 error (mm/s)", xlabel="Halfspace count M")
            cdf.axvline(5, color="#8f3f45", ls="--", linewidth=1)
            scatter.axhline(5, color="#8f3f45", ls="--", linewidth=1)
        axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "fig1_forward_error_cdf.png")


def gradients(raw):
    fig, axes = figure(2, 3, (13, 8.8), "Differentiation against Clarabel central differences",
                       "Distributions are over 200 real active cases. FD uses ε = 0.0001 m/s. Singular values show the scale of the action interface.")
    if "fd" not in raw:
        for ax in axes.ravel():
            empty(ax)
    else:
        descriptions = [
            ("Frobenius cosine", "frob", "Cosine"),
            ("Random VJP cosine", "vjp", "Cosine"),
            ("Jacobian norm ratio", "ratio", "Autograd / FD"),
        ]
        for ax, (title, suffix, label) in zip(axes[0], descriptions, strict=True):
            positions = []
            vals = []
            colors = []
            for i, key in enumerate(ACTIONS):
                for j, mode in enumerate(MODES):
                    value = raw[f"{mode}_{key}_{suffix}"].ravel()
                    positions.append(i + (j - .5) * .26)
                    vals.append(value[np.isfinite(value)])
                    colors.append(MODE_COLORS[mode])
            boxes = ax.boxplot(vals, positions=positions, widths=.22, showfliers=False, patch_artist=True)
            for box, color in zip(boxes["boxes"], colors, strict=True):
                box.set(facecolor=color, alpha=.7)
            ax.set(title=title, ylabel=label)
            ax.set_xticks(range(3), ACTIONS)
        for ax, source in zip(axes[1], ("fd", *MODES), strict=True):
            values = raw[source]
            singular = np.linalg.svd(values, compute_uv=False)
            items = [np.maximum(singular[:, key, k], 1e-9) for key in range(3) for k in (-1, 0)]
            boxes = ax.boxplot(items, widths=.6, showfliers=False, patch_artist=True)
            for i, box in enumerate(boxes["boxes"]):
                box.set(facecolor=COLORS[i % 2], alpha=.65)
            ax.set(title=source, yscale="log", ylabel="Jacobian singular value")
            ax.set_xticks((1.5, 3.5, 5.5), ACTIONS)
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=MODE_COLORS[name], label=name) for name in MODES]
                   + [Patch(color=COLORS[0], label="minimum singular value"),
                      Patch(color=COLORS[1], label="maximum singular value")],
                   ncol=4, loc="upper left", bbox_to_anchor=(.09, .925), frameon=False, fontsize=8)
    save(fig, "fig2_gradient_fd_alignment.png")


def tangential(data, raw, model, mode):
    fig, axes = figure(2, 2, (10, 9), "Gradients on four real obstruction frames",
                       "Gray lines are terminal halfspaces in XY at the returned v_z. Arrows compare the input, safe action and VJP for a tangent probe.\n"
                       "Gradient arrows are shown at equal display length to compare direction; numerical magnitudes are in the gate report.")
    fig.subplots_adjust(top=.82, bottom=.17)
    if "diagnostic_fd" not in raw or mode + "_diagnostic" not in raw:
        for ax in axes.ravel():
            empty(ax)
    else:
        ids = raw["diagnostic_indices"]
        with torch.no_grad():
            solution = model(*gpu_inputs({key: data[key][ids] for key in
                                         ("v_RL", "v_0", "a_0", "N_pad", "b_pad", "mask")}))
        output, slack = solution.v_H.cpu().numpy(), solution.xi.cpu().numpy()
        from matplotlib.lines import Line2D
        shades = ("#415f90", "#148271", "#b16c25", "#be3455")
        labels = ("Raw intent", "Safe terminal velocity", "Autograd VJP", "FD VJP")
        fig.legend(handles=[Line2D([0], [0], color=color, label=label, lw=2)
                            for color, label in zip(shades, labels)],
                   ncol=4, loc="upper left", bbox_to_anchor=(.09, .925), frameon=False, fontsize=8)
        for j, (ax, k) in enumerate(zip(axes.ravel(), ids)):
            mask = data["mask"][k]
            normals = data["N_pad"][k][mask]
            limits = data["b_pad"][k][mask] + slack[j][mask] - normals[:, 2] * output[j, 2]
            margins = limits - normals[:, :2] @ output[j, :2]
            selected = np.argsort(margins)[:min(10, len(normals))]
            for idx in selected:
                normal = normals[idx, :2]
                norm = np.linalg.norm(normal)
                if norm < 1e-9:
                    continue
                unit = normal / norm
                pivot = unit * limits[idx] / norm
                tangent = np.array([-unit[1], unit[0]])
                line = pivot + np.array([-2, 2])[:, None] * tangent
                ax.plot(line[:, 0], line[:, 1], color="#818c94", alpha=.36, lw=1)
            horiz = [idx for idx in selected if np.linalg.norm(normals[idx, :2]) > .5]
            probe = np.array([-normals[horiz[0], 1], normals[horiz[0], 0], 0.]) if horiz else np.array([0., 1., 0.])
            fd = (probe @ raw["diagnostic_fd"][j, 2])[:2]
            grad = (probe @ raw[mode + "_diagnostic"][j, 2])[:2]
            vectors = (data["v_RL"][k, :2], output[j, :2],
                       .22 * grad / max(np.linalg.norm(grad), 1e-12),
                       .22 * fd / max(np.linalg.norm(fd), 1e-12))
            for index, (vector, color) in enumerate(zip(vectors, shades)):
                start = (0., 0.) if index < 2 else tuple(data["v_RL"][k, :2])
                ax.annotate("", xy=np.array(start) + vector, xytext=start, arrowprops=dict(
                    arrowstyle="->", color=color, linewidth=2 if index != 3 else 1.3,
                    linestyle="--" if index == 3 else "-"))
            ax.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.08), aspect="equal",
                   title=f"{data['suite'][k]} · {data['scenario'][k]} · frame {data['frame'][k]}",
                   xlabel="$v_x$ (m/s)", ylabel="$v_y$ (m/s)")
    save(fig, "fig3_real_stall_tangential_gradients.png")


def latency_and_toys(report, raw):
    fig, axes = figure(1, 3, (14, 5.6), "GPU batch latency and illustrative steering trajectories",
                       "Latency covers 200 forward/backward passes with batch size 256. Dots mark the start and end of each 300-step toy run.")
    latency, wall, gap = axes[0]
    rows = report["gate_results"]["gate3"].get("modes", {})
    for i, mode in enumerate(MODES):
        latency_row = rows.get(mode, {})
        if "forward_ms" not in latency_row:
            continue
        fwd, bwd = latency_row["forward_ms"]["mean"], latency_row["backward_ms"]["mean"]
        latency.bar(i, fwd, width=.5, color=COLORS[0], label="Forward" if i == 0 else None)
        latency.bar(i, bwd, bottom=fwd, width=.5, color=COLORS[1], label="Backward" if i == 0 else None)
    latency.axhline(8, color="#a24146", lw=1, ls="--", label="8 ms gate")
    latency.set_xticks(range(2), ("Truncated", "Implicit"))
    latency.set(title="Forward + backward", ylabel="Mean latency (ms)")
    latency.legend(frameon=False, fontsize=8)
    for ax, label in ((wall, "wall"), (gap, "gap")):
        for method, color in zip(("diff", "straight_through", "pullback_only"), COLORS, strict=True):
            key = label + "_" + method
            if key not in raw:
                continue
            path = raw[key][:, :2]
            ax.plot(path[:, 0], path[:, 1], color=color, label=method)
            ax.scatter(path[[0, -1], 0], path[[0, -1], 1], color=color, s=18)
        ax.set(title="Single wall" if label == "wall" else "Two-pillar gap",
               xlabel="Intent $v_x$ (m/s)", ylabel="Intent $v_y$ (m/s)")
        if ax.lines:
            ax.legend(frameon=False, fontsize=7)
        else:
            empty(ax)
    save(fig, "fig4_gpu_latency_and_toy_steer.png")


def make_plots(report, data, raw, model):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    forward(data, raw)
    gradients(raw)
    tangential(data, raw, model, report["evaluated_toy_mode"])
    latency_and_toys(report, raw)
