"""Plot measured controller traces and sections of the collision geometry."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D
import numpy as np

CASES = [
    ("F1_00_hidden", "Occluded post", "plan"),
    ("F2_00_sequence", "Equipment aisle", "side"),
    ("F3_00_branch_log", "Understory", "plan"),
    ("G1_02_debris", "Koutzi + debris", "section"),
]


def section(obj, height):
    """Intersect triangles with a horizontal plane, no texture or invented walls."""
    vertices, faces = [], []
    for line in obj.read_text().splitlines():
        if line.startswith("v "):
            vertices.append(line.split()[1:])
        elif line.startswith("f "):
            faces.append(line.split()[1:])
    tri = np.array(vertices, float)[np.array(faces, int)-1]
    ends = np.roll(tri, 1, axis=1)
    cut = (tri[:, :, 2] < height) != (ends[:, :, 2] < height)
    start = tri[cut]
    vector = ends[cut]-start
    pts = start + vector*((height-start[:, 2])/vector[:, 2])[:, None]
    return pts[:, :2].reshape(-1, 2, 2)


def plot(maps, runs, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7))
    fig.subplots_adjust(left=.066, bottom=.104, right=.973, top=.82, wspace=.21, hspace=.56)
    fig.text(.052, .935, "Navigation maps   /   PyBullet flight checks", fontsize=21,
             weight="bold", color="#162f43")
    fig.text(.053, .892, "CF2X     •     15 Hz decisions     •     120 Hz control     •     240 Hz physics",
             fontsize=10, color="#486278")
    legend = [Line2D([], [], color="#007c91", lw=2.4, label="Measured flight"),
              Line2D([], [], color="#239563", marker="o", ls="", label="Start"),
              Line2D([], [], color="#d65d25", marker="*", ms=12, ls="", label="Goal")]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.98, .963),
               ncol=3, frameon=False, fontsize=10)
    for ax, (name, title, view) in zip(axes.flat, CASES):
        spec = json.loads((maps/(name+".json")).read_text())["map"]
        with np.load(runs/(name+".npz")) as raw:
            xyz = raw["t_xyz_vxyz"][:, 1:4]
        idx = [0, 2 if view == "side" else 1]
        for ob in spec["obstacles"]:
            xy = np.array(ob["position"])[idx]
            color = ob["color"]
            if ob["kind"] == "cylinder":
                art = Circle(xy, ob["radius"], color=color)
            elif ob["kind"] == "mesh":
                seg = section(maps/ob["mesh_path"], spec["start_pos"][2])
                ax.add_collection(LineCollection(seg, colors="#605750", lw=2))
                continue
            else:
                if ob["name"].startswith("side_"):
                    continue
                ext = np.array(ob["half_extents"])[idx]
                art = Rectangle(xy-ext, *2*ext, facecolor=color,
                                alpha=.35 if ob["name"] == "rack" else 1)
            ax.add_patch(art)
        def label(x, y, text):
            ax.text(x, y, text, ha="center", color="#334e5c", fontsize=9,
                    bbox=dict(fc="white", ec="none", pad=2, alpha=.92))
        if name.startswith("F2"):
            label(3, 1.65, "Pass beside")
        if name.startswith("F3"):
            label(-1.95, .68, "Over log")
            label(1.8, -.62, "Under branch")
        ax.plot(*xyz[:, idx].T, color="white", lw=4)
        ax.plot(*xyz[:, idx].T, color="#007c91", lw=2.4)
        ax.scatter(*np.array(spec["start_pos"])[idx], color="#239563", s=64, zorder=5)
        ax.scatter(*np.array(spec["target_pos"])[idx], color="#d65d25", s=130, marker="*", zorder=5)
        ax.set_title(f"{name[:2]}    {title}", loc="left", color="#172f40", weight="bold", pad=10)
        ax.set_title("z = 1.22 m" if view == "section" else view, loc="right", color="#5a6c74",
                     fontsize=10, pad=10)
        x, y = spec["xy_half_extents"]
        ax.set_xlim(-x, x)
        ax.set_ylim((0, 2.86) if view == "side" else (-y, y))
        if view != "side":
            ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)", color="#486278")
        ax.set_ylabel("z (m)" if view == "side" else "y (m)", color="#486278")
        ax.tick_params(labelsize=8, colors="#486278", length=0, pad=5)
        ax.set_axisbelow(True)
        ax.set_facecolor("#f3f7f8")
        ax.grid(color="#dde6e9", lw=.6)
        for edge in ax.spines.values():
            edge.set_visible(False)
    fig.text(.052, .021, "Privileged waypoint pilot for feasibility checks only.   F2 uses an expanded vertical axis.   G1 uses a translated Koutzi mesh section.",
             fontsize=9, color="#486278")
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.maps, args.runs, args.output)
