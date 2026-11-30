"""Render the V2.1 comparisons with the earlier layouts."""

import json
from pathlib import Path

import numpy as np

import plot_results as renderer


HERE = Path(__file__).resolve().parent
FAIR = "Baseline-FF-0.8"
OLD = "V2-Aligned"
NAMES = ("V2.1-Aligned", "V2.1-Elastic")
ROOTS = {
    FAIR: HERE.parent / "uk_qp_ff_stage1",
    OLD: HERE.parent / "uk_qp_v2_ff",
    "No-P": HERE.parent / "uk_qp_stage1",
}


def load_trace(level, name, case):
    root = ROOTS.get(name, HERE)
    return np.genfromtxt(root / "results" / level / f"{name}_{case}.csv", delimiter=",", names=True)


def main():
    report = json.loads((HERE / "summary_report.json").read_text(encoding="utf-8"))
    renderer.PLOTS = HERE / "plots"
    renderer.PLOTS.mkdir(exist_ok=True)
    renderer.load_trace = load_trace
    renderer.VARIANTS = (FAIR, OLD, *NAMES)
    renderer.COLORS = ("#283c52", "#898490", "#aa4e31", "#127b66")
    renderer.pulses()
    renderer.narrow(report)
    renderer.VARIANTS = (FAIR, *NAMES)
    renderer.fixed40(report)
    print("Rendered the three V2.1 comparisons.", flush=True)


if __name__ == "__main__":
    main()
