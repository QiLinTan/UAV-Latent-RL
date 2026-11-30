"""Render Stage 2 results in the archived three-figure layout."""

import json
from pathlib import Path

import numpy as np

import plot_results as renderer


HERE = Path(__file__).resolve().parent
NAMES = ("Baseline (no-FF)", "Baseline-FF-0.8", "V2-Core", "V2-Aligned", "V2-Elastic")
SOURCES = {
    "Baseline (no-FF)": (HERE.parent / "uk_qp_ff_stage1", "Baseline"),
    "Baseline-FF-0.8": (HERE.parent / "uk_qp_ff_stage1", "Baseline-FF-0.8"),
    "No-P": (HERE.parent / "uk_qp_stage1", "No-P"),
}


def load_trace(level, name, case):
    root, stem = SOURCES.get(name, (HERE, name))
    path = root / "results" / level / f"{stem}_{case}.csv"
    return np.genfromtxt(path, delimiter=",", names=True)


def main():
    report = json.loads((HERE / "summary_report.json").read_text(encoding="utf-8"))
    renderer.PLOTS = HERE / "plots"
    renderer.PLOTS.mkdir(exist_ok=True)
    renderer.VARIANTS = NAMES
    renderer.COLORS = ("#292d37", "#3568a1", "#bc562f", "#8765aa", "#138565")
    renderer.load_trace = load_trace
    renderer.pulses()
    renderer.narrow(report)
    if report["status"] == "complete":
        renderer.fixed40(report)
        print("Rendered all three Stage 2 comparison plots.", flush=True)


if __name__ == "__main__":
    main()
