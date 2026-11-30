"""Render the same three comparison figures using read-only historical traces."""

import json
from pathlib import Path

import numpy as np

import plot_results as renderer


HERE = Path(__file__).resolve().parent
REFERENCES = ("Baseline (no-FF)", "Baseline-FF-0.8", "V2-Aligned")
ROOTS = {
    "Baseline (no-FF)": (HERE.parent / "uk_qp_stage1", "Baseline"),
    "Baseline-FF-0.8": (HERE.parent / "uk_qp_ff_stage1", "Baseline-FF-0.8"),
    "V2-Aligned": (HERE.parent / "uk_qp_v2_ff", "V2-Aligned"),
    "No-P": (HERE.parent / "uk_qp_stage1", "No-P"),
}


def load_trace(level, name, case):
    root, stem = ROOTS.get(name, (HERE, name))
    return np.genfromtxt(root / "results" / level / f"{stem}_{case}.csv", delimiter=",", names=True)


def legend(fig, handles):
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False, fontsize=9)


def main():
    report = json.loads((HERE / "summary_report.json").read_text(encoding="utf-8"))
    renderer.PLOTS = HERE / "plots"
    renderer.PLOTS.mkdir(exist_ok=True)
    renderer.load_trace = load_trace
    renderer.legend = legend
    renderer.VARIANTS = (*REFERENCES[1:], *report["selection"]["candidates"])
    renderer.COLORS = ("#283c52", "#99909f", "#c25c36", "#237f73", "#b17e40", "#795a91")
    renderer.pulses()
    renderer.narrow(report)
    renderer.VARIANTS = (*REFERENCES, *report["selection"]["selected"])
    renderer.fixed40(report)
    print("Rendered all three v2.2 comparison plots.", flush=True)


if __name__ == "__main__":
    main()
