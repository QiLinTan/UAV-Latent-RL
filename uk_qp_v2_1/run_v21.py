"""Fixed-gain narrow-passage retuning against the archived fair baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import os
from pathlib import Path
from types import FunctionType

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError('Set CUDA_VISIBLE_DEVICES="" before importing Torch')

import numpy as np
import torch

import run_ff as ff
import run_stage1 as stage
import run_v2 as v2
from diagnose_narrow import OLD
from execution import Variant
from execution_v21 import trace
from uk_qp_v2_layer import Parameters


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FAIR = v2.FAIR
NAMES = ("V2.1-Aligned", "V2.1-Elastic")


def bind(method, **bindings):
    clone = FunctionType(method.__code__, method.__globals__ | bindings, method.__name__, method.__defaults__)
    clone.__kwdefaults__ = method.__kwdefaults__
    return clone


def diagnostic_summary(records):
    return dict(v2.diagnostic_summary(records),
                bilateral_lateral_damping_frames=sum(r["bilateral_lateral_damping"] for r in records))


_local = bind(v2.local_trial, OUT=OUT, trace=trace, diagnostic_summary=diagnostic_summary)
_frozen = bind(v2.frozen_trial, OUT=OUT, trace=trace, diagnostic_summary=diagnostic_summary)


def local_trial(name, variant, group, case, kwargs):
    _, _, _, data = _local(name, variant, group, case, kwargs)
    if case == "brake":
        data.update(brake_peaks(OUT / group / f"{name}_{case}.csv"))
    return name, group, case, data


def frozen_trial(name, variant, actor, density, seed):
    return _frozen(name, variant, actor, density, seed)


def brake_peaks(path):
    rows = np.loadtxt(path, delimiter=",", skiprows=1)
    velocity = rows[:, 4:7]
    reference_a = rows[:, 10:13]
    direction = velocity[239] / np.linalg.norm(velocity[239])
    actual_a = np.diff(velocity[239:], axis=0) / stage.DT
    return dict(brake_peak_forward_reference_deceleration_mps2=float(np.max(-reference_a[240:] @ direction)),
                brake_peak_forward_actual_deceleration_mps2=float(np.max(-actual_a @ direction)))


def asset_snapshot():
    assets = v2.archived_assets()
    assets["trees"][OLD.name] = {p.relative_to(OLD).as_posix(): stage.sha(p) for p in OLD.rglob("*") if p.is_file()}
    return assets


def rollup(rows):
    references = [dict(v2.old_episode(ff.HERE, FAIR, *key), variant="Baseline") for key in v2.KEYS]
    all_rows = references + rows
    stage.verify_initials(all_rows)
    result = {}
    for actor in stage.MODELS:
        result[actor] = {}
        for name in (FAIR, *NAMES):
            key = "Baseline" if name == FAIR else name
            data = stage.aggregate(all_rows, actor, key)
            group = sorted([r for r in all_rows if r["variant"] == key and r["actor"] == actor],
                           key=lambda r: (r["stage"], r["seed"]))
            if len(group) != 40:
                raise RuntimeError(f"missing fixed maps in {name} / {actor}")
            data.update(
                source="Stage 1 FF archive" if name == FAIR else "V2.1 rerun",
                decision_frames_ge_8_333ms=sum(t >= v2.BUDGET_MS for r in group for t in r["diagnostic"]["decision_wall_ms"]),
                bilateral_lateral_damping_frames=sum(r["diagnostic"].get("bilateral_lateral_damping_frames", 0) for r in group),
                episode_results=[{k: r[k] for k in ("stage", "seed", "initial", "reason", "seconds", "path_m",
                                 "actual_jerk_rms", "tracking_rmse", "command_ref_mean", "min_clearance_m")} |
                                 {"fallback_count": r["diagnostic"]["fallback_count"]} for r in group],
            )
            result[actor][name] = data
    return result


def main():
    parser = argparse.ArgumentParser()
    for key in ("rv1", "parent", "model", "gate"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("GPU visible in a CPU-only run")
    diagnosis = stage.load(HERE / "narrow_gap_diagnosis.json")
    if diagnosis["status"] != "complete":
        raise RuntimeError("verified narrow diagnosis required")
    for group in ("level1", "level2", "level3"):
        (OUT / group).mkdir(parents=True, exist_ok=True)
    before = asset_snapshot()
    stage.initialize(args)
    base = stage.load(OLD / "summary_report.json")
    fair = stage.load(ff.HERE / "summary_report.json")
    prior = base["variants"]["V2-Aligned"]
    c1 = prior["horizontal_c1"]
    parameters = Parameters(4, 2.2, 12., .05)
    variants = {name: Variant(parameters, horizontal_c1=c1, elastic=name == NAMES[1]) for name in NAMES}
    summary = dict(
        ticket="UK-QP-v2.1", status="running", CUDA_VISIBLE_DEVICES="", cpu_only=True, workers=9, k_ff=.8,
        training_steps=0, historical=fair["historical"], variants={name: asdict(v) for name, v in variants.items()},
        cost=dict(terminal_acceleration_tilde=.12, path_acceleration_tilde=.04,
                  aligned_jerk_tilde=.05, elastic_jerk_tilde_far=.12, elastic_jerk_tilde_near=.04,
                  bilateral_lateral_acceleration_tilde=.08),
        targeted_change=dict(
            basis=diagnosis["aligned_throat_vx_cap_counterfactuals"],
            implementation="If both sides have known near horizontal P rows (clearance ≤0.32 m), "
                           "add 0.08*(0.8/A_eff)^2 to lateral acceleration weight across all H steps. "
                           "Bilateral test uses target-heading forward projection in (0.05,0.75), "
                           "and lateral projections ≥+0.65 and ≤−0.65. Minimum XY target speed 0.10 m/s.",
            preserved="Original V2-Aligned c1, geometry, clearance, and every halfspace cap rule. "
                      "World-frame solution uses the exact rotation back from the temporary heading-aligned cost frame."
        ),
        metrics=dict(common_arrivals="Intersection with archived Baseline-FF-0.8 for each actor",
                     solver_wall="Includes v2 assembly/updates/validation. Stage 1 baseline projection times exclude feasible shortcut."),
        narrow_diagnosis_file="narrow_gap_diagnosis.json",
        stage2_aligned_reference=dict(
            brake_peaks=brake_peaks(OLD / "results" / "level1" / "V2-Aligned_brake.csv"),
            narrow_progress_m=base["level2"]["V2-Aligned"]["cases"]["narrow"]["x_progress_m"],
            brake_forward_m=base["level1"]["V2-Aligned"]["brake"]["brake_max_forward_m"],
        ),
    )
    with ProcessPoolExecutor(max_workers=9) as pool:
        local = bind(v2.run_local, local_trial=local_trial)(pool, variants)
        summary["level1"] = {FAIR: fair["level1"][FAIR], **{name: local[name]["level1"] for name in NAMES}}
        summary["level1"][FAIR]["brake"].update(brake_peaks(
            ff.HERE / "results" / "level1" / f"{FAIR}_brake.csv"))
        summary["level2"] = {FAIR: fair["level2"][FAIR], **{name: local[name]["level2"] for name in NAMES}}
        summary["brake_targets"] = {name: {
            "forward_lt_0_400": local[name]["level1"]["brake"]["brake_max_forward_m"] < .4,
            "zero_rebound": local[name]["level1"]["brake"]["brake_reverse_peak_mps"] <= 1e-9,
        } for name in NAMES}
        stage.save(HERE / "summary_report.json", summary)
        print("Level 1–2 complete:", summary["brake_targets"], flush=True)
        rows = []
        for name, variant in variants.items():
            futures = [pool.submit(frozen_trial, name, variant, *key) for key in v2.KEYS]
            for future in as_completed(futures):
                rows.append(future.result())
                if len(rows) % 20 == 0:
                    print("Completed Level 3:", len(rows), "/ 160", flush=True)
    if len(rows) != 160 or len({(x["actor"], x["stage"], x["seed"], x["variant"]) for x in rows}) != 160:
        raise RuntimeError("expected 160 unique newly evaluated episodes")
    summary["level3"] = rollup(rows)
    if asset_snapshot() != before:
        raise RuntimeError("protected assets changed during V2.1")
    summary["protected_assets_verified"] = {name: len(files) for name, files in before["trees"].items()}
    summary["protected_external_assets_verified"] = before["external_files"]
    summary["status"] = "complete"
    stage.save(HERE / "summary_report.json", summary)


if __name__ == "__main__":
    main()
