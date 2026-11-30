"""Run the four structure probes and gate the final frozen-actor evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from decoupled_execution import Configuration, acceleration_for_p, trace
from uk_qp_v2_layer import Parameters


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ALIGNED_ROOT = HERE.parent / "uk_qp_v2_ff"
NO_FF, FAIR, ALIGNED = "Baseline (no-FF)", "Baseline-FF-0.8", "V2-Aligned"
REFERENCES = (NO_FF, FAIR, ALIGNED)


def bind(method, **bindings):
    clone = FunctionType(method.__code__, method.__globals__ | bindings, method.__name__, method.__defaults__)
    clone.__kwdefaults__ = method.__kwdefaults__
    return clone


def diagnostic_summary(records):
    data = v2.diagnostic_summary(records)
    true = np.array([r["a_ref_true_world"] for r in records])
    transformed = np.array([r["a_ref_for_p_world"] for r in records])
    actual_a0 = np.array([r["a0_qp_world"] for r in records])
    error = float(np.max(abs(actual_a0 - true), initial=0.))
    if error > 1e-7:
        raise RuntimeError(f"the QP initial acceleration was changed: {error}")
    data.update(max_qp_a0_change_mps2=error, a_ref_for_p_changed_frames=int(np.count_nonzero(
        np.linalg.norm(transformed - true, axis=1) > 1e-10)),
        bilateral_lateral_damping_frames=sum(r["bilateral_lateral_damping"] for r in records))
    return data


_local = bind(v2.local_trial, OUT=OUT, trace=trace, diagnostic_summary=diagnostic_summary)
_frozen = bind(v2.frozen_trial, OUT=OUT, trace=trace, diagnostic_summary=diagnostic_summary)


def local_trial(name, config, group, case, kwargs):
    _, _, _, data = _local(name, config, group, case, kwargs)
    if case == "narrow":
        rows = np.loadtxt(OUT / group / f"{name}_{case}.csv", delimiter=",", skiprows=1)
        data["max_abs_lateral_offset_m"] = float(np.max(abs(rows[:, 2])))
    if group == "level1":
        new = np.loadtxt(OUT / group / f"{name}_{case}.csv", delimiter=",", skiprows=1)
        old = np.loadtxt(ALIGNED_ROOT / "results" / group / f"{ALIGNED}_{case}.csv", delimiter=",", skiprows=1)
        data["stage2_aligned_level1_trace_max_difference"] = ff.max_difference(new, old)
    return name, group, case, data


def frozen_trial(name, config, actor, density, seed):
    return _frozen(name, config, actor, density, seed)


def verify_assets(audit):
    expected = audit["protected_tree_fingerprints"]
    assets = v2.archived_assets()
    for tree in expected.keys() - assets["trees"].keys():
        root = HERE.parent / tree
        assets["trees"][tree] = {p.relative_to(root).as_posix(): stage.sha(p) for p in root.rglob("*") if p.is_file()}
    if assets["trees"] != expected:
        raise RuntimeError("a protected historical directory differs from the audit manifest")
    return dict(files_per_tree={name: len(entries) for name, entries in expected.items()},
                external_files=assets["external_files"])


def verify_transforms():
    cases = [
        ("Full", [.6, .8, 0.], [.8, 0., 0.], [1., -2., .5], [0., 0., 0.]),
        ("Lat", [.6, .8, 0.], [.8, 0., 0.], [1., -2., .5], [-.6, -.8, .5]),
        ("Lat", [.05, 0., 0.], [0., -.2, 0.], [1., -2., .5], [0., -2., .5]),
        ("Lat", [.05, 0., 0.], [0., .05, 0.], [1., -2., .5], [0., 0., .5]),
        ("Lat", [-.2, 0., 0.], [0., -.4, 0.], [1., -2., .5], [1., 0., .5]),
    ]
    for mode, target, reference, accel, expected in cases:
        t, r, a = map(np.asarray, (target, reference, accel))
        if not np.allclose(acceleration_for_p(mode, t, r, a), expected, atol=1e-14):
            raise RuntimeError("unexpected decoupling projection")
    return len(cases)


def score(trial):
    braking = trial["level1"]["brake"]
    summary = trial["level2"]["totals"]
    narrow = trial["level2"]["cases"]["narrow"]
    reverse = narrow["reverse_after_x_0_8"]["full_window_backward_travel_m"]
    bounce = braking["brake_reverse_peak_mps"]
    overshoot = max(c["max_speed_overshoot_mps"] for c in trial["level1"].values())
    gates = dict(e3_collision=summary["collisions"] == 0, e3_bounds=summary["out_of_bounds"] == 0,
                 e3_fallback=summary["fallback_count"] == 0, rebound=bounce <= .005,
                 speed_overshoot=overshoot <= .020, narrow_cumulative_reverse=reverse <= .005)
    return dict(passed=all(gates.values()), gates=gates, failed=[name for name, passed in gates.items() if not passed],
                e3=summary, overshoot_mps=overshoot, brake_forward_m=braking["brake_max_forward_m"],
                brake_reverse_mps=bounce, narrow_progress_m=narrow["x_progress_m"], narrow_reverse_m=reverse,
                narrow_max_abs_y_m=narrow["max_abs_lateral_offset_m"])


def select(trials, thresholds):
    metrics = {name: score(data) for name, data in trials.items()}
    plain = ("V2.2-Full", "V2.2-Lat")
    qualified = sorted((name for name in plain if metrics[name]["passed"]),
                       key=lambda name: (-metrics[name]["narrow_progress_m"], name))
    selected, primary = [], None
    explanation = "No undamped configuration passed all required gates."
    if qualified:
        primary = qualified[0]
        selected.append(primary)
        damp = primary + "-LatDamp"
        p, d = metrics[primary], metrics[damp]
        improvement = d["narrow_progress_m"] - p["narrow_progress_m"]
        clearance_threshold = thresholds["significant_e3_min_clearance_gain_m"]
        clearance_gain = d["e3"]["min_clearance_m"] - p["e3"]["min_clearance_m"]
        if len(qualified) == 2:
            alternate = qualified[1]
            q = metrics[alternate]
            different = (abs(p["narrow_progress_m"] - q["narrow_progress_m"]) >= .10 or
                         abs(p["e3"]["min_clearance_m"] - q["e3"]["min_clearance_m"]) >= clearance_threshold)
        else:
            different = False
        if different:
            selected.append(alternate)
            explanation = "Both undamped structures passed and met the predeclared effect-size rule."
        elif d["passed"] and (improvement >= .03 or clearance_gain >= clearance_threshold):
            selected.append(damp)
            explanation = "The corresponding LatDamp passed and added sufficient progress or clearance."
        else:
            explanation = "Only the best undamped configuration qualified under the secondary-selection rules."
    return dict(primary=primary, selected=selected, explanation=explanation, candidates=metrics,
                thresholds=thresholds)


def historical_rows():
    refs = ((NO_FF, stage.HERE, "Baseline"), (FAIR, ff.HERE, FAIR), (ALIGNED, ALIGNED_ROOT, ALIGNED))
    return [dict(v2.old_episode(root, recorded, *key), variant="Baseline" if name == FAIR else name)
            for name, root, recorded in refs for key in v2.KEYS]


def pairs(group, reference):
    original = {(r["stage"], r["seed"]): r for r in reference if r["reason"] == "success"}
    common = [(r, original[r["stage"], r["seed"]]) for r in group
              if r["reason"] == "success" and (r["stage"], r["seed"]) in original]
    result = {"count": len(common)}
    for i, key in enumerate(("candidate", "reference")):
        for metric in ("seconds", "path_m"):
            result[f"{key}_mean_{metric}"] = float(np.mean([r[i][metric] for r in common])) if common else None
    return result


def rollup(rows, selected):
    rows = historical_rows() + rows
    stage.verify_initials(rows)
    result = {}
    for actor in stage.MODELS:
        result[actor] = {}
        groups = {name: sorted([r for r in rows if r["actor"] == actor and
                               r["variant"] == ("Baseline" if name == FAIR else name)],
                               key=lambda r: (r["stage"], r["seed"])) for name in (*REFERENCES, *selected)}
        for name, group in groups.items():
            if len(group) != 40:
                raise RuntimeError(f"missing frozen episodes: {name}/{actor}")
            data = stage.aggregate(rows, actor, "Baseline" if name == FAIR else name)
            data.update(origin="read-only historical archive" if name in REFERENCES else "new CPU evaluation",
                        independent_pairs={ref: pairs(group, groups[ref]) for ref in REFERENCES},
                        decision_frames_ge_8_333ms=sum(t >= v2.BUDGET_MS for r in group
                                                       for t in r["diagnostic"]["decision_wall_ms"]),
                        bilateral_lateral_damping_frames=sum(r["diagnostic"].get("bilateral_lateral_damping_frames", 0)
                                                             for r in group),
                        episode_results=[{k: r[k] for k in ("stage", "seed", "initial", "reason", "seconds", "path_m",
                                             "actual_jerk_rms", "tracking_rmse", "command_ref_mean", "min_clearance_m")}
                                         | {"fallback_count": r["diagnostic"]["fallback_count"]} for r in group])
            result[actor][name] = data
    return result


def main():
    parser = argparse.ArgumentParser()
    for key in ("rv1", "parent", "model", "gate"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("GPU visible in a CPU-only run")
    audit = stage.load(HERE / "decouple_audit.json")
    verify_assets(audit)
    preflight = verify_transforms()
    stage.initialize(args)
    prior = stage.load(ALIGNED_ROOT / "summary_report.json")
    params = Parameters(4, 2.2, 12., .08)
    locked = prior["variants"][ALIGNED]
    c1 = locked["horizontal_c1"]
    if Parameters(**locked["parameters"]) != params or c1 != .5448263735508714 or locked["elastic"]:
        raise RuntimeError("archived V2-Aligned parameters do not match the freeze")
    configs = {"V2.2-" + mode + ("-LatDamp" if damp else ""): Configuration(params, c1, mode, damp)
               for damp in (False, True) for mode in ("Full", "Lat")}
    for group in ("level1", "level2", "level3"):
        (OUT / group).mkdir(parents=True, exist_ok=True)
    summary = dict(ticket="UK-QP-v2.2-Decoupled", status="running", CUDA_VISIBLE_DEVICES="", cpu_only=True, workers=9,
                   k_ff=.8, training_steps=0, transform_checks=preflight, historical=prior["historical"],
                   historical_sources={"no_ff": "uk_qp_stage1", "fair": "uk_qp_ff_stage1", "aligned": "uk_qp_v2_ff"},
                   freeze=audit["frozen"], timing_conventions=dict(
                       v2="Assembly or data update, solve, and validation. Complete path includes halfspaces and filtering.",
                       original_P="Archived projection timing. Solver percentiles exclude already-feasible decisions.",
                       worker_counts="Archived no-FF six workers, FF and V2-Aligned nine workers, this run nine workers."))
    with ProcessPoolExecutor(max_workers=9) as pool:
        trials = bind(v2.run_local, local_trial=local_trial)(pool, configs)
        decision = select(trials, audit["selection_operational_thresholds"])
        selected = decision["selected"]
        stage.save(HERE / "part_a_decouple_check.json",
                   dict(ticket=summary["ticket"], status="complete", workers=9, CUDA_VISIBLE_DEVICES="",
                        k_ff=.8, selection=decision, candidates=trials))
        summary["selection"] = decision
        for level in ("level1", "level2"):
            summary[level] = {name: prior[level][name] for name in REFERENCES}
            summary[level].update({name: trial[level] for name, trial in trials.items()})
        stage.save(HERE / "summary_report.json", summary)
        print("Part A complete:", decision, flush=True)
        rows = []
        for name in selected:
            futures = [pool.submit(frozen_trial, name, configs[name], *key) for key in v2.KEYS]
            for future in as_completed(futures):
                rows.append(future.result())
                if len(rows) % 20 == 0:
                    print("Completed Level 3:", len(rows), "/", 80 * len(selected), flush=True)
    expected = {(name, *key) for name in selected for key in v2.KEYS}
    if {(r["variant"], r["actor"], r["stage"], r["seed"]) for r in rows} != expected or len(rows) != len(expected):
        raise RuntimeError("fixed 40 map coverage mismatch")
    summary["level3"] = rollup(rows, selected)
    summary["level3_new_episodes"] = len(rows)
    summary["protected_assets_verified"] = verify_assets(audit)
    summary["status"] = "complete"
    stage.save(HERE / "summary_report.json", summary)


if __name__ == "__main__":
    main()
