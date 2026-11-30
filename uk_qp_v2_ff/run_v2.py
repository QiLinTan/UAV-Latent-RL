"""Eight CPU screening configurations and three frozen-policy v2 comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
import os
from pathlib import Path
import shutil

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError('Set CUDA_VISIBLE_DEVICES="" before importing Torch')

import numpy as np
import torch

import run_ff as ff
import run_stage1 as stage
from execution import Variant, trace
from uk_qp_v2_layer import Parameters, V2QP


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
V2_NAMES = ("V2-Core", "V2-Aligned", "V2-Elastic")
FAIR = "Baseline-FF-0.8"
NO_FF = "Baseline (no-FF)"
TIMING_KEYS = ("solver_wall_ms", "clarabel_internal_ms", "decision_wall_ms", "raw_M")
GRID = {
    f"H{h}-A{a:.1f}-J{j:.0f}-L{weight:.2f}": Variant(Parameters(h, a, j, weight))
    for h, (a, j), weight in product((3, 4), ((2., 10.), (2.2, 12.)), (.08, .18))
}
KEYS = [(actor, density, seed) for actor in stage.MODELS for density in (0, 3) for seed in range(20)]
BUDGET_MS = 1000 / 120


def archived_assets():
    old_ff_audit = stage.load(ff.HERE / "ff_interface_audit.json")
    external = ff.verify_assets(old_ff_audit)["external_files"]
    trees = {}
    for root in (stage.HERE, ff.HERE):
        trees[root.name] = {p.relative_to(root).as_posix(): stage.sha(p) for p in root.rglob("*") if p.is_file()}
    return dict(trees=trees, external_files=external)


def verify_program():
    """Check the assembled linear rows against independent state integration."""
    rng = np.random.default_rng(1802)
    count_checks = 0
    for h in (3, 4):
        qp = V2QP(Parameters(h, 2.2, 12., .08))
        for count in (0, 7, 163):
            for _ in range(2):
                v, a = rng.normal(0., .3, (2, 3))
                normals = rng.normal(size=(count, 3))
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
                caps = rng.uniform(0., .8, count)
                plan = qp.solve([.8, 0., 0.], v, a, normals, caps)
                if plan.diagnostic["fallback"]:
                    raise RuntimeError(f"v2 matrix preflight fell back: {plan.diagnostic}")
                template = qp.templates[count]
                jerks = rng.normal(size=(h, 3))
                slacks = rng.uniform(0., 1., count)
                zeta = .25
                actual = template.rhs - template.matrix @ np.r_[jerks.ravel(), slacks, zeta]
                velocities, accelerations = [], []
                v_initial = v.copy()
                for jerk in jerks:
                    v = v + stage.DT * 8 * a + .5 * (stage.DT * 8)**2 * jerk
                    a = a + stage.DT * 8 * jerk
                    velocities.append(v)
                    accelerations.append(a)
                velocities = np.array(velocities)
                schedule = (1. - np.arange(1, h + 1)[:, None] / h) * np.maximum(normals @ v_initial - caps, 0.)
                expected_safe = (caps + schedule + slacks - velocities @ normals.T).ravel()
                expected_z = np.r_[.3 + zeta - velocities[:, 2], .3 + zeta + velocities[:, 2]]
                expected_soc = np.column_stack((np.full(h, 12.), jerks, np.full(h, 2.2), accelerations,
                                                np.full(h, .8 + zeta), velocities[:, :2])).ravel()
                if not np.allclose(actual, np.r_[slacks, zeta, expected_safe, expected_z, expected_soc], atol=1e-13):
                    raise RuntimeError("v2 constraint assembly differs from independent integration")
                count_checks += 1
            if not plan.diagnostic["reused_solver"]:
                raise RuntimeError("Clarabel unexpectedly rebuilt for the same M")
    return dict(linear_and_soc_matrix_checks=count_checks, solver_reuse_verified=True)


def brake_metrics(result):
    rows = result[3]
    velocities = rows[240:, 3:6]
    direction = rows[239, 3:6] / np.linalg.norm(rows[239, 3:6])
    above = np.flatnonzero(np.linalg.norm(velocities, axis=1) > .08)
    stable = int(above[-1]) + 2 if len(above) else 1
    return dict(brake_persistent_008mps_s=stable * stage.DT if stable <= len(velocities) else None,
                brake_reverse_peak_mps=float(max(0., -(velocities @ direction).min())))


def effective_limits(result, config, pulse):
    a = result[3][:, 9:12]
    previous = np.vstack((np.zeros((1, 3)), a[:-1]))
    j = (a - previous) / stage.DT
    first = 240 if pulse else 0
    amax, jmax = float(np.linalg.norm(a[first:], axis=1).max()), float(np.linalg.norm(j[first:], axis=1).max())
    if amax > config.a_eff + 1e-7 or jmax > config.j_eff + 1e-7:
        raise RuntimeError(f"effective limits exceeded after phase start: {amax}, {jmax}")
    return dict(effective_ref_a_max=amax, effective_ref_j_max=jmax)


def diagnostic_summary(records):
    data = stage.process_diagnostics(records, False)
    data["reused_solver_frames"] = sum(r["reused_solver"] for r in records)
    data["solver_status_counts"] = count_status(records)
    return data


def count_status(records):
    counts = {}
    for row in records:
        status = row["status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


def local_trial(name, variant, group, case, kwargs):
    result, controller = trace(variant, **kwargs)
    path = OUT / group
    stage.write_trace(path / f"{name}_{case}.csv", result[3])
    stage.save(path / f"{name}_{case}_decisions.json", result[4])
    diagnostics = diagnostic_summary(result[4])
    for key in TIMING_KEYS:
        diagnostics[key] = stage.percentile(diagnostics[key])
    data = dict(stage.summarize(result), **effective_limits(result, variant.parameters, group == "level1"),
                **diagnostics, **ff.install_limit_checks(controller))
    if group == "level1":
        data.update(stage.pulse_metrics(case, result))
        if case == "brake":
            data.update(brake_metrics(result))
    if case == "narrow":
        data["reverse_after_x_0_8"] = ff.ringing_metrics(result[3])
    return name, group, case, data


def run_local(pool, variants):
    jobs = []
    for name, variant in variants.items():
        for case, target in stage.PULSES.items():
            jobs.append((name, variant, "level1", case, dict(pulse=True, tape=ff.pulse_tape(target))))
        for case, z, obstacles, command, stop in stage.targeted_cases():
            jobs.append((name, variant, "level2", case, dict(scene=stage.fixture(case, z, obstacles),
                        tape=[command] * stop + [(0., 0., 0.)] * (60 - stop))))
    futures = [pool.submit(local_trial, *job) for job in jobs]
    trials = {name: dict(variant=asdict(variant), level1={}, level2={"cases": {}}) for name, variant in variants.items()}
    for future in as_completed(futures):
        name, group, case, data = future.result()
        block = trials[name][group]
        (block if group == "level1" else block["cases"])[case] = data
    for variant in trials.values():
        l2 = variant["level2"]
        data = list(l2["cases"].values())
        l2["totals"] = dict(collisions=sum(x["reason"] == "collision" for x in data),
                            out_of_bounds=sum(x["reason"] in stage.BOUNDS for x in data),
                            fallback_count=sum(x["fallback_count"] for x in data),
                            min_clearance_m=min((x["min_clearance_m"] for x in data if x["min_clearance_m"] is not None),
                                                default=None),
                            max_xi=max((x["max_xi"] for x in data if x["max_xi"] is not None), default=None))
    return trials


def rank_trial(trial):
    l1, l2 = trial["level1"], trial["level2"]
    brake = l1["brake"]
    narrow = l2["cases"]["narrow"]
    bounce = brake["brake_reverse_peak_mps"]
    overshoot = max(c["max_speed_overshoot_mps"] for c in l1.values())
    forward = brake["brake_max_forward_m"]
    reverse = narrow["reverse_after_x_0_8"]["full_window_backward_travel_m"]
    turn = l1["turn90"]["actual_within15deg_s"]
    total = l2["totals"]
    gates = {
        "E3_collisions": total["collisions"] == 0,
        "E3_out_of_bounds": total["out_of_bounds"] == 0,
        "E3_fallbacks": total["fallback_count"] == 0,
        "brake_reverse_peak_le_0_025": bounce <= .025,
        "speed_overshoot_le_0_040": overshoot <= .040,
        "brake_forward_lt_0_410": forward < .410,
        "narrow_reverse_le_0_020": reverse <= .020,
    }
    excess = sum(max(0., value / limit - 1.) for value, limit in
                 ((bounce, .025), (overshoot, .040), (forward, .410), (reverse, .020)))
    response = forward / .410 + (turn if turn is not None else 2.) / .7083333333333334
    return dict(all_pass=all(gates.values()), gates=gates, failed=[key for key, passed in gates.items() if not passed],
                narrow_progress_m=narrow["x_progress_m"], narrow_backward_m=reverse,
                brake_forward_m=forward, brake_reverse_mps=bounce, max_overshoot_mps=overshoot,
                turn90_s=turn, normalized_excess=excess, response_score=response)


def select(trials):
    metrics = {name: rank_trial(trial) for name, trial in trials.items()}
    passing = [name for name, row in metrics.items() if row["all_pass"]]
    if passing:
        ordered = sorted(passing, key=lambda n: (-metrics[n]["narrow_progress_m"], metrics[n]["response_score"], n))
    else:
        def closest(n):
            t, m = trials[n]["level2"]["totals"], metrics[n]
            return (t["collisions"] + t["out_of_bounds"], t["fallback_count"], len(m["failed"]),
                    m["normalized_excess"], -m["narrow_progress_m"], m["response_score"], n)
        ordered = sorted(metrics, key=closest)
    return dict(winner=ordered[0], all_gates_passed=bool(passing), ranking=ordered, metrics=metrics,
                rule="Pass: maximize 4 s advance, then minimize brake distance/0.410 plus 90 degree time/Baseline-FF time. "
                     "No pass: minimize E3 collision plus bounds, then E3 fallbacks, failed gate count, "
                     "sum of normalized positive metric exceedances, then apply the same advance and response ordering.")


def full_width_stress(config):
    qp = V2QP(config)
    angles = np.arange(163) * (2 * np.pi / 163)
    normals = np.c_[np.cos(angles), np.sin(angles), np.zeros(163)]
    normals[-2:] = [[0., 0., 1.], [0., 0., -1.]]
    caps = np.r_[np.linspace(0., .15, 161), .06, .12]
    rows = [qp.solve([.8, 0., 0.], [.65, .1, .08], [.1, .2, -.2], normals, caps).diagnostic
            for _ in range(100)]
    return dict(M=163, synthetic=True, serial=True, samples=100, cold_setup_included=True,
                fallback_count=sum(x["fallback"] for x in rows), reuse_count=sum(x["reused_solver"] for x in rows),
                solver_wall_ms=stage.percentile([x["elapsed_ms"] for x in rows]),
                clarabel_internal_ms=stage.percentile([x["clarabel_ms"] for x in rows if x["clarabel_ms"] is not None]))


def old_episode(root, label, actor, density, seed):
    return stage.load(root / "results" / "level3" / f"{label}_{actor}_s{density}_{seed:02}.json")


def frozen_trial(name, variant, actor, density, seed):
    result, controller = trace(variant, stage_id=density, seed=seed, actor=actor)
    row = dict(stage.summarize(result), **effective_limits(result, variant.parameters, False),
               **ff.install_limit_checks(controller), variant=name, actor=actor, stage=density, seed=seed,
               diagnostic=diagnostic_summary(result[4]))
    old = old_episode(ff.HERE, FAIR, actor, density, seed)
    if old["initial"] != row["initial"]:
        raise RuntimeError(f"archived episode initial state changed: {name}/{actor}/{density}/{seed}")
    stage.save(OUT / "level3" / f"{name}_{actor}_s{density}_{seed:02}.json", row)
    return row


def frozen_rollup(rows):
    # The archived aggregate associates the comparison group with its "Baseline" key.
    fair_rows = [dict(old_episode(ff.HERE, FAIR, *k), variant="Baseline") for k in KEYS]
    no_ff_rows = [dict(old_episode(stage.HERE, "Baseline", *k), variant=NO_FF) for k in KEYS]
    all_rows = [*fair_rows, *no_ff_rows, *rows]
    stage.verify_initials(all_rows)
    groups = {}
    for actor in stage.MODELS:
        groups[actor] = {}
        for name in (FAIR, NO_FF, *V2_NAMES):
            key = "Baseline" if name == FAIR else name
            data = stage.aggregate(all_rows, actor, key)
            episodes = sorted([r for r in all_rows if r["actor"] == actor and r["variant"] == key],
                              key=lambda r: (r["stage"], r["seed"]))
            if len(episodes) != 40:
                raise RuntimeError(f"missing fixed-map runs: {name}/{actor}")
            data.update(origin="Stage 1 FF archive" if name == FAIR else
                        "Stage 1 no-FF archive" if name == NO_FF else "Stage 2 rerun",
                        decision_frames_ge_8_333ms=sum(t >= BUDGET_MS for r in episodes
                                                       for t in r["diagnostic"]["decision_wall_ms"]),
                        reused_solver_frames=sum(r["diagnostic"].get("reused_solver_frames", 0) for r in episodes),
                        episode_results=[{k: r[k] for k in ("stage", "seed", "initial", "reason", "seconds", "path_m",
                                             "actual_jerk_rms", "tracking_rmse", "command_ref_mean", "min_clearance_m")} |
                                         dict(fallback_count=r["diagnostic"]["fallback_count"]) for r in episodes])
            groups[actor][name] = data
    return groups


def stage_core_traces(name):
    for group in ("level1", "level2"):
        for src in (OUT / group).glob(f"{name}_*"):
            shutil.copyfile(src, src.with_name(src.name.replace(name, "V2-Core", 1)))


def main():
    parser = argparse.ArgumentParser()
    for name in ("rv1", "parent", "model", "gate"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("GPU visible in CPU-only run")
    for group in ("level1", "level2", "level3"):
        (OUT / group).mkdir(parents=True, exist_ok=True)
    before = archived_assets()
    stage.save(HERE / "protected_asset_manifest.json", before)
    stage.initialize(args)
    preflight = verify_program()
    historical = stage.load(ff.HERE / "summary_report.json")
    if historical["selection"]["selected_k_ff"] != .8:
        raise RuntimeError("archived fair baseline does not use the specified gain")
    summary = dict(ticket="UK-QP-v2-FF", status="running", cpu_only=True, CUDA_VISIBLE_DEVICES="", workers=9,
                   k_ff=.8, training_steps=0, preflight=preflight, historical=historical["historical"],
                   metrics=dict(common_arrivals=f"Per-actor intersection with {FAIR}",
                                historical_timings="Stage 1 no-FF used six workers, Stage 1 FF and Stage 2 used nine",
                                solver_wall="Per decision solve-path wall time including v2 assembly/updates/validation. "
                                            "For the archived P projection, excludes already-feasible decisions."))
    with ProcessPoolExecutor(max_workers=9) as pool:
        sweep = run_local(pool, GRID)
        selection = select(sweep)
        winner = selection["winner"]
        selected = GRID[winner]
        stage_core_traces(winner)
        stage.save(HERE / "part_a_sweep.json", dict(ticket=summary["ticket"], status="complete", k_ff=.8, workers=9,
                                                   selection=selection, candidates=sweep))
        print("Part A completed:", winner, selection["metrics"][winner], flush=True)
        summary["part_a_selection"] = selection
        summary["full_width_stress"] = full_width_stress(selected.parameters)
        brake = sweep[winner]["level1"]["brake"]
        c1 = brake["brake_max_forward_m"] / .811
        aligned = Variant(selected.parameters, horizontal_c1=c1)
        local = run_local(pool, {"V2-Aligned": aligned})
        no_collision = local["V2-Aligned"]["level2"]["totals"]["collisions"] == 0
        elastic = Variant(selected.parameters, horizontal_c1=c1 if no_collision else None, elastic=True)
        local.update(run_local(pool, {"V2-Elastic": elastic}), **{"V2-Core": sweep[winner]})
        summary.update(level1={name: historical["level1"][key] for name, key in ((FAIR, FAIR), (NO_FF, "Baseline"))},
                       level2={name: historical["level2"][key] for name, key in ((FAIR, FAIR), (NO_FF, "Baseline"))},
                       variants={name: local[name]["variant"] for name in V2_NAMES},
                       alignment=dict(horizontal_c1_s=c1, denominator_mps=.811,
                                      measured_start_actual_mps=brake["start_actual_speed_mps"],
                                      measured_max_forward_m=brake["brake_max_forward_m"],
                                      elastic_base="V2-Aligned" if no_collision else "V2-Core",
                                      unchanged="clearance margins, body geometry, scan delay and up/down models",
                                      urgency="Stage 1 continuous raw ray urgency with vertical ground decoupling and 0.05 m soft denominator"))
        for level in ("level1", "level2"):
            summary[level].update({name: local[name][level] for name in V2_NAMES})
        stage.save(HERE / "summary_report.json", summary)
        print("Part B local and full-width stress completed", flush=True)
        variants = dict(zip(V2_NAMES, (selected, aligned, elastic)))
        rows = []
        for name, variant in variants.items():
            futures = [pool.submit(frozen_trial, name, variant, *key) for key in KEYS]
            for future in as_completed(futures):
                rows.append(future.result())
                if len(rows) % 20 == 0:
                    print("Completed Level 3:", len(rows), "/ 240", flush=True)
    if len(rows) != 240:
        raise RuntimeError("expected 240 new frozen policy episodes")
    summary["level3"] = frozen_rollup(rows)
    if archived_assets() != before:
        raise RuntimeError("a protected asset changed during the run")
    summary["protected_assets_verified"] = {name: len(items) for name, items in before["trees"].items()}
    summary["protected_external_assets_verified"] = before["external_files"]
    summary["status"] = "complete"
    stage.save(HERE / "summary_report.json", summary)


if __name__ == "__main__":
    main()
