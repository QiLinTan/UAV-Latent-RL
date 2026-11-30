"""Fill the missing strict Jerk and navigation evidence on archived T3 nodes."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path

import numpy as np

import closure_eval as runner
from closure_eval import BLACKBOX, DIFF, HERE, LABELS, NODES, PATCH_SHA, ROOT, T5, WORKERS, cross, tier1
from report_t5 import load_tier1
from stage5_paths import sha
from summarize_cross_layer import pair_rollouts, terminal
from wiring_environment import read, write


DESTINATION = HERE / "seed43_native_coverage"
SIZE = 2 * (80 * len(NODES) + 224)
T5_TRAJECTORIES = HERE / "seed43_t5_trajectory_coverage"
T5_SIZE = 3 * 224


def ensure_coverage(runtime):
    cross.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Seed43 supplement requires CPU-only execution")
    status_path = DESTINATION / "run_status.json"
    if status_path.is_file() and read(status_path)["status"] == "complete":
        cross.require(len(list(DESTINATION.rglob("*.json.gz"))) == SIZE, "Incomplete Seed43 supplement")
        return

    DESTINATION.mkdir(exist_ok=True)
    runner.ENV = tier1.adaptation_contract()
    entries = read(ROOT / "stage5a_t3_synergy/stage5a_tier1_summary.json")["evaluations"]["new_checkpoints"]
    fixed = [dict(id=tier1.fixed_id(stage, case), stage=stage, case=case) for stage, case in tier1.FIXED_ROSTER]
    states = dict(status="evaluating", total=SIZE, completed=0, workers=WORKERS,
                  cuda_visible_devices="", training_steps=0, cohorts={})
    write(status_path, states)
    source = dict(driver=sha(Path(__file__)), evaluator=sha(Path(runner.__file__)),
                  tap=sha(Path(runner.diag.__file__)), suite=runtime["binding"])
    print(f"Seed43 native coverage supplement: {SIZE} episodes", flush=True)
    try:
        for arm in (DIFF, BLACKBOX):
            for node in NODES:
                entry = next(row for row in entries if row["id"] == f"{arm}_seed43_{node}")
                cross.require(sha(Path(entry["path"])) == entry["sha256"], "Seed43 checkpoint hash mismatch")
                suites = {"fixed80": fixed}
                if node == 200000:
                    suites.update(cross.CASES)
                replay_node(arm, node, entry, suites, source, states, status_path)
        cross.require(states["completed"] == SIZE, "Unexpected Seed43 supplement size")
        states["status"] = "complete"
        write(status_path, states)
    except Exception as exc:
        states.update(status="paused", error=str(exc))
        write(status_path, states)
        raise


def ensure_t5_coverage(runtime):
    cross.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Seed43 T5 supplement requires CPU-only execution")
    status_path = T5_TRAJECTORIES / "run_status.json"
    if status_path.is_file() and read(status_path)["status"] == "complete":
        cross.require(len(list(T5_TRAJECTORIES.rglob("*.json.gz"))) == T5_SIZE, "Incomplete Seed43 T5 supplement")
        return

    T5_TRAJECTORIES.mkdir(exist_ok=True)
    runner.ENV = tier1.adaptation_contract()
    patch = ROOT / "stage5a_t3_synergy/diag_z_halfspace_patch/patched_halfspace.py"
    cross.require(sha(patch) == PATCH_SHA, "±Z patch SHA256 differs")
    summary = read(ROOT / "stage5a_t5_synergy/stage5a_t5_seed43_summary.json")
    entries = summary["evaluation"]["checkpoint_entries"]
    states = dict(status="evaluating", total=T5_SIZE, completed=0, workers=WORKERS,
                  cuda_visible_devices="", training_steps=0, cohorts={})
    write(status_path, states)
    source = dict(driver=sha(Path(__file__)), evaluator=sha(Path(runner.__file__)),
                  tap=sha(Path(runner.diag.__file__)), patch=PATCH_SHA, suite=runtime["binding"])
    print(f"Seed43 T5 trajectory supplement: {T5_SIZE} episodes", flush=True)
    try:
        for node, mode in ((200000, "native"), (240000, "native"), (240000, "zpatch")):
            entry = entries[str(node)]
            cross.require(sha(Path(entry["path"])) == entry["sha256"], "Seed43 T5 checkpoint hash mismatch")
            replay_node(T5, node, entry, cross.CASES, source, states, status_path, mode=mode)
        cross.require(states["completed"] == T5_SIZE, "Unexpected Seed43 T5 supplement size")
        states["status"] = "complete"
        write(status_path, states)
    except Exception as exc:
        states.update(status="paused", error=str(exc))
        write(status_path, states)
        raise


def load_archive(arm, node, mode, suite, ids, entry):
    if arm != T5:
        return {row["navigation"]["id"]: row for row in load_tier1(arm, node, suite, ids, entry)}
    if mode == "native":
        return runner.diag.load_t5_archive(node, suite, ids)
    folder = ROOT / "stage5a_t5_synergy/diag_t5_240k_zpatch_xy/replays/T5-Z/240000" / suite
    return {case_id: cross.load_episode(folder / f"{case_id}.json.gz", identifier=case_id) for case_id in ids}


def replay_node(arm, node, entry, suites, source, states, status_path, *, mode="native"):
    jobs = []
    archives = {}
    for suite, cases in suites.items():
        directory = status_path.parent / LABELS[arm] / f"{node:06d}" / mode / suite
        directory.mkdir(parents=True, exist_ok=True)
        binding = cross.digest(dict(source=source, arm=arm, node=node, mode=mode, suite=suite, sha256=entry["sha256"]))
        archives[suite] = load_archive(arm, node, mode, suite, [case["id"] for case in cases], entry)
        for case in cases:
            jobs.append((arm, 43, node, mode, suite, case, entry, directory / f"{case['id']}.json.gz", binding))
    missing = [job for job in jobs if not job[-2].exists()]
    if missing:
        runner.POLICIES = {(arm, 43, node): runner.policy(arm, 43, node, entry)}
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
            futures = [pool.submit(runner.run_case, job) for job in missing]
            for future in as_completed(futures):
                path, invalid = future.result()
                if invalid:
                    write(status_path.parent / "numerical_gate.json", dict(path=str(path), invalid=invalid))
                    for remaining in futures:
                        remaining.cancel()
                    raise RuntimeError(f"Seed43 supplement numerical gate {path}: {invalid}")
    counters = {suite: Counter() for suite in suites}
    for _, _, _, _, suite, case, _, path, binding in jobs:
        row = cross.load_episode(path, binding, case["id"])
        runner.validate_episode(row)
        old = archives[suite][case["id"]]
        pair_rollouts([row], [old])
        label = terminal(row)
        cross.require(label == terminal(old), f"Seed43 terminal drift on {path}")
        current, archived = row["execution"], old["execution"]
        cross.require(current["decisions"] == archived["decisions"], f"Seed43 decisions drift on {path}")
        cross.require(np.isclose(current["jerk_squared_sum"], archived["jerk_squared_sum"], rtol=1e-8, atol=1e-7),
                      f"Seed43 full Jerk drift on {path}")
        if arm == T5 and mode == "native":
            modulation = np.asarray([[d["physics_tick"], *d["pos"], *d["mod"]] for d in row["decisions"]])
            cross.require(np.array_equal(modulation, np.asarray(old["modulation_timeline"])),
                          f"Seed43 T5 positions or modulation drift on {path}")
        counters[suite][label] += 1
    states["cohorts"][f"{arm}/{node}/{mode}"] = counters
    states["completed"] += len(jobs)
    write(status_path, states)
    print(f"Seed43 strict coverage {states['completed']}/{states['total']} · {arm} {node}", flush=True)
