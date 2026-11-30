"""Reuse the frozen Stage 3.5 navigation and 120 Hz execution measurements."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import traceback

import numpy as np
import torch

from agent import MSGPAgent
import evaluate_cross_layer as cross
from perception import ObservationBuilder
from experiments.rv1_range_cnn.lidar import LidarConfig
from summarize_cross_layer import pair_rollouts

from stage5_paths import (DIRECT, FIXED_NODES, HERE, LAST, NODES, RUNS, SEALED_NODES, SEED, STATUS, TICKET, ZERO_BASE,
                          ZERO_LAT, checkpoint_path, read, run_folder, sha, write)


WORKERS = 9
FIXED_ROSTER = tuple((stage, case) for stage in range(4) for case in range(20))
EXPECTED_CASES = 800 + 896
ENV_CONTRACT = None
ACTORS = {}


def fixed_id(stage, case):
    return f"fixed_stage{stage}_{case:02d}"


def adaptation_contract():
    source = cross.ENTRIES["T3", SEED]["entry"]
    state = torch.load(source["path"], map_location="cpu", mmap=True, weights_only=False)
    con = state["contract"]
    cross.require(con["use_far_branch"] and con["pool_fingerprint"] == cross.TRAINING_POOL
                  and con["seed"] == SEED and con["course"] == "original" and not con["short"],
                  "Archived Seed43 T3 evaluation contract differs")
    return con


def reference_row(label, evaluation_step, archived_step, suite, raw):
    return {**raw, "model": label, "chain": label, "suite": suite, "source_checkpoint": archived_step,
            "checkpoint": evaluation_step}


def full_direct_archive(node, archive):
    t4 = cross.T4
    path = t4 / f"heldout_results/t3_{SEED}_{node}.json"
    abc = read(path)
    cross.require(abc["checkpoint_sha256"] == archive["sha256"] and abc["suite_fingerprint"] == ARCHIVE_ABC
                  and len(abc["rows"]) == 144 and abc["step"] == node, "T4 Direct ABC archive mismatch")
    navs = {row["id"]: row for row in abc["rows"]}
    directory = cross.D / f"results_verified/t3_{SEED}_{node}"
    result = {}
    for suite, cases in cross.CASES.items():
        rows = []
        for case in cases:
            if suite.startswith("D"):
                nav = read(directory / f"{case['id']}.json")
                cross.require(nav["run"]["sha256"] == archive["sha256"]
                              and nav["initial_digest"] == cross.digest(case["initial"])
                              and nav["geometry_sha256"] == case["geometry_sha256"]
                              and nav["suite_fingerprint"] == cross.MANIFEST_D["fingerprint"],
                              f"Direct D archive pairing mismatch on {case['id']}")
                with gzip.open(directory / nav["trace"], "rb") as stream:
                    trace = json.load(stream)
                velocity = np.asarray(trace["velocity_mps"], dtype=float)
                cross.require(trace["control_hz"] == 120 and np.isfinite(velocity).all()
                              and len(velocity)-1 == round(nav["duration_s"]*120),
                              f"Direct D velocity trace mismatch on {case['id']}")
                execution = cross.scalar_motion(velocity[1:], velocity[0])
            else:
                nav, execution = navs[case["id"]], None
                cross.require(nav["init"]["geometry_sha256"] == case["geometry_sha256"], "Direct ABC geometry mismatch")
            rows.append(dict(navigation=nav, execution=execution, modulation=None, seed=SEED,
                             missing_field_status="not_collected"))
        result[suite] = [reference_row(DIRECT, node, node, suite, row) for row in rows]
    return result


def load_archives():
    fixed, sealed = {}, {}
    t4 = cross.T4
    archived = read(t4 / "frozen_seed43.json")["models"]["t3"]["checkpoints"]
    frozen_initial = None
    for node in FIXED_NODES:
        document = read(t4 / f"standard_results/t3_{SEED}_{node}.json")
        cross.require(document["step"] == node and document["checkpoint_sha256"] == archived[str(node)]["sha256"]
                      and [(r["stage"], r["case"]) for r in document["rows"]] == list(FIXED_ROSTER),
                      "T4 standard archive mismatch")
        initial = [r["init"] for r in document["rows"]]
        if frozen_initial is None:
            frozen_initial = initial
        cross.require(frozen_initial == initial, "Frozen fixed forest starts differ between Direct nodes")
        fixed[node] = [reference_row(DIRECT, node, node, "fixed80", dict(
            seed=SEED, navigation={**nav, "id": fixed_id(nav["stage"], nav["case"])},
            execution=None, modulation=None, missing_field_status="not_collected")) for nav in document["rows"]]
    zero = {}
    for label, chain in ((ZERO_BASE, cross.BASELINE), (ZERO_LAT, cross.LAT)):
        zero[label] = {}
        for suite, cases in cross.CASES.items():
            folder = cross.episode_path("T3", SEED, chain, suite, cases[0]).parent
            binding = cross.shard_binding("T3", SEED, chain, suite)
            ids = [case["id"] for case in cases]
            cross.require(cross.validate_shard(folder, binding, ids), f"Missing archived Stage 3.5 shard {folder}")
            zero[label][suite] = [cross.load_episode(folder / f"{key}.json.gz", binding, key) for key in ids]
    for node in SEALED_NODES:
        sealed[node] = {DIRECT: full_direct_archive(node, archived[str(node)])}
        sealed[node].update({label: {suite: [reference_row(label, node, LAST, suite, row) for row in rows]
                                     for suite, rows in suites.items()} for label, suites in zero.items()})
        for suite in cross.SUITES:
            for label in zero:
                pair_rollouts(sealed[node][label][suite], sealed[node][DIRECT][suite])
    return fixed, sealed


def load_candidate(group, node, path):
    cfg = ENV_CONTRACT
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    con = state["contract"]
    cross.require(con["ticket"] == TICKET and con["seed"] == SEED and con["group"] == group
                  and con["pool"] == cfg["pool_fingerprint"] and con["td3"] == cfg["td3"]
                  and state["core"]["step"] == node, "Stage 5A checkpoint evaluation contract differs")
    agent = MSGPAgent(cfg["td3"], True, "cpu")
    agent.actor.load_state_dict(state["agent"]["actor"])
    agent.actor.eval().requires_grad_(False)
    cross.require(all(p.device.type == "cpu" for p in agent.actor.parameters()), "Non-CPU Actor")
    del state
    return agent, ObservationBuilder("cpu", LidarConfig(**cfg["sensor"]), True)


def run_episode(task):
    group, node, suite, case, entry, path, binding = task
    actor, builder = ACTORS[group, node]
    tap = cross.EpisodeTap(cross.LAT)
    abc = cross.ABC
    abc.base.agent, abc.base.contract, abc.base.step = actor, ENV_CONTRACT, node
    abc.base.builder = lambda obs: tap.build(builder, obs)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), torch.inference_mode():
        if suite.startswith("D"):
            runner = cross.D_RUNNER
            make = runner.make_env
            with (cross.bind_attribute(runner, "make_env", lambda *args: tap.install(make(*args), False)),
                  cross.bind_attribute(runner, "replace_json", lambda *_: None)):
                nav = runner.evaluate_case(case, path.parent / "_unwritten", entry, cross.MANIFEST_D["fingerprint"])
            nav.pop("trace")
        elif suite == "fixed80":
            make = abc.base.make_validation_env
            with cross.bind_attribute(abc.base, "make_validation_env", lambda cfg: tap.install(make(cfg), False)):
                nav, = abc.fixed_forest(case["stage"], [case["case"]])
            nav["id"] = case["id"]
        else:
            make = abc.RangeImageEnv
            with cross.bind_attribute(abc, "RangeImageEnv", lambda **kwargs: tap.install(make(**kwargs), False)):
                nav = abc.heldout_case(case)
    metrics = tap.results()
    events = [dict(decision_frame_zero_based=frame, physics_tick=row["physics_tick"], halfspaces_M=row["raw_M"],
                   residual=row["residual"], status=row["status"], fallback=row["fallback"])
              for frame, row in enumerate(tap.env.controller.records) if row["fallback"]]
    metrics["solver_fallback_events"] = events
    cross.save_episode(path, dict(binding=binding, model=group, seed=SEED, checkpoint=node, source_checkpoint=node,
                                 chain=group, suite=suite, navigation=nav, execution=metrics, modulation=None))
    return path.parent


def evaluate(state):
    global ACTORS
    cases_fixed = [dict(id=fixed_id(stage, case), stage=stage, case=case) for stage, case in FIXED_ROSTER]
    layouts, shards, tasks, pending, entries = {}, {}, [], Counter(), {}
    for group in RUNS:
        check_run_complete(group)
        for node in FIXED_NODES:
            path = checkpoint_path(group, node)
            entry = dict(id=f"{group}_seed{SEED}_{node}", model="t3", seed=SEED,
                         checkpoint=node, path=str(path), sha256=sha(path))
            entries[group, node] = entry
            suite_cases = {"fixed80": cases_fixed, **(cross.CASES if node in SEALED_NODES else {})}
            for suite, cases in suite_cases.items():
                folder = HERE / "shards" / run_folder(group).name / str(node) / suite
                folder.mkdir(parents=True, exist_ok=True)
                binding = cross.digest(dict(ticket=TICKET, benchmark=cross.RUN_BINDING, adapter=sha(Path(__file__)),
                                            checkpoint=entry["sha256"], group=group, node=node, suite=suite))
                ids = [case["id"] for case in cases]
                shards[folder] = binding, ids
                layouts[group, node, suite] = folder
                if cross.validate_shard(folder, binding, ids):
                    continue
                for case in cases:
                    target = folder / f"{case['id']}.json.gz"
                    if target.exists():
                        cross.load_episode(target, binding, case["id"])
                    else:
                        tasks.append((group, node, suite, case, entry, target, binding))
                        pending[folder] += 1
                if not pending[folder]:
                    cross.finish_shard(folder, binding, ids)
    cross.require(sum(len(ids) for _, ids in shards.values()) == EXPECTED_CASES, "Evaluation episode count differs")
    state.update(status="evaluating", evaluation_completed=EXPECTED_CASES-len(tasks), evaluation_total=EXPECTED_CASES,
                 workers=WORKERS, cuda_visible_devices="", updated_at=cross.now())
    write(STATUS, state)
    if tasks:
        active = {(group, node) for group, node, *_ in tasks}
        ACTORS = {key: load_candidate(*key, Path(entries[key]["path"])) for key in active}
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
            futures = [pool.submit(run_episode, task) for task in tasks]
            for future in as_completed(futures):
                folder = future.result()
                state["evaluation_completed"] += 1
                pending[folder] -= 1
                if not pending[folder]:
                    cross.finish_shard(folder, *shards[folder])
                if state["evaluation_completed"] % 18 == 0 or not pending[folder]:
                    state.update(updated_at=cross.now(), latest_shard=folder.relative_to(HERE).as_posix())
                    write(STATUS, state)
                    print(f"CPU evaluations {state['evaluation_completed']}/{EXPECTED_CASES}", flush=True)
        ACTORS = {}
    episodes = {}
    for key, folder in layouts.items():
        binding, ids = shards[folder]
        cross.require(cross.validate_shard(folder, binding, ids), f"Incomplete shard {folder}")
        episodes[key] = [cross.load_episode(folder / f"{identifier}.json.gz", binding, identifier) for identifier in ids]
    return episodes, entries


def check_run_complete(group):
    run = run_folder(group)
    cross.require((run / "completed.json").is_file() and read(run / "completed.json")["transitions"] == LAST,
                  f"Training must finish before evaluation: {group}")


def main():
    global ENV_CONTRACT, ARCHIVE_ABC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    audit = {}
    state = read(STATUS) if STATUS.exists() else dict(ticket=TICKET)
    if not args.preflight:
        state.update(status="preparing_evaluation", updated_at=cross.now())
        write(STATUS, state)
    try:
        cross.setup(audit)
        ENV_CONTRACT = adaptation_contract()
        ARCHIVE_ABC = read(cross.HERE / "cross_repo_audit.json")["manifests"]["abc"]["fingerprint"]
        fixed, sealed = load_archives()
        probes = []
        if args.preflight:
            for group in RUNS:
                path = checkpoint_path(group, NODES[0])
                if path.exists():
                    agent, _ = load_candidate(group, NODES[0], path)
                    with torch.inference_mode():
                        action = agent.action(torch.zeros(agent.dim))
                    cross.require(action.shape == (3,) and np.isfinite(action).all(), "CPU checkpoint action smoke failed")
                    probes.append(group)
        write(HERE / "archive_preflight.json", dict(binding=audit["binding"], workers=WORKERS,
              cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
              fixed_cases=sum(map(len, fixed.values())), sealed_direct_cases=sum(
                  len(rows) for cohort in sealed.values() for rows in cohort[DIRECT].values()),
              sealed_zeroshot_unique_cases=sum(len(rows) for label in (ZERO_BASE, ZERO_LAT)
                                                for rows in sealed[LAST][label].values()), archive_rollouts_repeated=0,
              new_checkpoint_cpu_load_probes=probes))
        if args.preflight:
            print("Frozen CPU evaluation archives validated", flush=True)
            return
        candidate, entries = evaluate(state)
        state.update(status="summarizing", updated_at=cross.now())
        write(STATUS, state)
        from report_stage5a import generate_report

        report = generate_report(candidate, entries, fixed, sealed, audit)
        state.update(status="complete", tier2_recommendation=report["tier2"]["recommend_direct_release"],
                     updated_at=cross.now())
        write(STATUS, state)
    except Exception as exc:
        if not args.preflight:
            state.update(status="evaluation_paused", reason=str(exc), traceback=traceback.format_exc(), updated_at=cross.now())
            write(STATUS, state)
        raise


if __name__ == "__main__":
    main()
