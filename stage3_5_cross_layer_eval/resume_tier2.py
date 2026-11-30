"""Continue the frozen evaluation with the approved Tier 2 gate and solver telemetry."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import math
import multiprocessing
from pathlib import Path
import traceback

import evaluate_cross_layer as run

LIMIT = .01
TIER2 = (44, 45)
STATUS = run.HERE / "run_status.json"
DIAGNOSTICS = run.HERE / "solver_diagnostics.json"
HISTORICAL_CASE = ("RV1", 43, run.LAT, "D3", "suite_d_d3_15")
ORIGINAL_BINDING = run.shard_binding


class RevisedGatePause(Exception):
    pass


class DiagnosticTap(run.EpisodeTap):
    def results(self):
        metrics = super().results()
        events = []
        if self.chain == run.LAT:
            for frame, row in enumerate(self.env.controller.records):
                residual = row["residual"]
                if residual is not None and not math.isfinite(residual):
                    raise FloatingPointError(f"Nonfinite UK-QP residual at decision frame {frame}")
                if row["status"] == "residual_exceeded" or row["fallback"]:
                    events.append(dict(
                        decision_frame_zero_based=frame, physics_tick=row["physics_tick"],
                        halfspaces_M=row["raw_M"], residual=residual, status=row["status"],
                        fallback=row["fallback"],
                    ))
        metrics["solver_fallback_events"] = events
        return metrics

    def tap_activity(self, qp):
        super().tap_activity(qp)
        measured_solve = qp.solve

        def checked_solve(target, velocity, acceleration, normals, caps, weight):
            plan = measured_solve(target, velocity, acceleration, normals, caps, weight)
            if plan.diagnostic["status"] == "invalid_solution":
                template = qp.templates[len(caps)]
                if template.solver is not None:
                    output = run.np.asarray(template.solver.get_solution().x)
                    if not run.np.isfinite(output).all():
                        raise FloatingPointError("Nonfinite UK-QP solution")
            return plan

        qp.solve = checked_solve


def diagnostic_binding(model, seed, chain, suite):
    binding = ORIGINAL_BINDING(model, seed, chain, suite)
    if seed in TIER2 and chain != run.DIRECT:
        return run.digest(dict(original=binding, additional_telemetry="solver_fallback_events",
                               tier2_gate="nonfinite_crash_or_group_fallback_above_1pct"))
    return binding


def entries_for(seeds):
    for model in run.MODELS:
        for chain in run.CHAINS[1:]:
            for suite, cases in run.CASES.items():
                for seed in seeds:
                    binding = run.shard_binding(model, seed, chain, suite)
                    folder = run.episode_path(model, seed, chain, suite, cases[0]).parent
                    yield (model, chain, suite), seed, folder, binding, cases


def freeze_tier1():
    shards, checks = {}, []
    for key, seed, folder, binding, cases in entries_for((43,)):
        identifiers = [case["id"] for case in cases]
        run.require(run.validate_shard(folder, binding, identifiers), f"Incomplete Tier 1 shard: {folder}")
        shards[folder] = (binding, identifiers)
        checks.append(count_group(key, [(folder, binding, identifiers)], (seed,)))
    run.require(sum(check["episodes"] for check in checks) == 1344, "Tier 1 roster mismatch")
    run.require(all(check["passed"] for check in checks), "Tier 1 exceeds revised fallback limit")
    return shards, checks


def count_group(key, folders, seeds):
    model, chain, suite = key
    decisions = fallbacks = count = 0
    events = []
    for seed, (folder, binding, identifiers) in zip(seeds, folders, strict=True):
        for identifier in identifiers:
            episode = run.load_episode(folder / f"{identifier}.json.gz", binding, identifier)
            telemetry = episode["execution"]
            count += 1
            decisions += telemetry["decisions"]
            fallbacks += telemetry["fallback_count"]
            for record in telemetry.get("solver_fallback_events", []):
                events.append(dict(model=model, seed=seed, middleware=chain, suite=suite,
                                   scenario=identifier, **record))
    rate = fallbacks / decisions
    return dict(model=model, middleware=chain, suite=suite, seeds=list(seeds), episodes=count,
                decisions=decisions, fallbacks=fallbacks, fallback_rate=rate, passed=rate <= LIMIT,
                solver_events=events)


def relaunch_diagnostic():
    model, seed, chain, suite, identifier = HISTORICAL_CASE
    case = next(case for case in run.CASES[suite] if case["id"] == identifier)
    historical = run.load_episode(run.episode_path(model, seed, chain, suite, case))
    original = historical["execution"]
    folder = run.HERE / "diagnostics"
    folder.mkdir(exist_ok=True)
    result_path = folder / "seed43_rv1_lat_suite_d_d3_15_replay.json.gz"
    binding = run.digest(dict(original=historical["binding"], purpose="diagnostic_replay"))
    try:
        if not result_path.exists():
            with run.bind_attribute(run, "episode_path", lambda *_: result_path):
                run.rollout((model, seed, chain, suite, case, run.ENTRIES[model, seed]["entry"], binding))
        replay = run.load_episode(result_path, binding, identifier)
        telemetry = replay["execution"]
        nav_fields = ("terminal", "path_length_m", "duration_s")
        execution_fields = ("decisions", "solver_statuses", "fallback_count", "halfspaces")
        reproduced = all(replay["navigation"][field] == historical["navigation"][field] for field in nav_fields)
        reproduced &= all(telemetry[field] == original[field] for field in execution_fields)
        return dict(model=model, seed=seed, middleware=chain, suite=suite, scenario=identifier,
                    original_status="residual_exceeded", original_decision_frame_zero_based=None,
                    original_halfspaces_M=None, original_residual=None,
                    replay_matches_archived_rollout=reproduced, replay_path=str(result_path),
                    replay_solver_events=telemetry["solver_fallback_events"])
    except Exception:
        return dict(model=model, seed=seed, middleware=chain, suite=suite, scenario=identifier,
                    original_status="residual_exceeded", error=traceback.format_exc())


def run_one(task):
    try:
        path, fallbacks, _ = run.rollout(task)
        return dict(path=path, fallbacks=fallbacks)
    except Exception:
        model, seed, chain, suite, case, *_ = task
        return dict(model=model, seed=seed, middleware=chain, suite=suite, scenario=case["id"],
                    error=traceback.format_exc())


def run_tier2(args, state, ledger):
    groups, folders, shards, pending, tasks = {}, {}, {}, Counter(), []
    for key, seed, folder, binding, cases in entries_for(TIER2):
        identifiers = [case["id"] for case in cases]
        model, chain, suite = key
        groups.setdefault(key, []).append((folder, binding, identifiers))
        folders[folder] = (key, binding, identifiers)
        shards[folder] = (binding, identifiers)
        folder.mkdir(parents=True, exist_ok=True)
        if run.validate_shard(folder, binding, identifiers):
            continue
        for case in cases:
            path = run.episode_path(model, seed, chain, suite, case)
            if path.exists():
                run.load_episode(path, binding, case["id"])
            else:
                entry = run.ENTRIES[model, seed]["entry"]
                tasks.append((model, seed, chain, suite, case, entry, binding))
                pending[folder] += 1
        if not pending[folder]:
            run.finish_shard(folder, binding, identifiers)

    def record_group(key):
        if any(pending[folder] for folder, *_ in groups[key]):
            return
        check = count_group(key, groups[key], TIER2)
        ledger["tier2_groups"].append(check)
        run.save(DIAGNOSTICS, ledger)
        if not check["passed"]:
            state["failed_check"] = check
            raise RevisedGatePause("Tier 2 group fallback rate exceeded 1.0%")

    state.update(status="running_tier2", tier_seeds=list(TIER2), tier_total=2688, tier1_completed=1344,
                 tier_completed=2688 - len(tasks), updated_at=run.now())
    run.save(STATUS, state)
    for key in groups:
        record_group(key)

    active = {(task[0], task[1]) for task in tasks}
    active.add(("RV1", 43))
    run.POLICIES = {key: run.load_policy(*key, run.ENTRIES[key]["entry"]) for key in sorted(active)}
    print(f"Tier 2: {len(tasks)} remaining formal episodes with {args.workers} CPU workers.", flush=True)
    task_iter = iter(tasks)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        replay = pool.submit(relaunch_diagnostic)
        inflight = {replay}

        def enqueue():
            task = next(task_iter, None)
            if task is not None:
                inflight.add(pool.submit(run_one, task))

        for _ in range(args.workers - 1):
            enqueue()
        while inflight:
            finished, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                if future is replay:
                    ledger["seed43_diagnostic_replay"] = result
                    run.save(DIAGNOSTICS, ledger)
                else:
                    if "error" in result:
                        state["failed_episode"] = result
                        raise RevisedGatePause("Tier 2 rollout crashed or produced nonfinite data")
                    path = Path(result["path"])
                    folder = path.parent
                    key, binding, identifiers = folders[folder]
                    pending[folder] -= 1
                    state["tier_completed"] += 1
                    if not pending[folder]:
                        run.finish_shard(folder, binding, identifiers)
                        record_group(key)
                    if state["tier_completed"] % 18 == 0 or not pending[folder] or result["fallbacks"]:
                        state.update(updated_at=run.now(), latest_episode=str(path))
                        run.save(STATUS, state)
                enqueue()
    run.POLICIES = {}
    return shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(9, 10), default=9)
    args = parser.parse_args()
    state = dict(ticket="Stage3.5-CrossLayer-ZeroShot", status="verifying_tier1",
                 workers=args.workers, CUDA_VISIBLE_DEVICES="", training_steps=0, started_at=run.now(),
                 resume_source_sha256=run.sha(Path(__file__)), fallback_limit=LIMIT)
    run.save(STATUS, state)
    try:
        run.setup(state)
        run.EpisodeTap = DiagnosticTap
        run.shard_binding = diagnostic_binding
        first, checks = freeze_tier1()
        ledger = dict(threshold=LIMIT, tier1_groups=checks, tier2_groups=[],
                      gate="Pause on nonfinite data, rollout crash, or a completed model/middleware/suite group above 1.0%.",
                      seeds_per_tier2_group=list(TIER2))
        run.save(DIAGNOSTICS, ledger)
        second = run_tier2(args, state, ledger)
        run.require(len(ledger["tier2_groups"]) == 48 and state["tier_completed"] == 2688,
                    "Tier 2 count mismatch")
        state.update(status="summarizing", updated_at=run.now())
        run.save(STATUS, state)
        from summarize_cross_layer import generate

        generate(run, first | second, state)
        state.update(status="complete", formal_rollouts=4032, updated_at=run.now())
        run.save(STATUS, state)
        return 0
    except RevisedGatePause as error:
        state.update(status="paused_tier2_gate", reason=str(error), updated_at=run.now())
        run.save(STATUS, state)
        print(str(error), flush=True)
        return 2
    except Exception:
        state.update(status="error", traceback=traceback.format_exc(), updated_at=run.now())
        run.save(STATUS, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
