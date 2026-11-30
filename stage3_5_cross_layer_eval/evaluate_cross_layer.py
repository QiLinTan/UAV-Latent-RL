"""Run the gated frozen cross-layer benchmark with restartable CPU shards."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from datetime import datetime
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter_ns
import traceback
from zoneinfo import ZoneInfo

from audit import (BRAKING, D, GATE, HERE, LABELS, STEP, T4, T5,
                   bind_attribute, read, require, save, sha)

DIRECT = "Direct"
BASELINE = "Baseline-FF-0.8"
LAT = "UK-QP-V2.2-Lat"
CHAINS = (DIRECT, BASELINE, LAT)
SUITES = ("A_forest", "A_aperture", "B", "C", "D1", "D2", "D3", "D4")
MODELS = ("RV1", "T3", "T5")
SEEDS = (43, 44, 45)
INVALID_SOLVES = {"NumericalError", "InsufficientProgress", "invalid_solution", "residual_exceeded"}
SHARDS = HERE / "shards"


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def load_episode(path, binding=None, identifier=None):
    with gzip.open(path, "rb") as stream:
        episode = json.load(stream)
    if binding is not None:
        require(episode["binding"] == binding and episode["navigation"]["id"] == identifier,
                f"Episode archive binding mismatch: {path}")
    return episode


def save_episode(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(canonical(data), compresslevel=1, mtime=0))
    temp.replace(path)


def scalar_motion(positions, initial_velocity, reference=None, command=None):
    accelerations = np.diff(positions, axis=0, prepend=[initial_velocity]) * 120
    jerks = np.diff(accelerations, axis=0) * 120
    return dict(
        jerk_squared_sum=float(np.square(jerks).sum()), jerk_samples=len(jerks),
        tracking_squared_sum=None if reference is None else float(np.square(positions - reference).sum()),
        tracking_samples=None if reference is None else len(positions),
        command_distance_sum=None if command is None else float(np.linalg.norm(command - reference, axis=1).sum()),
        command_samples=None if command is None else len(positions),
    )


class EpisodeTap:
    def __init__(self, chain):
        self.chain = chain
        self.env = None
        self.velocity = []
        self.references = []
        self.commands = []
        self.modulation = []
        self.solver_activity = []
        self.controller_ns = []
        self.decision_ms = []
        self.decision_start = None

    def build(self, builder, obs):
        self.decision_start = perf_counter_ns()
        if "modulation" in obs:
            self.modulation.append(obs["modulation"][4:6].tolist())
        return builder(obs)

    def install(self, env, t5):
        from decoupled_execution import Configuration, DecoupledExecution
        from dynamic_v22 import attach_frame_observer
        from feedforward import attach
        from integration import install
        from uk_qp_v2_layer import Parameters
        from vc_rg_async_td3.generator import Limits

        if self.chain == BASELINE:
            install(env, "Baseline", Limits(**LIMITS), BRAKING)
        else:
            env.controller = DecoupledExecution(
                env, BRAKING, Configuration(Parameters(**FREEZE["parameters"]), C1, "Lat", False))
            self.tap_activity(env.controller.layer)
        self.env = env
        attach(env.controller, FREEZE["ff"])
        if t5:
            attach_frame_observer(env)
        self.tap_controller(env.controller)
        self.tap_observation(env)
        return env

    def tap_activity(self, qp):
        original = qp.solve

        def solve(target, velocity, acceleration, normals, caps, weight):
            plan = original(target, velocity, acceleration, normals, caps, weight)
            if plan.diagnostic["fallback"] or not len(caps):
                self.solver_activity.append(False)
                return plan
            solution = np.asarray(qp.templates[len(caps)].solver.get_solution().x)
            v = plan.velocity + qp.steps[:, None] * (plan.acceleration / 15)
            v += (qp.vel_map @ solution[:qp.nj]).reshape(qp.h, 3)
            rhs = caps + (1 - qp.steps[:, None] / qp.h) * np.maximum(normals @ velocity - caps, 0)
            slack = solution[qp.nj:-1]
            residual = rhs + slack - v @ normals.T
            self.solver_activity.append(bool((slack > 1e-7).any() or (residual <= 1e-7).any()))
            return plan

        qp.solve = solve

    def tap_controller(self, controller):
        update = controller.update
        plant_step = self.env.base_env.step

        def timed_update(packet, state):
            if packet is not None:
                self.command = np.asarray(packet.velocity_world)
            start = perf_counter_ns()
            result = update(packet, state)
            self.controller_ns.append(perf_counter_ns() - start)
            self.reference = controller.last_reference.velocity
            return result

        def track_plant(motor):
            result = plant_step(motor)
            self.references.append(self.reference)
            self.commands.append(self.command)
            return result

        controller.update = timed_update
        self.env.base_env.step = track_plant

    def tap_observation(self, env):
        from experiments.direct_velocity_full_v1.contracts import yaw_from_quaternion, yaw_rotation
        reset, step = env.reset, env.step
        base = env.base_env

        def reset_and_capture(**kwargs):
            result = reset(**kwargs)
            self.initial_velocity = base.vel[0].copy()
            return result

        def step_and_capture(action):
            result = step(action)
            self.decision_ms.append((perf_counter_ns() - self.decision_start) / 1e6)
            self.velocity.extend(tick["velocity"] for tick in env.last_ticks)
            obs = result[0]["state"]
            expected = (yaw_rotation(yaw_from_quaternion(base.quat[0])).T @ base.accepted_world) / [.8, .8, .3]
            require(obs.shape == (18,) and np.array_equal(obs[13:16], expected.astype(np.float32))
                    and np.isfinite(obs).all(), "State18 drift")
            require(np.linalg.norm(base.accepted_world[:2]) <= .8 + 1e-9
                    and abs(base.accepted_world[2]) <= .3 + 1e-9, "Applied reference exceeded frozen envelope")
            return result

        env.reset, env.step = reset_and_capture, step_and_capture

    def results(self):
        baseline = self.chain == BASELINE
        records = self.env.predictive_records if baseline else self.env.controller.records
        require(len(records) == len(self.decision_ms), "Decision count differs from diagnostic count")
        require(len(self.velocity) == len(self.references) == len(self.commands) == len(self.controller_ns),
                "Incomplete 120 Hz reference samples")
        motion = scalar_motion(np.asarray(self.velocity), self.initial_velocity,
                               np.asarray(self.references), np.asarray(self.commands))
        diagnostic = STAGE.process_diagnostics(records, baseline)
        if baseline:
            activity = sum(np.linalg.norm(np.subtract(r["raw"], r["corrected"])) > 1e-9 for r in records)
            statuses = Counter(r.get("solver", {}).get("status", r["reason"]) for r in records)
            anomalies = sum(r["reason"] == "invalid_state" for r in records)
        else:
            require(len(self.solver_activity) == len(records), "Incomplete UK-QP activity records")
            activity = sum(self.solver_activity)
            statuses = Counter(r["status"] for r in records)
            anomalies = sum(count for status, count in statuses.items()
                            if status in INVALID_SOLVES or status.startswith("exception_"))
            anomalies += sum(r["sensor_status"] == "invalid_state" for r in records)
        return dict(
            **motion, safety_interventions=int(activity), decisions=len(records),
            fallback_count=diagnostic["fallback_count"], numerical_anomalies=anomalies, solver_statuses=statuses,
            halfspaces=diagnostic["raw_M"], max_xi=diagnostic["max_xi"], max_zeta=diagnostic["max_zeta"],
            solver_wall_ms=diagnostic["solver_wall_ms"], middleware_wall_ms=diagnostic["decision_wall_ms"],
            full_decision_ms=self.decision_ms,
            controller_over_8_333_ms=sum(value > 8_333_000 for value in self.controller_ns),
            controller_ticks=len(self.controller_ns),
        )


def load_policy(model, seed, entry):
    path = Path(entry["path"])
    if model == "T5":
        actor, builder, contract = T5_RUNNER.load_policy(path, "cpu", seed, STEP, TRAINING_POOL)
    else:
        ABC.load_worker("a1" if model == "RV1" else "t3", seed, STEP, path, TRAINING_POOL)
        actor, builder, contract = ABC.base.agent, ABC.base.builder, ABC.base.contract
    actor.actor.requires_grad_(False)
    require(all(p.device.type == "cpu" for p in actor.actor.parameters()), "Non-CPU actor parameters")
    return actor, builder, contract


def rollout(task):
    model, seed, chain, suite, case, entry, binding = task
    original_builder = POLICIES[model, seed][1]
    actor, _, contract = POLICIES[model, seed]
    tap = EpisodeTap(chain)
    ABC.base.agent, ABC.base.contract, ABC.base.step = actor, contract, STEP
    ABC.base.builder = lambda obs: tap.build(original_builder, obs)
    path = episode_path(model, seed, chain, suite, case)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), torch.inference_mode():
        if suite.startswith("D"):
            make = D_RUNNER.make_env
            with (bind_attribute(D_RUNNER, "make_env", lambda *args: tap.install(make(*args), model == "T5")),
                  bind_attribute(D_RUNNER, "replace_json", lambda *_: None)):
                navigation = D_RUNNER.evaluate_case(case, HERE / "_unused_trace_path", entry, MANIFEST_D["fingerprint"])
            navigation.pop("trace")
        else:
            make = ABC.RangeImageEnv
            with bind_attribute(ABC, "RangeImageEnv", lambda **kw: tap.install(make(**kw), model == "T5")):
                navigation = ABC.heldout_case(case)
    execution = tap.results()
    episode = dict(binding=binding, model=model, seed=seed, chain=chain, suite=suite,
                   navigation=navigation, execution=execution, modulation=tap.modulation or None)
    save_episode(path, episode)
    return path.as_posix(), execution["fallback_count"], execution["numerical_anomalies"]


def episode_path(model, seed, chain, suite, case):
    return SHARDS / f"{model}_seed{seed}_{chain}_{suite}" / f"{case['id']}.json.gz"


def validate_shard(folder, binding, identifiers):
    marker = folder / "complete.json"
    if not marker.exists():
        return False
    current = read(marker)
    require(current["binding"] == binding and set(current["files"]) == set(identifiers),
            f"Unexpected complete shard binding or roster: {folder}")
    require(all(sha(folder / f"{key}.json.gz") == value for key, value in current["files"].items()),
            f"Completed shard checksum mismatch: {folder}")
    return True


def finish_shard(folder, binding, identifiers):
    save(folder / "complete.json", dict(binding=binding, count=len(identifiers), completed_at=now(),
         files={key: sha(folder / f"{key}.json.gz") for key in identifiers}))


def run_tier(seeds, workers, state):
    global POLICIES
    tasks, groups, pending = [], {}, Counter()
    for seed in seeds:
        for model in MODELS:
            entry = ENTRIES[model, seed]["entry"]
            for chain in CHAINS[1:]:
                for suite, cases in CASES.items():
                    binding = shard_binding(model, seed, chain, suite)
                    folder = episode_path(model, seed, chain, suite, cases[0]).parent
                    folder.mkdir(parents=True, exist_ok=True)
                    identifiers = [case["id"] for case in cases]
                    groups[folder] = (binding, identifiers)
                    if validate_shard(folder, binding, identifiers):
                        continue
                    for case in cases:
                        path = episode_path(model, seed, chain, suite, case)
                        if path.exists():
                            load_episode(path, binding, case["id"])
                        else:
                            tasks.append((model, seed, chain, suite, case, entry, binding))
                            pending[folder] += 1
                    if not pending[folder]:
                        finish_shard(folder, binding, identifiers)
    expected = len(seeds) * len(MODELS) * 2 * 224
    state.update(status="running", tier_seeds=list(seeds), tier_completed=expected - len(tasks),
                 tier_total=expected, updated_at=now())
    save(HERE / "run_status.json", state)
    if tasks:
        active = sorted({(model, seed) for model, seed, *_ in tasks})
        POLICIES = {key: load_policy(*key, ENTRIES[key]["entry"]) for key in active}
        print(f"Seeds {seeds}: running {len(tasks)} remaining episodes with {workers} CPU workers", flush=True)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            futures = [pool.submit(rollout, task) for task in tasks]
            for future in as_completed(futures):
                path, fallbacks, anomalies = future.result()
                folder = Path(path).parent
                pending[folder] -= 1
                state["tier_completed"] += 1
                if pending[folder] == 0:
                    finish_shard(folder, *groups[folder])
                if state["tier_completed"] % 18 == 0 or not pending[folder] or fallbacks or anomalies:
                    state.update(updated_at=now(), latest_episode=path)
                    save(HERE / "run_status.json", state)
        POLICIES = {}
    return groups


def shard_binding(model, seed, chain, suite):
    return digest(dict(run=RUN_BINDING, checkpoint=ENTRIES[model, seed]["entry"]["sha256"],
                       model=model, seed=seed, chain=chain, suite=suite))


def setup(state):
    global np, torch, ABC, D_RUNNER, T5_RUNNER, STAGE, LIMITS, FREEZE, C1, TRAINING_POOL
    global CASES, ENTRIES, MANIFEST_D, RUN_BINDING
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty")
    import numpy as np
    import torch
    import run_stage1 as STAGE
    import t4_evaluate as ABC
    import t5_evaluate as T5_RUNNER
    import suite_d.run as D_RUNNER

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(torch.cuda.device_count() == 0, "CUDA devices visible")
    audit = read(HERE / "cross_repo_audit.json")
    require(len(audit["direct_regression"]) == 8 and len(audit["closed_topology_smoke"]) == 4 and
            all(row["status"] == "pass" for key in ("direct_regression", "closed_topology_smoke")
                for row in audit[key]), "Step 0 rollout checks failed")
    abc_path = T4 / "heldout_suite/manifest.json"
    d_path = D / "manifest.json"
    require(sha(abc_path) == audit["manifests"]["abc"]["sha256"]
            and sha(d_path) == audit["manifests"]["d"]["sha256"], "Audited manifest file changed")
    abc = ABC.load_suite(abc_path)
    MANIFEST_D = D_RUNNER.load_manifest(d_path)
    TRAINING_POOL = MANIFEST_D["training_pool_fingerprint"]
    CASES = {suite: [c for c in (MANIFEST_D["cases"] if suite.startswith("D") else abc["maps"])
                     if c.get("topology", c.get("suite")) == suite] for suite in SUITES}
    require(tuple(map(len, CASES.values())) == (80, 24, 20, 20, 20, 20, 20, 20), "Scenario roster changed")
    LIMITS = read(GATE)["limits"]
    FREEZE = audit["middleware"]["stage2_freeze"]
    C1 = FREEZE["axes"]["horizontal"]["c1"]
    require(FREEZE["parameters"] == dict(horizon=4, a_eff=2.2, j_eff=12., lambda_j_tilde=.08)
            and FREEZE["ff"] == .8 and C1 == .5448263735508714
            and sha(GATE) == audit["middleware"]["gate_sha256"]
            and sha(BRAKING) == audit["middleware"]["braking_model_sha256"], "Frozen middleware input changed")
    ENTRIES = {}
    for item in audit["checkpoints"]:
        model, seed = item["model"], item["seed"]
        tag = next(tag for tag, label in LABELS.items() if label == model)
        require(sha(Path(item["path"])) == item["sha256"], "Frozen checkpoint changed")
        require(sha(Path(item["direct_abc"])) == item["direct_abc_sha256"], "Direct ABC archive changed")
        ENTRIES[model, seed] = {**item, "entry": dict(id=f"{tag}_{seed}_{STEP}", model=tag, seed=seed,
                                                   checkpoint=STEP, path=item["path"], sha256=item["sha256"])}
    from decoupled_execution import DecoupledExecution
    from feedforward import attach
    from integration import install
    from modulation_v22 import BRAKE
    from predictive_braking import PredictiveBraking
    from uk_qp_v2_layer import V2QP
    from vc_rg_async_td3.execution import ReferenceExecution
    from velocity_projection import solve
    from inspect import getsourcefile

    require(BRAKE == .221289, "T5 brake scale changed")
    source = {str(path): sha(path) for path in (
        Path(__file__), Path(ABC.__file__), Path(T5_RUNNER.__file__), T5 / "dynamic_v22.py", T5 / "modulation_v22.py",
        Path(D_RUNNER.__file__), D / "metrics.py", D / "geometry.py",
        *(Path(getsourcefile(obj)) for obj in (DecoupledExecution, attach, install, PredictiveBraking,
                                              V2QP, ReferenceExecution, solve)))}
    RUN_BINDING = digest(dict(sources=source, abc=abc["fingerprint"], d=MANIFEST_D["fingerprint"],
                              braking=sha(BRAKING), gate=sha(GATE), parameters=FREEZE))
    state.update(binding=RUN_BINDING, sources=source, cpu_affinity_count=len(os.sched_getaffinity(0)))


def gate_seed43():
    gates = []
    for model in MODELS:
        for chain in CHAINS[1:]:
            for suite, cases in CASES.items():
                binding = shard_binding(model, 43, chain, suite)
                rows = [load_episode(episode_path(model, 43, chain, suite, case), binding,
                                     case["id"])["execution"] for case in cases]
                frames = sum(r["decisions"] for r in rows)
                count = sum(r["fallback_count"] for r in rows)
                anomalies = sum(r["numerical_anomalies"] for r in rows)
                gates.append(dict(model=model, chain=chain, suite=suite, episodes=len(rows), decisions=frames,
                                  fallbacks=count, fallback_rate=count / frames, numerical_anomalies=anomalies,
                                  passed=count / frames <= .05 and anomalies == 0))
    return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(9, 10), default=9)
    args = parser.parse_args()
    state = dict(ticket="Stage3.5-CrossLayer-ZeroShot", status="initializing",
                 workers=args.workers, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
                 training_steps=0, started_at=now())
    save(HERE / "run_status.json", state)
    try:
        setup(state)
        tier1 = run_tier((43,), args.workers, state)
        gates = gate_seed43()
        passed = all(row["passed"] for row in gates)
        save(HERE / "tier1_seed43_preview.json", dict(
            completed_at=now(), pass_gate=passed, workers=args.workers, training_steps=0, episodes=1344,
            max_fallback_rate=.05, checks=gates))
        if not passed:
            state.update(status="paused_tier1_gate", updated_at=now(),
                         failed_checks=[row for row in gates if not row["passed"]])
            save(HERE / "run_status.json", state)
            return 2
        print("Tier 1 passed all Seed43 gates. Starting Tier 2.", flush=True)
        tier2 = run_tier((44, 45), args.workers, state)
        state.update(status="summarizing", updated_at=now())
        save(HERE / "run_status.json", state)
        import summarize_cross_layer

        summarize_cross_layer.generate(sys.modules[__name__], tier1 | tier2, state)
        state.update(status="complete", formal_rollouts=4032, updated_at=now())
        save(HERE / "run_status.json", state)
        return 0
    except Exception:
        state.update(status="error", traceback=traceback.format_exc(), updated_at=now())
        save(HERE / "run_status.json", state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
