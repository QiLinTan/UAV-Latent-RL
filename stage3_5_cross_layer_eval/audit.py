"""Read-only provenance checks and Stage 0 CPU rollouts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import traceback
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PERCEPTION = PROJECT.parent / "感知/work/msgp_conv7_circ16"
T4 = PERCEPTION / "t4_benchmark"
T5 = PERCEPTION / "t5_phase3"
D = T4 / "suite_d"
BASE = Path("/opt/uav-training-20261103")
RUNTIME = BASE / "rv1_project"
ARCHIVE = BASE / "artifacts_frozen/perception_v1"
EXTERNAL = Path("/mnt/e/Postgraduate/Codex_documents")
MIDDLEWARE = EXTERNAL / "2026-11-10/files-pasted-by-the-user-codex/outputs"
OLD_RUNTIME = EXTERNAL / "2026-11-02/uav-latent-rl-u-tequila-1/work/prepared-check/project"
BRAKING = MIDDLEWARE / "m2_vcrgp_formal/E1/model.json"
GATE = MIDDLEWARE / "vc_rg_async_td3_r1/gate_fast/metrics/gate_a.json"
LABELS = {"a1": "RV1", "t3": "T3", "dynamic": "T5"}
STEP = 240000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
        return result.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def archive_index(abc, suite_d, report):
    published = PERCEPTION / "freeze_packaging/PERCEPTION_FREEZE_MANIFEST.md"
    manifest_text = published.read_text(encoding="utf-8")
    catalog = read(ARCHIVE / "checkpoint_hashes.json")
    report["checkpoints"] = records = []
    report["direct_archive_fields"] = fields = {}
    direct = {}
    for entry in catalog["checkpoints"]:
        if entry["step"] != STEP:
            continue
        model, seed = entry["model"], entry["seed"]
        path = ARCHIVE / entry["archive_relative_path"]
        actual = sha(path)
        require(actual == entry["sha256"] and actual in manifest_text
                and path.stat().st_size == entry["bytes"], f"Checkpoint mismatch: {path}")
        identifier = f"{model}_{seed}_{STEP}"
        records.append(dict(model=LABELS[model], seed=seed, step=STEP, path=str(path), sha256=actual))
        source = T5 if model == "dynamic" else T4
        abc_path = source / "heldout_results" / f"{identifier}.json"
        d_path = (T5 / "suite_d_results" if model == "dynamic" else D / "results_verified") / identifier
        bundle = read(abc_path)
        rows = {r["id"]: r for r in bundle["rows"]}
        identity = (bundle["entry"]["model"], bundle["entry"]["seed"], bundle["entry"]["checkpoint"]
                    ) if model == "dynamic" else (bundle["model"], bundle["seed"], bundle["step"])
        require(bundle["checkpoint_sha256"] == actual and bundle["suite_fingerprint"] == abc["fingerprint"]
                and identity == (model, seed, STEP)
                and len(rows) == len(bundle["rows"]) == 144, f"ABC archive mismatch: {abc_path}")
        for case in abc["maps"]:
            row = rows[case["id"]]
            require(row["suite"] == case["suite"] and row["init"]["geometry_sha256"] == case["geometry_sha256"],
                    f"ABC archived pairing mismatch: {identifier}/{case['id']}")
        d_rows = {}
        for case in suite_d["cases"]:
            row = read(d_path / f"{case['id']}.json")
            require(row["id"] == case["id"] and row["topology"] == case["topology"]
                    and row["suite_fingerprint"] == suite_d["fingerprint"] and row["run"]["sha256"] == actual
                    and row["run"]["id"] == identifier and row["geometry_sha256"] == case["geometry_sha256"]
                    and row["initial_digest"] == d_digest(case["initial"])
                    and (d_path / row["trace"]).is_file(), f"Suite D archive mismatch: {identifier}/{case['id']}")
            d_rows[case["id"]] = row
        direct[model, seed] = (rows, d_rows)
        if model == "dynamic":
            fields[identifier] = dict(
                abc_modulation_trace_count=Counter(r["suite"] for r in rows.values() if r.get("modulation_trace")),
                d_modulation_trace_count=sum(r.get("phase3") is not None for r in d_rows.values()))
        records[-1].update(direct_abc=str(abc_path), direct_abc_sha256=sha(abc_path), direct_d=str(d_path),
                           direct_abc_count=len(rows), direct_d_count=len(d_rows))
    require(set(direct) == {(model, seed) for model in LABELS for seed in (43, 44, 45)}, "Incomplete roster")
    return direct


def verify_runtime(report, abc, suite_d):
    from experiments.direct_velocity_full_v1.contracts import ControlSpec
    from experiments.direct_velocity_full_v1.task_factory import load_config
    from experiments.rv1_range_cnn.lidar import LidarConfig
    from modulation_v22 import BRAKE
    from uk_qp_layer import DT, XY_MAX, Z_MAX

    config = load_config()
    spec = ControlSpec(**config["control_spec"])
    limits = read(GATE)["limits"]
    freeze = read(PROJECT / "uk_qp_v2_2_decoupled/summary_report.json")
    ff = read(PROJECT / "uk_qp_ff_stage1/summary_report.json")
    shared = (*suite_d["bound_sources"],
              "experiments/direct_velocity_full_v1/contracts.py",
              "experiments/direct_velocity_full_v1/controls/velocity_control_adapter.py",
              "experiments/direct_velocity_full_v1/observations/local_nav_state.py")
    bindings = {name: dict(perception=sha(RUNTIME / name), middleware=sha(OLD_RUNTIME / name))
                for name in shared if (OLD_RUNTIME / name).is_file()}
    report["runtime"] = dict(
        shared_sources=bindings, suite_d_bound_sources=suite_d["bound_sources"],
        control_spec=config["control_spec"], rate_hz=dict(decision=15, control=120, physics=240),
        lidar=vars(LidarConfig()), goal_radius_m=.20, bounds=dict(height_m=[.08, 2.75],
        xy="map bounds", closed_D3_D4="walls and contact, no independent XY/Z checks"),
        suite_d_timeout="max(20, 3 * l_geo_m / 0.8); physics ticks = 2 * ceil(T_max * 120)",
        state18=dict(indices_zero_based=[13, 14, 15], frame="current yaw-local", scale_mps=[.8, .8, .3],
                     source="command_applied_world at the last 120 Hz tick",
                     direct="applied policy command", middleware="applied reference after native lower envelope"),
    )
    require(all(v["perception"] == v["middleware"] for v in bindings.values()),
            "Shared environment/control sources differ")
    require((spec.max_xy_mps, spec.max_z_mps) == (XY_MAX, Z_MAX) == (limits["xy"], limits["z"]) == (.8, .3)
            and 1 / DT == 120, "Velocity or control rate mismatch")
    import math

    require(all(case["timeout_s"] == max(20., 3 * case["l_geo_m"] / .8)
                and case["timeout_physics_ticks"] == 2 * math.ceil(case["timeout_s"] * 120)
                for case in suite_d["cases"]), "Frozen timeout mismatch")
    require(abc["frozen_training_pool_fingerprint"] == suite_d["training_pool_fingerprint"],
            "Training pool mismatch")
    report["t5_v22"] = dict(d_brake_0_8_m=BRAKE, frozen_sources={
        name: sha(T5 / name) for name in ("dynamic_v22.py", "modulation_v22.py")})
    require(BRAKE == .221289, "T5 brake constant drift")
    report["middleware"] = dict(
        archived_primary=freeze["selection"]["primary"], archived_selected=freeze["selection"]["selected"],
        archived_baseline_status=ff["status"], stage2_freeze=freeze["freeze"], fast_jerk_limits=limits,
        braking_model_path=str(BRAKING), braking_model_sha256=sha(BRAKING), gate_sha256=sha(GATE),
        archived_v2_slack=dict(safety="one per halfspace, shared across horizon stages",
                               speed="one separate value shared across horizon stages"),
        smoke_variant="archived V2.2-Lat (undamped), explicitly named in the work order",
    )


def initialize(policy):
    global POLICY
    POLICY = policy


@contextlib.contextmanager
def bind_attribute(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


def run_case(task):
    import numpy as np
    import torch
    import t4_evaluate as abc_runner
    from dynamic_v22 import attach_frame_observer
    from experiments.direct_velocity_full_v1.contracts import yaw_from_quaternion, yaw_rotation
    from feedforward import attach
    from integration import install
    from decoupled_execution import Configuration, DecoupledExecution
    from run_stage1 import process_diagnostics, percentile
    from uk_qp_v2_layer import Parameters
    from vc_rg_async_td3.generator import Limits

    suite, case, chain, archive_row, entry, fingerprint = task
    actor, builder, contract = POLICY["t3" if chain == "Direct" else "dynamic"]
    abc_runner.base.agent, abc_runner.base.builder, abc_runner.base.contract = actor, builder, contract
    abc_runner.base.step = STEP
    chain_folder = HERE / "audit_rollouts" / chain
    chain_folder.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=case["id"] + "_", dir=chain_folder))
    geometry = dict(id=case["id"], suite=suite, execution_chain=chain, output_dir=str(folder))
    diagnostics = {}

    def instrument(env):
        if chain == "Direct":
            return env
        base = env.base_env
        if chain == "Baseline-FF-0.8":
            install(env, "Baseline", Limits(**read(GATE)["limits"]), BRAKING)
        else:
            cfg = Configuration(Parameters(4, 2.2, 12., .08), .5448263735508714, "Lat", False)
            env.controller = DecoupledExecution(env, BRAKING, cfg)
        attach(env.controller, .8)
        env = attach_frame_observer(env)
        native_reset, native_step = env.reset, env.step
        frames, modulation, times = [], [], []
        diagnostics.update(env=env, frames=frames, modulation=modulation, times=times)

        def record(obs):
            expected = (yaw_rotation(yaw_from_quaternion(base.quat[0])).T @ base.accepted_world) / [.8, .8, .3]
            require(obs["state"].shape == (18,) and np.array_equal(obs["state"][13:16], expected.astype(np.float32))
                    and np.isfinite(obs["state"]).all(), "State18 applied reference mismatch")
            require(np.linalg.norm(base.accepted_world[:2]) <= .8 + 1e-9
                    and abs(base.accepted_world[2]) <= .3 + 1e-9, "Lower envelope exceeded")
            require(np.isfinite(obs["modulation"]).all(), "Nonfinite T5 modulation")
            modulation.append(obs["modulation"][4:6].tolist())

        def reset(**kwargs):
            obs, info = native_reset(**kwargs)
            record(obs)
            return obs, info

        def step(action):
            from time import perf_counter_ns

            began = perf_counter_ns()
            result = native_step(action)
            times.append((perf_counter_ns() - began) / 1e6)
            frames.extend(env.last_ticks)
            if not (result[2] or result[3]):
                record(result[0])
            return result

        env.reset, env.step = reset, step
        return env

    try:
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null), torch.inference_mode():
            if suite.startswith("D"):
                make = D_RUNNER.make_env
                with bind_attribute(D_RUNNER, "make_env", lambda *args: instrument(make(*args))):
                    row = D_RUNNER.evaluate_case(case, folder, entry, fingerprint)
            else:
                make = abc_runner.RangeImageEnv
                with bind_attribute(abc_runner, "RangeImageEnv", lambda **kwargs: instrument(make(**kwargs))):
                    row = abc_runner.heldout_case(case)
                save(folder / "result.json", row)
        fields = ("terminal" if suite.startswith("D") else "terminal_class", "path_length_m", "duration_s")
        values = {field: row[field] for field in fields}
        if chain == "Direct":
            expected = {field: archive_row[field] for field in fields}
            differences = {field: values[field] - expected[field] for field in fields[1:]}
            return dict(**geometry, status="pass" if values == expected else "mismatch",
                        actual=values, archived=expected, differences_actual_minus_archived=differences)
        env = diagnostics["env"]
        baseline = chain == "Baseline-FF-0.8"
        records = env.predictive_records if baseline else env.controller.records
        summary = process_diagnostics(records, baseline)
        modulation = np.asarray(diagnostics["modulation"])
        t5_stats = {name: dict(mean=float(values.mean()), p05=float(np.percentile(values, 5)),
                               p95=float(np.percentile(values, 95)))
                    for name, values in zip(("alpha_t", "s_t"), modulation.T, strict=True)}
        require(records and len(records) == len(diagnostics["times"]), "Missing smoke solver records")
        require(not any(r["reason"] == "invalid_state" for r in records if baseline),
                "Invalid state in Predictive Braking")
        require(not any(r.get("status", "").startswith("exception_") for r in records),
                "Solver raised an exception")
        return dict(**geometry, status="pass", actual=values, decisions=len(records),
                    max_M=summary["max_raw_M"], solver_wall_ms=percentile(summary["solver_wall_ms"]),
                    fallback_count=summary["fallback_count"], max_xi=summary["max_xi"],
                    max_speed_slack=summary["max_zeta"], state18_frames=len(modulation),
                    t5_modulation=t5_stats, env_step_wall_ms=percentile(diagnostics["times"]))
    except Exception:
        return dict(**geometry, status="error", traceback=traceback.format_exc())


def main():
    global D_RUNNER, d_digest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(9, 10), default=9)
    args = parser.parse_args()
    output = HERE / "cross_repo_audit.json"
    report = dict(ticket="Stage3.5-CrossLayer-ZeroShot", status="running_step_0",
                  updated_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  workers=args.workers, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  training_steps=0, formal_rollouts=0, direct_regression=[], closed_topology_smoke=[])
    try:
        require(report["CUDA_VISIBLE_DEVICES"] == "", "CUDA visibility is not disabled")
        import clarabel
        import numpy as np
        import torch
        import suite_d.run as D_RUNNER
        from contract import digest as d_digest
        from t4_suite import load_suite
        import t4_evaluate as t4
        import t5_evaluate as t5

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        require(torch.cuda.device_count() == 0, "CUDA devices are visible")
        report["dependencies"] = dict(torch=torch.__version__, cuda_visible_count=0, clarabel=clarabel.__version__,
                                      numpy=np.__version__, cpu_affinity_count=len(os.sched_getaffinity(0)))
        abc_path, d_path = T4 / "heldout_suite/manifest.json", D / "manifest.json"
        abc, suite_d = load_suite(abc_path), D_RUNNER.load_manifest(d_path)
        abc_sizes = Counter(c["suite"] for c in abc["maps"])
        require(abc_sizes == {"A_forest": 80, "A_aperture": 24, "B": 20, "C": 20}
                and Counter(c["stage"] for c in abc["maps"] if c["suite"] == "A_forest")
                == dict.fromkeys(range(4), 20), "ABC scenario counts changed")
        report["manifests"] = dict(
            abc=dict(path=str(abc_path), sha256=sha(abc_path), fingerprint=abc["fingerprint"], sizes=abc_sizes),
            d=dict(path=str(d_path), sha256=sha(d_path), fingerprint=suite_d["fingerprint"],
                   sizes=Counter(c["topology"] for c in suite_d["cases"])))
        direct = archive_index(abc, suite_d, report)
        report["archived_direct_total"] = 2016
        verify_runtime(report, abc, suite_d)
        entries = {r["model"]: dict(id=f"{model}_43_{STEP}", model=model, seed=43, checkpoint=STEP,
                                    path=r["path"], sha256=r["sha256"])
                   for r in report["checkpoints"] if r["seed"] == 43
                   for model in LABELS if LABELS[model] == r["model"]}
        fp = suite_d["training_pool_fingerprint"]
        t4.load_worker("t3", 43, STEP, Path(entries["T3"]["path"]), fp)
        static_policy = (t4.base.agent, t4.base.builder, t4.base.contract)
        dynamic_policy = t5.load_policy(Path(entries["T5"]["path"]), "cpu", 43, STEP, fp)
        for model in (static_policy, dynamic_policy):
            model[0].actor.requires_grad_(False)
            require(all(p.device.type == "cpu" for p in model[0].actor.parameters()), "Actor has non-CPU parameters")
        direct_abc, direct_d = direct["t3", 43]
        def first(cases, key, value, count):
            return sorted((c for c in cases if c[key] == value), key=lambda c: c["id"])[:count]

        abc_tasks = [(label, c, "Direct", direct_abc[c["id"]], entries["T3"], abc["fingerprint"])
                     for label, count in (("A_forest", 1), ("A_aperture", 1), ("B", 2), ("C", 2))
                     for c in first(abc["maps"], "suite", label, count)]
        d_tasks = [(label, c, "Direct", direct_d[c["id"]], entries["T3"], suite_d["fingerprint"])
                   for label in ("D3", "D4") for c in first(suite_d["cases"], "topology", label, 1)]
        smoke = [(label, c, chain, None, dict(entries["T5"], middleware=chain), suite_d["fingerprint"])
                 for label in ("D3", "D4")
                 for c, chain in zip(first(suite_d["cases"], "topology", label, 2),
                                     ("Baseline-FF-0.8", "UK-QP-V2.2-Lat"), strict=True)]
        report["sample_selection"] = "Lexicographically first case(s) of each named group, Seed43; T3 Direct and T5 smoke"
        save(output, report)
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(args.workers, mp_context=context, initializer=initialize,
                                 initargs=({"t3": static_policy, "dynamic": dynamic_policy},)) as pool:
            futures = [pool.submit(run_case, task) for task in (*abc_tasks, *d_tasks, *smoke)]
            for future in as_completed(futures):
                result = future.result()
                key = "direct_regression" if result["execution_chain"] == "Direct" else "closed_topology_smoke"
                report[key].append(result)
                print(result["execution_chain"], result["id"], result["status"], flush=True)
                save(output, report)
        problems = []
        if any(r["status"] != "pass" for r in report["direct_regression"]):
            problems.append("direct_exact_regression_failed")
        if any(r["status"] != "pass" for r in report["closed_topology_smoke"]):
            problems.append("closed_topology_smoke_failed")
        if report["middleware"]["archived_primary"] != "V2.2-Lat":
            problems.append("specified_lat_differs_from_archived_primary")
        problems.append("archived_v2_has_per_halfspace_safety_slack_and_separate_speed_slack")
        problems.append("direct_archive_lacks_all_suite_t5_modulation_and_abc_control_tick_telemetry")
        report["blockers"] = problems
        report["status"] = "blocked_step_0"
    except Exception:
        report["status"] = "blocked_step_0"
        report["error"] = traceback.format_exc()
        print(report["error"], flush=True)
    finally:
        report["updated_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
        save(output, report)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
