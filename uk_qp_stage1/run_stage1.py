"""Reproduce the archived fixtures and compare five CPU-only execution modes."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import clarabel
import numpy as np
import torch

from envs.map_atlas.forest_pool import ForestPool
from experiments.direct_velocity_full_v1.contracts import (
    VelocityCommand, normalized_action_to_world, yaw_from_quaternion,
)
from experiments.direct_velocity_full_v1.rl.td3_adapter import project
from experiments.direct_velocity_full_v1.task_factory import ROOT, load_config
from experiments.rv1_range_cnn.environment import RangeImageEnv
from vc_rg_async_td3.evaluate import rv1_setup
from vc_rg_async_td3.generator import Limits

from e3_targeted import cylinder
from acceptance import fixture
from integration import UnifiedExecution, install
from uk_qp_layer import DT, UnifiedQP


HERE = Path(__file__).resolve().parent
VARIANTS = ("Baseline", "UK-QP-V0", "UK-QP-V1", "UK-QP-V2", "UK-QP-V3")
PULSES = {"brake": (0., 0., 0.), "turn90": (0., .8, 0.), "reverse180": (-.8, 0., 0.)}
BOUNDS = {"height_bound", "xy_bound", "attitude_bound"}
SCALE = np.array([.8, .8, .3])
MODELS = ("RV1", "P-T")
CTX = {}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = load_config()
    pool = ForestPool(ROOT / config["forest_pool_path"])
    archived = torch.load(args.rv1, map_location="cpu", weights_only=False)
    parent = torch.load(args.parent, map_location="cpu", weights_only=False)
    if (sha(args.rv1) != "19bd596be3b612ed23d0520b8bf9390ae142ab3f8be98a68babc1c5ddf6c6980" or
            parent["step"] != 240000 or parent["mode"] != "P" or parent["model_hash"] != sha(args.model)):
        raise ValueError("frozen actor or P-T model provenance mismatch")
    audit = load(HERE / "audit_report.json")
    expected_parent = next(digest for path, digest in audit["source_sha256"].items()
                           if "rv1_p_long240k" in path and path.endswith("checkpoint_240000.pt"))
    if sha(args.parent) != expected_parent:
        raise ValueError("P-T 240k checkpoint differs from audited artifact")
    rv1, encode, make, _ = rv1_setup(archived, pool, ROOT)
    pt, _, _, _ = rv1_setup(archived, pool, ROOT)
    for actor, payload in ((rv1, archived), (pt, parent)):
        actor.load_state_dict(payload["agent"]["actor"], strict=True)
        actor.requires_grad_(False).eval()
    CTX.update(actors=dict(zip(MODELS, (rv1, pt))), encode=encode, make=make, model=args.model,
               limits=Limits(**load(args.gate)["limits"]), out=HERE / "results")


def percentile(values):
    if not len(values):
        return dict(samples=0, p50=None, p95=None, p99=None, max=None)
    q = np.percentile(values, (50, 95, 99, 100)).tolist()
    return dict(samples=len(values), **dict(zip(("p50", "p95", "p99", "max"), q)))


def process_diagnostics(records, baseline):
    if baseline:
        rows = [r["solver"] for r in records if "solver" in r]
        walls = [r["elapsed_us"] / 1000 for r in rows if r["status"] != "already_feasible"]
        all_decisions = [r["elapsed_us"] / 1000 for r in rows]
        internal = []
        statuses = [r["reason"] for r in records]
        fallback = statuses.count("projection_unresolved")
        counts = [len(r["constraints"]) for r in records]
        xi = zeta = 0.
        sensor_stops = sum(s not in ("projection_unresolved", "unchanged", "directional_limit") for s in statuses)
    else:
        walls = [r["elapsed_ms"] for r in records]
        all_decisions = [r["decision_wall_ms"] for r in records]
        internal = [r["clarabel_ms"] for r in records if r["clarabel_ms"] is not None]
        counts = [r["raw_M"] for r in records]
        fallback = sum(r["fallback"] for r in records)
        sensor_stops = sum(r["safety_stop_target"] for r in records)
        xi = max((r["max_xi"] for r in records if r["max_xi"] is not None), default=None)
        zeta = max((r["max_zeta"] for r in records if r["max_zeta"] is not None), default=None)
    return dict(fallback_count=fallback, legacy_stop_targets=sensor_stops, max_xi=xi, max_zeta=zeta,
                max_raw_M=max(counts, default=0), frames_M_gt_48=sum(c > 48 for c in counts),
                raw_M=counts, solver_wall_ms=walls, clarabel_internal_ms=internal,
                decision_wall_ms=all_decisions)


def trace(variant, *, stage=None, seed=0, actor=None, scene=None, tape=None, pulse=False, c1=None):
    env = RangeImageEnv(map_spec=scene) if scene is not None else CTX["make"](stage is None)
    primary = "Baseline" if pulse else variant
    install(env, primary, CTX["limits"], CTX["model"], c1)
    base = env.base_env
    pending = []
    applied_world = None

    def tap_controller():
        current = env.controller.update

        def update(packet, state):
            if packet is not None and applied_world is not None:
                packet = VelocityCommand(packet.sequence_id, packet.accepted_at_lower_tick, applied_world)
            return current(packet, state)

        env.controller.update = update

    original_plant = base.step

    def plant_step(motor):
        result = original_plant(motor)
        ref = env.controller.last_reference
        pending.append((ref.velocity, ref.acceleration, result[4]["min_tree_clearance"]))
        return result

    tap_controller()
    base.step = plant_step
    if stage is not None:
        env.obstacle_curriculum.stage = stage
        env.start_curriculum.level = 4
    try:
        obs, info = env.reset(seed=seed)
        initial = dict(position=base.pos[0].tolist(), velocity=base.vel[0].tolist(),
                       target=base.TARGET_POS.tolist(), quaternion=base.quat[0].tolist(),
                       map_id=info.get("map_id"), geometry=info.get("geometry_sha256"),
                       episode_limit_s=float(base.EPISODE_LEN_SEC))
        initial_clearance = float(info["min_tree_clearance"])
        rows = []
        limit = len(tape) if tape is not None else None
        reason = "tape_end"
        decision = 0
        while limit is None or decision < limit:
            if pulse and decision == 30 and variant != "Baseline":
                old = env.controller
                env.controller = old.lower
                current = UnifiedExecution(env, CTX["model"], CTX["limits"], variant, c1)
                current.reset_reference(old.rg.snapshot())
                env.controller = current
                tap_controller()
            if tape is not None:
                applied_world = np.asarray(tape[decision])
                action = applied_world / SCALE
                command = applied_world
            else:
                with torch.inference_mode():
                    action = project(CTX["actors"][actor](CTX["encode"](obs))).numpy().reshape(3)
                command = normalized_action_to_world(action, yaw_from_quaternion(base.quat[0]))
            pending.clear()
            obs, _, term, trunc, info = env.step(action)
            for tick, (reference, acceleration, clearance) in zip(env.last_ticks, pending, strict=True):
                k = tick["lower_tick"]
                if k != len(rows) + 1 or tick["physics_tick"] != 2 * k:
                    raise RuntimeError("historical multirate contract changed")
                rows.append((*tick["position"], *tick["velocity"], *reference, *acceleration,
                             *tick["command_world"], *command, clearance))
            decision += 1
            if term or trunc:
                reason = info["done_reason"]
                break
        records = env.controller.records if isinstance(env.controller, UnifiedExecution) else env.predictive_records
        return initial, initial_clearance, reason, np.array(rows), records
    finally:
        env.close()


def summarize(result):
    initial, initial_clearance, reason, rows, _ = result
    pos, vel, ref, acc, control, cmd = (rows[:, i:i + 3] for i in range(0, 18, 3))
    actual_a = np.diff(vel, axis=0, prepend=[initial["velocity"]]) / DT
    actual_j = np.diff(actual_a, axis=0) / DT
    ref_j = np.diff(acc, axis=0, prepend=np.zeros((1, 3))) / DT
    accel_norm, jerk_norm = (np.linalg.norm(x, axis=1) for x in (acc, ref_j))
    valid_clear = rows[np.isfinite(rows[:, 18]), 18].tolist()
    if np.isfinite(initial_clearance):
        valid_clear.append(initial_clearance)
    amax, jmax = CTX["limits"].acceleration, CTX["limits"].jerk
    return dict(
        initial=initial, reason=reason, ticks=len(rows), seconds=len(rows) * DT,
        path_m=float(np.linalg.norm(np.diff(pos, axis=0, prepend=[initial["position"]]), axis=1).sum()),
        x_progress_m=float(pos[-1, 0] - initial["position"][0]),
        min_clearance_m=min(valid_clear, default=None),
        height_margin_m=float(min(pos[:, 2].min() - .08, 2.75 - pos[:, 2].max())),
        actual_jerk_sq_sum=float(np.square(actual_j).sum()), actual_jerk_samples=len(actual_j),
        actual_jerk_rms=float(np.sqrt(np.square(actual_j).sum(axis=1).mean())) if len(actual_j) else None,
        tracking_sq_sum=float(np.square(vel - ref).sum()),
        tracking_rmse=float(np.sqrt(np.square(vel - ref).sum(axis=1).mean())),
        command_ref_mean=float(np.linalg.norm(cmd - ref, axis=1).mean()),
        tracking_applied_rmse=float(np.sqrt(np.square(vel - control).sum(axis=1).mean())),
        lower_envelope_clips=int(np.count_nonzero(np.linalg.norm(ref - control, axis=1) > 1e-9)),
        ref_acceleration_max=float(accel_norm.max()), ref_jerk_max=float(jerk_norm.max()),
        ref_acceleration_pass_fraction=float(np.mean(accel_norm <= amax + 1e-7)),
        ref_jerk_pass_fraction=float(np.mean(jerk_norm <= jmax + 1e-7)),
    )


def first_sustained(condition):
    found = np.flatnonzero(condition[:-2] & condition[1:-1] & condition[2:])
    return None if not len(found) else (int(found[0]) + 1) * DT


def pulse_metrics(name, result):
    rows = result[3]
    i = 240
    pos, velocity, ref, command = (rows[:, k:k + 3] for k in (0, 3, 6, 15))
    speed = np.linalg.norm(velocity[i:], axis=1)
    data = dict(start_actual_speed_mps=float(np.linalg.norm(velocity[i - 1])),
                start_reference_speed_mps=float(np.linalg.norm(ref[i - 1])),
                max_actual_speed_mps=float(speed.max()),
                max_speed_overshoot_mps=float(max(0., speed.max() - .8)))
    if name == "brake":
        direction = velocity[i - 1] / np.linalg.norm(velocity[i - 1])
        data.update(brake_time_s=first_sustained(speed <= .08),
                    brake_max_forward_m=float(np.max((pos[i:] - pos[i - 1]) @ direction, initial=0.)))
    else:
        target = command[i]
        direction = target / np.linalg.norm(target)
        change = target - command[i - 1]
        delta_norm = np.linalg.norm(change)
        for label, v in (("actual", velocity), ("reference", ref)):
            speeds = np.linalg.norm(v[i:i + 120], axis=1)
            alignment = v[i:i + 120] @ direction
            progress = (v[i:i + 120] - v[i - 1]) @ (change / delta_norm)
            data[label + "_within15deg_s"] = first_sustained(
                (speeds >= .08) & (alignment >= np.cos(np.pi / 12) * speeds)
            )
            data[label + "_half_response_s"] = first_sustained(progress >= .5 * delta_norm)
    return data


def write_trace(path, rows):
    columns = [f"{prefix}_{axis}" for prefix in ("p", "v", "ref", "a_ref", "applied", "cmd") for axis in "xyz"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", *columns, "clearance_m"])
        for i, row in enumerate(rows, 1):
            writer.writerow([i * DT, *row])


def local_case(group, name, variant, c1=None, **kwargs):
    result = trace(variant, c1=c1, **kwargs)
    path = CTX["out"] / group
    path.mkdir(exist_ok=True)
    write_trace(path / f"{variant}_{name}.csv", result[3])
    diag = process_diagnostics(result[4], variant in ("Baseline", "No-P"))
    save(path / f"{variant}_{name}_decisions.json", result[4])
    stats = summarize(result)
    for key in ("solver_wall_ms", "clarabel_internal_ms", "decision_wall_ms", "raw_M"):
        diag[key] = percentile(diag[key])
    stats.update(diag)
    if group == "level1":
        stats.update(pulse_metrics(name, result))
    return stats


def targeted_cases():
    return (
        ("front", 1., (cylinder(1.25, 0., .18),), (.8, 0., 0.), 60),
        ("front_low_speed", 1., (cylinder(.95, 0., .18),), (.5, 0., 0.), 60),
        ("side", 1., (cylinder(1., .40, .16),), (.8, 0., 0.), 60),
        ("narrow", 1., (cylinder(1., .32, .14), cylinder(1., -.32, .14)), (.8, 0., 0.), 60),
        ("upper", 2.42, (), (0., 0., .3), 60),
        ("lower", .39, (), (0., 0., -.3), 60),
        ("upper_actor_stops", 2.46, (), (0., 0., .3), 18),
        ("lower_actor_stops", .37, (), (0., 0., -.3), 18),
        ("combined", 2.45, (cylinder(1.15, .1, .17),), (.75, .15, .3), 60),
    )


def run_local(variant, c1):
    l1 = {name: local_case("level1", name, variant, c1, pulse=True,
                           tape=[(.8, 0., 0.)] * 30 + [target] * 60)
          for name, target in PULSES.items()}
    l2 = {name: local_case("level2", name, variant, c1, scene=fixture(name, z, obstacles),
                           tape=[command] * stop + [(0., 0., 0.)] * (60 - stop))
          for name, z, obstacles, command, stop in targeted_cases()}
    l2_totals = dict(collisions=sum(x["reason"] == "collision" for x in l2.values()),
                    out_of_bounds=sum(x["reason"] in BOUNDS for x in l2.values()),
                    min_clearance_m=min(x["min_clearance_m"] for x in l2.values() if x["min_clearance_m"] is not None),
                    max_xi=max((x["max_xi"] for x in l2.values() if x["max_xi"] is not None), default=None),
                    fallback_count=sum(x["fallback_count"] for x in l2.values()))
    return l1, {"cases": l2, "totals": l2_totals}


def frozen_trial(key):
    variant, actor, stage, seed, c1 = key
    path = CTX["out"] / "level3" / f"{variant}_{actor}_s{stage}_{seed:02}.json"
    result = trace(variant, actor=actor, stage=stage, seed=seed, c1=c1)
    stats = dict(summarize(result), variant=variant, actor=actor, stage=stage, seed=seed,
                 diagnostic=process_diagnostics(result[4], variant == "Baseline"))
    save(path, stats)
    return stats


def aggregate(all_rows, actor, variant):
    chosen = [x for x in all_rows if x["actor"] == actor and x["variant"] == variant]
    if not chosen:
        return None
    baseline = {(x["stage"], x["seed"]): x for x in all_rows
                if x["actor"] == actor and x["variant"] == "Baseline"}
    common = [(x, baseline[x["stage"], x["seed"]]) for x in chosen
              if x["reason"] == "success" and (x["stage"], x["seed"]) in baseline and
              baseline[x["stage"], x["seed"]]["reason"] == "success"]
    ticks = sum(x["ticks"] for x in chosen)
    jerk_samples = sum(x["actual_jerk_samples"] for x in chosen)
    jerk_sq = sum(x["actual_jerk_sq_sum"] for x in chosen)
    data = dict(
        episodes=len(chosen), arrivals=sum(x["reason"] == "success" for x in chosen),
        collisions=sum(x["reason"] == "collision" for x in chosen),
        timeouts=sum(x["reason"] == "timeout" for x in chosen),
        out_of_bounds=sum(x["reason"] in BOUNDS for x in chosen), common_arrivals=len(common),
        actual_jerk_rms=float(np.sqrt(jerk_sq / jerk_samples)) if jerk_samples else None,
        tracking_rmse=float(np.sqrt(sum(x["tracking_sq_sum"] for x in chosen) / ticks)),
        tracking_applied_rmse=float(np.sqrt(sum(x["tracking_applied_rmse"]**2 * x["ticks"] for x in chosen) / ticks)),
        command_ref_mean=sum(x["command_ref_mean"] * x["ticks"] for x in chosen) / ticks,
        lower_envelope_clips=sum(x["lower_envelope_clips"] for x in chosen),
    )
    for i, arm in enumerate(("variant", "baseline")):
        for key in ("seconds", "path_m"):
            data[f"common_mean_{key}_{arm}"] = float(np.mean([p[i][key] for p in common])) if common else None
    diagnostics = [x["diagnostic"] for x in chosen]
    for key in ("solver_wall_ms", "clarabel_internal_ms", "decision_wall_ms", "raw_M"):
        data[key] = percentile([value for d in diagnostics for value in d[key]])
    for key in ("fallback_count", "legacy_stop_targets", "frames_M_gt_48"):
        data[key] = sum(d[key] for d in diagnostics)
    data["max_raw_M"] = max(d["max_raw_M"] for d in diagnostics)
    return data


def stress():
    solver = UnifiedQP(CTX["limits"].acceleration, CTX["limits"].jerk)
    angles = np.arange(163) * (2 * np.pi / 163)
    normals = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
    normals[-2:] = [[0., 0., 1.], [0., 0., -1.]]
    caps = np.r_[np.linspace(0., .15, 161), .06, .12]
    rows = [solver.solve([.8, 0., 0.], [.65, .1, .08], [.1, .2, -.2], normals, caps).diagnostic
            for _ in range(100)]
    return dict(M=163, synthetic=True, samples=len(rows), fallback_count=sum(r["fallback"] for r in rows),
                solver_wall_ms=percentile([r["elapsed_ms"] for r in rows]),
                clarabel_internal_ms=percentile([r["clarabel_ms"] for r in rows if r["clarabel_ms"] is not None]))


def main():
    parser = argparse.ArgumentParser()
    for name in ("rv1", "parent", "model", "gate"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    initialize(args)
    CTX["out"].mkdir(exist_ok=True)
    (CTX["out"] / "level3").mkdir(exist_ok=True)
    report_path = HERE / "summary_report.json"
    report = dict(
        ticket="UK-QP-Stage1", status="running", cpu_only=True, training_steps=0,
        provenance=dict(rv1_sha256=sha(args.rv1), pt_sha256=sha(args.parent), model_sha256=sha(args.model),
                        clarabel=clarabel.__version__, parallel_rollout_workers=args.workers),
        historical=dict(rv1_arrivals=39, pt_arrivals=40, narrow_no_p_m=2.743, narrow_baseline_m=1.532),
        metrics=dict(reference="analytic open-loop reference; lower applied hard-envelope command logged separately",
                     level1="paired historical 30-decision Baseline prefix from reset; switch only at t=2 s",
                     solver_wall="UK-QP assembly, solve and validation; Baseline Clarabel branch elapsed, excluding feasible shortcut",
                     clarabel_internal="Clarabel-reported time, unavailable for the archived Baseline API",
                     decision_wall="UK-QP halfspaces, urgency and full solve; Baseline legacy projection elapsed only"),
        level1={}, level2={}, level3={}, full_width_stress=stress(),
    )
    c1 = None
    selected = {}
    for variant in VARIANTS:
        selected[variant] = c1
        report["level1"][variant], report["level2"][variant] = run_local(variant, c1)
        if variant == "UK-QP-V0":
            braking = report["level1"][variant]["brake"]
            if braking["brake_time_s"] is None:
                raise RuntimeError("V0 physical brake did not meet the calibration endpoint")
            c1 = braking["brake_max_forward_m"] / braking["start_actual_speed_mps"]
            report["v2_calibration"] = dict(
                horizontal_c1_s=c1, based_on="matched V0 physical 0.811 m/s brake; max forward displacement / initial actual speed",
                measured_time_s=braking["brake_time_s"], measured_distance_m=braking["brake_max_forward_m"],
                retained="c0, c2, existing margins, physical geometry, scan delay, and both vertical models",
            )
            # V1 alone adds the anisotropic weight.
            c1_v2 = c1
            c1 = None
        if variant == "UK-QP-V1":
            c1 = c1_v2
        if variant == "UK-QP-V2":
            collided = report["level2"][variant]["totals"]["collisions"] > 0
            if collided:
                c1 = None
            report["v3_base"] = "UK-QP-V1" if collided else "UK-QP-V2"
            report["v3_urgency"] = (
                "Across unbinned returns in the legacy slab, or ground returns with -Z normal: "
                "u_kin=clip(max(predicted displacement without margin / (max(clearance-margin,0)+0.05)),0,1); "
                "u_clear=clip(max(margin / (max(clearance,0)+0.05)),0,1)."
            )
        save(report_path, report)
        print("Completed Level 1/2:", variant, flush=True)
    name, z, obstacles, command, stop = targeted_cases()[3]
    report["level2"]["narrow_no_p_repeat"] = local_case(
        "level2", name, "No-P", scene=fixture(name, z, obstacles), tape=[command] * stop
    )
    save(report_path, report)
    if args.local_only:
        return

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for variant in VARIANTS:
            futures = [executor.submit(frozen_trial, (variant, actor, stage, seed, selected[variant]))
                       for actor in MODELS for stage in (0, 3) for seed in range(20)]
            for future in as_completed(futures):
                rows.append(future.result())
                if len(rows) % 20 == 0:
                    print("Completed Level 3:", len(rows), "/ 400", flush=True)
            for actor in MODELS:
                report["level3"].setdefault(actor, {})[variant] = aggregate(rows, actor, variant)
            save(report_path, report)
    verify_initials(rows)
    report["status"] = "complete"
    report["baseline_alignment"] = {
        "RV1": report["level3"]["RV1"]["Baseline"]["arrivals"] == 39,
        "P-T": report["level3"]["P-T"]["Baseline"]["arrivals"] == 40,
        "narrow_baseline": round(report["level2"]["Baseline"]["cases"]["narrow"]["x_progress_m"], 3) == 1.532,
        "narrow_no_p": round(report["level2"]["narrow_no_p_repeat"]["x_progress_m"], 3) == 2.743,
        "matched_fixed40_initials": True,
    }
    save(report_path, report)


def verify_initials(rows):
    index = {}
    for row in rows:
        key = row["stage"], row["seed"]
        if row["initial"] != index.setdefault(key, row["initial"]):
            raise RuntimeError(f"unmatched fixed map geometry or physics initial state: {key}")


if __name__ == "__main__":
    main()
