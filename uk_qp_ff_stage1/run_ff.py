"""CPU-only comparison of acceleration FF on two frozen reference layers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import inspect
import os
from pathlib import Path, PureWindowsPath

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError('Launch with CUDA_VISIBLE_DEVICES="" before importing Torch')

import numpy as np
import torch

import run_stage1 as stage
from feedforward import attach
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OLD = stage.HERE
ARMS = ("Baseline", "UK-QP-V0")
GAINS = (0., .8, 1.)
LOCAL_LABELS = ("Baseline", "Baseline-FF-0.8", "Baseline-FF-1.0", "V0", "V0-FF-0.8", "V0-FF-1.0")
PULSE_CHANGE = 240


def label(arm, gain):
    name = "Baseline" if arm == "Baseline" else "V0"
    return name if gain == 0. else f"{name}-FF-{gain:.1f}"


def trace(arm, gain, *, stage_id=None, seed=0, actor=None, scene=None, tape=None, pulse=False):
    ctx = stage.CTX
    env = stage.RangeImageEnv(map_spec=scene) if scene is not None else ctx["make"](stage_id is None)
    stage.install(env, "Baseline" if pulse else arm, ctx["limits"], ctx["model"])
    if not pulse and gain is not None:
        attach(env.controller, gain)
    if stage_id is not None:
        env.obstacle_curriculum.stage = stage_id
        env.start_curriculum.level = 4
    base = env.base_env
    captured = []
    force_diagnostics = []
    world_override = None

    def install_packet_tap():
        original = env.controller.update

        def update(packet, state):
            if packet is not None and world_override is not None:
                packet = stage.VelocityCommand(packet.sequence_id, packet.accepted_at_lower_tick, world_override)
            return original(packet, state)

        env.controller.update = update

    native_plant = base.step
    native_lower = env.controller.lower.update

    def lower_update(*args):
        rpm, diagnostics = native_lower(*args)
        force = diagnostics["force_limited_n"]
        raw_acceleration = diagnostics["acceleration_raw"]
        a_ref = diagnostics.get("ff_reference_acceleration")
        force_diagnostics.append((force, raw_acceleration, diagnostics["force_raw_n"],
                                  diagnostics["force_limited"], diagnostics["allocation_saturated"], a_ref))
        return rpm, diagnostics

    def plant_step(motor):
        result = native_plant(motor)
        ref = env.controller.last_reference
        captured.append((ref.velocity, ref.acceleration, result[4]["min_tree_clearance"]))
        return result

    env.controller.lower.update = lower_update
    base.step = plant_step
    install_packet_tap()
    try:
        obs, info = env.reset(seed=seed)
        initial = dict(position=base.pos[0].tolist(), velocity=base.vel[0].tolist(),
                       target=base.TARGET_POS.tolist(), quaternion=base.quat[0].tolist(),
                       map_id=info.get("map_id"), geometry=info.get("geometry_sha256"),
                       episode_limit_s=float(base.EPISODE_LEN_SEC))
        clearance = float(info["min_tree_clearance"])
        rows, controller_rows = [], []
        reason = "tape_end"
        decision = 0
        while tape is None or decision < len(tape):
            if pulse and decision == 30:
                if arm == "UK-QP-V0":
                    previous = env.controller
                    env.controller = previous.lower
                    env.controller = stage.UnifiedExecution(env, ctx["model"], ctx["limits"], arm)
                    env.controller.reset_reference(previous.rg.snapshot())
                    install_packet_tap()
                if gain is not None:
                    attach(env.controller, gain)
            if tape is None:
                with torch.inference_mode():
                    action = stage.project(ctx["actors"][actor](ctx["encode"](obs))).numpy().reshape(3)
                command = stage.normalized_action_to_world(action, stage.yaw_from_quaternion(base.quat[0]))
            else:
                command = world_override = np.asarray(tape[decision])
                action = world_override / stage.SCALE
            captured.clear()
            force_diagnostics.clear()
            obs, _, term, trunc, info = env.step(action)
            for tick, (ref, acc, gap), (force, raw_acc, raw_force, limited, allocation, ff_sample) in zip(
                    env.last_ticks, captured, force_diagnostics, strict=True):
                k = tick["lower_tick"]
                if k != len(rows) + 1 or tick["physics_tick"] != 2 * k:
                    raise RuntimeError("120/240 Hz sampling mismatch")
                active_ff = gain and (not pulse or decision >= 30)
                if active_ff and (ff_sample is None or not np.array_equal(ff_sample, acc)):
                    raise RuntimeError("Feedforward used a different sample from the same v_ref tick")
                rows.append((*tick["position"], *tick["velocity"], *ref, *acc, *tick["command_world"], *command, gap))
                controller_rows.append((*tick["rpm"], *tick["rpy"], *tick["velocity_integral"],
                                        *tick["attitude_integral"], *force, *raw_acc, *raw_force,
                                        limited, allocation, tick["reward"]))
            decision += 1
            if term or trunc:
                reason = info["done_reason"]
                break
        records = env.predictive_records if arm == "Baseline" else env.controller.records
        return (initial, clearance, reason, np.asarray(rows), records), np.asarray(controller_rows)
    finally:
        env.close()


def max_difference(left, right):
    if left.shape != right.shape or not np.array_equal(np.isfinite(left), np.isfinite(right)):
        return float("inf")
    mask = np.isfinite(left)
    return float(np.max(np.abs(left[mask] - right[mask]), initial=0.))


def pulse_tape(target):
    return [(.8, 0., 0.)] * 30 + [target] * 60


def zero_regression():
    cases = {"empty_brake": dict(pulse=True, tape=pulse_tape(stage.PULSES["brake"])),
             "RV1_stage0_seed0": dict(actor="RV1", stage_id=0, seed=0)}
    results = {}
    for name, kwargs in cases.items():
        native, native_controller = trace("Baseline", None, **kwargs)
        zero, zero_controller = trace("Baseline", 0., **kwargs)
        difference = max(max_difference(native[3], zero[3]), max_difference(native_controller, zero_controller))
        assert native[:3] == zero[:3] and difference < 1e-12, (name, difference)
        results[name] = dict(ticks=len(zero[3]), maximum_absolute_error=difference, outcome=zero[2])
    return dict(tolerance=1e-12, cases=results)


def install_limit_checks(controller):
    force = controller[:, 13:16]
    peak = float(np.linalg.norm(force, axis=1).max())
    tilt = float(np.arctan2(np.linalg.norm(force[:, :2], axis=1), force[:, 2]).max())
    if peak > .9 * .027 * 9.8 * 2.25 + 1e-12 or tilt > .45 + 1e-12 or (force[:, 2] <= 0.).any():
        raise RuntimeError("unsafe force or tilt escaped the original limiter")
    return dict(max_force_n=peak, max_tilt_rad=tilt, force_limited_ticks=int(controller[:, 22].sum()),
                allocation_saturated_ticks=int(controller[:, 23].sum()))


def ringing_metrics(rows):
    x, vx = rows[:, 0], rows[:, 3]
    full_window = dict(full_window_backward_travel_m=float(np.maximum(0., -np.diff(x)).sum()),
                       full_window_reverse_peak_mps=float(max(0., -vx.min())))
    crossed = np.flatnonzero(x >= .8)
    if not len(crossed):
        return dict(crossed_x_0_8=False, reverse_peak_mps=None, backward_travel_m=None,
                    max_drawdown_m=None, completed_reverse_recovery_cycles=None,
                    first_crossing_s=None, **full_window)
    first = crossed[0]
    x, vx = x[first:], vx[first:]
    # A cycle consists of three consecutive reverse and then forward samples.
    cycle_count, reversing = 0, False
    for i in range(2, len(vx)):
        window = vx[i - 2:i + 1]
        if (window < -.03).all():
            reversing = True
        elif reversing and (window > .03).all():
            cycle_count += 1
            reversing = False
    return dict(crossed_x_0_8=True, reverse_peak_mps=float(max(0., -vx.min())),
                backward_travel_m=float(np.maximum(0., -np.diff(x)).sum()),
                max_drawdown_m=float(np.max(np.maximum.accumulate(x) - x)),
                completed_reverse_recovery_cycles=cycle_count,
                first_crossing_s=(int(first) + 1) * stage.DT, **full_window)


def local_trial(group, case, arm, gain, kwargs):
    result, controller = trace(arm, gain, **kwargs)
    path = OUT / group
    stem = f"{label(arm, gain)}_{case}"
    stage.write_trace(path / f"{stem}.csv", result[3])
    stage.save(path / f"{stem}_decisions.json", result[4])
    diagnostics = stage.process_diagnostics(result[4], arm == "Baseline")
    for key in ("raw_M", "solver_wall_ms", "decision_wall_ms", "clarabel_internal_ms"):
        diagnostics[key] = stage.percentile(diagnostics[key])
    data = dict(stage.summarize(result), **diagnostics, **install_limit_checks(controller))
    if group == "level1":
        data.update(stage.pulse_metrics(case, result))
        if case == "brake":
            v = result[3][PULSE_CHANGE:, 3:6]
            prefix_v = result[3][PULSE_CHANGE - 1, 3:6]
            unit = prefix_v / np.linalg.norm(prefix_v)
            speed = np.linalg.norm(v, axis=1)
            above = np.flatnonzero(speed > .08)
            stable_tick = int(above[-1]) + 2 if len(above) else 1
            data.update(brake_persistent_008mps_s=stable_tick * stage.DT if stable_tick <= len(speed) else None,
                        brake_reverse_peak_mps=float(max(0., -(v @ unit).min())))
    elif case == "narrow":
        data["reverse_after_x_0_8"] = ringing_metrics(result[3])
    if gain == 0.0:
        historical = np.loadtxt(OLD / "results" / group / f"{arm}_{case}.csv", delimiter=",", skiprows=1)[:, 1:]
        error = max_difference(result[3], historical)
        assert error < 1e-12, (arm, case, error)
        data["historical_trajectory_max_error"] = error
    return group, case, label(arm, gain), data


def local_experiment(pool, report):
    jobs = []
    for arm in ARMS:
        for gain in GAINS:
            for case, target in stage.PULSES.items():
                jobs.append(("level1", case, arm, gain, dict(pulse=True, tape=pulse_tape(target))))
            for case, z, obstacles, command, stop in stage.targeted_cases():
                jobs.append(("level2", case, arm, gain, dict(scene=stage.fixture(case, z, obstacles),
                            tape=[command] * stop + [(0., 0., 0.)] * (60 - stop))))
    futures = [pool.submit(local_trial, *job) for job in jobs]
    l1 = report["level1"] = {key: {} for key in LOCAL_LABELS}
    l2 = report["level2"] = {key: {"cases": {}} for key in LOCAL_LABELS}
    for future in as_completed(futures):
        group, case, name, data = future.result()
        (l1[name] if group == "level1" else l2[name]["cases"])[case] = data
    for row in l2.values():
        cases = list(row["cases"].values())
        clearances = [c["min_clearance_m"] for c in cases if c["min_clearance_m"] is not None]
        row["totals"] = dict(collisions=sum(c["reason"] == "collision" for c in cases),
                             out_of_bounds=sum(c["reason"] in stage.BOUNDS for c in cases),
                             fallback_count=sum(c["fallback_count"] for c in cases),
                             min_clearance_m=min(clearances, default=None))


def select_gain(report):
    scores = {}
    for gain in GAINS[1:]:
        labels = [label(arm, gain) for arm in ARMS]
        probes = [x for name in labels for x in report["level1"][name].values()]
        l2 = [report["level2"][name] for name in labels]
        narrow = [x["cases"]["narrow"]["reverse_after_x_0_8"] for x in l2]
        brake = [report["level1"][name]["brake"] for name in labels]
        scores[gain] = dict(
            severe=sum(x["totals"]["collisions"] + x["totals"]["out_of_bounds"] for x in l2),
            response_failures=sum(x["brake_persistent_008mps_s"] is None for x in brake) +
                sum(x.get("actual_within15deg_s") is None for x in probes if "actual_within15deg_s" in x),
            abnormal_ringing=sum((x["completed_reverse_recovery_cycles"] or 0) >= 2 for x in narrow) +
                sum(x["brake_reverse_peak_mps"] > .08 for x in brake),
            max_overshoot_mps=max(x["max_speed_overshoot_mps"] for x in probes),
            max_brake_reverse_mps=max(x["brake_reverse_peak_mps"] for x in brake),
            max_narrow_backward_m=max((x["backward_travel_m"] or 0.) for x in narrow),
        )
    smaller, larger = scores[.8], scores[1.]
    priorities = ("severe", "response_failures", "abnormal_ringing")
    first, second = tuple(smaller[k] for k in priorities), tuple(larger[k] for k in priorities)
    if first != second:
        selected = .8 if first < second else 1.
        basis = "paired safety, response completion, then abnormal ringing"
    elif abs(smaller["max_overshoot_mps"] - larger["max_overshoot_mps"]) > .01:
        selected = min(scores, key=lambda gain: scores[gain]["max_overshoot_mps"])
        basis = "lower worst actual speed overshoot across both arms"
    else:
        selected, basis = 1., "overshoot within 0.01 m/s with equal safety and ringing classification"
    return dict(selected_k_ff=selected, scores=scores, basis=basis,
                shared_gain_for_both_arms=True, abnormal_ringing_definition=(
                    "Brake reverse speed >0.08 m/s, or at least two narrow reverse/recovery cycles after x=0.8 m. "
                    "Each direction must exceed 0.03 m/s for three consecutive ticks."))


def frozen_trial(arm, gain, actor, stage_id, seed):
    result, controller = trace(arm, gain, actor=actor, stage_id=stage_id, seed=seed)
    row = dict(stage.summarize(result), **install_limit_checks(controller), variant=arm, actor=actor,
               stage=stage_id, seed=seed, k_ff=gain,
               diagnostic=stage.process_diagnostics(result[4], arm == "Baseline"))
    historical = stage.load(OLD / "results" / "level3" / f"{arm}_{actor}_s{stage_id}_{seed:02}.json")
    if historical["initial"] != row["initial"]:
        raise RuntimeError(f"Archived physical initial state changed: {arm}/{actor}/{stage_id}/{seed}")
    row["matched_no_ff"] = {key: historical[key] for key in (
        "reason", "seconds", "path_m", "actual_jerk_rms", "tracking_rmse", "command_ref_mean")}
    stage.save(OUT / "level3" / f"{label(arm, gain)}_{actor}_s{stage_id}_{seed:02}.json", row)
    return row


def frozen_summary(rows, historical):
    level3 = {}
    for actor in stage.MODELS:
        level3[actor] = {}
        for arm in ARMS:
            name = "Baseline-FF" if arm == "Baseline" else "V0-FF"
            group = stage.aggregate(rows, actor, arm)
            episodes = sorted((r for r in rows if r["actor"] == actor and r["variant"] == arm),
                              key=lambda r: (r["stage"], r["seed"]))
            common = [r for r in episodes if r["reason"] == r["matched_no_ff"]["reason"] == "success"]
            paired = dict(count=len(common))
            for side in ("ff", "no_ff"):
                for key in ("seconds", "path_m"):
                    values = [r[key] if side == "ff" else r["matched_no_ff"][key] for r in common]
                    paired[f"{side}_mean_{key}"] = float(np.mean(values)) if values else None
            historic = historical["level3"][actor][arm]
            group.update(same_arm_no_ff_pair=paired, historical_no_ff={k: historic[k] for k in (
                "arrivals", "collisions", "timeouts", "out_of_bounds", "actual_jerk_rms",
                "tracking_rmse", "command_ref_mean", "solver_wall_ms", "fallback_count")},
                decision_frames_ge_8_333ms=sum(ms >= 1000 / 120 for r in episodes
                                              for ms in r["diagnostic"]["decision_wall_ms"]),
                episode_results=[{k: r[k] for k in ("stage", "seed", "initial", "reason", "seconds", "path_m",
                                 "tracking_rmse", "command_ref_mean", "actual_jerk_rms",
                                 "min_clearance_m", "matched_no_ff")} | dict(
                                     fallback_count=r["diagnostic"]["fallback_count"]) for r in episodes])
            level3[actor][name] = group
    return level3


def path_from_audit(path):
    if os.name == "nt":
        return Path(path)
    windows = PureWindowsPath(path)
    return Path("/mnt", windows.drive[0].lower(), *windows.parts[1:])


def verify_assets(audit):
    current = {p.relative_to(OLD).as_posix(): stage.sha(p) for p in OLD.rglob("*") if p.is_file()}
    if current != audit["stage1_tree_sha256"]:
        raise RuntimeError("Protected Stage 1 directory changed")
    for file, digest in audit["protected_external_sha256"].items():
        if stage.sha(path_from_audit(file)) != digest:
            raise RuntimeError(f"Protected asset changed: {file}")
    if stage.sha(Path(inspect.getfile(DSLPIDControl))) != audit["source_paths"]["DSLPID_expected_sha256"]:
        raise RuntimeError("Installed DSLPID hash changed")
    return dict(stage1_files=len(current), external_files=len(audit["protected_external_sha256"]) + 1)


def main():
    parser = argparse.ArgumentParser()
    for key in ("rv1", "parent", "model", "gate"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    for group in ("level1", "level2", "level3"):
        (OUT / group).mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        raise RuntimeError("GPU visible during CPU-only experiment")
    historical = stage.load(OLD / "summary_report.json")
    audit_file = HERE / "ff_interface_audit.json"
    audit = stage.load(audit_file)
    verify_assets(audit)
    stage.initialize(args)
    regression = zero_regression()
    audit.update(status="verified", zero_gain_regression=regression)
    stage.save(audit_file, audit)
    print("Zero-feedforward regression:", regression, flush=True)
    report_file = HERE / "summary_report.json"
    report = dict(ticket="UK-QP-FF-Stage1", status="running", cpu_only=True, CUDA_VISIBLE_DEVICES="",
                  training_steps=0, workers=args.workers, historical=historical["historical"],
                  zero_gain_regression=regression, level3={},
                  metrics=dict(solver_wall=historical["metrics"]["solver_wall"],
                               brake_first="First three consecutive ticks at <=0.08 m/s",
                               overshoot="Maximum post-switch actual speed above the 0.8 m/s envelope",
                               common_arrivals="V0-FF versus Baseline-FF for each actor, using the same selected gain"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        local_experiment(pool, report)
        report["selection"] = select_gain(report)
        gain = report["selection"]["selected_k_ff"]
        stage.save(report_file, report)
        print("Completed Levels 1–2. Selected:", report["selection"], flush=True)
        futures = [pool.submit(frozen_trial, arm, gain, actor, stage_id, seed)
                   for arm in ARMS for actor in stage.MODELS for stage_id in (0, 3) for seed in range(20)]
        rows = []
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 20 == 0:
                print("Completed Level 3:", len(rows), "/ 160", flush=True)
    stage.verify_initials(rows)
    report["level3"] = frozen_summary(rows, historical)
    report["protected_assets_verified"] = verify_assets(audit)
    report["status"] = "complete"
    stage.save(report_file, report)


if __name__ == "__main__":
    main()
