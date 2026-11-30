"""Run the 78 scheduled open-loop calibration branches on nine CPU workers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError('Set CUDA_VISIBLE_DEVICES="" before importing Torch')

import numpy as np
import torch

import run_ff as ff
import run_stage1 as stage
import run_v2 as v2
from decoupled_execution import Configuration, trace as historical_uk
from physical_probe import ARMS, C1, FF, NO_FF, PARAMETERS, STATUS, TICK, UK, PhysicalProbe
from vc_rg_async_td3.generator import Limits


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
LEVELS = dict(X=(.8, 1.2, 1.5, 2., 2.5, 3.), Z=(.3, .5, .7, 1., 1.2),
              mixed=((1.5, .6), (1.5, -.6), (2., .75), (2., -.75)))
HOVER_DECISIONS = 6
WORKERS = 9
CTX = {}


def first_sustained(mask):
    hits = np.flatnonzero(mask[:-2] & mask[1:-1] & mask[2:])
    return None if not len(hits) else (int(hits[0]) + 1) * TICK


def threshold_times(speed, threshold):
    exceed = np.flatnonzero(speed > threshold)
    stable = int(exceed[-1]) + 1 if len(exceed) else 0
    return dict(threshold_mps=threshold, first_s=float_or_none(first_sustained(speed <= threshold)),
                persistent_s=(stable + 1) * TICK if stable < len(speed) else None)


def float_or_none(x):
    return None if x is None else float(x)


def norm(rows):
    return np.linalg.norm(rows, axis=1)


def save_trace(path, rows):
    labels = [f"{key}_{axis}" for key in ("p", "v", "ref", "a_ref", "applied", "cmd", "omega") for axis in "xyz"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", *labels, "tilt_rad", "limited_force_norm_n", "collective_n", *STATUS])
        writer.writerows(((i + 1) * TICK, *x) for i, x in enumerate(rows))


def longest_saturation(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return int(np.max(edges[1::2] - edges[::2], initial=0)) * TICK


def saturation(rows):
    return {key: float(rows[:, i + 24].mean()) for i, key in enumerate(STATUS)}


def probe_stats(rows, command, onset, warmup_start, mode):
    speed_cmd = np.linalg.norm(command)
    axis = command / speed_cmd
    v = rows[:, 3:6]
    ref = rows[:, 6:9]
    result = dict(complete_warmup=onset < len(rows), total_samples=len(rows), warmup_end_tick=onset,
                  envelope_clip_ticks=int(np.count_nonzero(norm(rows[:, 12:15] - ref) > 1e-8)),
                  max_body_tilt_deg=float(np.degrees(rows[:, 21].max())),
                  max_force_n=float(rows[:, 22].max()), min_collective_n=float(rows[:, 23].min()),
                  worst_consecutive_saturation_s=longest_saturation(np.any(rows[:, [24, 28]], axis=1)),
                  all_phase_saturation=saturation(rows))
    if onset >= len(rows):
        return result
    steady = slice(onset - 60, onset)
    sv = v[steady]
    vm = sv.mean(axis=0)
    warm = rows[warmup_start:onset]
    result["warmup"] = dict(
        steady_mean_velocity_world_mps=vm.tolist(), steady_mean_speed_error_mps=float(np.linalg.norm(vm - command)),
        steady_mean_axis_error_mps=float(abs(vm @ axis - speed_cmd)),
        steady_mean_norm_error_mps=float(norm(sv - command).mean()),
        steady_command_rmse_mps=float(np.sqrt(np.square(sv - command).sum(axis=1).mean())),
        steady_tracking_rmse_mps=float(np.sqrt(np.square(sv - ref[steady]).sum(axis=1).mean())),
        steady_attitude_angular_rate_xy_rms_radps=float(np.sqrt(np.square(rows[steady, 18:20]).sum(axis=1).mean())),
        acceleration_overshoot_mps=float(max(0., np.max(warm[:, 3:6] @ axis) - speed_cmd)),
        steady_body_max_tilt_deg=float(np.degrees(rows[steady, 21].max())),
        steady_saturation=saturation(rows[steady]), saturation=saturation(warm))
    vv = v[onset:]
    p = rows[onset:, :3] - rows[onset - 1, :3]
    speed = norm(vv)
    actual_a = np.diff(v[onset - 2:], axis=0) / TICK
    jerk = np.diff(actual_a, axis=0) / TICK
    phase = dict(samples=len(p), entry_actual_world_mps=v[onset-1].tolist(),
                 entry_actual_axis_mps=float(v[onset-1] @ axis),
                 saturation=saturation(rows[onset:]), max_body_tilt_deg=float(np.degrees(rows[onset:, 21].max())),
                 angular_rate_xy_rms_radps=float(np.sqrt(np.square(rows[onset:, 18:20]).sum(axis=1).mean())),
                 peak_actual_acceleration_mps2=float(norm(actual_a[1:]).max()),
                 actual_jerk_rms_mps3=float(np.sqrt(np.square(jerk).sum(axis=1).mean())))
    if mode == "brake":
        phase.update(stop_008=threshold_times(speed, .08), stop_10pct=threshold_times(speed, .10 * speed_cmd),
                     stop_vertical_historical_003=threshold_times(speed, .03),
                     stopping_distance_m=float(np.max(p @ axis, initial=0.)),
                     stopping_displacement_xy_m=float(np.linalg.norm(p[:, :2], axis=1).max()),
                     stopping_z_positive_m=float(np.max(p[:, 2], initial=0.)),
                     stopping_z_negative_m=float(np.max(-p[:, 2], initial=0.)),
                     stopping_displacement_norm_m=float(norm(p).max()),
                     maximum_reverse_mps=float(np.max(-(vv @ axis), initial=0.)),
                     peak_forward_deceleration_mps2=float(np.max(-actual_a[1:] @ axis, initial=0.)))
    else:
        aligned = (speed >= .08) & (vv[:, 1] >= np.cos(np.deg2rad(15.)) * speed)
        alignment = first_sustained(aligned)
        end = len(p) if alignment is None else round(alignment / TICK)
        phase.update(alignment_15deg_s=alignment, speed_overshoot_mps=float(max(0., speed.max() - speed_cmd)),
                     turn_radius_x_m=None if alignment is None else float(np.max(p[:end, 0], initial=0.)),
                     unaligned_window_forward_lower_bound_m=None if alignment is not None else float(np.max(p[:, 0], initial=0.)))
    result[mode] = phase
    return result


def one_trial(arm, suite, command, mode):
    rows = np.asarray(command)
    initial_z = 2. if suite == "X" else 12. if command[2] < 0. else 1.5
    warm_decisions = 53 if suite in ("X", "3D") else 38
    observation_ticks = 360 if suite in ("X", "3D") else 300
    end_command = (0., command[0], 0.) if mode == "turn" else (0., 0., 0.)
    probe = PhysicalProbe(arm, rows, initial_z, CTX["limits"], CTX["model"])
    try:
        probe.segment((0., 0., 0.), HOVER_DECISIONS)
        hover_speed = float(np.linalg.norm(probe.plant.vel[0]))
        if hover_speed > .01:
            raise RuntimeError(f"did not establish steady hover: {hover_speed}")
        probe.segment(command, warm_decisions)
        onset = (HOVER_DECISIONS + warm_decisions) * 8
        probe.segment(end_command, (observation_ticks + 7) // 8)
        data, fallbacks = probe.raw()
        data = data[:onset + observation_ticks]
        path = OUT / f"{arm}_{suite}_x{command[0]:.2f}_z{command[2]:+.2f}_{mode}.csv"
        save_trace(path, data)
        status = probe.termination or "tape_complete"
        result = dict(arm=arm, suite=suite, mode=mode, command_world_mps=list(command), initial_z_m=initial_z,
                      hover_seconds=HOVER_DECISIONS / 15, hover_end_speed_mps=hover_speed,
                      commanded_warmup_seconds=warm_decisions / 15, observation_seconds=observation_ticks * TICK,
                      software_envelope_mps=[float(probe.xy), float(probe.z)], fallback_or_rejection_count=fallbacks,
                      status=status, trace=str(path.relative_to(HERE)))
        result.update(probe_stats(data, rows, onset, HOVER_DECISIONS * 8, mode))
        if probe.arm == UK:
            acc = data[:, 9:12]
            result["reference_acceleration_max_mps2"] = float(norm(acc).max())
            result["reference_jerk_max_mps3"] = float(norm(np.diff(np.vstack((np.zeros((1, 3)), acc)), axis=0) / TICK).max())
            if result["reference_acceleration_max_mps2"] > 2.2 + 1e-7 or result["reference_jerk_max_mps3"] > 12. + 1e-7:
                raise RuntimeError("frozen UK-QP v2.2 acceleration or jerk limit was exceeded")
        result["observed_samples_complete"] = len(data) == onset + observation_ticks
        return result
    finally:
        probe.close()


def brake_distance(rows, onset=240):
    direction = rows[onset - 1, 3:6] / np.linalg.norm(rows[onset - 1, 3:6])
    return float(np.max((rows[onset:, :3] - rows[onset - 1, :3]) @ direction, initial=0.))


def anchors():
    # First run the archive entry points exactly, then test the expanded
    # wrapper with the same state and timing to detect calibration drift.
    stage.CTX.update(CTX, make=lambda empty: stage.RangeImageEnv())
    tape = ff.pulse_tape((0., 0., 0.))
    archive = HERE.parent / "uk_qp_v2_2_decoupled"
    sequence = [(NO_FF, ff.HERE, "Baseline", .509), (UK, archive, "V2.2-Lat", .442)]
    results = {}
    for arm, root, stem, expected in sequence:
        previous = np.loadtxt(root / "results" / "level1" / f"{stem}_brake.csv", delimiter=",", skiprows=1)[:, 1:]
        if arm == NO_FF:
            native, _ = ff.trace("Baseline", 0., pulse=True, tape=tape)
        else:
            native, _ = historical_uk(Configuration(PARAMETERS, C1, "Lat", False), pulse=True, tape=tape)
        native_error = ff.max_difference(native[3], previous)
        native_distance = brake_distance(native[3])
        probe = PhysicalProbe(arm, np.array([.8, 0., 0.]), 1., CTX["limits"], CTX["model"],
                              x=-3.5, history_anchor=True)
        try:
            probe.segment((.8, 0., 0.), 30)
            if arm == UK:
                probe.install(UK, probe.env.controller.rg.snapshot())
            probe.segment((0., 0., 0.), 60)
            raw, fallback = probe.raw()
            wrapped_distance = brake_distance(raw)
        finally:
            probe.close()
        if (native_error >= 1e-12 or round(native_distance, 3) != expected or
                round(wrapped_distance, 3) != expected or abs(wrapped_distance - native_distance) >= 1e-7 or fallback):
            raise RuntimeError(f"historical 0.8 m/s anchor drifted: {arm}: {native_error}, {native_distance}, {wrapped_distance}")
        results[arm] = dict(archive_trace_max_abs_error=native_error, archived_protocol_distance_m=native_distance,
                            expanded_test_envelope_distance_m=wrapped_distance, expected_rounded_m=expected)
    return results


def verify_assets(audit):
    external = v2.archived_assets()["external_files"]
    for name, expected in audit["protected_trees"].items():
        root = HERE.parent / name
        actual = {p.relative_to(root).as_posix(): stage.sha(p) for p in root.rglob("*") if p.is_file()}
        if actual != expected:
            raise RuntimeError(f"protected experiment directory changed: {name}")
    for filename, digest in audit["extra_source_sha256"].items():
        if stage.sha(ff.path_from_audit(filename)) != digest:
            raise RuntimeError(f"protected calibration source changed: {filename}")
    return dict(experiment_files={name: len(items) for name, items in audit["protected_trees"].items()},
                prior_external_files=external, calibration_source_hashes=len(audit["extra_source_sha256"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("GPU visible in CPU-only run")
    OUT.mkdir(exist_ok=True)
    audit_path = HERE / "speed_envelope_audit.json"
    audit = stage.load(audit_path)
    verify_assets(audit)
    CTX.update(model=args.model, limits=Limits(**stage.load(args.gate)["limits"]))
    benchmark = anchors()
    audit.update(status="verified", zero_drift_regression=benchmark)
    stage.save(audit_path, audit)
    print("Verified both 0.8 m/s anchors:", benchmark, flush=True)
    cases = [("X", (x, 0., 0.), mode) for x in LEVELS["X"] for mode in ("brake", "turn")]
    cases += [(suite, (0., 0., sign * z), "brake") for suite, sign in (("Z+", 1), ("Z-", -1)) for z in LEVELS["Z"]]
    cases += [("3D", (x, 0., z), "brake") for x, z in LEVELS["mixed"]]
    results = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(one_trial, arm, *case) for arm in ARMS for case in cases]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 15 == 0:
                print("Calibrated branches:", len(results), "/", len(futures), flush=True)
    if len(results) != 78:
        raise RuntimeError("full ladder coverage not achieved")
    ordered = sorted(results, key=lambda r: (ARMS.index(r["arm"]), r["suite"], r["command_world_mps"], r["mode"]))
    # The turn branches and the brake branches must start from exactly the same realized warmup state.
    index = {(r["arm"], r["suite"], tuple(r["command_world_mps"]), r["mode"]): r for r in results}
    matched_prefixes = 0
    for turn in (r for r in results if r["mode"] == "turn"):
        brake = index[(turn["arm"], "X", tuple(turn["command_world_mps"]), "brake")]
        if turn.get("warmup") != brake.get("warmup") or turn["turn"]["entry_actual_world_mps"] != brake["brake"]["entry_actual_world_mps"]:
            raise RuntimeError("independent X branches did not realize an identical warmup state")
        matched_prefixes += 1
    stage.save(HERE / "summary_report.json", dict(
        ticket="UK-QP-Stage3-SpeedCalib", status="data_complete", CUDA_VISIBLE_DEVICES="", workers=WORKERS,
        cpu_only=True, training_steps=0, zero_drift_regression=benchmark, x_matched_warmup_prefixes=matched_prefixes,
        protected_assets_verified=verify_assets(audit), runs=ordered))


if __name__ == "__main__":
    main()
