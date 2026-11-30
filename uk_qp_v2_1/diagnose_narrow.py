"""Replay archived narrow-passage logs and isolate state-dependent caps and damping."""

import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

import run_ff as ff
import run_stage1 as stage
from execution import V2Execution, Variant
from integration import directional_model
from uk_qp_v2_layer import Parameters, V2QP
from vc_rg_async_td3.execution import ReferenceExecution


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "uk_qp_v2_ff"
NAMES = ("Baseline-FF-0.8", "V2-Aligned")
START_TICK, STOP_TICK = 144, 480


def bind_trace(install, construct=None):
    archived = ff.trace
    bindings = vars(stage) | {"install": install}
    if construct is not None:
        bindings["UnifiedExecution"] = construct
    method = FunctionType(archived.__code__, archived.__globals__ | {"stage": SimpleNamespace(**bindings)},
                          archived.__name__, archived.__defaults__)
    method.__kwdefaults__ = archived.__kwdefaults__
    return method


def projection_cap(normals, caps):
    """Maximize forward velocity over the archived XY disk and halfspaces."""
    horizontal = np.linalg.norm(normals[:, :2], axis=1) > 1e-14
    if np.any(np.abs(normals[horizontal, 2]) > 1e-12) or np.any(caps < 0):
        raise ValueError("expected orthogonal vertical and horizontal P rows with nonnegative caps")
    n, b = normals[horizontal, :2], caps[horizontal]
    candidates = [np.array([[.8, 0.], [0., 0.]])]
    if len(n):
        length = np.linalg.norm(n, axis=1)
        axes = n / length[:, None]
        offset = b / length
        crossing = offset <= .8
        unit, offset = axes[crossing], offset[crossing]
        tangent = np.column_stack((-unit[:, 1], unit[:, 0]))
        center = offset[:, None] * unit
        span = np.sqrt(np.maximum(0., .8**2 - offset**2))[:, None] * tangent
        candidates.extend((center + span, center - span))
        i, j = np.triu_indices(len(n), 1)
        det = n[i, 0] * n[j, 1] - n[i, 1] * n[j, 0]
        good = abs(det) > 1e-12
        i, j, det = i[good], j[good], det[good]
        candidates.append(np.c_[(b[i] * n[j, 1] - n[i, 1] * b[j]) / det,
                                (n[i, 0] * b[j] - b[i] * n[j, 0]) / det])
    xy = np.vstack(candidates)
    feasible = (np.linalg.norm(xy, axis=1) <= .8 + 1e-10) & np.all(xy @ n.T <= b + 1e-10, axis=1)
    best = xy[feasible][np.argmax(xy[feasible, 0])]
    forward = n[:, 0] > 1e-12
    x_caps = b[forward] / n[forward, 0]
    lateral = n[forward, 1]
    return dict(vx_max=float(best[0]), vy_at_vx_max=float(best[1]),
                vx_max_vy_zero=float(min(.8, np.min(x_caps, initial=.8))),
                vx_cap_positive_y_rows=float(min(.8, np.min(x_caps[lateral > 0], initial=.8))),
                vx_cap_negative_y_rows=float(min(.8, np.min(x_caps[lateral < 0], initial=.8))))


def describe(diagnostics):
    rows = diagnostics["constraints"]
    normals = np.asarray([row["direction"] for row in rows]).reshape(-1, 3)
    caps = np.array([row["cap"] for row in rows])
    values = dict(reason=diagnostics["reason"], M=len(rows), rows=rows, **projection_cap(normals, caps))
    if diagnostics["reason"] not in ("unchanged", "directional_limit"):
        values.update(effective_vx_max=0., effective_vx_max_vy_zero=0.)
    else:
        values.update(effective_vx_max=values["vx_max"], effective_vx_max_vy_zero=values["vx_max_vy_zero"])
    return values, normals, caps


def damping_counterfactual(qp, term, path):
    """Set the diagnostic-only acceleration cost before any solver is compiled."""
    qp.weights_a = np.repeat(np.r_[np.full(qp.h - 1, path), term] * (.8 / qp.amax)**2, 3)
    qp.grad_a = qp.acc_map.T * qp.weights_a
    qp.hessian = qp.grad_v @ qp.vel_map + qp.grad_a @ qp.acc_map
    return qp


def replay(name, parameters, c1):
    is_baseline = name == NAMES[0]
    root = ff.HERE if is_baseline else OLD
    historical = root / "results" / "level2" / f"{name}_narrow.csv"
    old_rows = np.loadtxt(historical, delimiter=",", skiprows=1)
    old_log = stage.load(historical.with_name(f"{name}_narrow_decisions.json"))
    counterfactuals = {} if is_baseline else {
        "archived_cost": V2QP(parameters),
        "lower_a_damping_only": damping_counterfactual(V2QP(parameters), .12, .04),
        "lower_a_damping_and_j_regularization": damping_counterfactual(V2QP(parameters), .12, .04),
    }
    frames = []

    def install(env, arm, limits, model):
        if arm == "Baseline":
            stage.install(env, arm, limits, model)
        else:
            env.controller = V2Execution(env, model, Variant(parameters, c1))
        native = env.controller.update
        old_p, aligned_p = directional_model(model, None), directional_model(model, c1)
        diagnostic_lidar = type(env.lidar)(env.lidar.config)

        def update(packet, state):
            if packet is not None:
                source, plant = env.controller, env.base_env
                if isinstance(source, ReferenceExecution):
                    ref = source.rg.snapshot()
                    v0, a0 = np.asarray(ref.velocity), np.asarray(ref.acceleration)
                else:
                    v0, a0 = source.velocity, source.acceleration
                target = np.asarray(packet.velocity_world)
                tick = plant.physics_ticks
                args = (target, plant.pos[0], state.velocity_world, v0, a0, env.lidar.cache, tick / 240.,
                        plant.COLLISION_R, plant.COLLISION_H / 2)
                old, _, _ = describe(old_p(*args)[1])
                aligned, normals, caps = describe(aligned_p(*args)[1])
                actual = old if is_baseline else aligned
                logged = old_log[tick // 16]
                if (logged["physics_tick"] != tick or
                        (logged["constraints"] != actual["rows"] if is_baseline else logged["raw_M"] != actual["M"])):
                    raise RuntimeError(f"Archived narrow halfspace evidence mismatch: {name} tick {tick}")
                model_at_frame = old_p if is_baseline else aligned_p
                centered = np.array(plant.pos[0], copy=True)
                centered[1] = 0.
                center_scan = diagnostic_lidar.scan(
                    client_id=plant.CLIENT, position=centered, quaternion_xyzw=plant.quat[0],
                    timestamp_s=tick / 240., self_ids=tuple(map(int, plant.DRONE_IDS)),
                    ground_ids=(int(plant.PLANE_ID),), obstacle_ids=tuple(plant._tree_ids),
                )
                center_args = (target, centered, state.velocity_world, v0, a0, center_scan, *args[6:])
                no_lateral_acceleration = a0.copy()
                no_lateral_acceleration[1] = 0.
                center_cap = describe(model_at_frame(*center_args)[1])[0]
                accel_cap = describe(model_at_frame(*args[:4], no_lateral_acceleration, *args[5:])[1])[0]
                plans = {}
                for key, qp in counterfactuals.items():
                    weight = .05 if key == "lower_a_damping_and_j_regularization" else None
                    command = target if actual["reason"] in ("unchanged", "directional_limit") else np.zeros(3)
                    solution = qp.solve(command, v0, a0, normals, caps, weight)
                    end_v, end_a = solution.sample(8)
                    plans[key] = dict(first_jerk=solution.jerk.tolist(), end_v_ref=end_v.tolist(),
                                      end_a_ref=end_a.tolist(), fallback=solution.diagnostic["fallback"],
                                      max_xi=solution.diagnostic["max_xi"])
                frames.append(dict(
                    time_s=tick / 240., physics_tick=tick, position=np.asarray(plant.pos[0]).tolist(),
                    v_actual=np.asarray(state.velocity_world).tolist(), v_ref_start=v0.tolist(),
                    a_ref_start=a0.tolist(), v_safe=logged["corrected"] if is_baseline else None,
                    recorded_reason=logged["reason"] if is_baseline else logged["sensor_status"],
                    old_p=old, aligned_p=aligned, actual_halfspace_model="old_p" if is_baseline else "aligned_p",
                    centered_scan_same_motion=center_cap, measured_scan_zero_lateral_a_ref=accel_cap,
                    counterfactual_plans=plans,
                ))
            return native(packet, state)

        env.controller.update = update
        return env

    _, z, trees, command, count = stage.targeted_cases()[3]
    result, _ = bind_trace(install)("Baseline" if is_baseline else "UK-QP-V0", .8,
                                    scene=stage.fixture("narrow", z, trees), tape=[command] * count)
    error = ff.max_difference(result[3], old_rows[:, 1:])
    if error > 1e-10 or len(frames) != len(old_log):
        raise RuntimeError(f"narrow replay does not reproduce {name} archived trace: {error}")
    for i, frame in enumerate(frames):
        ref = result[3][i * 8 + 7, 6:12]
        frame.update(v_ref_end=ref[:3].tolist(), a_ref_end=ref[3:].tolist())
        if not is_baseline:
            plan = frame["counterfactual_plans"]["archived_cost"]
            if plan["fallback"] or np.max(np.abs(ref - np.r_[plan["end_v_ref"], plan["end_a_ref"]])) > 1e-7:
                raise RuntimeError(f"frozen-state QP did not reproduce {name} at decision {i}")
    return dict(source_csv=str(historical), source_decisions=str(historical.with_name(f"{name}_narrow_decisions.json")),
                archived_trajectory_max_error=error, frames=frames), result[3]


def sample(rows, frames, tick):
    row = rows[tick - 1]
    return dict(position=row[:3].tolist(), v_actual=row[3:6].tolist(), v_ref=row[6:9].tolist(),
                a_ref=row[9:12].tolist(), v_applied=row[12:15].tolist(),
                held_decision_tick=frames[min(tick // 8, 59)]["physics_tick"])


def at_position(rows, frames, x):
    stop = next(i for i in range(START_TICK - 1, STOP_TICK) if rows[i, 0] >= x)
    before, after = rows[stop - 1], rows[stop]
    fraction = (x - before[0]) / (after[0] - before[0])
    interpolated = before + fraction * (after - before)
    seconds = (stop + fraction) * stage.DT
    decision = frames[min(int((seconds + 1e-12) * 15), 59)]
    cap = decision[decision["actual_halfspace_model"]]
    return dict(time_s=seconds, xy=interpolated[:2].tolist(), v_x_actual=float(interpolated[3]),
                v_x_ref=float(interpolated[6]), a_x_ref=float(interpolated[9]),
                vx_max=cap["vx_max"], vx_max_vy_zero=cap["vx_max_vy_zero"],
                v_safe=decision["v_safe"], held_decision_tick=decision["physics_tick"])


def run(parameters, c1):
    sources, traces = {}, {}
    for name in NAMES:
        sources[name], traces[name] = replay(name, parameters, c1)
    baseline, aligned = (traces[n] for n in NAMES)
    frames = [sources[n]["frames"] for n in NAMES]
    window = [{**{name: sample(traces[name], sources[name]["frames"], tick) for name in NAMES},
               "time_s": tick * stage.DT} for tick in range(START_TICK, STOP_TICK + 1)]
    x_min = max(baseline[START_TICK - 1, 0], aligned[START_TICK - 1, 0])
    x_max = min(baseline[-1, 0], aligned[-1, 0])
    points = np.arange(np.ceil(x_min / .025) * .025, x_max, .025)
    position_window = [dict(x_m=float(x), **{n: at_position(traces[n], sources[n]["frames"], x) for n in NAMES})
                       for x in points]
    late = [p for p in position_window if p["x_m"] >= .9]
    by_time = []
    for i in range(START_TICK, STOP_TICK, 24):
        j = min(STOP_TICK, i + 24)
        b, v = baseline[j - 1, 0] - baseline[i - 1, 0], aligned[j - 1, 0] - aligned[i - 1, 0]
        by_time.append(dict(from_s=i * stage.DT, to_s=j * stage.DT,
                            baseline_advance_m=float(b), aligned_advance_m=float(v), gap_added_m=float(b-v)))
    of_interest = frames[1][18:]
    damp_delta = [f["counterfactual_plans"]["lower_a_damping_only"]["end_v_ref"][0] - f["v_ref_end"][0]
                  for f in of_interest if f["position"][0] >= .9]
    both_delta = [f["counterfactual_plans"]["lower_a_damping_and_j_regularization"]["end_v_ref"][0] - f["v_ref_end"][0]
                  for f in of_interest if f["position"][0] >= .9]
    throat = [f for f in of_interest if .9 <= f["position"][0] <= 1.02]
    statistics = dict(
        position_gap_at_1_2_m=float(baseline[START_TICK-1, 0] - aligned[START_TICK-1, 0]),
        position_gap_at_4_m=float(baseline[-1, 0] - aligned[-1, 0]),
        max_abs_y_m={n: float(np.max(np.abs(traces[n][START_TICK-1:, 1]))) for n in NAMES},
        # Same plant state, vary only the old/aligned c1 coefficient.
        c1_only_vx_max_delta_mps={n: {key: float(fn([
            f["aligned_p"]["vx_max"] - f["old_p"]["vx_max"] for f in sources[n]["frames"][18:]
        ])) for key, fn in (("mean", np.mean), ("min", np.min), ("max", np.max))} for n in NAMES},
        after_x_0_9_same_position={n: {
            key: float(np.mean([point[n][key] for point in late]))
            for key in ("vx_max", "vx_max_vy_zero", "v_x_actual", "v_x_ref", "a_x_ref")
        } for n in NAMES},
        after_x_0_9_same_position_baseline_v_safe_x=float(np.mean([p[NAMES[0]]["v_safe"][0] for p in late])),
        aligned_after_x_0_9_lower_damping_first_decision_mean_vx_delta_mps=float(np.mean(damp_delta)),
        aligned_after_x_0_9_lower_damping_and_j_first_decision_mean_vx_delta_mps=float(np.mean(both_delta)),
        aligned_throat_vx_cap_counterfactuals={
            "samples": len(throat), "x_range_m": [.9, 1.02],
            "measured_mean_mps": float(np.mean([f["aligned_p"]["vx_max"] for f in throat])),
            "recast_at_centerline_mean_mps": float(np.mean([f["centered_scan_same_motion"]["vx_max"] for f in throat])),
            "remove_lateral_reference_acceleration_mean_mps": float(np.mean([
                f["measured_scan_zero_lateral_a_ref"]["vx_max"] for f in throat
            ])),
        },
    )
    for source in sources.values():
        source["frames"] = source["frames"][18:]
    report = dict(ticket="UK-QP-v2.1", status="complete", interval_s=[1.2, 4.],
                  samples_120hz=len(window), decisions_per_arm=42, **statistics,
                  methods=dict(vx_max="Maximize +X over the XY speed disk and exact raw old-P world halfspaces; "
                                      "vertical rows admit vz=0. Also solve with vy=0.",
                               archived_replay="Archived Baseline contains full rows; V2-Aligned stores M only. "
                                               "Both traces were replayed and measured before the decision using the original LiDAR cache, "
                                               "and V2 M and end v/a were checked against the archive.",
                               position_matching="Interpolate each first crossing at the same x, holding the preceding 15 Hz cap.",
                               throat_counterfactuals="Recast a separate diagnostic scan at y=0 keeping x, z, yaw and motion; "
                                                      "or keep the measured scan and zero the reference's lateral acceleration. "
                                                      "Neither counterfactual alters the replay plant or runtime safety model.",
                               cost="Change only acceleration cost, or acceleration plus jerk, on identical V2-Aligned state and halfspaces. "
                                    "These one-decision counterfactuals do not identify the full closed-loop effect."),
                  per_decision=sources, per_tick_by_time=window, matched_position=position_window, time_gap_ledger=by_time)
    stage.save(HERE / "narrow_gap_diagnosis.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    for key in ("rv1", "parent", "model", "gate"):
        parser.add_argument("--" + key, type=Path, required=True)
    stage.initialize(parser.parse_args())
    historical = stage.load(OLD / "summary_report.json")
    variant = historical["variants"]["V2-Aligned"]
    report = run(Parameters(**variant["parameters"]), variant["horizontal_c1"])
    print("Narrow replay verified. Final gap:", report["position_gap_at_4_m"], flush=True)


if __name__ == "__main__":
    main()
