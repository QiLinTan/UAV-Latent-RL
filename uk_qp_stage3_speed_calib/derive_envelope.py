"""Fit empirical stops and invert the two delay-specific distance envelopes."""

import json
from math import sqrt, tan, pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
UK, FF, NO_FF = "UK-QP-V2.2", "Baseline-FF-0.8", "Baseline-noFF"
ARMS = (UK, FF, NO_FF)
AXES = ("X", "Z+", "Z-")
R_SAFE = .162
DELAY = {"A": .0784, "B": .0684}
DISTANCES = (.3, .5, .8, 1., 1.4, 2., 3., 5.)
RANGES = {"near": 1.4, "far": 4.}
ETAS = (.65, .75)
TURN_SPACE = (1., 1.2)


def save(name, data):
    path = HERE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def speed_cmd(row):
    return float(np.linalg.norm(row["command_world_mps"]))


def quality(row):
    w, b = row.get("warmup", {}), row.get("brake", {})
    flags = dict(
        completed=row["status"] == "tape_complete" and row["observed_samples_complete"],
        steady_error=w.get("steady_mean_speed_error_mps", float("inf")) <= .1,
        rebound=b.get("maximum_reverse_mps", float("inf")) <= .03,
        no_persistent_force_or_allocation_saturation=(
            row["worst_consecutive_saturation_s"] <= .20
            and max(w.get("steady_saturation", {}).get(k, 1.) for k in ("force_limited", "allocation_saturated")) <= .05
        ),
        stopped_within_window=b.get("stop_008", {}).get("persistent_s") is not None,
        solver_fallback_or_packet_rejection=row["fallback_or_rejection_count"] == 0,
    )
    return dict(passed=all(flags.values()), gates=flags, failed=[k for k, v in flags.items() if not v])


def fit_stop(rows):
    # The independent variable is realized directional entry velocity.
    eligible = [r for r in rows if r.get("brake", {}).get("stop_008", {}).get("persistent_s") is not None
                and r["status"] == "tape_complete" and r["observed_samples_complete"]]
    if len(eligible) < 3:
        raise RuntimeError("not enough completed stop traces for a quadratic fit")
    x = np.array([r["brake"]["entry_actual_axis_mps"] for r in eligible])
    y = np.array([r["brake"]["stopping_distance_m"] for r in eligible])
    c2, c1, c0 = (float(a) for a in np.polyfit(x, y, 2))
    residual = y - ((c2 * x + c1) * x + c0)
    if np.min(2 * c2 * x + c1) <= 0:
        raise RuntimeError("fitted stopping distance is nonmonotone on the observed interval")
    return dict(c2=c2, c1=c1, c0=c0, actual_speed_fit_range_mps=[float(x.min()), float(x.max())],
                r2=float(1. - np.sum(residual**2) / np.sum((y - y.mean())**2)),
                max_abs_residual_m=float(abs(residual).max()),
                max_underprediction_m=float(np.max(residual, initial=0.)),
                sample_count=len(x), excluded_commands_mps=[speed_cmd(r) for r in rows if r not in eligible],
                samples=[dict(command_mps=speed_cmd(row), achieved_entry_mps=float(x[i]),
                              d_stop_m=float(y[i]), measured_minus_fit_m=float(residual[i]))
                         for i, row in enumerate(eligible)])


def requirement(fit, tau, speed):
    return R_SAFE + ((fit["c2"] * speed + fit["c1"] + tau) * speed + fit["c0"])


def invert(fit, tau, clearance):
    a, b = fit["c2"], fit["c1"] + tau
    gap = clearance - R_SAFE - fit["c0"]
    if gap <= 0.:
        return 0.
    if abs(a) < 1e-12:
        return gap / b if b > 0. else None
    disc = b * b + 4. * a * gap
    if disc < 0. or b + sqrt(max(0., disc)) <= 0.:
        return None
    speed = 2. * gap / (b + sqrt(disc))
    if abs(requirement(fit, tau, speed) - clearance) > 1e-9:
        raise RuntimeError("analytical inverse failed its forward residual check")
    return float(speed)


def position_of_root(root, fit):
    if root is None:
        return "no positive rising-branch root"
    low, high = fit["actual_speed_fit_range_mps"]
    return ("below measured range" if root < low else "above measured range" if root > high else "within measured range")


def quality_ceiling(rows):
    tests = [dict(command_mps=speed_cmd(r), actual_entry_mps=r.get("brake", {}).get("entry_actual_axis_mps"),
                  **quality(r)) for r in rows]
    contiguous = []
    for t in tests:
        if not t["passed"]:
            break
        contiguous.append(t)
    # Use the greatest passing tier in the uninterrupted measured prefix.
    return dict(command_ceiling_mps=contiguous[-1]["command_mps"] if contiguous else 0.,
                tested=tests, passed_prefix_length=len(contiguous),
                higher_isolated_passes_mps=[t["command_mps"] for t in tests[len(contiguous):] if t["passed"]])


def turning_limit(rows, limit):
    samples = [(speed_cmd(r), r.get("turn", {}).get("turn_radius_x_m")) for r in rows]
    passed = []
    first_failure = None
    for entry in samples:
        if entry[1] is None or entry[1] > limit:
            first_failure = entry
            break
        passed.append(entry)
    last = passed[-1] if passed else None
    interpolated = None
    if last and first_failure and first_failure[1] is not None:
        x0, y0 = last
        x1, y1 = first_failure
        interpolated = float(x0 + (limit - y0) * (x1 - x0) / (y1 - y0))
    used = interpolated if interpolated is not None else last[0] if last else 0.
    return dict(max_forward_inertia_m=limit, last_passing_measured_command_mps=last[0] if last else None,
                first_failing_command_mps=first_failure[0] if first_failure else None,
                interpolated_crossing_mps=interpolated, combined_cap_input_mps=used,
                right_censored=first_failure is None, samples=[dict(command_mps=x, radius_m=y) for x, y in samples])


def arm_model(rows):
    brake = {axis: sorted([r for r in rows if r["suite"] == axis and r["mode"] == "brake"], key=speed_cmd)
             for axis in AXES}
    turns = sorted([r for r in rows if r["suite"] == "X" and r["mode"] == "turn"], key=speed_cmd)
    fits = {axis: fit_stop(tests) for axis, tests in brake.items()}
    quality_cap = {axis: quality_ceiling(tests) for axis, tests in brake.items()}
    turning = {str(r): turning_limit(turns, r) for r in TURN_SPACE}
    cutoffs = {delay: {region: {axis: {
        "actual_speed_root_mps": invert(fits[axis], tau, radius),
        "root_scope": position_of_root(invert(fits[axis], tau, radius), fits[axis]),
    } for axis in AXES} for region, radius in RANGES.items()} for delay, tau in DELAY.items()}
    limits = {}
    for delay, cuts in cutoffs.items():
        limits[delay] = {}
        for region, boundaries in cuts.items():
            limits[delay][region] = {}
            for turning_radius, turn in turning.items():
                velocity_caps = {axis: min(quality_cap[axis]["command_ceiling_mps"],
                                           boundaries[axis]["actual_speed_root_mps"] or 0.)
                                 for axis in AXES}
                xy = min(velocity_caps["X"], turn["combined_cap_input_mps"])
                vertical = {}
                for eta in ETAS:
                    slope = eta * tan(pi / 6)
                    vertical[str(eta)] = dict(
                        v_xy_max_mps=xy, lidar_cap_at_v_xy_max_mps=slope*xy,
                        v_z_up_max_mps=min(velocity_caps["Z+"], slope*xy),
                        v_z_down_abs_max_mps=min(velocity_caps["Z-"], slope*xy),
                        fov_slope=slope, up_axis_ceiling_mps=velocity_caps["Z+"],
                        down_axis_ceiling_mps=velocity_caps["Z-"])
                limits[delay][region][turning_radius] = vertical
    data = {delay: [{**{axis: {
        "physical_inverse_mps": invert(fits[axis], tau, distance),
        "root_scope": position_of_root(invert(fits[axis], tau, distance), fits[axis]),
    } for axis in AXES}, "d_min_m": distance} for distance in DISTANCES] for delay, tau in DELAY.items()}
    for cells in data.values():
        for cell in cells:
            vx = cell["X"]["physical_inverse_mps"]
            cell["horizontal_candidate_caps_by_turn_space_mps"] = {
                space: (min(vx, quality_cap["X"]["command_ceiling_mps"], bound["combined_cap_input_mps"])
                        if cell["X"]["root_scope"] != "below measured range" and vx is not None else None)
                for space, bound in turning.items()
            }
    mixed = []
    for row in rows:
        if row["suite"] == "3D":
            x, _, z = row["command_world_mps"]
            mixed.append(dict(command_world_mps=row["command_world_mps"], **quality(row),
                              geometric_etas_passed=[eta for eta in ETAS if abs(z) <= eta*tan(pi/6)*x]))
    return dict(braking_fits=fits, redline1_quality=quality_cap, redline2_clearance_roots=cutoffs,
                redline3_turning=turning, redline4_joint_envelope=limits, inverse_lookup=data, sampled_3d_quality=mixed)


def difference(left, right):
    return None if left is None or right is None else left - right


def compare_inverse(models):
    comparison = {}
    for delay in DELAY:
        comparison[delay] = []
        for cells in zip(*(models[arm]["inverse_lookup"][delay] for arm in ARMS), strict=True):
            by_axis = {}
            for axis in AXES:
                values = {arm: cell[axis]["physical_inverse_mps"] for arm, cell in zip(ARMS, cells)}
                by_axis[axis] = dict(physical_inverse_mps=values, UK_minus_FF_mps=difference(values[UK], values[FF]),
                                     UK_minus_noFF_mps=difference(values[UK], values[NO_FF]),
                                     scopes={arm: cell[axis]["root_scope"] for arm, cell in zip(ARMS, cells)})
            comparison[delay].append(dict(d_min_m=cells[0]["d_min_m"], **by_axis))
    return comparison


def main():
    summary = json.loads((HERE / "summary_report.json").read_text(encoding="utf-8"))
    models = {arm: arm_model([r for r in summary["runs"] if r["arm"] == arm]) for arm in ARMS}
    result = dict(
        ticket="UK-QP-Stage3-SpeedCalib", status="complete", r_safe_m=R_SAFE, tau_delay_s=DELAY,
        physical_requirement="d_req = 0.162 + tau_d*v + c2*v^2 + c1*v + c0",
        inverse_formula="2*(d_min-0.162-c0)/(c1+tau_d+sqrt((c1+tau_d)^2+4*c2*(d_min-0.162-c0))) on rising branch. "
                        "Return zero if clearance is at or below the fitted zero-speed distance; retain extrapolation flags.",
        speed_fit_basis="Directional measured speed at the brake switch, not the command tier; valid stops complete within the window.",
        quality_rule="Mean vector steady velocity error <=0.10, rebound <=0.03, completed and continuously stopped in window. "
                     "Steady force/allocation saturation <=5%, and any continuous force/allocation saturation <=0.20 s. "
                     "Use the contiguous passing prefix of command tiers.",
        turning_rule="Maximum +X displacement until three consecutive turn samples within 15 degrees; "
                     "interpolate first passing/failing adjacent tiers when bracketed and cap at tested maximum otherwise.",
        joint_rule="X ceiling is the minimum of the command-quality, physical-clearance and turning limits. "
                   "Vertical up/down each intersect their independent quality and clearance caps with eta*tan(30 degrees)*Vxy. "
                   "This is an empirical candidate envelope for empty-field data.",
        scopes=dict(A="MSGP 15 Hz wait plus T1 P99", B="pure control 15 Hz wait plus UK-QP",
                    fit_scope="One deterministic empty-field seed. Distance lookup extrapolations are not validated motion limits."),
        models=models, comparative_inverse_lookup=compare_inverse(models))
    save("envelope_derivation.json", result)
    summary.update(status="complete", derivation_file="envelope_derivation.json",
                   redline_recommendations=models[UK]["redline4_joint_envelope"])
    save("summary_report.json", summary)
    print("Completed empirical fits and both analytical envelopes.", flush=True)


if __name__ == "__main__":
    main()
