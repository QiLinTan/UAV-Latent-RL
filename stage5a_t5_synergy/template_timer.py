"""Reset Clarabel instances in the offline training wrapper."""

import json
import os
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from uk_qp_v2_layer import Parameters, V2QP


HERE = Path(__file__).resolve().parent
RESET_INTERVAL = 5000
SELF_CHECK = HERE / "template_timer_selfcheck.jsonl"


def append_record(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


class TemplateTimer:
    def __init__(self, qp, solve, *, interval=RESET_INTERVAL, on_reset=None):
        self.qp = qp
        self.native = solve
        self.interval = interval
        self.on_reset = on_reset
        self.calls = self.since_clear = self.resets = 0

    def reset(self, reason, count=None):
        if count is None:
            discarded = sum(template.solver is not None for template in self.qp.templates.values())
            self.qp.templates.clear()
            self.since_clear = 0
        else:
            template = self.qp.templates[count]
            discarded = int(template.solver is not None)
            template.solver = None
        self.resets += 1
        if self.on_reset is not None:
            self.on_reset(dict(reason=reason, M=count, discarded_instances=discarded, solve_index=self.calls))

    def solve(self, target, v0, a0, normals, caps, weight=None, *, retry=False):
        if self.since_clear == self.interval:
            self.reset("periodic_5000")
        if retry and len(caps) in self.qp.templates:
            self.reset("maxtime_retry", len(caps))
        plan = self.native(target, v0, a0, normals, caps, weight)
        self.calls += 1
        self.since_clear += 1
        if retry and plan.diagnostic["reused_solver"]:
            raise RuntimeError("MaxTime retry used the stale Clarabel instance")
        return plan


def measured_trial(qp, solve, inputs):
    solutions, velocities, margins = [], [], []
    for _ in range(200):
        began = perf_counter_ns()
        plan = solve(*inputs)
        wall_ms = (perf_counter_ns()-began)/1e6
        if plan.diagnostic["fallback"]:
            raise RuntimeError(f"Self-check QP failed: {plan.diagnostic['status']}")
        solution = qp.templates[0].solver.get_solution()
        x = np.asarray(solution.x)
        solutions.append(x)
        terminal = plan.velocity + qp.steps[-1]/15 * plan.acceleration + qp.vel_map[-3:] @ x[:qp.nj]
        velocities.append(terminal)
        margins.append(wall_ms-plan.diagnostic["clarabel_ms"])
    return np.asarray(solutions), np.asarray(velocities), np.asarray(margins)


def self_check():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Timer self-check requires CUDA_VISIBLE_DEVICES=''")
    began = perf_counter()
    source = HERE.parent / "uk_qp_v2_2_decoupled/summary_report.json"
    params = Parameters(**json.loads(source.read_text(encoding="utf-8"))["freeze"]["parameters"])
    event = json.loads((HERE / "solver_fallback_events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert event["M"] == 0 and event["status"] == "MaxTime"
    inputs = (np.asarray(event["target"]), np.asarray(event["v_0"]), np.asarray(event["a_0"]),
              np.empty((0, 3)), np.empty(0), None)

    cached = V2QP(params)
    left, reused_v, reused_margin = measured_trial(cached, cached.solve, inputs)
    rebuilt = V2QP(params)
    # Exercise a real cache reset on every comparison after warm-up, independent of production cadence.
    guard = TemplateTimer(rebuilt, rebuilt.solve, interval=1)
    guard.solve(*inputs)
    right, rebuilt_v, rebuilt_margin = measured_trial(rebuilt, guard.solve, inputs)

    qp = V2QP(params)
    actual = TemplateTimer(qp, qp.solve)
    actual.solve(*inputs)
    cached_instance = qp.templates[0].solver
    actual.since_clear = RESET_INTERVAL - 1
    at_boundary = actual.solve(*inputs)
    assert at_boundary.diagnostic["reused_solver"] and actual.resets == 0
    after_boundary = actual.solve(*inputs)
    assert not after_boundary.diagnostic["reused_solver"] and actual.resets == 1 and actual.since_clear == 1
    retry_old_instance = qp.templates[0].solver
    retried = actual.solve(*inputs, retry=True)
    assert not retried.diagnostic["reused_solver"] and actual.resets == 2
    assert qp.templates[0].solver is not cached_instance and qp.templates[0].solver is not retry_old_instance

    cruise = (np.array([.4, .2, .02]), np.array([.4, .2, .02]), np.zeros(3), *inputs[3:])
    level_cached, level_reset = V2QP(params), V2QP(params)
    level_guard = TemplateTimer(level_reset, level_reset.solve, interval=1)
    level_guard.solve(*cruise)
    _, level_left, _ = measured_trial(level_cached, level_cached.solve, cruise)
    _, level_right, level_margin = measured_trial(level_reset, level_guard.solve, cruise)
    level_delta = float(np.linalg.norm(level_left-level_right, axis=1).max())
    fp32_left, fp32_right = reused_v.astype(np.float32), rebuilt_v.astype(np.float32)
    delta = float(np.linalg.norm(fp32_left-fp32_right, axis=1).max())
    elapsed = perf_counter()-began
    report = dict(passed=delta == level_delta == 0. and bool(np.all(rebuilt_margin > 0.) and
                                                           np.all(level_margin > 0.)) and elapsed < 5.,
                  original_case_step=event["step"], M=0, solves_per_arm=200, production_interval=RESET_INTERVAL,
                  self_check_interval=guard.interval, timer_resets_tested=guard.resets,
                  production_boundary_passed=True, fresh_retry_instance_passed=True,
                  reused_clarabel_below_wall_frames=int(np.count_nonzero(reused_margin > 0.)),
                  reset_clarabel_below_wall_frames=int(np.count_nonzero(rebuilt_margin > 0.)),
                  reset_min_wall_minus_clarabel_ms=float(rebuilt_margin.min()), solution_l2_max=delta,
                  solution_representation="v_H in the float32 training interface, unrounded",
                  constant_velocity_v_H_l2_max_fp64=level_delta,
                  constant_velocity_reset_clarabel_below_wall_frames=int(np.count_nonzero(level_margin > 0.)),
                  v_H_l2_max_fp64=float(np.linalg.norm(reused_v-rebuilt_v, axis=1).max()),
                  clarabel_primal_l2_max_fp64=float(np.linalg.norm(left-right, axis=1).max()),
                  elapsed_seconds=elapsed, training_transitions=0, evaluation_rollouts=0, cuda_visible_devices="")
    append_record(SELF_CHECK, report)
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise RuntimeError("Timer self-check failed")


if __name__ == "__main__":
    self_check()
