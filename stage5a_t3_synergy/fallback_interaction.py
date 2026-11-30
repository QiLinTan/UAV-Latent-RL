"""Keep the frozen capture for successful solves and record native braking fallbacks."""

import copy
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pybullet
import torch

from stage5_paths import BLACKBOX, DIFF, HERE, write
from experiments.direct_velocity_full_v1.contracts import VelocityCommand
from uk_qp_layer import Plan, SUBSTEPS, UnifiedQP, braking_jerk
from wired_td3 import decode_context, to_world
from wiring_environment import CPUInteraction, K, SCALE, check, empty_context, rotate_local


RECOVERY_STEP = 117099
EVENTS = HERE / "solver_fallback_events.jsonl"
RETRIES = HERE / "solver_retry_events.jsonl"
RECOVERY = HERE / f"recovery_frame_{RECOVERY_STEP}.json"


class NativeBraking(Exception):
    def __init__(self, plan):
        self.plan = plan


def finite_values(value):
    array = np.asarray(value)
    return [float(item) if math.isfinite(item) else None for item in array.flat]


def finite_scalar(value):
    return float(value) if value is not None and math.isfinite(value) else None


def project_braking(plan, qp):
    """Use the native first interval, then repeat its bounded braking law for three intervals."""
    knots = []
    for interval in range(qp.h):
        velocity, acceleration = plan.sample(SUBSTEPS)
        knots.append(velocity)
        if interval+1 < qp.h:
            jerk = braking_jerk(velocity, acceleration, qp.amax, qp.jmax)
            jerk = UnifiedQP.limit_roundoff(qp, acceleration, jerk)
            plan = Plan(velocity, acceleration, jerk, {})
    result = np.asarray(knots)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite native braking rollout")
    return result


def append_event(path, event):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def controller_roundoff(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(controller_roundoff(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(controller_roundoff(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return math.isfinite(right) and abs(left-right) <= 1e-12
    return left == right


def rigid_state(base):
    return dict(position=base.pos[0], quat=base.quat[0], velocity=base.vel[0], omega=base.ang_v[0])


def require_exact_rigid_state(base, data):
    for key, current in rigid_state(base).items():
        check(current.dtype == data[key].dtype and current.tobytes() == data[key].tobytes(),
              f"Checkpoint rigid-body {key} does not match bitwise")


class FallbackInteraction(CPUInteraction):
    def __init__(self, group, *, executor=None, events=EVENTS, recovery=RECOVERY,
                 retry_maxtime=False, retry_events=RETRIES, **kwargs):
        super().__init__(**kwargs)
        self.group, self.executor = group, executor
        self.events, self.recovery = events, recovery
        self.retry_maxtime, self.retry_events = retry_maxtime, retry_events
        self.native_solve = self.original_solve
        self.original_solve = self.solve_for_capture
        self.step_number = None
        self.diagnostic = None
        self.retry_diagnostic = None

    def apply_saved_controller(self, saved):
        controller = self.layer
        lower = controller.lower
        saved_lower = saved["lower"]
        check(controller.substep == saved["substep"] and controller.tick == saved_lower["tick"],
              "Checkpoint controller clock mismatch")
        lower.pi.integral = np.asarray(saved_lower["integral"], dtype=float)
        lower.adapter.restore(saved_lower["attitude"])
        command = saved_lower["command"]
        lower.command = VelocityCommand(**command) if command is not None else None
        controller.velocity = np.asarray(saved["velocity"], dtype=float)
        controller.acceleration = np.asarray(saved["acceleration"], dtype=float)

    def restore(self, data):
        controller = self.layer
        base = self.env.base_env
        original_snapshot = controller.snapshot

        def restore_saved_controller():
            saved, rebuilt = data["controller"], original_snapshot()
            if rebuilt == saved:
                return rebuilt
            check(controller_roundoff(saved, rebuilt), "Checkpoint controller drift exceeds reconstruction roundoff")
            require_exact_rigid_state(base, data)
            self.apply_saved_controller(saved)
            accepted_world = data["base"]["accepted_world"]
            check(np.allclose(base.accepted_world, accepted_world, atol=1e-12, rtol=0), "Checkpoint applied reference drift")
            base.accepted_world = accepted_world.copy()
            restored = original_snapshot()
            check(restored == saved, "Checkpoint controller values could not be restored exactly")
            return restored

        controller.snapshot = restore_saved_controller
        try:
            return super().restore(data)
        except RuntimeError as exc:
            if self.group != BLACKBOX or str(exc) != "physical reconstruction mismatch":
                raise
        finally:
            controller.snapshot = original_snapshot
        return self.restore_bullet_boundary(data)

    def restore_bullet_boundary(self, data):
        """Correct tape roundoff from the stored Bullet state at a complete decision boundary."""
        env, controller = self.env, self.layer
        base = env.base_env
        check(env.upper_tick == data["upper_tick"] and env.active == data["active"]
              and base.physics_ticks == data["base"]["physics_ticks"]
              and controller.substep == data["controller"]["substep"] == SUBSTEPS,
              "Cannot restore a Bullet snapshot outside its saved decision boundary")
        check(all(np.allclose(current, data[key], atol=1e-7, rtol=0) for key, current in rigid_state(base).items()),
              "Replay moved outside checkpoint roundoff before Bullet restore")
        with tempfile.TemporaryDirectory(dir=HERE / ".tmp") as temp:
            snapshot = Path(temp) / "checkpoint.bullet"
            snapshot.write_bytes(data["bullet_snapshot"])
            pybullet.restoreState(fileName=str(snapshot), physicsClientId=base.CLIENT)
        base._updateAndStoreKinematicInformation()
        require_exact_rigid_state(base, data)
        self.apply_saved_controller(data["controller"])
        check(controller.snapshot() == data["controller"], "Restored Bullet boundary has different controller state")
        for key, value in data["base"].items():
            setattr(base, key, copy.deepcopy(value))
        base._rng.bit_generator.state = data["base_rng"]
        env.lidar.cache_key = None
        observation = env._observation(base._computeObs())
        check(np.array_equal(env.lidar.cache.range_m, data["sensor_range"])
              and env.lidar.cache.timestamp_s == data["sensor_time_s"], "Restored Bullet boundary has different LiDAR scan")
        env.lidar.scan_count, env.lidar.batch_calls = data["sensor_scan_count"], data["sensor_batch_calls"]
        env.last_ticks = []
        return observation

    def solve_for_capture(self, target, v0, a0, normals, caps, weight):
        plan = self.native_solve(target, v0, a0, normals, caps, weight)
        if self.flags is None:
            return plan
        if self.retry_maxtime and plan.diagnostic["status"] == "MaxTime":
            first = plan.diagnostic
            self.retry_diagnostic = dict(group=self.group, step=self.step_number, M=len(caps), retry_count=1,
                                         packet_physics_tick=int(self.env.base_env.physics_ticks), initial_status="MaxTime",
                                         initial_clarabel_ms=finite_scalar(first["clarabel_ms"]),
                                         initial_qp_wall_ms=finite_scalar(first["elapsed_ms"]))
            plan = self.native_solve(target, v0, a0, normals, caps, weight)
            self.retry_diagnostic.update(final_status=plan.diagnostic["status"], fallback=bool(plan.diagnostic["fallback"]),
                                         retry_clarabel_ms=finite_scalar(plan.diagnostic["clarabel_ms"]),
                                         retry_qp_wall_ms=finite_scalar(plan.diagnostic["elapsed_ms"]))
        diagnostic = plan.diagnostic
        fallback = bool(diagnostic["fallback"])
        if fallback or (self.group == DIFF and self.step_number == RECOVERY_STEP):
            count = len(caps)
            template = self.layer.layer.templates.get(count)
            solver = template.solver if template is not None else None
            solution = solver.get_solution() if solver is not None else None
            info = solver.get_info() if solver is not None else None
            self.diagnostic = dict(
                group=self.group, step=self.step_number, status=diagnostic["status"], M=count,
                residual=finite_scalar(diagnostic["residual"]),
                clarabel_status=str(solution.status) if solution is not None else None,
                clarabel_solution_finite=bool(np.isfinite(solution.x).all()) if solution is not None else None,
                clarabel_residuals={key: finite_scalar(getattr(info, key, None)) for key in ("res_primal", "res_dual")},
                clarabel_iterations=diagnostic["iterations"],
                clarabel_solve_ms=finite_scalar(diagnostic["clarabel_ms"]),
                qp_wall_ms=finite_scalar(diagnostic["elapsed_ms"]),
                clarabel_reused_solver=bool(diagnostic["reused_solver"]),
                v_0=finite_values(v0), a_0=finite_values(a0), target=finite_values(target),
                halfspace_normals=[finite_values(normal) for normal in normals], halfspace_bounds=finite_values(caps),
                packet_physics_tick=int(self.env.base_env.physics_ticks),
                fallback_mode="native_braking_1_interval_plus_3_bounded_braking_intervals" if fallback else None,
                fallback=fallback, native_braking_jerk=finite_values(plan.jerk) if fallback else None,
                gpu_diff_v_H_finite=None,
                retry_count=int(self.retry_diagnostic is not None),
            )
        if fallback:
            # Let the archived solver complete, then route around its capture-only assertion.
            raise NativeBraking(plan)
        return plan

    def capture_solve(self, target, v0, a0, normals, caps, weight):
        try:
            return super().capture_solve(target, v0, a0, normals, caps, weight)
        except NativeBraking as fallback:
            plan = fallback.plan
        yaw, intended = self.flags
        count = len(caps)
        check(count <= K, f"CPU halfspaces {count} exceed frozen GPU width")
        allowed = np.array_equal(target, intended)
        check(allowed or np.array_equal(target, np.zeros(3)), "Unexpected modification of RL command")
        qp = self.layer.layer
        velocities = project_braking(plan, qp)
        terminal = velocities[-1]
        c, s = np.cos(yaw), np.sin(yaw)
        context = empty_context()
        context[:6] = np.r_[v0, a0]
        context[6:6 + K*3].reshape(K, 3)[:count] = normals
        context[6 + K*3:6 + K*4][:count] = caps
        context[6 + K*4:6 + K*5][:count] = 1
        rhs = caps + (1. - qp.steps[:, None]/qp.h) * np.maximum(normals @ v0 - caps, 0.)
        active = np.any(rhs - velocities @ normals.T <= 1e-7)
        context[-4:] = c, s, float(allowed), float(active)
        executed = (rotate_local(terminal, c, s) / SCALE).astype(np.float32)
        if not np.isfinite(context).all() or not np.isfinite(executed).all():
            raise FloatingPointError("Nonfinite native fallback replay capture")
        self.capture_pending = dict(context=context, u_exec=executed, terminal_world=terminal,
                                    used_target=np.array(target), raw_target=intended,
                                    cpu_solver_ms=plan.diagnostic["elapsed_ms"], fallback=True)
        self.diagnostic["braking_velocity_knots_world"] = velocities.tolist()
        self.fallbacks += 1
        return plan

    def record_diagnostic(self, raw, trace):
        event = self.diagnostic
        event["cpu_replay_v_H_world"] = trace["terminal_world"].tolist()
        event["cpu_replay_u_exec_norm"] = trace["u_exec"].tolist()
        event["first_interval_reference_world"] = self.layer.velocity.tolist()
        if self.executor is None:
            event["gpu_diagnostic"] = "not_run_blackbox"
            return
        with torch.inference_mode():
            raw_tensor = torch.as_tensor(raw, device="cuda").reshape(1, 3)
            context = torch.as_tensor(trace["context"], device="cuda").reshape(1, -1)
            result = self.executor.layer(to_world(raw_tensor, context), *decode_context(context))
            gpu_h = result.v_H[0].cpu().numpy()
        event.update(gpu_diagnostic="track_b_batch1_no_grad", gpu_diff_v_H_finite=bool(np.isfinite(gpu_h).all()),
                     gpu_diff_v_H_world=finite_values(gpu_h), gpu_safety_slack_max=finite_scalar(result.xi.max().item()),
                     gpu_speed_slack=finite_scalar(result.zeta.max().item()))
        if not event["gpu_diff_v_H_finite"]:
            raise FloatingPointError("Nonfinite GPU Diff-UKQP fallback diagnostic")
        event["gpu_vs_cpu_replay_v_H_l2_mps"] = float(np.linalg.norm(gpu_h-trace["terminal_world"]))

    def step(self, raw):
        self.diagnostic = None
        self.retry_diagnostic = None
        try:
            outcome = super().step(raw)
            _, reward, _, _, _, trace = outcome
            ticks = self.env.last_ticks
            if not np.isfinite(reward) or any(not np.isfinite([tick[key] for tick in ticks]).all()
                                             for key in ("position", "velocity", "rpy")):
                raise FloatingPointError("Nonfinite native simulation state")
            if self.diagnostic is not None:
                self.record_diagnostic(raw, trace)
            retry = self.retry_diagnostic
            trace["retry_count"] = int(retry is not None)
            if retry is not None:
                trace["cpu_solver_ms"] += retry["initial_qp_wall_ms"]
            return outcome
        except Exception as error:
            if self.diagnostic is not None:
                self.diagnostic["frame_error"] = str(error)
            if self.retry_diagnostic is not None:
                self.retry_diagnostic["frame_error"] = str(error)
            raise
        finally:
            if self.retry_diagnostic is not None:
                append_event(self.retry_events, self.retry_diagnostic)
                if self.retry_events == RETRIES:
                    retry = self.retry_diagnostic
                    print(f"{self.group} retry {self.step_number} | MaxTime -> {retry.get('final_status')} "
                          f"fallback={retry.get('fallback')}", flush=True)
            event = self.diagnostic
            if event is not None:
                if event["fallback"]:
                    append_event(self.events, event)
                    if self.events == EVENTS:
                        print(f"{self.group} fallback {self.step_number} | {event['status']} M={event['M']} "
                              f"residual={event['residual']} GPU finite={event['gpu_diff_v_H_finite']}", flush=True)
                if self.group == DIFF and self.step_number == RECOVERY_STEP:
                    write(self.recovery, event)
