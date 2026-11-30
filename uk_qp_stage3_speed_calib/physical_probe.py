"""Empty-field calibration through the original 15/120/240 Hz execution path."""

from dataclasses import replace
from types import FunctionType

import numpy as np

from execution import V2Execution, Variant
from experiments.direct_velocity_full_v1.contracts import VelocityCommand
from experiments.direct_velocity_full_v1.envs.direct_velocity_full import DirectVelocityFullEnv
from experiments.rv1_range_cnn.environment import RangeImageEnv, plant_kwargs
from feedforward import attach
from uk_qp_v2_layer import Parameters, V2QP
from vc_rg_async_td3.execution import install as install_reference


UK = "UK-QP-V2.2"
FF = "Baseline-FF-0.8"
NO_FF = "Baseline-noFF"
ARMS = (UK, FF, NO_FF)
PARAMETERS = Parameters(4, 2.2, 12., .08)
C1 = .5448263735508714
TICK = 1 / 120
STATUS = ("force_limited", "tilt_limited", "total_force_limited", "vertical_force_limited",
          "allocation_saturated", "min_vertical_force_limited", "max_vertical_force_limited",
          "low_pwm_saturated", "high_pwm_saturated", "rpm_limited")


def with_envelope(method, xy, z, qp):
    bound = FunctionType(method.__code__, method.__globals__ | {"XY_MAX": xy, "Z_MAX": z},
                         method.__name__, method.__defaults__)
    return bound.__get__(qp)


def stop_reason(plant, state, *, collision=None):
    if plant._checkCollision() if collision is None else bool(collision):
        return "collision"
    if abs(state[7]) > .65 or abs(state[8]) > .65:
        return "attitude_bound"
    if plant.step_counter / plant.PYB_FREQ > plant.EPISODE_LEN_SEC:
        return "timeout"
    return "running"


class PhysicalProbe:
    def __init__(self, arm, command, z, limits, model, *, x=0., history_anchor=False):
        self.arm, self.model = arm, model
        self.xy = max(.8, 1.5 * np.linalg.norm(command[:2]))
        self.z = max(.3, 1.5 * abs(command[2]))
        self.limits = replace(limits, xy=self.xy, z=self.z)
        kwargs = plant_kwargs()
        kwargs.update(initial_xyzs=np.array([[x, 0., z]]), target_pos=[3.5, 0., z], episode_len_sec=20.)
        self.env = RangeImageEnv(plant_kwargs=kwargs)
        self.plant = self.env.base_env
        self.plant._classifyDoneReason = lambda state, *, collision=None: stop_reason(
            self.plant, state, collision=collision
        )
        self.lower = self.env.controller
        self.lower.spec = replace(self.lower.spec, max_xy_mps=self.xy, max_z_mps=self.z)
        self.command = np.zeros(3)
        self.records = []
        self.pending = []
        self.termination = None
        self.install(NO_FF if history_anchor else arm)
        native_lower = self.lower.update
        native_plant = self.plant.step

        def lower_update(packet, state):
            rpm, diag = native_lower(packet, state)
            self.telemetry = diag
            return rpm, diag

        def plant_step(motor):
            result = native_plant(motor)
            reference = self.env.controller.last_reference
            telemetry = self.telemetry
            ff_sample = telemetry.get("ff_reference_acceleration")
            if self.current_arm != NO_FF and not np.array_equal(ff_sample, reference.acceleration):
                raise RuntimeError("120 Hz feedforward sample is out of phase")
            force = telemetry["force_limited_n"]
            maximum = self.lower.model.max_force_n * self.lower.spec.max_force_fraction
            minimum_z = self.lower.model.weight_n * self.lower.spec.min_vertical_weight_fraction
            commanded_tilt = np.arctan2(np.linalg.norm(force[:2]), force[2])
            if np.linalg.norm(force) > maximum + 1e-12 or commanded_tilt > self.lower.spec.max_tilt_rad + 1e-12:
                raise RuntimeError("physical force constraint bypassed")
            raw_z = telemetry["force_raw_n"][2]
            pwm = telemetry["pwm_raw"]
            flags = [int(telemetry[key]) for key in STATUS[:5]] + [
                int(raw_z < minimum_z), int(raw_z > maximum),
                int(np.any(pwm < self.lower.model.min_pwm)), int(np.any(pwm > self.lower.model.max_pwm)),
                int(np.any(telemetry["physical_rpm_saturation_mask"])),
            ]
            quat = self.plant.quat[0]
            body_tilt = np.arccos(np.clip(1. - 2. * (quat[0]**2 + quat[1]**2), -1., 1.))
            self.pending.append((*self.plant.pos[0], *self.plant.vel[0], *reference.velocity,
                                 *reference.acceleration, *telemetry["command_applied_world"], *self.command,
                                 *self.plant.ang_v[0], body_tilt, float(np.linalg.norm(force)),
                                 telemetry["collective_requested_n"], *flags))
            return result

        self.lower.update = lower_update
        self.plant.step = plant_step
        self.env.reset(seed=0)
        if not np.allclose(self.plant.pos[0], [x, 0., z], atol=1e-9) or np.linalg.norm(self.plant.vel[0]) > 1e-10:
            raise RuntimeError(f"requested initial hover state changed: {self.plant.pos[0]}")

    def install(self, arm, inherited=None):
        self.env.controller = self.lower
        if arm == UK:
            execution = V2Execution(self.env, self.model, Variant(PARAMETERS, C1, elastic=False))
            planner = execution.layer
            planner.compile = with_envelope(V2QP.compile, self.xy, self.z, planner)
            planner.solve = with_envelope(V2QP.solve, self.xy, self.z, planner)
            # No obstacles and no navigation height planes in the physical probe.
            execution.halfspaces = lambda target, *args: (target, {"reason": "unchanged", "constraints": []})
            if inherited is not None:
                execution.reset_reference(inherited)
            self.env.controller = execution
        else:
            install_reference(self.env, "jerk_limited", self.limits)
        self.current_arm = arm
        attach(self.env.controller, 0. if arm == NO_FF else .8)
        native = self.env.controller.update

        def update(packet, state):
            if packet is not None:
                packet = VelocityCommand(packet.sequence_id, packet.accepted_at_lower_tick, self.command)
            return native(packet, state)

        self.env.controller.update = update

    def segment(self, velocity, decisions):
        self.command = np.asarray(velocity, dtype=float)
        if not self.limits.contains(self.command):
            raise ValueError("requested probe exceeds its test envelope")
        for _ in range(decisions):
            if self.termination is not None:
                break
            self.pending.clear()
            before = self.plant.physics_ticks
            # The native scheduler ignores the dummy action at the packet tap.
            _, _, done, truncated, info = DirectVelocityFullEnv.step(self.env, np.zeros(3))
            if self.plant.physics_ticks - before != 2 * len(self.pending):
                raise RuntimeError("physics/control clock changed")
            self.records.extend(self.pending)
            if done or truncated:
                self.termination = info["done_reason"]

    def close(self):
        self.env.close()

    def raw(self):
        values = np.asarray(self.records)
        if self.arm == UK:
            fallback = sum(r["fallback"] for r in self.env.controller.records)
        else:
            fallback = sum(self.env.controller.rg.rejections.values())
        return values, fallback
