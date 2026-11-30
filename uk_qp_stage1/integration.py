"""Per-environment UK-QP adapter for the archived world-velocity interface."""

from types import FunctionType
from time import perf_counter_ns

import numpy as np

from experiments.direct_velocity_full_v1.contracts import VelocityCommand
from predictive_braking import PredictiveBraking, install_predictive
from vc_rg_async_td3.execution import install as install_fast_jerk
from vc_rg_async_td3.generator import Reference

from uk_qp_layer import SUBSTEPS, UnifiedQP


def collect_halfspaces(target, directions, caps):
    # The archived method has already assembled diagnostics with the exact rows.
    # Return its input to bypass only the old projection inside that method.
    return target, {"status": "collected"}


def directional_model(model_path, horizontal_c1):
    limiter = PredictiveBraking(model_path)
    if horizontal_c1 is not None:
        coefficients, margin = limiter.models["horizontal"]
        coefficients[1] = horizontal_c1
    # Reuse the complete archived geometry and branching per instance. The
    # original module globals stay intact for Baseline in the same process.
    method = PredictiveBraking.constrain
    return FunctionType(method.__code__, {**method.__globals__, "solve": collect_halfspaces}).__get__(limiter)


def urgency(scan, pos, target, actual, reference, acceleration, radius, half_height, limiter):
    """Apply continuous ray clearances to the jerk regularizer."""
    ranges = scan.range_m
    hits = (scan.scanned_mask & scan.hit_mask & np.isfinite(ranges) &
            (ranges >= scan.config.origin_offset_m - 1e-6) &
            (ranges <= scan.config.max_range_m + 1e-6))
    points = scan.origin_world + scan.directions_world[hits] * ranges[hits, None]
    delta = points - pos
    distance = np.linalg.norm(delta[:, :2], axis=1)
    ground = np.abs(points[:, 2]) <= 1e-4
    slab = half_height + limiter.lookahead * max(abs(x[2]) for x in (target, actual, reference))
    horizontal = ~ground & (abs(delta[:, 2]) <= slab) & (distance > 1e-10)
    groups = [("horizontal", np.c_[delta[horizontal, :2] / distance[horizontal, None],
                                  np.zeros(np.count_nonzero(horizontal))], distance[horizontal] - radius)]
    if ground.any():
        groups.append(("down", np.array([[0., 0., -1.]]), np.array([pos[2] - half_height])))

    u_kin = u_clear = 0.
    for axis, normals, clearance in groups:
        if not len(clearance):
            continue
        c, margin = limiter.models[axis]
        delay = limiter.lookahead
        speed = np.maximum(0., np.maximum(normals @ actual, normals @ reference))
        acc = np.maximum(0., normals @ acceleration)
        predicted = c[0] + (c[1] + delay) * speed + (c[2] + delay * (.5 * delay + c[1])) * acc
        u_kin = max(u_kin, float(np.max(predicted / (np.maximum(clearance - margin, 0.) + .05))))
        u_clear = max(u_clear, float(np.max(margin / (np.maximum(clearance, 0.) + .05))))
    return min(1., u_kin), min(1., u_clear)


class UnifiedExecution:
    def __init__(self, env, model_path, limits, variant, horizontal_c1=None):
        self.env = env
        self.lower = env.controller
        self.layer = UnifiedQP(limits.acceleration, limits.jerk, 1. if variant == "UK-QP-V0" else .35)
        self.halfspaces = directional_model(model_path, horizontal_c1)
        self.elastic = variant == "UK-QP-V3"
        self.records = []
        self.reset_reference()

    @property
    def tick(self):
        return self.lower.tick

    @property
    def pi(self):
        return self.lower.pi

    @property
    def adapter(self):
        return self.lower.adapter

    def reset_reference(self, reference=None):
        self.velocity = np.zeros(3) if reference is None else np.asarray(reference.velocity)
        self.acceleration = np.zeros(3) if reference is None else np.asarray(reference.acceleration)
        self.plan = self.packet = self.last_reference = None
        self.substep = SUBSTEPS

    def reset(self, state, lower_tick=0):
        self.lower.reset(state, lower_tick)
        self.reset_reference()
        self.records.clear()

    def finish_episode(self):
        self.lower.finish_episode()
        self.reset_reference()

    def update(self, packet, state):
        tick = self.tick
        if packet is not None:
            start = perf_counter_ns()
            self.packet = packet
            target = np.asarray(packet.velocity_world)
            plant = self.env.base_env
            scan = self.env.lidar.cache
            _, diagnostics = self.halfspaces(target, plant.pos[0], state.velocity_world,
                                            self.velocity, self.acceleration, scan, plant.physics_ticks / 240.,
                                            plant.COLLISION_R, plant.COLLISION_H / 2)
            rows = diagnostics["constraints"]
            normals = np.asarray([row["direction"] for row in rows]).reshape(-1, 3)
            caps = np.asarray([row["cap"] for row in rows])
            reason = diagnostics["reason"]
            full_stop = reason not in ("unchanged", "directional_limit")
            weight = .015
            u_kin = u_clear = None
            if self.elastic:
                if full_stop:
                    u_kin, u_clear = 1., 1.
                else:
                    u_kin, u_clear = urgency(scan, plant.pos[0], target, state.velocity_world,
                                             self.velocity, self.acceleration, plant.COLLISION_R,
                                             plant.COLLISION_H / 2, self.halfspaces.__self__)
                weight = .06 * (1. - max(u_kin, u_clear)) + .005 * max(u_kin, u_clear)
            self.plan = self.layer.solve(np.zeros(3) if full_stop else target, self.velocity,
                                         self.acceleration, normals, caps, weight)
            self.substep = 0
            self.records.append(dict(self.plan.diagnostic, physics_tick=plant.physics_ticks,
                                     sensor_status=reason, safety_stop_target=full_stop,
                                     u_kin=u_kin, u_clear=u_clear,
                                     decision_wall_ms=(perf_counter_ns() - start) / 1e6))
        if self.substep >= SUBSTEPS:
            raise RuntimeError("UK-QP requires one decision packet every eight lower ticks")
        self.substep += 1
        self.velocity, self.acceleration = self.plan.sample(self.substep)
        result = self.lower.update(VelocityCommand(tick, tick, self.velocity), state)
        self.last_reference = Reference(self.tick, self.packet.sequence_id, self.packet.accepted_at_lower_tick,
                                        self.packet.accepted_at_lower_tick, tuple(self.packet.velocity_world),
                                        True, tuple(self.velocity), tuple(self.acceleration))
        return result


def install(env, variant, limits, model_path, horizontal_c1=None):
    if variant in ("Baseline", "No-P"):
        return install_predictive(install_fast_jerk(env, "jerk_limited", limits),
                                  PredictiveBraking(model_path), predictive_braking_enabled=variant == "Baseline")
    if env.active:
        raise ValueError("install UK-QP before reset")
    env.controller = UnifiedExecution(env, model_path, limits, variant, horizontal_c1)
    return env
