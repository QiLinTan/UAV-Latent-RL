"""Reuse the sealed world-velocity, scan and feedforward interfaces."""

from time import perf_counter_ns

import numpy as np

import run_stage1 as stage
from diagnose_narrow import bind_trace
from execution import V2Execution
from integration import directional_model, urgency
from uk_qp_layer import SUBSTEPS
from uk_qp_v2_1_layer import V21Planner, channel_frame
from vc_rg_async_td3.generator import Reference


class V21Execution(V2Execution):
    def __init__(self, env, model, variant):
        self.env = env
        self.lower = env.controller
        self.layer = V21Planner(variant.parameters)
        self.halfspaces = directional_model(model, variant.horizontal_c1)
        self.elastic = variant.elastic
        self.records = []
        self.reset_reference()

    def update(self, packet, state):
        tick = self.tick
        if packet is not None:
            began = perf_counter_ns()
            self.packet = packet
            target = np.asarray(packet.velocity_world)
            plant = self.env.base_env
            scan = self.env.lidar.cache
            radius, half_height = plant.COLLISION_R, plant.COLLISION_H / 2
            _, diagnostics = self.halfspaces(target, plant.pos[0], state.velocity_world, self.velocity,
                                            self.acceleration, scan, plant.physics_ticks / 240., radius, half_height)
            rows = diagnostics["constraints"]
            normals = np.asarray([row["direction"] for row in rows]).reshape(-1, 3)
            caps = np.asarray([row["cap"] for row in rows])
            reason = diagnostics["reason"]
            full_stop = reason not in ("unchanged", "directional_limit")
            weight = u_kin = u_clear = None
            if self.elastic:
                if full_stop:
                    u_kin, u_clear = 1., 1.
                else:
                    u_kin, u_clear = urgency(scan, plant.pos[0], target, state.velocity_world,
                                             self.velocity, self.acceleration, radius, half_height,
                                             self.halfspaces.__self__)
                near = max(u_kin, u_clear)
                weight = .12 * (1. - near) + .04 * near
            frame = None if full_stop else channel_frame(target, rows)
            self.plan = self.layer.solve(np.zeros(3) if full_stop else target, self.velocity,
                                         self.acceleration, normals, caps, weight, frame)
            self.substep = 0
            self.records.append(dict(self.plan.diagnostic, physics_tick=plant.physics_ticks, sensor_status=reason,
                                     safety_stop_target=full_stop, u_kin=u_kin, u_clear=u_clear,
                                     bilateral_lateral_damping=frame is not None,
                                     decision_wall_ms=(perf_counter_ns() - began) / 1e6))
        if self.substep >= SUBSTEPS:
            raise RuntimeError("V2.1 requires one decision packet every eight lower ticks")
        self.substep += 1
        self.velocity, self.acceleration = self.plan.sample(self.substep)
        result = self.lower.update(stage.VelocityCommand(tick, tick, self.velocity), state)
        self.last_reference = Reference(self.tick, self.packet.sequence_id, self.packet.accepted_at_lower_tick,
                                        self.packet.accepted_at_lower_tick, tuple(self.packet.velocity_world),
                                        True, tuple(self.velocity), tuple(self.acceleration))
        return result


def trace(variant, **kwargs):
    def construct(env, model, limits, arm):
        return V21Execution(env, model, variant)

    def install(env, arm, limits, model):
        if arm == "Baseline":
            return stage.install(env, arm, limits, model)
        if env.active:
            raise ValueError("install V2.1 before reset")
        env.controller = construct(env, model, limits, arm)
        return env

    return bind_trace(install, construct)("UK-QP-V0", .8, **kwargs)
