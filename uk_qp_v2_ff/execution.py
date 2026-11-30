"""Hold the same Stage 1 environment, LiDAR and 120 Hz feedforward seam."""

from dataclasses import dataclass
from time import perf_counter_ns
from types import FunctionType, SimpleNamespace

import numpy as np

import run_ff as ff
import run_stage1 as stage
from integration import UnifiedExecution, directional_model, urgency
from uk_qp_layer import SUBSTEPS
from uk_qp_v2_layer import Parameters, V2QP
from vc_rg_async_td3.generator import Reference


@dataclass(frozen=True)
class Variant:
    parameters: Parameters
    horizontal_c1: float | None = None
    elastic: bool = False


class V2Execution(UnifiedExecution):
    def __init__(self, env, model, variant):
        self.env = env
        self.lower = env.controller
        self.layer = V2QP(variant.parameters)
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
                weight = .30 * (1. - near) + .06 * near
            self.plan = self.layer.solve(np.zeros(3) if full_stop else target, self.velocity,
                                         self.acceleration, normals, caps, weight)
            self.substep = 0
            self.records.append(dict(self.plan.diagnostic, physics_tick=plant.physics_ticks, sensor_status=reason,
                                     safety_stop_target=full_stop, u_kin=u_kin, u_clear=u_clear,
                                     decision_wall_ms=(perf_counter_ns() - began) / 1e6))
        if self.substep >= SUBSTEPS:
            raise RuntimeError("UK-QP v2 requires one decision packet every eight lower ticks")
        self.substep += 1
        self.velocity, self.acceleration = self.plan.sample(self.substep)
        result = self.lower.update(stage.VelocityCommand(tick, tick, self.velocity), state)
        self.last_reference = Reference(self.tick, self.packet.sequence_id, self.packet.accepted_at_lower_tick,
                                        self.packet.accepted_at_lower_tick, tuple(self.packet.velocity_world),
                                        True, tuple(self.velocity), tuple(self.acceleration))
        return result


def trace(variant, **kwargs):
    """Bind the previous trace harness to this instance's execution constructor."""
    def construct(env, model, limits, arm):
        return V2Execution(env, model, variant)

    def install(env, arm, limits, model):
        if arm == "Baseline":
            return stage.install(env, arm, limits, model)
        if env.active:
            raise ValueError("install UK-QP v2 before reset")
        env.controller = construct(env, model, limits, arm)
        return env

    # Isolate the archived harness's two construction seams per run. This
    # leaves its plant, PM command tape, and exact same-tick FF checks intact.
    seams = SimpleNamespace(**(vars(stage) | {"install": install, "UnifiedExecution": construct}))
    archived = ff.trace
    bound = FunctionType(archived.__code__, archived.__globals__ | {"stage": seams},
                         archived.__name__, archived.__defaults__)
    bound.__kwdefaults__ = archived.__kwdefaults__
    return bound("UK-QP-V0", .8, **kwargs)
