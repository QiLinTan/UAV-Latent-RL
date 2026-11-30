"""Change only the legacy halfspace acceleration input of the frozen v2 layer."""

from dataclasses import dataclass

import numpy as np

import run_stage1 as stage
from diagnose_narrow import bind_trace
from execution import V2Execution, Variant
from uk_qp_layer import Plan
from uk_qp_v2_1_layer import channel_frame
from uk_qp_v2_layer import Parameters, V2QP


@dataclass(frozen=True)
class Configuration:
    parameters: Parameters
    horizontal_c1: float
    mode: str
    lateral_damping: bool


def acceleration_for_p(mode, target, reference, acceleration):
    if mode == "Full":
        return np.zeros(3)
    if mode != "Lat":
        raise ValueError("expected Full or Lat decoupling")
    horizontal = target[:2]
    speed = np.linalg.norm(horizontal)
    if speed <= .05:
        horizontal = reference[:2]
        speed = np.linalg.norm(horizontal)
    result = np.array([0., 0., acceleration[2]])
    if speed > .05:
        heading = horizontal / speed
        result[:2] = (acceleration[:2] @ heading) * heading
    return result


class BilateralDamping:
    def __init__(self, nominal, parameters):
        self.nominal = nominal
        self.damped = V2QP(parameters)
        # Keep the archived v2 costs, adding only the archived V2.1 lateral
        # penalty in the instantaneous command-aligned horizontal frame.
        qp = self.damped
        qp.weights_a[1::3] += .08 * (.8 / parameters.a_eff)**2
        qp.grad_a = qp.acc_map.T * qp.weights_a
        qp.hessian = qp.grad_v @ qp.vel_map + qp.grad_a @ qp.acc_map
        self.frame = None

    def solve(self, target, velocity, acceleration, normals, caps, weight):
        if self.frame is None:
            return self.nominal.solve(target, velocity, acceleration, normals, caps, weight)
        frame = self.frame
        plan = self.damped.solve(target @ frame, velocity @ frame, acceleration @ frame,
                                 normals @ frame, caps, weight)
        return Plan(frame @ plan.velocity, frame @ plan.acceleration, frame @ plan.jerk, plan.diagnostic)


class DecoupledExecution(V2Execution):
    def __init__(self, env, model, config):
        super().__init__(env, model, Variant(config.parameters, config.horizontal_c1, elastic=False))
        self.mode = config.mode
        self.legacy_halfspaces = self.halfspaces
        self.halfspaces = self.decoupled_halfspaces
        self.bilateral = BilateralDamping(self.layer, config.parameters) if config.lateral_damping else None
        if self.bilateral is not None:
            self.layer = self.bilateral

    def decoupled_halfspaces(self, target, position, actual, reference, acceleration, scan, now, radius, half_height):
        effective = acceleration_for_p(self.mode, target, reference, acceleration)
        result, diagnostic = self.legacy_halfspaces(target, position, actual, reference, effective, scan,
                                                    now, radius, half_height)
        active = False
        if self.bilateral is not None:
            safe = diagnostic["reason"] in ("unchanged", "directional_limit")
            self.bilateral.frame = channel_frame(target, diagnostic["constraints"]) if safe else None
            active = self.bilateral.frame is not None
        self.last_p_inputs = dict(a_ref_true_world=acceleration.tolist(), a_ref_for_p_world=effective.tolist(),
                                  bilateral_lateral_damping=active)
        return result, diagnostic

    def update(self, packet, state):
        result = super().update(packet, state)
        if packet is not None:
            self.records[-1].update(self.last_p_inputs, a0_qp_world=self.plan.acceleration.tolist())
        return result


def trace(config, **kwargs):
    def construct(env, model, limits, arm):
        return DecoupledExecution(env, model, config)

    def install(env, arm, limits, model):
        if arm == "Baseline":
            return stage.install(env, arm, limits, model)
        if env.active:
            raise ValueError("install the decoupled layer before reset")
        env.controller = construct(env, model, limits, arm)
        return env

    return bind_trace(install, construct)("UK-QP-V0", .8, **kwargs)
