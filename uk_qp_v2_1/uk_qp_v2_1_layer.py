"""V2.1 cost update and LiDAR-gated lateral acceleration damping."""

import numpy as np

from diagnose_narrow import damping_counterfactual
from uk_qp_layer import Plan
from uk_qp_v2_layer import V2QP


class V21Planner:
    def __init__(self, parameters):
        self.normal = damping_counterfactual(V2QP(parameters), .12, .04)
        self.channel = damping_counterfactual(V2QP(parameters), .12, .04)
        self.channel.weights_a[1::3] += .08 * (.8 / parameters.a_eff)**2
        self.channel.grad_a = self.channel.acc_map.T * self.channel.weights_a
        self.channel.hessian = (self.channel.grad_v @ self.channel.vel_map +
                                self.channel.grad_a @ self.channel.acc_map)

    def solve(self, target, velocity, acceleration, normals, caps, weight, channel_frame):
        if channel_frame is None:
            return self.normal.solve(target, velocity, acceleration, normals, caps, weight)
        rotate = channel_frame
        plan = self.channel.solve(target @ rotate, velocity @ rotate, acceleration @ rotate,
                                  normals @ rotate, caps, weight)
        return Plan(rotate @ plan.velocity, rotate @ plan.acceleration, rotate @ plan.jerk, plan.diagnostic)


def channel_frame(target, rows):
    speed = np.linalg.norm(target[:2])
    if speed < .10 or not rows:
        return None
    heading = target[:2] / speed
    lateral = np.array([-heading[1], heading[0]])
    near = np.asarray([r["direction"][:2] for r in rows
                       if r["axis"] == "horizontal" and not r["unknown"] and 0. <= r["available"] <= .32])
    if not len(near):
        return None
    ahead = near @ heading
    side = (near @ lateral)[(.05 < ahead) & (ahead < .75)]
    if not ((side >= .65).any() and (side <= -.65).any()):
        return None
    frame = np.eye(3)
    frame[:2, :2] = np.column_stack((heading, lateral))
    return frame
