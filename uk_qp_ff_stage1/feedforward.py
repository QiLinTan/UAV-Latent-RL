"""Per-instance acceleration feedforward on the frozen 120 Hz PI seam."""

import numpy as np

from experiments.direct_velocity_full_v1.contracts import vector
from experiments.direct_velocity_full_v1.controls.velocity_tracking import VelocityPI, constrain_force
from vc_rg_async_td3.execution import ReferenceExecution


class FeedforwardPI(VelocityPI):
    def __init__(self, original, k_ff, sample_acceleration):
        super().__init__(original.model, original.spec)
        self.integral = original.integral.copy()
        self.k_ff = k_ff
        self.sample_acceleration = sample_acceleration

    def propose(self, command_world, actual_velocity_world, *, allocation_saturated=False):
        command = vector(command_world, 3, "command_world")
        velocity = vector(actual_velocity_world, 3, "actual_velocity_world")
        a_ref = vector(self.sample_acceleration(), 3, "a_ref_world")
        error = command - velocity
        acceleration = np.asarray(self.spec.kp) * error + self.integral
        acceleration += self.k_ff * a_ref
        raw_force = self.model.mass_kg * (acceleration + [0., 0., self.model.gravity_mps2])
        force, limits = constrain_force(raw_force, self.model, self.spec)

        # Preserve the native PI law; the residual now includes FF saturation.
        residual_acceleration = (force - raw_force) / self.model.mass_kg
        blocked = error * residual_acceleration < -1e-12
        if allocation_saturated:
            blocked[:] = True
        error_increment = np.where(blocked, 0., np.asarray(self.spec.ki) * error * self.spec.dt)
        unwind = np.where(self.integral * residual_acceleration < 0.,
                          np.asarray(self.spec.kaw) * residual_acceleration * self.spec.dt, 0.)
        unwind = np.sign(unwind) * np.minimum(abs(unwind), abs(self.integral))
        candidate = np.clip(self.integral + unwind + error_increment,
                            -np.asarray(self.spec.integral_limit_mps2), self.spec.integral_limit_mps2)
        diagnostics = dict(command_world=command, actual_velocity_world=velocity,
                           velocity_error=error, acceleration_raw=acceleration,
                           force_raw_n=raw_force, force_limited_n=force,
                           velocity_integral_before=self.integral.copy(),
                           velocity_integral_after=candidate.copy(), integrator_blocked=blocked,
                           allocation_feedback_saturated=bool(allocation_saturated),
                           ff_reference_acceleration=a_ref, **limits)
        return force, diagnostics, candidate


def attach(execution, k_ff):
    if not np.isfinite(k_ff) or k_ff < 0.:
        raise ValueError("finite nonnegative feedforward gain required")
    if k_ff == 0.:
        return

    def sample():
        if isinstance(execution, ReferenceExecution):
            reference = execution.rg.snapshot()
            if reference.tick != execution.lower.tick + 1:
                raise RuntimeError("Fast-Jerk acceleration is not from this controller tick")
            return reference.acceleration
        return execution.acceleration

    execution.lower.pi = FeedforwardPI(execution.lower.pi, k_ff, sample)
