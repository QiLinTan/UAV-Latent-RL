"""Six-decision world-frame kinodynamic safety QP with Clarabel cones."""

from dataclasses import dataclass
from time import perf_counter

import clarabel
import numpy as np
from scipy import sparse


H = 6
SUBSTEPS = 8
DT = 1 / 120
T = SUBSTEPS * DT
XY_MAX, Z_MAX = 0.8, 0.3
N_JERK = 3 * H
I3 = np.eye(3)
GAMMA = np.repeat(np.r_[np.full(H - 1, 1 / H), 2 / H], 3)
_m = np.arange(1, H + 1)[:, None]
_r = np.arange(H)[None, :]
ACC_MAP = np.kron(T * (_r < _m), I3)
VEL_MAP = np.kron(T**2 * np.maximum(_m - _r - .5, 0), I3)
END_A = ACC_MAP[-3:]


@dataclass(frozen=True)
class Plan:
    velocity: np.ndarray
    acceleration: np.ndarray
    jerk: np.ndarray
    diagnostic: dict

    def sample(self, substep):
        t = substep * DT
        return self.velocity + self.acceleration * t + .5 * self.jerk * t**2, self.acceleration + self.jerk * t


def tracking_weight(target, beta):
    xy = target[:2]
    speed = np.linalg.norm(xy)
    direction = xy / speed if speed > 1e-6 else np.array([1., 0.])
    anisotropy = min(speed / .1, 1.) * (1. - beta)
    weight = I3.copy()
    weight[:2, :2] -= anisotropy * (np.eye(2) - np.outer(direction, direction))
    return weight


def braking_jerk(velocity, acceleration, amax, jmax):
    """Minimize forward endpoint acceleration over the two feasible balls."""
    speed = np.linalg.norm(velocity)
    magnitude = np.linalg.norm(acceleration)
    reach = T * jmax
    if speed <= 1e-12:
        return -acceleration * min(1. / T, jmax / max(magnitude, 1e-12))
    direction = velocity / speed
    nearest = acceleration - reach * direction
    if np.linalg.norm(nearest) <= amax:
        return -jmax * direction
    extreme = -amax * direction
    if np.linalg.norm(extreme - acceleration) <= reach:
        return (extreme - acceleration) / T
    axis = acceleration / magnitude
    circle_center = (amax**2 + magnitude**2 - reach**2) / (2 * magnitude)
    circle_radius = np.sqrt(max(0., amax**2 - circle_center**2))
    tangent = direction - (direction @ axis) * axis
    endpoint = circle_center * axis - circle_radius * tangent / np.linalg.norm(tangent)
    return (endpoint - acceleration) / T


class UnifiedQP:
    def __init__(self, amax, jmax, beta=1.):
        if not (np.isfinite([amax, jmax, beta]).all() and amax > 0 and jmax > 0 and 0 < beta <= 1):
            raise ValueError("invalid UK-QP limits or anisotropy")
        self.amax, self.jmax, self.beta = amax, jmax, beta
        self.lambda_a = .30 * (.8 / amax)**2
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.max_threads = 1
        self.settings.time_limit = T
        self.settings.tol_feas = 1e-9
        self.settings.tol_gap_abs = 1e-9
        self.settings.tol_gap_rel = 1e-9

    def solve(self, target, velocity, acceleration, normals, caps, lambda_j_tilde=.015):
        began = perf_counter()
        target, velocity, acceleration, normals, caps = (
            np.asarray(value, dtype=float) for value in (target, velocity, acceleration, normals, caps)
        )
        count = len(caps)
        if (any(x.shape != (3,) for x in (target, velocity, acceleration)) or
                caps.shape != (count,) or normals.shape != (count, 3) or
                not all(np.isfinite(x).all() for x in (target, velocity, acceleration, normals, caps)) or
                not np.isfinite(lambda_j_tilde) or lambda_j_tilde <= 0):
            raise ValueError("invalid UK-QP input")

        initial_acceleration_norm = np.linalg.norm(acceleration)
        acceleration = acceleration / max(1., initial_acceleration_norm / self.amax)
        velocities = velocity + T * _m * acceleration
        linear = velocities - target
        weight = tracking_weight(target, self.beta)
        weighted_map = np.einsum("ij,mjk->mik", weight, VEL_MAP.reshape(H, 3, N_JERK)).reshape(3 * H, N_JERK)
        weight_gamma = GAMMA[:, None] * weighted_map
        lambda_j = lambda_j_tilde * (.8 / self.jmax)**2
        hessian = VEL_MAP.T @ weight_gamma + self.lambda_a * (END_A.T @ END_A) + lambda_j * np.eye(N_JERK)
        gradient = weight_gamma.T @ linear.ravel() + self.lambda_a * (END_A.T @ acceleration)
        n_xi = H * count
        n = N_JERK + n_xi + H
        quadratic = sparse.block_diag(
            (np.triu(hessian), sparse.diags(np.full(n_xi + H, 500.) +
             np.r_[np.zeros(n_xi), np.full(H, 500.)])), format="csc"
        )
        q = np.r_[gradient, np.full(n_xi, 50.), np.full(H, 100.)]

        # Clarabel form: matrix @ x + cone_slack = rhs.
        slack_nonnegative = sparse.hstack((sparse.csc_matrix((n_xi + H, N_JERK)),
                                           -sparse.eye(n_xi + H)), format="csc")
        stage_maps = VEL_MAP.reshape(H, 3, N_JERK)
        safety_jerk = (normals @ stage_maps).reshape(n_xi, N_JERK)
        safety = sparse.hstack((safety_jerk, -sparse.eye(n_xi),
                                sparse.csc_matrix((n_xi, H))), format="csc")
        z_map = stage_maps[:, 2]
        z = sparse.hstack((np.vstack((z_map, -z_map)), sparse.csc_matrix((2 * H, n_xi)),
                           -sparse.vstack((sparse.eye(H), sparse.eye(H)))), format="csc")
        linear_rhs = np.r_[np.zeros(n_xi + H), (caps - velocities @ normals.T).ravel(),
                           Z_MAX - velocities[:, 2], Z_MAX + velocities[:, 2]]

        kinematic = np.zeros((H, 11, n))
        kinematic[:, 1:4, :N_JERK] = -np.eye(N_JERK).reshape(H, 3, N_JERK)
        kinematic[:, 5:8, :N_JERK] = -ACC_MAP.reshape(H, 3, N_JERK)
        kinematic[np.arange(H), 8, N_JERK + n_xi + np.arange(H)] = -1.
        kinematic[:, 9:11, :N_JERK] = -stage_maps[:, :2]
        cone_rhs = np.zeros((H, 11))
        cone_rhs[:, 0] = self.jmax
        cone_rhs[:, 4] = self.amax
        cone_rhs[:, 5:8] = acceleration
        cone_rhs[:, 8] = XY_MAX
        cone_rhs[:, 9:11] = velocities[:, :2]
        matrix = sparse.vstack((slack_nonnegative, safety, z, kinematic.reshape(-1, n)), format="csc")
        rhs = np.r_[linear_rhs, cone_rhs.ravel()]
        cones = [clarabel.NonnegativeConeT(len(linear_rhs))]
        for _ in range(H):
            cones.extend((clarabel.SecondOrderConeT(4), clarabel.SecondOrderConeT(4),
                          clarabel.SecondOrderConeT(3)))

        settings = self.settings
        iterations = None
        xi = zeta = solver_ms = residual = None
        jerk = None
        try:
            solution = clarabel.DefaultSolver(quadratic, q, matrix, rhs, cones, settings).solve()
            status = str(solution.status)
            iterations = solution.iterations
            solver_ms = solution.solve_time * 1000
            if status in ("Solved", "AlmostSolved"):
                x = np.asarray(solution.x)
                if x.shape == (n,) and np.isfinite(x).all():
                    predicted_a = acceleration + (ACC_MAP @ x[:N_JERK]).reshape(H, 3)
                    predicted_v = velocities + (VEL_MAP @ x[:N_JERK]).reshape(H, 3)
                    safe = x[N_JERK:N_JERK + n_xi].reshape(H, count)
                    speed = x[-H:]
                    residual = float(max(
                        np.max(np.linalg.norm(x[:N_JERK].reshape(H, 3), axis=1) - self.jmax),
                        np.max(np.linalg.norm(predicted_a, axis=1) - self.amax),
                        np.max(np.linalg.norm(predicted_v[:, :2], axis=1) - XY_MAX - speed),
                        np.max(np.abs(predicted_v[:, 2]) - Z_MAX - speed),
                        np.max(predicted_v @ normals.T - caps - safe, initial=0.),
                        np.max(-safe, initial=0.),
                        np.max(-speed),
                    ))
                    if residual <= 1e-7:
                        jerk = x[:3].copy()
                        xi = float(np.max(safe, initial=0.))
                        zeta = float(max(0., np.max(speed)))
                    else:
                        status = "residual_exceeded"
                else:
                    status = "invalid_solution"
        except (ValueError, RuntimeError, ArithmeticError) as error:
            status = f"exception_{type(error).__name__}"
        fallback = jerk is None
        if fallback:
            jerk = braking_jerk(velocity, acceleration, self.amax, self.jmax)
        jerk = self.limit_roundoff(acceleration, jerk)
        return Plan(velocity, acceleration, jerk, dict(
            status=status, fallback=fallback, raw_M=count, max_xi=xi, max_zeta=zeta,
            iterations=iterations, residual=residual, clarabel_ms=solver_ms,
            elapsed_ms=(perf_counter() - began) * 1000, lambda_j_tilde=lambda_j_tilde,
            initial_acceleration_clip=max(0., float(initial_acceleration_norm - self.amax)),
        ))

    def limit_roundoff(self, acceleration, jerk):
        # First ensure the jerk norm. If radial endpoint error remains, the
        # feasible acceleration ball allows contraction along the same jerk.
        jerk = jerk / max(1., np.linalg.norm(jerk) / self.jmax)
        delta = T * jerk
        if np.linalg.norm(acceleration + delta) > self.amax:
            dot = acceleration @ delta
            delta_sq = delta @ delta
            reserve = max(0., self.amax**2 - acceleration @ acceleration)
            fraction = (-dot + np.sqrt(dot**2 + delta_sq * reserve)) / delta_sq
            jerk *= min(1., fraction)
        return jerk
