"""Short-horizon isotropic UK-QP with shared slack and precompiled sparsity."""

from dataclasses import dataclass
from time import perf_counter

import clarabel
import numpy as np
from scipy import sparse

from uk_qp_layer import Plan, T, XY_MAX, Z_MAX, UnifiedQP, braking_jerk


@dataclass(frozen=True)
class Parameters:
    horizon: int
    a_eff: float
    j_eff: float
    lambda_j_tilde: float

    def __post_init__(self):
        values = (self.a_eff, self.j_eff, self.lambda_j_tilde)
        if self.horizon not in (3, 4) or not np.isfinite(values).all() or min(values) <= 0.:
            raise ValueError("invalid v2 horizon, limits or weight")


@dataclass
class Template:
    quadratic: sparse.csc_matrix
    matrix: sparse.csc_matrix
    rhs: np.ndarray
    q: np.ndarray
    cones: list
    safety_slots: np.ndarray
    jerk_diagonal: np.ndarray
    solver: object = None


class V2QP:
    def __init__(self, config):
        self.config = config
        self.h = config.horizon
        self.amax, self.jmax = config.a_eff, config.j_eff
        self.nj = 3 * self.h
        self.steps = np.arange(1, self.h + 1)
        elapsed = self.steps[:, None] - np.arange(self.h)
        velocity_coefficients = T**2 * np.maximum(elapsed - .5, 0.)
        self.acc_map = np.kron(T * (elapsed > 0), np.eye(3))
        self.vel_map = np.kron(velocity_coefficients, np.eye(3))
        self.weights_v = np.repeat(np.r_[np.ones(self.h - 1), 2.] / self.h, 3)
        self.weights_a = np.repeat(np.r_[np.full(self.h - 1, .10), .40] * (.8 / self.amax)**2, 3)
        self.grad_v = self.vel_map.T * self.weights_v
        self.grad_a = self.acc_map.T * self.weights_a
        self.hessian = self.grad_v @ self.vel_map + self.grad_a @ self.acc_map
        self.safety_stages, self.safety_cols = np.nonzero(np.repeat(elapsed > 0, 3, axis=1))
        self.safety_scale = velocity_coefficients[self.safety_stages, self.safety_cols // 3]
        self.z_map = self.vel_map.reshape(self.h, 3, self.nj)[:, 2]
        self.z_row, self.z_col = np.nonzero(np.vstack((self.z_map, -self.z_map)))
        self.z_value = np.vstack((self.z_map, -self.z_map))[self.z_row, self.z_col]
        kinematics = np.zeros((self.h, 11, self.nj))
        kinematics[:, 1:4] = -np.eye(self.nj).reshape(self.h, 3, self.nj)
        kinematics[:, 5:8] = -self.acc_map.reshape(self.h, 3, self.nj)
        kinematics[:, 9:11] = -self.vel_map.reshape(self.h, 3, self.nj)[:, :2]
        kinematics = kinematics.reshape(-1, self.nj)
        self.kin_row, self.kin_col = np.nonzero(kinematics)
        self.kin_value = kinematics[self.kin_row, self.kin_col]
        settings = self.settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.time_limit = T
        settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = 1e-9
        settings.presolve_enable = False
        self.templates = {}

    def compile(self, count):
        h, nj = self.h, self.nj
        cbf = count + 1
        z = cbf + h * count
        soc = z + 2 * h
        zeta_col = nj + count
        indexes = np.arange(count)
        dynamic_rows = (cbf + self.safety_stages[:, None] * count + indexes).ravel()
        dynamic_cols = np.repeat(self.safety_cols, count)
        rows = np.r_[dynamic_rows, np.arange(cbf), np.arange(cbf, z),
                     z + self.z_row, np.arange(z, soc), soc + self.kin_row, soc + np.arange(h) * 11 + 8]
        cols = np.r_[dynamic_cols, nj + np.arange(cbf), nj + np.tile(indexes, h),
                     self.z_col, np.full(2 * h, zeta_col), self.kin_col, np.full(h, zeta_col)]
        values = np.r_[np.zeros(len(dynamic_rows)), -np.ones(cbf + h * count),
                       self.z_value, -np.ones(2 * h), self.kin_value, -np.ones(h)]
        order = np.lexsort((rows, cols))
        column_starts = np.searchsorted(cols[order], np.arange(zeta_col + 2))
        matrix = sparse.csc_matrix((values[order], rows[order], column_starts),
                                   shape=(soc + 11 * h, zeta_col + 1))
        rhs = np.zeros(matrix.shape[0])
        cone_rhs = rhs[soc:].reshape(h, 11)
        cone_rhs[:, 0] = self.jmax
        cone_rhs[:, 4] = self.amax
        cone_rhs[:, 8] = XY_MAX
        quadratic = sparse.block_diag((sparse.csc_matrix(np.triu(self.hessian)),
                                       sparse.diags(np.r_[np.full(count, 400.), 1000.])), format="csc")
        cones = [clarabel.NonnegativeConeT(soc)] + [
            clarabel.SecondOrderConeT(size) for size in (4, 4, 3) * h
        ]
        return Template(quadratic, matrix, rhs, np.r_[np.zeros(nj), np.full(count, 40.), 100.],
                        cones, np.argsort(order)[:len(dynamic_rows)],
                        quadratic.indptr[1:nj + 1] - 1)

    def solve(self, target, velocity, acceleration, normals, caps, lambda_j_tilde=None):
        began = perf_counter()
        target, velocity, acceleration, normals, caps = (
            np.asarray(value, dtype=float) for value in (target, velocity, acceleration, normals, caps)
        )
        count = len(caps)
        weight = self.config.lambda_j_tilde if lambda_j_tilde is None else lambda_j_tilde
        if (any(a.shape != (3,) for a in (target, velocity, acceleration)) or normals.shape != (count, 3)
                or caps.shape != (count,) or not all(np.isfinite(a).all() for a in
                    (target, velocity, acceleration, normals, caps)) or not np.isfinite(weight) or weight <= 0.):
            raise ValueError("invalid v2 QP input")
        original_norm = np.linalg.norm(acceleration)
        acceleration = acceleration / max(1., original_norm / self.amax)
        velocities = velocity + T * self.steps[:, None] * acceleration
        schedule = (1. - self.steps[:, None] / self.h) * np.maximum(normals @ velocity - caps, 0.)
        safe_rhs = caps + schedule

        template = self.templates.get(count)
        if template is None:
            template = self.templates[count] = self.compile(count)
        cbf = count + 1
        z = cbf + self.h * count
        soc = z + 2 * self.h
        template.rhs[cbf:z] = (safe_rhs - velocities @ normals.T).ravel()
        template.rhs[z:soc] = np.r_[Z_MAX - velocities[:, 2], Z_MAX + velocities[:, 2]]
        cone_rhs = template.rhs[soc:].reshape(self.h, 11)
        cone_rhs[:, 5:8] = acceleration
        cone_rhs[:, 9:11] = velocities[:, :2]
        template.matrix.data[template.safety_slots] = (
            self.safety_scale[:, None] * normals[:, self.safety_cols % 3].T
        ).ravel()
        template.q[:self.nj] = self.grad_v @ (velocities - target).ravel() + self.grad_a @ np.tile(acceleration, self.h)
        template.quadratic.data[template.jerk_diagonal] = (
            self.hessian.diagonal() + weight * (.8 / self.jmax)**2
        )
        iterations = solver_ms = residual = xi = zeta = None
        jerk = None
        reused = False
        try:
            if template.solver is None:
                template.solver = clarabel.DefaultSolver(template.quadratic, template.q, template.matrix,
                                                          template.rhs, template.cones, self.settings)
            else:
                template.solver.update(P=template.quadratic, q=template.q, A=template.matrix, b=template.rhs)
                reused = True
            solution = template.solver.solve()
            status = str(solution.status)
            iterations, solver_ms = solution.iterations, solution.solve_time * 1000
            if status in ("Solved", "AlmostSolved"):
                x = np.asarray(solution.x)
                if x.shape != (self.nj + count + 1,) or not np.isfinite(x).all():
                    status = "invalid_solution"
                else:
                    steps_j = x[:self.nj]
                    predicted_a = acceleration + (self.acc_map @ steps_j).reshape(self.h, 3)
                    predicted_v = velocities + (self.vel_map @ steps_j).reshape(self.h, 3)
                    safe, speed = x[self.nj:-1], x[-1]
                    residual = float(max(
                        np.max(np.linalg.norm(steps_j.reshape(self.h, 3), axis=1) - self.jmax),
                        np.max(np.linalg.norm(predicted_a, axis=1) - self.amax),
                        np.max(np.linalg.norm(predicted_v[:, :2], axis=1) - XY_MAX - speed),
                        np.max(np.abs(predicted_v[:, 2]) - Z_MAX - speed),
                        np.max(predicted_v @ normals.T - safe_rhs - safe, initial=0.),
                        np.max(-safe, initial=0.), -speed,
                    ))
                    if residual <= 1e-7:
                        jerk = steps_j[:3]
                        xi, zeta = float(np.max(safe, initial=0.)), float(max(0., speed))
                    else:
                        status = "residual_exceeded"
        except (ValueError, RuntimeError, ArithmeticError) as error:
            status = f"exception_{type(error).__name__}"
            template.solver = None
        fallback = jerk is None
        if fallback:
            jerk = braking_jerk(velocity, acceleration, self.amax, self.jmax)
        jerk = UnifiedQP.limit_roundoff(self, acceleration, jerk)
        return Plan(velocity, acceleration, jerk, dict(
            status=status, fallback=fallback, raw_M=count, max_xi=xi, max_zeta=zeta,
            iterations=iterations, residual=residual, clarabel_ms=solver_ms, reused_solver=reused,
            elapsed_ms=(perf_counter() - began) * 1000, lambda_j_tilde=weight,
            initial_acceleration_clip=max(0., float(original_norm - self.amax)),
        ))
