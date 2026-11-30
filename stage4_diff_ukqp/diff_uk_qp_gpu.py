"""Batched two-block ADMM for the frozen horizon-four UK-QP."""

from typing import NamedTuple

import torch
from torch import nn

H = 4
K = 36
T = 1 / 15
A_MAX, J_MAX = 2.2, 12.
XY_MAX, Z_MAX = .8, .3
RHO_1, RHO_2 = 40., 400.
RHO_V1, RHO_V2 = 100., 1000.


class Solution(NamedTuple):
    j: torch.Tensor
    a: torch.Tensor
    v: torch.Tensor
    xi: torch.Tensor
    zeta: torch.Tensor
    v_1: torch.Tensor
    v_bar: torch.Tensor
    v_H: torch.Tensor


class Problem(NamedTuple):
    L: torch.Tensor
    normals: torch.Tensor
    mask: torch.Tensor
    bound: torch.Tensor
    a_free: torch.Tensor
    v_free: torch.Tensor
    r_free: torch.Tensor
    linear: torch.Tensor


def shared_slack(excess, sigma, linear_cost, quadratic_cost):
    """Exact prox of a single nonnegative slack that bounds all violations in a row."""
    ordered = torch.sort(excess, dim=-1, descending=True).values
    count = torch.arange(1, excess.shape[-1] + 1, device=excess.device, dtype=excess.dtype)
    candidates = (ordered.cumsum(-1) - linear_cost / sigma) / (count + quadratic_cost / sigma)
    return candidates.amax(dim=-1).clamp_min(0)


def ball(y, radius):
    scale = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    return y * (radius / scale.clamp_min(1e-20)).clamp_max(1)


class ImplicitJerk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, target, j, derivative):
        ctx.save_for_backward(derivative)
        return j

    @staticmethod
    def backward(ctx, grad_j):
        (derivative,) = ctx.saved_tensors
        gradient = derivative.transpose(-1, -2) @ grad_j.flatten(1).unsqueeze(-1)
        return gradient.squeeze(-1), None, None


class DiffUKQP(nn.Module):
    def __init__(self, *, warm_steps=638, diff_steps=12, mode="truncated_unroll",
                 penalties=(.003, .2, 6., 50.), alpha_relax=1.6,
                 dtype=torch.float32):
        super().__init__()
        if mode not in ("truncated_unroll", "implicit_fp"):
            raise ValueError("Unsupported differentiation mode")
        if warm_steps < 0 or diff_steps < 1 or not 1.5 <= alpha_relax <= 1.7:
            raise ValueError("Invalid ADMM iteration counts or relaxation")
        if len(penalties) != 4 or min(penalties) <= 0:
            raise ValueError("Four positive ADMM penalties are required")
        self.warm_steps, self.diff_steps, self.mode = warm_steps, diff_steps, mode
        self.sj, self.sa, self.sw, self.sr = penalties
        self.alpha = alpha_relax

        steps = torch.arange(1, 5, dtype=torch.float64)
        elapsed = steps[:, None] - torch.arange(4, dtype=torch.float64)
        ga = (elapsed > 0).to(torch.float64) * T
        gv = (elapsed - .5).clamp_min(0) * T**2
        eye = torch.eye(3, dtype=torch.float64)
        ga_full, gv_full = torch.kron(ga, eye), torch.kron(gv, eye)
        gamma = torch.tensor([.25, .25, .25, .5], dtype=torch.float64)
        wa = torch.tensor([.1, .1, .1, .4], dtype=torch.float64) * (.8 / 2.2)**2
        hessian = gv_full.T @ (gamma.repeat_interleave(3)[:, None] * gv_full)
        hessian += ga_full.T @ (wa.repeat_interleave(3)[:, None] * ga_full)
        hessian += .08 * (.8 / 12.)**2 * torch.eye(12, dtype=torch.float64)
        precomputed = {
            "ga": ga, "gv": gv, "ga_full": ga_full, "gv_full": gv_full, "H0": hessian,
            "Hinv": torch.linalg.inv(hessian), "gamma": gamma, "wa": wa, "steps": steps,
            "base": hessian + self.sj * torch.eye(12, dtype=torch.float64)
                    + self.sa * (ga_full.T @ ga_full) + self.sw * (gv_full.T @ gv_full),
            "gv_gram": gv.T @ gv,
        }
        for name, tensor in precomputed.items():
            self.register_buffer(name, tensor.to(dtype))

    def prepare(self, target, v0, a0, N, b, mask):
        a0 = ball(a0, A_MAX)
        a_free = a0[:, None, :].expand(-1, H, -1)
        v_free = v0[:, None, :] + T * self.steps[None, :, None] * a_free
        mask = mask.to(torch.bool).unsqueeze(-1)
        normals = torch.where(mask, N, 0.)
        caps = torch.where(mask.squeeze(-1), b, 0.)
        v0n = (normals @ v0.unsqueeze(-1)).squeeze(-1)
        bound = caps.unsqueeze(-1) + (1. - self.steps / H) * (v0n - caps).clamp_min(0).unsqueeze(-1)
        r_free = normals @ v_free.transpose(-1, -2)
        cross = normals.transpose(-1, -2) @ normals
        matrix = self.base + self.sr * (self.gv_gram[None, :, None, :, None]
                                      * cross[:, None, :, None, :]).reshape(-1, 12, 12)
        # The matrix is SPD by construction. The _ex API avoids a device-wide error check per batch.
        L = torch.linalg.cholesky_ex(matrix, check_errors=False).L
        linear = self.gv.T @ ((v_free - target[:, None]) * self.gamma[:, None])
        linear += self.ga.T @ (a_free * self.wa[:, None])
        return Problem(L, normals, mask, bound, a_free, v_free, r_free, linear)

    def primal_fields(self, j, problem):
        a = self.ga @ j + problem.a_free
        v = self.gv @ j + problem.v_free
        r = problem.normals @ v.transpose(-1, -2)
        return j, a, v, r

    def project(self, ys, problem):
        j, a, w, r = ys
        excess_r = r - problem.bound
        xi = shared_slack(excess_r, self.sr, RHO_1, RHO_2)
        xi = torch.where(problem.mask.squeeze(-1), xi, 0.)
        r = torch.where(problem.mask, torch.minimum(r, problem.bound + xi.unsqueeze(-1)), 0.)
        xy, z = w[..., :2], w[..., 2]
        excess_w = torch.cat((torch.linalg.vector_norm(xy, dim=-1) - XY_MAX, z.abs() - Z_MAX), dim=-1)
        zeta = shared_slack(excess_w, self.sw, RHO_V1, RHO_V2)
        xy = ball(xy, XY_MAX + zeta[:, None, None])
        radius = Z_MAX + zeta[:, None]
        w = torch.cat((xy, z.clamp(min=-radius, max=radius).unsqueeze(-1)), dim=-1)
        return (ball(j, J_MAX), ball(a, A_MAX), w, r), (xi, zeta)

    def admm_step(self, p, projected, dual):
        zj, za, zw, zr = projected
        uj, ua, uw, ur = dual
        rhs = self.sj * (zj - uj) - p.linear
        rhs += self.sa * (self.ga.T @ (za - ua - p.a_free))
        rhs += self.sw * (self.gv.T @ (zw - uw - p.v_free))
        r_term = (zr - ur - p.r_free).transpose(-1, -2) @ p.normals
        rhs += self.sr * (self.gv.T @ r_term)
        # One Cholesky-system solve, written as its two triangular passes.
        # The MAGMA cholesky_solve dispatch allocates externally during CUDA graph capture.
        lower = torch.linalg.solve_triangular(p.L, rhs.reshape(-1, 12, 1), upper=False)
        j = torch.linalg.solve_triangular(p.L.transpose(-1, -2), lower, upper=True).reshape(-1, H, 3)
        fields = self.primal_fields(j, p)
        relaxed = tuple(self.alpha * field + (1. - self.alpha) * z
                        for field, z in zip(fields, projected, strict=True))
        ys = tuple(field + u for field, u in zip(relaxed, dual, strict=True))
        new_z, slack = self.project(ys, p)
        new_dual = tuple(y - z for y, z in zip(ys, new_z, strict=True))
        return j, new_z, new_dual, slack

    def warm_start(self, p, count):
        j = -(self.Hinv @ p.linear.reshape(-1, 12, 1)).reshape(-1, H, 3)
        fields = self.primal_fields(j, p)
        z, slack = self.project(fields, p)
        dual = tuple(torch.zeros_like(value) for value in z)
        for _ in range(count):
            j, z, dual, slack = self.admm_step(p, z, dual)
        return j, z, dual, slack

    @staticmethod
    def curvature(mapping, value, dual, sigma):
        direction = value / torch.linalg.vector_norm(value, dim=-1, keepdim=True).clamp_min(1e-18)
        gradient = (direction.unsqueeze(-2) @ mapping).squeeze(-2)
        radius = torch.linalg.vector_norm(value, dim=-1)
        multiplier = sigma * torch.linalg.vector_norm(dual, dim=-1)
        eye = torch.eye(value.shape[-1], device=value.device, dtype=value.dtype)
        tangent = eye - direction.unsqueeze(-1) * direction.unsqueeze(-2)
        weighted = mapping.transpose(-1, -2) @ tangent @ mapping
        return gradient, multiplier, weighted * (multiplier / radius.clamp_min(1e-18))[..., None, None]

    def implicit_derivative(self, p, z, dual, slack):
        """Differentiate the fixed point's active KKT system in jerk coordinates."""
        zj, za, zw, _ = (value.double() for value in z)
        uj, ua, uw, ur = (value.double() for value in dual)
        xi, zeta = (value.double() for value in slack)
        batch = zj.shape[0]
        eye = torch.eye(12, device=zj.device, dtype=zj.dtype)
        hj = eye.reshape(H, 3, 12)
        ha = self.ga_full.double().reshape(H, 3, 12)
        hv = self.gv_full.double().reshape(H, 3, 12)
        cj, mj, qj = self.curvature(hj, zj, uj, self.sj)
        ca, ma, qa = self.curvature(ha, za, ua, self.sa)
        cw, mw, qw = self.curvature(hv[:, :2], zw[..., :2], uw[..., :2], self.sw)
        cz = zw[..., 2].sign().unsqueeze(-1) * hv[:, 2]
        mz = self.sw * uw[..., 2].abs()
        q = self.H0.double() + (qj + qa + qw).sum(dim=1)
        constraints = [cj * (mj > 1e-9).unsqueeze(-1), ca * (ma > 1e-9).unsqueeze(-1)]

        def shared_rows(rows, strengths, amount, rho):
            active = strengths > 1e-8
            pivot = strengths.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(*strengths.shape[:-1], 1, 12)
            anchor = rows.gather(-2, pivot)
            positive = (amount > 1e-8).unsqueeze(-1).unsqueeze(-1)
            constrained = (rows - torch.where(positive, anchor, 0.)) * active.unsqueeze(-1)
            anchor = anchor * positive
            block = rho * (anchor.transpose(-1, -2) @ anchor)
            return constrained, block

        vr = (p.normals.double()[:, :, None, None, :] @ hv[None, None]).squeeze(-2)
        cr, qr = shared_rows(vr, self.sr * ur.clamp_min(0.), xi, RHO_2)
        constraints.append(cr.flatten(1, 2))
        q = q + qr.sum(dim=1)
        cv, qv = shared_rows(torch.cat((cw, cz), dim=1), torch.cat((mw, mz), dim=1), zeta, RHO_V2)
        constraints.append(cv)
        q = q + qv
        rows = torch.cat(constraints, dim=1)
        normal = rows / torch.linalg.vector_norm(rows, dim=-1, keepdim=True).clamp_min(1e-12)
        # Vanishing KKT regularization, in fp64, handles redundant active rows.
        active_gram = normal.transpose(-1, -2) @ normal
        forcing = self.gv.T.double() @ self.gamma.double()
        forcing = torch.kron(forcing[:, None], torch.eye(3, device=zj.device, dtype=zj.dtype))
        derivative = torch.linalg.solve_ex(q + 1e4 * active_gram, forcing.expand(batch, -1, -1),
                                           check_errors=False).result
        return derivative.to(z[0].dtype)

    @staticmethod
    def recover_feasible_jerk(j, a0):
        # Projection of the next acceleration onto the ball is nonexpansive.
        # Starting inside that ball preserves the jerk radius at each substep.
        acceleration = a0
        values = []
        for stage_jerk in j.unbind(dim=1):
            step = ball(stage_jerk, J_MAX)
            next_acceleration = ball(acceleration + T * step, A_MAX)
            values.append((next_acceleration - acceleration) / T)
            acceleration = next_acceleration
        return torch.stack(values, dim=1)

    def forward(self, target, v0, a0, N, b, mask):
        if self.mode == "implicit_fp":
            with torch.no_grad():
                p = self.prepare(target, v0, a0, N, b, mask)
                j, z, dual, slack = self.warm_start(p, self.warm_steps + self.diff_steps)
                derivative = self.implicit_derivative(p, z, dual, slack) if target.requires_grad else None
            if derivative is not None:
                j = ImplicitJerk.apply(target, j, derivative)
        else:
            p = self.prepare(target, v0, a0, N, b, mask)
            with torch.no_grad():
                j, z, dual, slack = self.warm_start(p, self.warm_steps)
            for _ in range(self.diff_steps):
                j, z, dual, slack = self.admm_step(p, z, dual)
        j = self.recover_feasible_jerk(j, p.a_free[:, 0])
        _, a, v, r = self.primal_fields(j, p)
        # Recover the minimal feasible slacks for the returned primal iterate.
        xi = torch.where(p.mask.squeeze(-1), (r - p.bound).amax(dim=-1).clamp_min(0.), 0.)
        zeta = torch.maximum((v[..., :2].norm(dim=-1) - XY_MAX).amax(dim=-1),
                             (v[..., 2].abs() - Z_MAX).amax(dim=-1)).clamp_min(0.)
        return Solution(j.flatten(1), a, v, xi, zeta,
                        v[:, 0], (v * self.gamma[:, None]).sum(dim=1) / self.gamma.sum(), v[:, -1])
