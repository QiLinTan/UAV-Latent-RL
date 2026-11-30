"""Twelve-dimensional Moreau ALM-SSN forward and the frozen implicit VJP."""

from typing import NamedTuple

import torch

from diff_uk_qp_gpu import (A_MAX, DiffUKQP, H, ImplicitJerk, J_MAX, RHO_1, RHO_2, RHO_V1,
                           RHO_V2, Solution, T, XY_MAX, Z_MAX, ball)

NETWORKS = {
    4: ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)),
    8: ((0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7),
        (0, 1), (2, 3), (4, 5), (6, 7), (2, 4), (3, 5), (1, 4), (3, 6), (1, 2), (3, 4), (5, 6)),
}


def compare_sort(value):
    ordered = list(value.unbind(dim=-1))
    for i, j in NETWORKS[len(ordered)]:
        left, right = ordered[i], ordered[j]
        ordered[i] = torch.maximum(left, right)
        ordered[j] = torch.minimum(left, right)
    return torch.stack(ordered, dim=-1)


def slack_prox(excess, sigma, rho1, rho2, count):
    ordered = compare_sort(excess)
    return ((ordered.cumsum(-1) - rho1 / sigma) / (count + rho2 / sigma)).amax(-1).clamp_min(0)


class Problem(NamedTuple):
    normal: torch.Tensor
    normals: torch.Tensor
    mask: torch.Tensor
    rhs: torch.Tensor
    a0: torch.Tensor
    v_free: torch.Tensor
    linear: torch.Tensor
    safety: torch.Tensor
    r_free: torch.Tensor


class Prox(NamedTuple):
    projected: tuple
    displacement: tuple
    slacks: tuple
    norms: tuple
    y: tuple


class ALMSSN(DiffUKQP):
    def __init__(self, *, outer=7, inner=4, start_penalty=(.003, .20, 6., 50.),
                 growth=2., dtype=torch.float32, line_steps=(1., .5, .25, .125, .0625, 0.)):
        super().__init__(mode="implicit_fp", dtype=dtype)
        self.outer, self.inner, self.start_penalty, self.growth = outer, inner, start_penalty, growth
        self.register_buffer("identity", torch.eye(12, dtype=dtype))
        self.register_buffer("eye3", torch.eye(3, dtype=dtype))
        self.register_buffer("count4", torch.arange(1, 5, dtype=dtype))
        self.register_buffer("count8", torch.arange(1, 9, dtype=dtype))
        self.register_buffer("lines", torch.tensor(line_steps, dtype=dtype))

    def setup(self, target, v0, a0, normals, caps, mask):
        mask = mask.bool().unsqueeze(-1)
        normals = torch.where(mask, normals, 0.)
        caps = torch.where(mask.squeeze(-1), caps, 0.)
        a0 = ball(a0, A_MAX)
        v_free = v0[:, None] + (T * self.steps[:, None]) * a0[:, None]
        left = (normals @ v0[..., None]).squeeze(-1) - caps
        rhs = caps[..., None] + (1. - self.steps / H) * left.clamp_min(0.)[..., None]
        linear = self.gv.T @ ((v_free - target[:, None]) * self.gamma[:, None])
        linear = linear + self.ga.T @ (a0[:, None] * self.wa[:, None])
        safety = torch.einsum("bki,mil->bkml", normals, self.gv_full.reshape(H, 3, 12))
        return Problem(normals, normals, mask, rhs, a0, v_free, linear.flatten(1), safety,
                       normals @ v_free.transpose(-1, -2))

    def fields(self, jerk, p):
        # Shape [B, L, 12]; L is one Newton point or the fixed line-search width.
        j = jerk.reshape(jerk.shape[0], jerk.shape[1], H, 3)
        a = self.ga @ j + p.a0[:, None, None]
        v = self.gv @ j + p.v_free[:, None]
        r = p.normal[:, None] @ v.transpose(-1, -2)
        return j, a, v, r

    def proximity(self, p, fields, shifts, sigma):
        sj, sa, sw, sr = sigma
        yj, ya, yw, yr = (field + shift[:, None] for field, shift in zip(fields, shifts, strict=True))
        lengths_j = yj.norm(dim=-1, keepdim=True)
        lengths_a = ya.norm(dim=-1, keepdim=True)
        j = yj * (J_MAX / lengths_j.clamp_min(1e-20)).clamp_max(1.)
        a = ya * (A_MAX / lengths_a.clamp_min(1e-20)).clamp_max(1.)
        excess = yr - p.rhs[:, None]
        xi = slack_prox(excess, sr, RHO_1, RHO_2, self.count4)
        xi = torch.where(p.mask[:, None, :, 0], xi, 0.)
        rr = torch.where(p.mask[:, None], torch.minimum(yr, p.rhs[:, None] + xi[..., None]), 0.)
        h = yw[..., :2]
        z = yw[..., 2]
        lengths_h = h.norm(dim=-1, keepdim=True)
        speed = torch.cat((lengths_h.squeeze(-1) - XY_MAX, z.abs() - Z_MAX), dim=-1)
        zeta = slack_prox(speed, sw, RHO_V1, RHO_V2, self.count8)
        zh = h * ((XY_MAX + zeta[..., None, None]) / lengths_h.clamp_min(1e-20)).clamp_max(1.)
        z_limit = Z_MAX + zeta[..., None]
        w = torch.cat((zh, z.clamp(-z_limit, z_limit)[..., None]), dim=-1)
        projected = j, a, w, rr
        shifted = yj, ya, yw, yr
        return Prox(projected, tuple(y - z for y, z in zip(shifted, projected, strict=True)),
                    (xi, zeta), (lengths_j, lengths_a, lengths_h), shifted)

    @staticmethod
    def gram(rows):
        return rows.transpose(-1, -2) @ rows

    @staticmethod
    def ball_jac(y, length, rad, eye3):
        length = length.clamp_min(1e-20)
        unit = y / length
        fraction = (rad / length).clamp_max(1.)
        rank = unit.unsqueeze(-1) * unit.unsqueeze(-2)
        return (1. - fraction).unsqueeze(-1) * eye3 + (
            fraction * (length > rad)).unsqueeze(-1) * rank

    def shared_hessian(self, rows, active, amount, sigma, rho):
        rows = rows * active.unsqueeze(-1)
        sums = rows.sum(dim=-2, keepdim=True)
        # Positive shared slack contributes one rank-one correction for that group.
        weight = (amount > 0.) * (sigma / (rho + sigma * active.sum(dim=-1)))
        return self.gram(rows), weight[..., None, None] * self.gram(sums)

    def gradient_hessian(self, j, p, proj, sigma):
        sj, sa, sw, sr = sigma
        dj, da, dv, dr = [x[:, 0] for x in proj.displacement]
        grad = (self.H0 @ j[..., None]).squeeze(-1) + p.linear
        mapped = sj * dj + sa * (self.ga.T @ da) + sw * (self.gv.T @ dv)
        mapped = mapped + sr * (self.gv.T @ (dr.transpose(-1, -2) @ p.normal))
        grad = grad + mapped.flatten(1)

        yj, ya, yw, yr = [x[:, 0] for x in proj.y]
        lj, la, lh = [x[:, 0] for x in proj.norms]
        xi, zeta = [x[:, 0] for x in proj.slacks]
        block_j = self.ball_jac(yj, lj, J_MAX, self.eye3)
        block_a = self.ball_jac(ya, la, A_MAX, self.eye3)
        ma = self.ga_full.reshape(H, 3, 12)
        mj = self.identity.reshape(H, 3, 12)
        hessian = self.H0 + (sj * (mj.transpose(-1, -2) @ block_j @ mj)
                              + sa * (ma.transpose(-1, -2) @ block_a @ ma)).sum(dim=1)

        mv = self.gv_full.reshape(H, 3, 12)
        unit = yw[..., :2] / lh.clamp_min(1e-20)
        axis = yw[..., 2]
        radial_rows = (unit.unsqueeze(-2) @ mv[:, :2]).squeeze(-2)
        tangent = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1)
        tangent_rows = (tangent.unsqueeze(-2) @ mv[:, :2]).squeeze(-2)
        vertical_rows = axis.sign().unsqueeze(-1) * mv[:, 2]
        active_h = lh[..., 0] > (XY_MAX + zeta.unsqueeze(-1))
        active_z = axis.abs() > (Z_MAX + zeta.unsqueeze(-1))
        speed_rows = torch.cat((radial_rows, vertical_rows), dim=-2)
        envelope, coupled = self.shared_hessian(speed_rows, torch.cat((active_h, active_z), dim=-1),
                                                zeta, sw, RHO_V2)
        tangent_weight = (1. - (XY_MAX + zeta[:, None]) / lh[..., 0].clamp_min(1e-20)).clamp_min(0.)
        tangential = tangent_rows.transpose(-1, -2) @ (tangent_rows * tangent_weight[..., None])
        hessian = hessian + sw * (envelope - coupled + tangential)

        active_r = (yr > p.rhs + xi[..., None]) & p.mask
        safety_rows = p.safety * active_r[..., None]
        summed = safety_rows.sum(dim=-2)
        weight = (xi > 0.) * sr / (RHO_2 + sr * active_r.sum(dim=-1))
        safety_gram = self.gram(safety_rows.flatten(1, 2))
        safety_coupled = summed.transpose(-1, -2) @ (summed * weight[..., None])
        hessian = hessian + sr * (safety_gram - safety_coupled)
        return grad, (hessian + hessian.transpose(-1, -2)) * .5 + 1e-8 * self.identity

    def objective(self, j, p, proj, sigma):
        objective = ((.5 * (j @ self.H0) + p.linear[:, None]) * j).sum(dim=-1)
        xi, zeta = proj.slacks
        objective = objective + (RHO_1 * xi + .5 * RHO_2 * xi.square()).sum(dim=-1)
        objective = objective + RHO_V1 * zeta + .5 * RHO_V2 * zeta.square()
        for weight, delta in zip(sigma, proj.displacement, strict=True):
            objective = objective + (.5 * weight) * delta.square().flatten(2).sum(dim=-1)
        return objective

    def newton(self, j, p, shifts, sigma):
        at_j = self.proximity(p, self.fields(j[:, None], p), shifts, sigma)
        grad, hessian = self.gradient_hessian(j, p, at_j, sigma)
        factor = torch.linalg.cholesky_ex(hessian, check_errors=False).L
        down = torch.linalg.solve_triangular(factor, -grad.unsqueeze(-1), upper=False)
        direction = torch.linalg.solve_triangular(factor.transpose(-1, -2), down, upper=True).squeeze(-1)
        candidates = j.unsqueeze(1) + self.lines[:, None] * direction.unsqueeze(1)
        prox = self.proximity(p, self.fields(candidates, p), shifts, sigma)
        merit = self.objective(candidates, p, prox, sigma)
        index = merit.argmin(dim=-1)
        return candidates.gather(1, index[:, None, None].expand(-1, 1, 12)).squeeze(1)

    def solve_primal(self, p):
        j = -(self.Hinv @ p.linear[..., None]).squeeze(-1)
        dual = tuple(torch.zeros_like(x[:, 0]) for x in self.fields(j[:, None], p))
        for outer_index in range(self.outer):
            sigma = tuple(base * self.growth**outer_index for base in self.start_penalty)
            shifts = tuple(value / weight for value, weight in zip(dual, sigma))
            for _ in range(self.inner):
                j = self.newton(j, p, shifts, sigma)
            proximal = self.proximity(p, self.fields(j[:, None], p), shifts, sigma)
            dual = tuple(weight * val[:, 0] for weight, val in zip(sigma, proximal.displacement))
        return j, proximal, dual

    def forward(self, target, v0, a0, normals, caps, mask):
        with torch.no_grad():
            p = self.setup(target, v0, a0, normals, caps, mask)
            j, prox, dual = self.solve_primal(p)
            grad = None
            if target.requires_grad:
                projected = tuple(val[:, 0] for val in prox.projected)
                # The frozen implicit system rescales to physical multipliers internally.
                scaled = tuple(val / sigma for val, sigma in zip(dual, (self.sj, self.sa, self.sw, self.sr)))
                grad = self.implicit_derivative(p, projected, scaled, tuple(val[:, 0] for val in prox.slacks))
        j = j.reshape(-1, H, 3)
        if grad is not None:
            j = ImplicitJerk.apply(target, j, grad)
        j = self.recover_feasible_jerk(j, p.a0)
        j1, a, v, r = [x[:, 0] for x in self.fields(j.flatten(1).unsqueeze(1), p)]
        xi = torch.where(p.mask.squeeze(-1), (r - p.rhs).amax(dim=-1).clamp_min(0.), 0.)
        zeta = torch.maximum((v[..., :2].norm(dim=-1) - XY_MAX).amax(dim=-1),
                             (v[..., 2].abs() - Z_MAX).amax(dim=-1)).clamp_min(0.)
        return Solution(j1.flatten(1), a, v, xi, zeta,
                        v[:, 0], (v * self.gamma[:, None]).sum(dim=1) / self.gamma.sum(), v[:, -1])
