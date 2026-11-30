"""Audit the environment and measure exclusive groups in ten frozen ADMM steps."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
import torch

from diff_uk_qp_gpu import DiffUKQP, ball, shared_slack
from run_bench_gates import INPUTS, gpu_inputs, save

HERE = Path(__file__).resolve().parent
OLD = HERE.parent
ASSETS = ("diff_uk_qp_gpu.py", "stage4_1_gate_report.json", "contract_audit.json", "real_frames_1000.npz")


def fingerprints():
    return {name: hashlib.sha256((OLD / name).read_bytes()).hexdigest() for name in ASSETS}


def compile_probe():
    try:
        f = torch.compile(lambda a, b: (a + b).square(), fullgraph=True)
        x = torch.ones(32, device="cuda")
        torch.testing.assert_close(f(x, x), x * 4)
        torch.cuda.synchronize()
        return dict(api_available=True, gpu_probe_passed=True)
    except Exception:
        return dict(api_available=hasattr(torch, "compile"), gpu_probe_passed=False,
                    error=traceback.format_exc(limit=5))


def inspect_steps(model, p, z, u):
    def step(z, u, measure):
        zj, za, zw, zr = z
        uj, ua, uw, ur = u
        def products():
            rhs = model.sj * (zj - uj) - p.linear
            rhs += model.sa * (model.ga.T @ (za - ua - p.a_free))
            rhs += model.sw * (model.gv.T @ (zw - uw - p.v_free))
            rhs += model.sr * (model.gv.T @ ((zr - ur - p.r_free).transpose(-1, -2) @ p.normals))
            return rhs
        rhs = measure("matrix_multiply", products)
        def solve():
            t = torch.linalg.solve_triangular(p.L, rhs.reshape(-1, 12, 1), upper=False)
            return torch.linalg.solve_triangular(p.L.transpose(-1, -2), t, upper=True).reshape_as(zj)
        j = measure("cholesky_solve", solve)
        fields = measure("matrix_multiply", lambda: model.primal_fields(j, p))
        yj, ya, yw, yr = measure("relaxation_and_elementwise", lambda: tuple(
            model.alpha * field + (1. - model.alpha) * value + multiplier
            for field, value, multiplier in zip(fields, z, u)))
        jj, aa = measure("l2_ball_projection", lambda: (ball(yj, 12.), ball(ya, 2.2)))
        d = measure("relaxation_and_elementwise", lambda: yr - p.bound)
        xi = measure("sort_cumsum_4", lambda: shared_slack(d, model.sr, 40., 400.))
        rr = measure("relaxation_and_elementwise", lambda: torch.where(
            p.mask, torch.minimum(yr, p.bound + xi.unsqueeze(-1)), 0.))
        def excess():
            return torch.cat((yw[..., :2].norm(dim=-1) - .8, yw[..., 2].abs() - .3), dim=-1)
        ds = measure("relaxation_and_elementwise", excess)
        zz = measure("sort_cumsum_8", lambda: shared_slack(ds, model.sw, 100., 1000.))
        def speed():
            radius = .3 + zz[:, None]
            return torch.cat((ball(yw[..., :2], .8 + zz[:, None, None]),
                              yw[..., 2].clamp(-radius, radius).unsqueeze(-1)), dim=-1)
        ww = measure("l2_ball_projection", speed)
        new_z = (jj, aa, ww, rr)
        new_u = measure("dual_update", lambda: tuple(y - residue for y, residue in zip(
            (yj, ya, yw, yr), new_z)))
        return j, new_z, new_u

    # Time the same 10-step segment as a CUDA graph so host dispatch does not inflate the splits.
    from collections import defaultdict
    pairs = defaultdict(list)
    def measure(name, function):
        start, stop = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        start.record()
        result = function()
        stop.record()
        pairs[name].append((start, stop))
        return result
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            _, z, u = step(z, u, measure)
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    times = {name: sum(a.elapsed_time(b) for a, b in group) for name, group in pairs.items()}
    total = sum(times.values())
    return {name: dict(segment_10_ms=ms, mean_step_ms=ms / 10, share=ms / total)
            for name, ms in times.items()}


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.preferred_linalg_library("cusolver")
    if "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The benchmark requires RTX 4080 SUPER")
    profile = dict(ticket="Stage4.1b-GPU-Forward-Speedup", stage41_assets=fingerprints(),
                   torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                   triton=importlib.metadata.version("triton"),
                   toolchain={name: shutil.which(name) for name in ("nvcc", "g++", "gcc", "clang++", "cl", "ninja")})
    with np.load(OLD / "real_frames_1000.npz") as f:
        inputs = gpu_inputs({key: f[key][:256] for key in INPUTS})
    model = DiffUKQP(mode="implicit_fp").cuda()
    with torch.no_grad():
        p = model.prepare(*inputs)
        _, z, u, _ = model.warm_start(p, 320)
        profile["original_650_step_admm"] = dict(batch=256, K=36, profiled_steps=10,
            segment="steps 321–330; CUDA events captured inside one graph; shares of instrumented groups",
            components=inspect_steps(model, p, z, u))
    profile["torch_compile"] = compile_probe()
    profile["corrected_moreau_gradient"] = "Use sigma * (shifted_y - prox) = mu + sigma * (primal - prox)."
    save(HERE / "env_and_profile.json", profile)
    print(json.dumps({key: val for key, val in profile.items() if key != "torch_compile"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
