"""Measure the four Stage 4.1 gates on the fixed GPU/Clarabel fixture."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
import torch
from torch import nn

from diff_uk_qp_gpu import DiffUKQP, K, T, ball
from uk_qp_v2_layer import Parameters, V2QP

HERE = Path(__file__).resolve().parent
MODES = ("truncated_unroll", "implicit_fp")
ACTIONS = ("v_1", "v_bar", "v_H")
INPUTS = ("v_RL", "v_0", "a_0", "N_pad", "b_pad", "mask")
GAMMA = np.array([.25, .25, .25, .5])


def save(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def stats(array):
    a = np.asarray(array, dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p10=float(np.percentile(a, 10)), p99=float(np.percentile(a, 99)),
                max=float(a.max())) if len(a) else None


def finite_counts(values):
    return dict(nan_count=int(np.isnan(values).sum()), inf_count=int(np.isinf(values).sum()))


def action_values(velocity):
    return np.stack((velocity[..., 0, :],
                     (velocity * GAMMA[:, None]).sum(axis=-2) / GAMMA.sum(),
                     velocity[..., -1, :]), axis=-2)


def gpu_inputs(data, dtype=torch.float32):
    return tuple(torch.as_tensor(data[key], device="cuda", dtype=torch.bool if key == "mask" else dtype)
                 for key in INPUTS)


def grid_cases():
    names = ("front_wall", "oblique_wall_45deg", "two_pillar_gap")
    targets = ((.66, .16, .03), (.55, .49, .02), (.68, .04, .02))
    velocities = ((.16, .07, 0.), (.15, .10, 0.), (.16, .02, 0.))
    normals = np.zeros((3, K, 3))
    normals[0, 0] = (1., 0., 0.)
    normals[1, 0] = (2**-.5, 2**-.5, 0.)
    normals[2, 0] = (.8, .6, 0.)
    normals[2, 1] = (.8, -.6, 0.)
    caps = np.zeros((3, K))
    caps[0, 0], caps[1, 0], caps[2, 0], caps[2, 1] = .16, .18, .22, .30
    return dict(v_RL=np.asarray(targets), v_0=np.asarray(velocities), a_0=np.zeros((3, 3)),
                N_pad=normals, b_pad=caps, mask=normals.any(-1), scenario=np.asarray(names),
                suite=np.asarray(names), M_raw=np.asarray((1, 1, 2)))


def forward_gate(model, data):
    inputs = gpu_inputs(data)
    with torch.no_grad():
        result = model(*inputs)
    outputs = np.stack([getattr(result, key).cpu().numpy() for key in ACTIONS], axis=1)
    fields = np.column_stack([value.detach().cpu().numpy().reshape(1000, -1) for value in result])
    velocity_error = np.linalg.norm(outputs - action_values(data["v_star"]), axis=-1)
    jerk_error = np.linalg.norm(result.j[:, :3].cpu().numpy() - data["j_star"][:, :3], axis=-1)
    errors = np.column_stack((velocity_error, jerk_error))
    m = data["M_raw"]
    strata = dict(all=np.ones(len(m), dtype=bool), M_zero=m == 0, M_1_to_10=(m > 0) & (m <= 10), M_gt_10=m > 10)
    summary = {label: {key: stats(errors[mask, index]) for index, key in enumerate((*ACTIONS, "j_0"))}
               for label, mask in strata.items()}
    counts = finite_counts(fields)
    passed = not any(counts.values()) and all(
        summary["all"][key]["mean"] < .001 and summary["all"][key]["p99"] < .005
        and summary["all"][key]["max"] < .015 for key in ("v_1", "v_H"))
    residuals = {
        "acceleration_L2_max_excess": float((result.a.norm(dim=-1).max() - 2.2).clamp_min(0).item()),
        "jerk_L2_max_excess": float((result.j.reshape(-1, 4, 3).norm(dim=-1).max() - 12.).clamp_min(0).item()),
    }
    return dict(passed=passed, errors=summary, primal_residuals=residuals, **counts), errors


def reference_velocity(qp, row, target):
    mask = row["mask"]
    result = qp.solve(target, row["v_0"], row["a_0"], row["N_pad"][mask], row["b_pad"][mask])
    solver = qp.templates[int(mask.sum())].solver
    solution = solver.get_solution()
    if str(solution.status) not in ("Solved", "AlmostSolved") or not np.isfinite(solution.x).all():
        raise RuntimeError(f"FD Clarabel did not return a finite solution: {solution.status}")
    v_free = result.velocity + T * qp.steps[:, None] * result.acceleration
    return v_free + (qp.vel_map @ np.asarray(solution.x[:12])).reshape(4, 3)


def finite_difference(data, indices):
    qp = V2QP(Parameters(4, 2.2, 12., .08))
    eps = 1e-4
    perturb = np.eye(3) * eps
    out = []
    for index in indices:
        row = {key: data[key][index] for key in INPUTS}
        target = row["v_RL"]
        derivatives = [(action_values(reference_velocity(qp, row, target + step))
                        - action_values(reference_velocity(qp, row, target - step))) / (2. * eps)
                       for step in perturb]
        out.append(np.stack(derivatives, axis=-1))
    return np.asarray(out)


def autograd_jac(model, data):
    target, *other = gpu_inputs(data)
    target.requires_grad_()
    result = model(target, *other)
    matrices = []
    for name in ACTIONS:
        v = getattr(result, name)
        gradients = [torch.autograd.grad(component.sum(), target, retain_graph=True)[0]
                     for component in v.unbind(dim=-1)]
        matrices.append(torch.stack(gradients, dim=-2).cpu().numpy())
    return np.stack(matrices, axis=1)


def cosine(left, right):
    norm_left = np.linalg.norm(left, axis=-1)
    norm_right = np.linalg.norm(right, axis=-1)
    denominator = norm_left * norm_right
    match = np.ones_like(denominator)
    match[(norm_left < 1e-10) != (norm_right < 1e-10)] = 0.
    np.divide((left * right).sum(-1), denominator, out=match, where=denominator > 1e-20)
    return np.clip(match, -1, 1)


def gradient_metrics(guess, truth, directions):
    left, right = guess.reshape(-1, 9), truth.reshape(-1, 9)
    frob = cosine(left, right)
    rng_vjp = cosine(np.einsum("noi,nko->nki", guess, directions),
                     np.einsum("noi,nko->nki", truth, directions))
    norms = np.linalg.norm(right, axis=-1)
    ratio = np.divide(np.linalg.norm(left, axis=-1), norms, out=np.ones_like(norms), where=norms > 1e-10)
    return dict(frobenius_cosine=stats(frob), random_vjp_cosine=stats(rng_vjp), magnitude_ratio=stats(ratio)), (frob, rng_vjp, ratio)


def geometry_probes(data, raw):
    return [
        dict(suite=str(data["suite"][idx]), scenario=str(data["scenario"][idx]),
             frame=int(data["frame"][idx]), halfspaces=int(data["M_raw"][idx]),
             v_H_jacobian={source: raw[key][offset, 2].tolist()
                           for source, key in (("fd", "diagnostic_fd"),
                                               *((mode, mode + "_diagnostic") for mode in MODES))})
        for offset, idx in enumerate(raw["diagnostic_indices"])
    ]


def gradient_gate(models, data, diagnostics):
    rng = np.random.default_rng(1441)
    subsets = (
        ("A_aperture", "opening", 50), ("D2", "opening", 50),
        ("D3", "closed_high_M", 50), ("D4", "closed_high_M", 25), ("B", "dense_B", 25),
    )
    indices = []
    for suite, stratum, count in subsets:
        candidates = np.flatnonzero((data["suite"] == suite) & (data["stratum"] == stratum) & (data["active"] > 0))
        if len(candidates) < count:
            raise RuntimeError(f"Gradient cohort lacks active samples for {suite}")
        indices.extend(rng.choice(candidates, count, replace=False))
    indices = np.asarray(indices)
    synthetic = grid_cases()
    truth = finite_difference(data, indices)
    probes = finite_difference(synthetic, range(3))
    directions = rng.normal(size=(len(indices), 8, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    raw = {"fd": truth, "probes_fd": probes, "indices": indices}
    reports = {}
    clearance = synthetic["N_pad"][:2, 0]
    tangent = np.column_stack((-clearance[:, 1], clearance[:, 0], np.zeros(2)))
    for tag, model in models.items():
        guess = autograd_jac(model, {key: data[key][indices] for key in INPUTS})
        guess_probes = autograd_jac(model, synthetic)
        raw[tag], raw[tag + "_probe"] = guess, guess_probes
        counts = finite_counts(np.r_[guess.ravel(), guess_probes.ravel(), truth.ravel(), probes.ravel()])
        details = {}
        for index, key in enumerate(ACTIONS):
            comparison, arrays = gradient_metrics(guess[:, index], truth[:, index], directions)
            normal_gain = np.einsum("ni,nij,nj->n", clearance, guess_probes[:2, index], clearance)
            tangent_gain = np.einsum("ni,nij,nj->n", tangent, guess_probes[:2, index], tangent)
            normal_fd = np.einsum("ni,nij,nj->n", clearance, probes[:2, index], clearance)
            tangent_fd = np.einsum("ni,nij,nj->n", tangent, probes[:2, index], tangent)
            comparison["analytic_wall_normal_gain"] = normal_gain.tolist()
            comparison["analytic_wall_tangent_gain"] = tangent_gain.tolist()
            comparison["analytic_wall_normal_gain_fd"] = normal_fd.tolist()
            comparison["analytic_wall_tangent_gain_fd"] = tangent_fd.tolist()
            comparison["probe_fd"] = probes[:, index].tolist()
            comparison["probe_autograd"] = guess_probes[:, index].tolist()
            for k, array in zip(("frob", "vjp", "ratio"), arrays, strict=True):
                raw[f"{tag}_{key}_{k}"] = array
            if not any(counts.values()):
                singular = np.linalg.svd(guess[:, index], compute_uv=False)
                comparison["singular_value_min"] = stats(singular[:, -1])
                comparison["singular_value_max"] = stats(singular[:, 0])
            similarity_pass = all(comparison[k]["median"] > .98 and comparison[k]["p10"] > .90
                                  for k in ("frobenius_cosine", "random_vjp_cosine"))
            ratio_pass = .85 <= comparison["magnitude_ratio"]["median"] <= 1.15
            wall_pass = (np.all(abs(normal_gain) < .5 * np.maximum(abs(tangent_gain), 1e-7))
                         and np.allclose(tangent_gain, tangent_fd, rtol=.15, atol=.007))
            comparison["passed"] = bool(similarity_pass and ratio_pass and wall_pass and not any(counts.values()))
            details[key] = comparison
        reports[tag] = dict(passed=details["v_bar"]["passed"] and details["v_H"]["passed"],
                            actions=details, **counts)
    raw["diagnostic_indices"] = diagnostics
    raw["diagnostic_fd"] = finite_difference(data, diagnostics)
    for tag, model in models.items():
        raw[tag + "_diagnostic"] = autograd_jac(model, {key: data[key][diagnostics] for key in INPUTS})
    return dict(passed=any(value["passed"] for value in reports.values()), epsilon_mps=1e-4,
                frames=len(indices), cohorts=Counter(data["suite"][indices].tolist()), modes=reports,
                geometry_probes=geometry_probes(data, raw)), raw


def latency_mode(model, data, repeats=200):
    import gc

    pool = gpu_inputs(data)
    size = pool[0].shape[0]
    indices = [torch.arange(i * 256, (i + 1) * 256, device="cuda") % size for i in range(repeats)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        batch = tuple(value[:256].clone() for value in pool)
        batch[0].requires_grad_()
        for _ in range(15):
            output = model(*batch)
            torch.autograd.grad(output.v_H.sum(), batch[0])
        del output
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    forward_samples, backward_samples, total_samples = [], [], []
    method = "cuda_graph_replay"
    graph_f, graph_b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_f, stream=stream):
        output = model(*batch)
        objective = output.v_H.sum()
    with torch.cuda.graph(graph_b, stream=stream, pool=graph_f.pool()):
        gradient = torch.autograd.grad(objective, batch[0], retain_graph=True)[0]
    start, middle, stop = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for index in indices:
        with torch.no_grad():
            for dest, source in zip(batch, pool, strict=True):
                dest.copy_(source.index_select(0, index))
        torch.cuda.synchronize()
        start.record()
        graph_f.replay()
        middle.record()
        graph_b.replay()
        stop.record()
        torch.cuda.synchronize()
        forward_samples.append(start.elapsed_time(middle))
        backward_samples.append(middle.elapsed_time(stop))
        total_samples.append(start.elapsed_time(stop))
    if not torch.isfinite(gradient).all().item():
        raise FloatingPointError("Nonfinite gradient in latency run")
    peak = (torch.cuda.max_memory_allocated() - baseline) / 1e6
    eager = model(*batch)
    eager_gradient = torch.autograd.grad(eager.v_H.sum(), batch[0])[0]
    torch.testing.assert_close(output.v_H, eager.v_H, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(gradient, eager_gradient, atol=2e-5, rtol=2e-5)
    total = stats(total_samples)
    return dict(method=method, batch=256, samples=repeats, forward_ms=stats(forward_samples),
                backward_ms=stats(backward_samples), total_ms=total, peak_increment_MB=peak,
                passed=total["mean"] <= 8. and peak < 200.)


def toy_gate(model):
    cases = grid_cases()
    # In the opening case, face the two normals into opposite walls.
    # Their common tangent leads forward through the opening.
    corridor_tangent = np.array([.96, .28, 0.])
    corridor_normal = np.array([-.28, .96, 0.])
    cases["N_pad"][2, :2] = (corridor_normal, -corridor_normal)
    cases["b_pad"][2, :2] = (.055, .055)
    cases["v_0"][2] = .16 * corridor_tangent - .035 * corridor_normal
    tasks = (("wall", 0, (.36, .55, 0.)), ("gap", 2, .53 * corridor_tangent))
    controls = ("diff", "straight_through", "pullback_only")
    histories, reports = {}, {}
    count = len(tasks) * len(controls)
    which = np.repeat([task[1] for task in tasks], len(controls))
    _, *contexts = gpu_inputs({key: cases[key][which] for key in INPUTS})
    goal = torch.as_tensor(np.asarray([task[2] for task in tasks for _ in controls]),
                           dtype=torch.float32, device="cuda")
    torch.manual_seed(5414)
    hidden, action = nn.Linear(2, 12).cuda(), nn.Linear(12, 3).cuda()
    w1 = nn.Parameter(hidden.weight.detach().repeat(count, 1, 1))
    b1 = nn.Parameter(hidden.bias.detach().repeat(count, 1))
    w2 = nn.Parameter(.04 * action.weight.detach().repeat(count, 1, 1))
    b2 = nn.Parameter(torch.tensor([[1.1, -.025, .01]] * 3 + [[.35, -.7, .01]] * 3, device="cuda"))
    optimizer = torch.optim.Adam((w1, b1, w2, b2), lr=.012)
    context_input = torch.tensor([.4, -.7], device="cuda")
    method = torch.arange(count, device="cuda") % len(controls)
    history = []
    for _ in range(300):
        features = (w1 @ context_input + b1).tanh()
        proposal = ((w2 @ features.unsqueeze(-1)).squeeze(-1) + b2).tanh()
        raw = torch.cat((ball(.8 * proposal[:, :2], .8), .3 * proposal[:, 2:]), dim=-1)
        executed = model(raw, *contexts).v_H
        ste = executed.detach() + raw - raw.detach()
        surrogate = torch.where((method == 0).unsqueeze(-1), executed, ste)
        value = -(executed.detach() - goal).square().sum(dim=-1)
        loss = torch.where(method == 2, (raw - executed.detach()).square().sum(dim=-1),
                           (surrogate - goal).square().sum(dim=-1)).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(torch.cat((raw.detach(), executed.detach(), value.unsqueeze(-1)), dim=1))
    histories_all = torch.stack(history, dim=1).cpu().numpy()
    for index, (name, _, _) in enumerate(tasks):
        reports[name] = {}
        for offset, control in enumerate(controls):
            trajectory = histories_all[index * len(controls) + offset]
            histories[name + "_" + control] = trajectory
            improvement = float(np.mean(trajectory[-20:, -1]) - trajectory[0, -1])
            tangent_gain = float(np.mean(trajectory[-20:, 1]) - trajectory[0, 1])
            reports[name][control] = dict(q_initial=float(trajectory[0, -1]),
                                          q_final_mean_20=float(np.mean(trajectory[-20:, -1])),
                                          q_improvement=improvement, raw_y_shift_mps=tangent_gain,
                                          raw_initial=trajectory[0, :3].tolist(),
                                          raw_final=trajectory[-1, :3].tolist(),
                                          finite=bool(np.isfinite(trajectory).all()))
        diff = reports[name]["diff"]
        pullback = reports[name]["pullback_only"]
        reports[name]["passed"] = bool(diff["finite"] and diff["q_improvement"] > .01
                                       and diff["q_final_mean_20"] > pullback["q_final_mean_20"] + .005
                                       and abs(diff["raw_y_shift_mps"]) > .05)
    return dict(passed=all(row["passed"] for row in reports.values()), optimizer_steps_per_trial=300,
                trials=reports, td3_steps=0,
                gap_fixture=dict(tangent=corridor_tangent.tolist(), lateral_normal=corridor_normal.tolist(),
                                 caps_mps=cases["b_pad"][2, :2].tolist(), goal_mps=goal[-1].tolist(),
                                 initial_velocity_mps=cases["v_0"][2].tolist()),
                criteria=dict(min_q_gain=.01, min_q_margin_vs_pullback=.005, min_abs_raw_y_shift_mps=.05)), histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toy-only", action="store_true", help="Recheck the revised toy fixture using the locked solver profile.")
    parser.add_argument("--warm-steps", type=int, default=638)
    parser.add_argument("--diff-steps", type=int, default=12)
    parser.add_argument("--penalties", type=float, nargs=4, default=(.003, .2, 6., 50.))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.preferred_linalg_library("cusolver")
    torch.set_num_threads(1)
    device = torch.cuda.get_device_name(0)
    if "RTX 4080 SUPER" not in device:
        raise RuntimeError(f"Benchmark requires RTX 4080 SUPER, got {device}")
    path = HERE / "real_frames_1000.npz"
    with np.load(path) as file:
        data = {key: file[key] for key in file.files}
    fixture_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    contract = json.loads((HERE / "contract_audit.json").read_text())
    if fixture_sha != contract["fixture"]["sha256"] or len(data["v_RL"]) != 1000:
        raise RuntimeError("Fixture failed integrity check")
    if args.toy_only:
        output = HERE / "stage4_1_gate_report.json"
        report = json.loads(output.read_text())
        if report["fixture_sha256"] != fixture_sha:
            raise RuntimeError("Previous gate report uses a different fixture")
        settings = report["solver_settings"]
        chosen = report["evaluated_toy_mode"]
        model = DiffUKQP(warm_steps=settings["warm_steps"], diff_steps=settings["diff_steps"],
                         penalties=tuple(settings["penalties"]), mode=chosen).cuda()
        started = perf_counter()
        revised, histories = toy_gate(model)
        revised["wall_seconds"] = perf_counter() - started
        report.setdefault("gate4_original_fixture", report["gate_results"]["gate4"])
        report["gate4_fixture_revision"] = ("The original two forward-facing constraint normals closed the goal direction. "
                                            "The revised opposing side-wall normals leave a traversable tangent; thresholds are unchanged.")
        report["gate_results"]["gate4"] = revised
        report["passed_all"] = all(row["passed"] for row in report["gate_results"].values())
        measured = HERE / "bench_measurements.npz"
        with np.load(measured) as previous:
            raw = {key: previous[key] for key in previous.files}
        raw.update(histories)
        if "diagnostic_fd" in raw:
            report["gate_results"]["gate2"]["geometry_probes"] = geometry_probes(data, raw)
        np.savez_compressed(measured, **raw)
        from plot_bench import latency_and_toys

        latency_and_toys(report, raw)
        save(output, report)
        print("gate4", "PASS" if revised["passed"] else "FAIL", flush=True)
        return 0 if report["passed_all"] else 2
    models = {mode: DiffUKQP(warm_steps=args.warm_steps, diff_steps=args.diff_steps,
                             penalties=tuple(args.penalties), mode=mode).cuda() for mode in MODES}
    report = dict(ticket="Stage4.1-Diff-UK-QP-Bench", device=device, torch_version=torch.__version__,
                  cuda_version=torch.version.cuda, td3_steps=0, dtype="float32", fixture_sha256=fixture_sha,
                  solver_settings=vars(args), gate_results={})
    output = HERE / "stage4_1_gate_report.json"
    diagnostics = [int(np.argmin(np.where((data["suite"] == suite) & (data["active"] > 0),
                                         data["braking_margin_m"], np.inf))) for suite in ("A_aperture", "D2", "D3", "B")]
    raw = {}

    def execute(name, callback):
        started = perf_counter()
        try:
            part, arrays = callback()
            raw.update(arrays)
        except Exception:
            part = dict(passed=False, error=traceback.format_exc())
            print(part["error"], flush=True)
        part["wall_seconds"] = perf_counter() - started
        report["gate_results"][name] = part
        save(output, report)
        print(name, "PASS" if part["passed"] else "FAIL", flush=True)
        return part

    def forward():
        measures, errors = forward_gate(models["implicit_fp"], data)
        return measures, {"forward_errors": errors}

    execute("gate1", forward)
    gradients = execute("gate2", lambda: gradient_gate(models, data, diagnostics))

    def latency():
        rows = {}
        for mode, model in models.items():
            try:
                rows[mode] = latency_mode(model, data)
            except Exception:
                rows[mode] = dict(passed=False, error=traceback.format_exc())
        qualified = [mode for mode in MODES if rows[mode]["passed"]
                     and gradients.get("modes", {}).get(mode, {}).get("passed")]
        winner = min(qualified, key=lambda key: rows[key]["total_ms"]["mean"]) if qualified else None
        return dict(passed=winner is not None, modes=rows, winner=winner), {}

    timing = execute("gate3", latency)
    chosen = timing.get("winner") or ("implicit_fp" if "modes" in gradients else "truncated_unroll")
    execute("gate4", lambda: toy_gate(models[chosen]))
    report["evaluated_toy_mode"] = chosen
    report["passed_all"] = all(row["passed"] for row in report["gate_results"].values())
    report["recommended_action"] = "v_H" if report["passed_all"] else None
    report["bench_preferred_action"] = "v_H" if gradients.get("modes", {}).get(chosen, {}).get("passed") else None
    with torch.no_grad():
        fp64 = DiffUKQP(warm_steps=args.warm_steps, diff_steps=args.diff_steps, mode="implicit_fp",
                       penalties=tuple(args.penalties), dtype=torch.float64).cuda()
        indices = np.linspace(0, 999, 20, dtype=int)
        double = fp64(*gpu_inputs({key: data[key][indices] for key in INPUTS}, torch.float64))
        report["float64_smoke"] = dict(frames=len(indices), dtype=str(double.j.dtype),
                                      **finite_counts(double.v.cpu().numpy()),
                                      v_H_error_mps=stats(np.linalg.norm(
                                          double.v_H.cpu().numpy() - data["v_star"][indices, -1], axis=-1)))
    raw["diagnostic_indices"] = np.asarray(diagnostics)
    np.savez_compressed(HERE / "bench_measurements.npz", **raw)
    save(output, report)
    from plot_bench import make_plots

    make_plots(report, data, raw, models[chosen])
    return 0 if report["passed_all"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
