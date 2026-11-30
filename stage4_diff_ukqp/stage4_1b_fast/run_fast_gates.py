"""Re-run the frozen gates and compare mixed versus all-high-pressure GPU batches."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import traceback
from types import FunctionType

import numpy as np
import torch

from alm_ssn_gpu import ALMSSN
from profile_original import fingerprints
from run_bench_gates import (INPUTS, forward_gate, gpu_inputs, gradient_gate, save, stats, toy_gate)

HERE = Path(__file__).resolve().parent
OLD = HERE.parent
MODES = ("eager", "cuda_graph")
LOADS = ("mixed", "worst")
REPEATS = 200


def evaluate_latency(model, data, workload, mode, repeats=REPEATS):
    dataset = gpu_inputs(data)
    n = len(data["v_RL"])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        batch = tuple(value.index_select(0, torch.arange(256, device="cuda") % n) for value in dataset)
        batch[0].requires_grad_()
        schedule = [torch.arange(i * 256, (i + 1) * 256, device="cuda") % n for i in range(repeats)]
        for _ in range(15):
            warm = model(*batch)
            torch.autograd.grad(warm.v_H.sum(), batch[0])
        del warm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if mode == "cuda_graph":
        forward_graph, backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(forward_graph, stream=stream):
            captured = model(*batch)
            objective = captured.v_H.sum()
        with torch.cuda.graph(backward_graph, stream=stream, pool=forward_graph.pool()):
            gradient = torch.autograd.grad(objective, batch[0], retain_graph=True)[0]
        for _ in range(4):
            forward_graph.replay()
            backward_graph.replay()
        torch.cuda.synchronize()
    start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    samples = []
    for ids in schedule:
        with torch.no_grad():
            for dest, source in zip(batch, dataset, strict=True):
                dest.copy_(source.index_select(0, ids))
        torch.cuda.synchronize()
        start.record()
        if mode == "cuda_graph":
            forward_graph.replay()
        else:
            captured = model(*batch)
            objective = captured.v_H.sum()
        middle.record()
        if mode == "cuda_graph":
            backward_graph.replay()
        else:
            gradient = torch.autograd.grad(objective, batch[0])[0]
        end.record()
        torch.cuda.synchronize()
        samples.append([start.elapsed_time(middle), middle.elapsed_time(end), start.elapsed_time(end)])
    allocated = (torch.cuda.max_memory_allocated() - baseline) / 1e6
    graph_vs_eager = None
    if mode == "cuda_graph":
        eager = model(*batch)
        eager_gradient = torch.autograd.grad(eager.v_H.sum(), batch[0])[0]
        torch.testing.assert_close(captured.v_H, eager.v_H, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(gradient, eager_gradient, atol=2e-5, rtol=2e-5)
        graph_vs_eager = dict(action_max=float((captured.v_H - eager.v_H).abs().max().item()),
                              vjp_max=float((gradient - eager_gradient).abs().max().item()))
    array = np.asarray(samples)
    total = stats(array[:, 2])
    return dict(workload=workload, mode=mode, count=repeats, batch=256, K=36, pool_frames=n,
                forward_ms=stats(array[:, 0]), backward_ms=stats(array[:, 1]), total_ms=total,
                peak_increment_MB=allocated, graph_eager_max_diff=graph_vs_eager,
                passed=total["mean"] <= 8. and total["p99"] <= 10. and allocated < 200.), array


def load_split(data):
    worst = (data["M_raw"] >= 10) & (data["active"] > 0) & np.isin(data["suite"], ("D3", "D4", "B"))
    if not worst.any():
        raise RuntimeError("Missing high-pressure load")
    return {"mixed": data, "worst": {key: data[key][worst] for key in data}}, worst


def revised_gradient(result):
    metrics = result["modes"]["implicit_fp"]["actions"]["v_H"]
    result["gate_v_H"] = metrics
    good = all(metrics[k]["median"] > .98 and metrics[k]["p10"] > .90
               for k in ("frobenius_cosine", "random_vjp_cosine"))
    good &= .85 <= metrics["magnitude_ratio"]["median"] <= 1.15
    good &= np.max(np.abs(metrics["analytic_wall_normal_gain"])) < 1e-6
    mode = result["modes"]["implicit_fp"]
    result["passed"] = bool(good and mode["nan_count"] == 0 and mode["inf_count"] == 0)
    return result


def measure_gradient(model, data):
    # The previous plotting helper assumes both modes. Reuse its sampling, FD,
    # and metric computation with the geometry schema narrowed to implicit_fp.
    def selected_probes(dataset, raw):
        return [dict(suite=str(dataset["suite"][index]), scenario=str(dataset["scenario"][index]),
                     frame=int(dataset["frame"][index]), halfspaces=int(dataset["M_raw"][index]),
                     v_H_jacobian={key: raw[name][offset, 2].tolist() for key, name in
                                   (("fd", "diagnostic_fd"), ("implicit_fp", "implicit_fp_diagnostic"))})
                for offset, index in enumerate(raw["diagnostic_indices"])]

    measured = FunctionType(gradient_gate.__code__, gradient_gate.__globals__ | {"geometry_probes": selected_probes},
                            gradient_gate.__name__)
    indices = [int(np.argmin(np.where((data["suite"] == suite) & (data["active"] > 0),
                                     data["braking_margin_m"], np.inf)))
               for suite in ("A_aperture", "D2", "D3", "B")]
    result, arrays = measured({"implicit_fp": model}, data, indices)
    return revised_gradient(result), arrays


def toy_retention(result, raw, baseline):
    def extra_variation(tail):
        # A monotonic tail has zero oscillation, even when it keeps improving.
        return float(np.abs(np.diff(tail)).sum() - abs(tail[-1] - tail[0]))

    with np.load(OLD / "bench_measurements.npz") as frozen:
        baseline_trajectories = {task: frozen[task + "_diff"][:, -1] for task in ("wall", "gap")}
    for task in ("wall", "gap"):
        trial = result["trials"][task]
        current = trial["diff"]
        incumbent = baseline["gate_results"]["gate4"]["trials"][task]["diff"]
        change = current["q_improvement"] - incumbent["q_improvement"]
        series = raw[task + "_diff"][:, -1]
        previous = baseline_trajectories[task]
        peak_diff = float(np.max(np.abs(series - previous)))
        current_oscillation, baseline_oscillation = map(extra_variation, (series[-20:], previous[-20:]))
        current.update(stage41_q_improvement=incumbent["q_improvement"],
                       q_gain_difference=change, q_tail_peak_to_peak=float(np.ptp(series[-20:])),
                       stage41_q_tail_peak_to_peak=float(np.ptp(previous[-20:])),
                       q_trajectory_max_absolute_difference=peak_diff,
                       q_tail_oscillation=current_oscillation, stage41_q_tail_oscillation=baseline_oscillation)
        original = (current["finite"] and current["q_improvement"] > .01
                    and current["q_final_mean_20"] > trial["pullback_only"]["q_final_mean_20"] + .005
                    and abs(current["raw_y_shift_mps"]) > .05)
        trial["passed"] = bool(original and abs(change) <= .001 and peak_diff <= .001
                               and current_oscillation <= baseline_oscillation + .0001)
    result["passed"] = all(group["passed"] for group in result["trials"].values())
    result["retention_tolerance"] = dict(q_gain_absolute=.001, q_trajectory_max_difference=.001,
                                        excess_oscillation_above_baseline=.0001)
    result["oscillation_definition"] = "Final 20 Q points: total variation minus absolute end-to-end change."
    return result


def revised_toys(model, baseline):
    result, raw = toy_gate(model)
    result = toy_retention(result, raw, baseline)
    return result, raw


def run_track(track, model, data, baseline, report, out, args):
    raw = {}
    result = report["tracks"].setdefault(track, {})

    def gate(label, fn):
        started = perf_counter()
        try:
            current, measurements = fn()
            raw.update(measurements)
        except Exception:
            current = dict(passed=False, error=traceback.format_exc())
            print(current["error"], flush=True)
        current["wall_seconds"] = perf_counter() - started
        result[label] = current
        save(out, report)
        print(f"{track} {label} {'PASS' if current['passed'] else 'FAIL'}", flush=True)

    def forward():
        measures, error = forward_gate(model, data)
        return measures, {"forward_errors": error}

    def latency():
        split, worst = load_split(data)
        timings, samples = {}, {}
        for mode in MODES:
            timings[mode] = {}
            for load in LOADS:
                try:
                    record, values = evaluate_latency(model, split[load], load, mode, args.latency_repeats)
                    samples[f"{mode}_{load}_ms"] = values
                except Exception:
                    record = dict(passed=False, error=traceback.format_exc())
                    print(record["error"], flush=True)
                timings[mode][load] = record
                print(f"{track} {mode} {load}: {record.get('total_ms')}", flush=True)
        fastest = [mode for mode in MODES if all(timings[mode][load]["passed"] for load in LOADS)]
        qualified = min(fastest, key=lambda mode: max(timings[mode][load]["total_ms"]["mean"] for load in LOADS),
                        default=None)
        return dict(passed=qualified is not None and args.latency_repeats == REPEATS, best_mode=qualified,
                    timings=timings, required_repeats=REPEATS,
                    worst_pool=dict(count=int(worst.sum()), minimum_M=int(data["M_raw"][worst].min()),
                                    maximum_M=int(data["M_raw"][worst].max()),
                                    counts_by_suite={name: int(np.count_nonzero(worst & (data["suite"] == name)))
                                                     for name in ("B", "D3", "D4")})), samples

    measured_path = HERE / f"{track}_measurements.npz"
    if args.gradient_only or args.recheck_toys:
        if not measured_path.is_file():
            raise RuntimeError("The existing measurements are required for an isolated Gate 2 rerun")
        with np.load(measured_path) as old:
            raw.update({key: old[key] for key in old.files})
        if args.gradient_only:
            gate("gate2", lambda: measure_gradient(model, data))
        if args.recheck_toys:
            record = result["gate4"]
            result["gate4"] = toy_retention(record, raw, baseline)
            print(f"{track} archived Gate 4 {'PASS' if record['passed'] else 'FAIL'}", flush=True)
            save(out, report)
    else:
        gate("gate1", forward)
        gate("gate2", lambda: measure_gradient(model, data))
        gate("gate3", latency)
        gate("gate4", lambda: revised_toys(model, baseline))
    np.savez_compressed(measured_path, **raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("track_a", "track_b"), default="track_a")
    parser.add_argument("--gradient-only", action="store_true")
    parser.add_argument("--recheck-toys", action="store_true",
                        help="Re-evaluate the stored 300-step traces against the frozen baseline.")
    parser.add_argument("--outer", type=int, default=7)
    parser.add_argument("--inner", type=int, default=4)
    parser.add_argument("--start-penalty", type=float, nargs=4,
                        default=(.023371768255103016, 6.109228797830229, .8700617745154294, 230.82745572732404))
    parser.add_argument("--growth", type=float, default=1.993606541357017)
    parser.add_argument("--latency-repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.preferred_linalg_library("cusolver")
    actual = fingerprints()
    profile = json.loads((HERE / "env_and_profile.json").read_text())
    contract = json.loads((OLD / "contract_audit.json").read_text())
    if actual != profile["stage41_assets"] or actual["real_frames_1000.npz"] != contract["fixture"]["sha256"]:
        raise RuntimeError("Blocked: frozen Stage 4.1 asset fingerprint mismatch")
    if "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected RTX 4080 SUPER")
    baseline = json.loads((OLD / "stage4_1_gate_report.json").read_text())
    with np.load(OLD / "real_frames_1000.npz") as file:
        data = {key: file[key] for key in file.files}
    out = HERE / "stage4_1b_gate_report.json"
    report = (json.loads(out.read_text()) if out.exists() else
              dict(ticket="Stage4.1b-GPU-Forward-Speedup", gpu=profile["gpu"], training_steps=0,
                   action="v_H", differentiation="implicit_fp", stage41_assets=actual, tracks={}))
    report["selected_track"] = None
    report["passed_all"] = False
    if args.track == "track_a":
        model = ALMSSN(outer=args.outer, inner=args.inner, start_penalty=tuple(args.start_penalty),
                       growth=args.growth, line_steps=(1., .5, .25, .125, .0625, .03125, 0.)).cuda()
        settings = dict(outer=args.outer, inner=args.inner, factor_solve_count=args.outer * args.inner,
                        penalty=args.start_penalty, growth=args.growth)
    else:
        from fused_runtime import FusedUKQP

        model = FusedUKQP().cuda()
        settings = model.describe()
    if args.gradient_only or args.recheck_toys:
        if report["tracks"][args.track]["settings"] != json.loads(json.dumps(settings)):
            raise RuntimeError("Cannot combine an isolated gradient rerun with another solver configuration")
    else:
        report["tracks"][args.track] = {"settings": settings}
    run_track(args.track, model, data, baseline, report, out, args)
    qualified = [track for track, row in report["tracks"].items()
                 if all(row.get(gate, {}).get("passed") for gate in ("gate1", "gate2", "gate3", "gate4"))]
    report["selected_track"] = qualified[-1] if qualified else None
    report["passed_all"] = bool(qualified)
    report["stage42_unlocked"] = bool(qualified)
    if fingerprints() != actual:
        raise RuntimeError("Frozen Stage 4.1 asset changed during evaluation")
    save(out, report)
    from plot_fast import generate

    generate(report, baseline)
    return 0 if qualified else 2


if __name__ == "__main__":
    raise SystemExit(main())
