"""Recheck the tripped gate's saved QP inputs without environment or training work."""

from collections import Counter
import json
import os
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from stage5_paths import sha
from t5_wiring import GROUP, HERE, ROOT, RUN, TICKET
from uk_qp_v2_layer import Parameters, V2QP
from wiring_environment import read, write


def event_rows(name):
    return [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines()]


def run_case(solver, event):
    normals = np.asarray(event["halfspace_normals"], dtype=float).reshape(-1, 3)
    began = perf_counter_ns()
    plan = solver.solve(event["target"], event["v_0"], event["a_0"], normals, event["halfspace_bounds"])
    wall_ms = (perf_counter_ns() - began) / 1e6
    keys = ("status", "fallback", "residual", "iterations", "clarabel_ms", "elapsed_ms", "reused_solver")
    return dict(step=event["step"], wall_ms=wall_ms, **{key: plan.diagnostic[key] for key in keys})


def summarize(rows, time_field):
    times = [row[time_field] for row in rows if row[time_field] is not None]
    return dict(statuses=dict(Counter(row["status"] for row in rows)),
                fallbacks=sum(row["fallback"] for row in rows), min_ms=min(times), median_ms=median(times),
                max_ms=max(times))


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Isolated solver diagnosis requires CUDA_VISIBLE_DEVICES=''")
    status = read(HERE / "run_status.json")
    if status["status"] != "paused" or status["pause_gate"] != "configured_training_gate":
        raise RuntimeError("No configured training gate to investigate")
    last = status["step"]
    checkpoint_path = RUN / "resume.pt"
    saved = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    assert saved["core"]["step"] == status["checkpoint_step"] and saved["contract"]["group"] == GROUP
    assert all(key in saved for key in ("agent", "replay", "environment", "action_rng", "rng", "cuda_rng", "state"))
    checkpoint = dict(path=str(checkpoint_path), step=saved["core"]["step"], sha256=sha(checkpoint_path),
                      wall_seconds=saved["core"]["wall_seconds"], critic_updates=saved["agent"]["updates"],
                      main_replay_rows=saved["replay"]["main"]["size"],
                      success_replay_rows=sum(ring["size"] for ring in saved["replay"]["success"]),
                      pending=saved["replay"]["pending"] is not None)
    events = [row for row in event_rows("solver_fallback_events.jsonl") if last-10000 < row["step"] <= last]
    retries = [row for row in event_rows("solver_retry_events.jsonl") if last-10000 < row["step"] <= last]
    freeze = read(ROOT / "uk_qp_v2_2_decoupled/summary_report.json")["freeze"]
    cases = [event for event in events if event["status"] == "MaxTime"]
    params = Parameters(**freeze["parameters"])
    cached = V2QP(params)
    trials = {"fresh_per_case": [run_case(V2QP(params), event) for event in cases],
              "reused_template": [run_case(cached, event) for event in cases]}
    captured = [row for row in retries if row["fallback"]]
    assert [row["step"] for row in captured] == [row["step"] for row in cases]
    result = dict(ticket=TICKET, stage="paused_timeout_diagnosis", checkpoint=checkpoint,
                  checkpoint_step=status["checkpoint_step"],
                  gate_step=last, rolling_fallbacks=len(events), total_logged_retries=len(retries),
                  retry_final_statuses=dict(Counter(row["final_status"] for row in retries)),
                  actual_retry_recoveries=len(retries)-len(captured), compared_cases=len(cases),
                  live_clarabel_time=summarize(cases, "clarabel_solve_ms"),
                  live_wrapped_wall_time=summarize(cases, "qp_wall_ms"),
                  gpu_v_H_all_finite=all(row["gpu_diff_v_H_finite"] for row in cases),
                  halfspace_counts=dict(Counter(str(row["M"]) for row in cases)),
                  time_limit_ms=1000*cached.settings.time_limit, worker_count=1,
                  cuda_visible_devices="", training_transitions=0, evaluation_rollouts=0,
                  isolated={mode: dict(clarabel=summarize(rows, "clarabel_ms"),
                                       wrapped_wall=summarize(rows, "wall_ms"), rows=rows)
                            for mode, rows in trials.items()})
    write(HERE / "timeout_gate_diagnosis.json", result)
    print(json.dumps({**result, "isolated": {mode: entry["clarabel"] for mode, entry in result["isolated"].items()}}))


if __name__ == "__main__":
    main()
