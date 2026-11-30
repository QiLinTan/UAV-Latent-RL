"""Re-solve the logged timeout inputs in isolation, without replaying training."""

from collections import Counter
import json
import os

import numpy as np

from stage5_paths import BLACKBOX, HERE, ROOT, read, write
from uk_qp_v2_layer import Parameters, V2QP


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Timeout probe requires an empty CUDA device mask")
    freeze = read(ROOT / "uk_qp_v2_2_decoupled/summary_report.json")["freeze"]
    solver = V2QP(Parameters(**freeze["parameters"]))
    events = [json.loads(line) for line in (HERE / "solver_fallback_events.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = [event for event in events if event["group"] == BLACKBOX and event["status"] == "MaxTime"]
    rows = []
    for event in cases:
        plan = solver.solve(event["target"], event["v_0"], event["a_0"],
                            np.asarray(event["halfspace_normals"], dtype=float).reshape(-1, 3), event["halfspace_bounds"])
        row = {key: plan.diagnostic[key] for key in ("status", "fallback", "residual", "iterations", "clarabel_ms", "elapsed_ms")}
        rows.append(dict(step=event["step"], **row))
    durations = [row["clarabel_ms"] for row in rows if row["clarabel_ms"] is not None]
    result = dict(cases=len(cases), time_limit_ms=1000*solver.settings.time_limit,
                  replayed_statuses=dict(Counter(row["status"] for row in rows)),
                  replayed_fallbacks=sum(row["fallback"] for row in rows), max_clarabel_ms=max(durations, default=None),
                  median_clarabel_ms=float(np.median(durations)) if durations else None, rows=rows,
                  training_transitions=0, evaluation_rollouts=0, method="Frozen QP on archived coefficients, single CPU thread")
    write(HERE / "blackbox_timeout_probe.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    main()
