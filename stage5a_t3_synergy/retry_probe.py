"""Exercise the bounded training-only MaxTime retry with the native CPU QP."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from fallback_interaction import FallbackInteraction
from stage5_paths import BLACKBOX, HERE, SEED, write
from wiring_environment import check


def probe(plant, action, *, step, forced_timeouts):
    native = plant.native_solve
    qp = plant.layer.layer
    normal_iterations = qp.settings.max_iter
    inputs = []

    def inject(*args):
        inputs.append(tuple(np.asarray(item).tobytes() for item in args))
        qp.settings.max_iter = 0 if len(inputs) <= forced_timeouts else normal_iterations
        qp.templates.clear()
        plan = native(*args)
        if len(inputs) <= forced_timeouts:
            check(plan.diagnostic["fallback"], "Injected native solve did not brake")
            return replace(plan, diagnostic={**plan.diagnostic, "status": "MaxTime"})
        return plan

    plant.native_solve = inject
    try:
        plant.step_number = step
        *_, trace = plant.step(action)
    finally:
        plant.native_solve = native
        qp.settings.max_iter = normal_iterations
    check(len(inputs) == (2 if forced_timeouts else 1) and all(x == inputs[0] for x in inputs),
          "Retry count or solve inputs differ")
    check(trace["retry_count"] == int(bool(forced_timeouts)) and trace["fallback"] == (forced_timeouts == 2),
          "Retry recovery or fallback counting differs")
    check(np.isfinite(trace["u_exec"]).all() and np.isfinite(trace["context"]).all(), "Retry replay capture is nonfinite")


def main():
    torch.set_num_threads(1)
    check(torch.cuda.device_count() == 0, "Retry probe must run on CPU")
    with tempfile.TemporaryDirectory(dir=HERE / ".tmp") as temp:
        events, retries = (Path(temp) / name for name in ("events.jsonl", "retries.jsonl"))
        with FallbackInteraction(BLACKBOX, device="cpu", events=events, retry_events=retries,
                                 retry_maxtime=True).managed() as plant:
            plant.reset(SEED)
            action = np.array([.15, -.3, .08], dtype=np.float32)
            for step, forced in enumerate((0, 1, 2), 1):
                probe(plant, action, step=step, forced_timeouts=forced)
            check(plant.fallbacks == 1, "Only the exhausted retry may count as a fallback")
        logged = [json.loads(line) for line in retries.read_text(encoding="utf-8").splitlines()]
        braking = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
        check(len(logged) == 2 and len(braking) == 1 and braking[0]["step"] == 3, "Retry audit log differs")
        check(logged[0]["final_status"] in ("Solved", "AlmostSolved") and not logged[0]["fallback"]
              and logged[1]["final_status"] == "MaxTime" and logged[1]["fallback"], "Retry statuses differ")
    write(HERE / "retry_patch_preflight.json", dict(passed=True, normal_calls=1, successful_retry_calls=2,
          exhausted_retry_calls=2, identical_retry_input=True, recovered_frame_fallbacks=0,
          exhausted_frame_fallbacks=1, blackbox_gpu_qp_calls=0))
    print("Training-only MaxTime retry preflight passed", flush=True)


if __name__ == "__main__":
    main()
