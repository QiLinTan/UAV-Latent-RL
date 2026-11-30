"""Check normal-frame identity and an actual native Clarabel rejection before resuming."""

import tempfile
from pathlib import Path

import numpy as np
import torch

from fallback_interaction import FallbackInteraction
from stage5_paths import BLACKBOX, HERE, SEED, write
from wiring_environment import CPUInteraction, check


def same_bits(a, b):
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return a == b


def main():
    torch.set_num_threads(1)
    check(torch.cuda.device_count() == 0, "Fallback probe must run on CPU")
    actions = np.random.default_rng(SEED).uniform(-1, 1, (128, 3)).astype(np.float32)
    with tempfile.TemporaryDirectory(dir=HERE / ".tmp") as temp:
        events = Path(temp) / "events.jsonl"
        with (CPUInteraction(device="cpu").managed() as frozen,
              FallbackInteraction(BLACKBOX, device="cpu", events=events).managed() as patched):
            frozen.reset(SEED)
            patched.reset(SEED)
            for step, action in enumerate(actions, 1):
                patched.step_number = step
                a, b = frozen.step(action), patched.step(action)
                for key in ("context", "u_exec", "terminal_world", "used_target", "raw_target", "fallback"):
                    check(same_bits(a[-1][key], b[-1][key]), f"Normal capture differs at {step}: {key}")
                check(same_bits(frozen.encode(a[0]), patched.encode(b[0])) and a[1:4] == b[1:4],
                      f"Normal physics differs at {step}")
                if a[2] or a[3]:
                    frozen.finish(a[4])
                    patched.finish(b[4])
                    frozen.reset()
                    patched.reset()
            check(not events.exists(), "Normal frames were logged as fallbacks")

            qp = patched.layer.layer
            qp.settings.max_iter = 0
            # Rebuild only the ephemeral probe templates with the iteration cap.
            qp.templates.clear()
            patched.step_number = 129
            *_, trace = patched.step(actions[-1])
            event = patched.diagnostic
            check(trace["fallback"] and patched.fallbacks == 1 and events.exists(), "Native braking did not execute")
            check(np.isfinite(trace["u_exec"]).all() and np.isfinite(trace["context"]).all(), "Fallback replay is nonfinite")
            check(event["braking_velocity_knots_world"][0] == event["first_interval_reference_world"],
                  "First projected interval differs from the executed native reference")
            check(event["gpu_diff_v_H_finite"] is None, "Blackbox fallback invoked a GPU diagnostic")
    write(HERE / "fallback_patch_preflight.json", dict(normal_frames_bitwise_identical=128,
          native_fallback_injected_status=event["status"], native_fallback_observation_finite=True,
          fallback_first_interval_matches_execution=True, blackbox_diagnostic_gpu_calls=0))
    print("Fallback patch preflight passed", flush=True)


if __name__ == "__main__":
    main()
