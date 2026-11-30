"""Read a retained state and measure discrepancies in frozen tape replay."""

import argparse
import numpy as np
import torch

from fallback_interaction import FallbackInteraction
from stage5_paths import BLACKBOX, DIFF, HERE, run_folder, write


def differences(expected, actual, path=""):
    if isinstance(expected, dict):
        return [item for key, value in expected.items() for item in differences(value, actual.get(key), path+"/"+key)]
    if isinstance(expected, (list, tuple, np.ndarray)) and np.asarray(expected).dtype.kind in "ifub":
        left, right = np.asarray(expected), np.asarray(actual)
        if not np.array_equal(left, right):
            return [dict(path=path, shape=list(left.shape), max_abs_error=float(np.max(np.abs(left-right))),
                         expected=left.tolist() if left.size < 40 else None,
                         actual=right.tolist() if right.size < 40 else None)]
        return []
    return [] if expected == actual else [dict(path=path, expected=expected, actual=actual)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blackbox", action="store_true")
    args = parser.parse_args()
    group, node = (BLACKBOX, 178000) if args.blackbox else (DIFF, 116000)
    torch.set_num_threads(1)
    saved = torch.load(run_folder(group) / f"checkpoint_{node:06d}_recovery.pt", mmap=True, map_location="cpu", weights_only=False)
    state = saved["environment"]
    with FallbackInteraction(group, device="cpu").managed() as plant:
        try:
            plant.restore(state)
            error = None
        except RuntimeError as exc:
            error = str(exc)
        env = plant.env
        base = env.base_env
        body = dict(position=base.pos[0], quat=base.quat[0], velocity=base.vel[0], omega=base.ang_v[0])
        report = dict(error=error, steps=len(state["episode_actions"]), pool_index=state["pool_index"],
                      start_source=state["start_source"], base_fields=list(state["base"]),
                      physics=differences({key: state[key] for key in body}, body),
                      controller=differences(state["controller"], env.controller.snapshot()),
                      sensor_max_abs=float(np.max(np.abs(state["sensor_range"] - env.lidar.cache.range_m))),
                      upper_tick=int(env.upper_tick), expected_upper_tick=int(state["upper_tick"]),
                      lidar_scan_count=int(env.lidar.scan_count), expected_scan_count=int(state["sensor_scan_count"]))
        name = "blackbox_restore_probe.json" if args.blackbox else "recovery_restore_probe.json"
        write(HERE / name, report)
        if error is not None or report["controller"] or report["physics"] or report["sensor_max_abs"] != 0:
            raise RuntimeError(f"{node} checkpoint does not reconstruct exactly")
    print(f"{node} rigid-body, controller and LiDAR restore verified", flush=True)


if __name__ == "__main__":
    main()
