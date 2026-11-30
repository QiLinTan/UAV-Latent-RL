"""Inventory, run and analyze the Stage 5A CPU-only diagnostic cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
import traceback

import torch

import evaluate_cross_layer as cross
import eval_stage5a as frozen
from diag_inventory import HERE, TICKET, WORKERS, inventory
from diag_trace import replay
from stage5_paths import DIFF, ZERO_LAT, SEED, write


TRACES = HERE / "telemetry"
STATUS = HERE / "diag_run_status.json"
TASKS = {}


def trace_path(key):
    name, node, suite, scenario = key
    label = "zeroshot_lat" if name == ZERO_LAT else name.lower()
    return TRACES / f"{label}_{node}" / suite / (scenario+".json.gz")


def run_one(key):
    case, entry, policy, expected, hazard, keep, signature = TASKS[key]
    path = trace_path(key)
    result = replay(case, entry, policy, expected, hazard, keep, HERE)
    cross.save_episode(path, dict(ticket=TICKET, model=key[0], checkpoint=key[1], suite=key[2],
                                  signature=signature, **result))
    return key


def run(inventory_result, tasks, index, entries):
    keys = list(tasks)
    cases = {case["id"]: case for records in cross.CASES.values() for case in records}
    hazards = {row["scenario_id"]: row["comparisons"][f"{DIFF}@240k"]["terminal_contacts"][0]["name"]
               for row in inventory_result["collisions"]}
    needs = []
    signatures = {}
    for key in keys:
        path = trace_path(key)
        path.parent.mkdir(exist_ok=True, parents=True)
        signatures[key] = cross.digest(dict(key=key, checkpoint=entries[key[:2]]["sha256"],
                                            runtime=inventory_result["frozen_runtime_binding"], version=1))
        if path.exists():
            cached = cross.load_episode(path)
            cross.require(cached["signature"] == signatures[key], f"Trace binding mismatch {path}")
        else:
            needs.append(key)
    policies = {}
    for name, node in {key[:2] for key in needs}:
        entry = entries[name, node]
        if name == ZERO_LAT:
            policies[name, node] = cross.load_policy("T3", SEED, entry)
        else:
            actor, builder = frozen.load_candidate(name, node, cross.Path(entry["path"]))
            policies[name, node] = actor, builder, frozen.ENV_CONTRACT
    for key in needs:
        name, node, _, scenario = key
        TASKS[key] = (cases[scenario], entries[name, node], policies[name, node], index.get(key), hazards.get(scenario),
                      scenario in hazards and name == DIFF and node == 240000, signatures[key])
    state = dict(ticket=TICKET, status="running", completed=len(keys)-len(needs), total=len(keys), workers=WORKERS, cuda_visible_devices="", errors=[])
    write(STATUS, state)
    if needs:
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
            futures = {pool.submit(run_one, key): key for key in needs}
            for f in as_completed(futures):
                try:
                    f.result()
                except Exception as exc:
                    state["errors"].append(dict(case=futures[f], error=str(exc)))
                    print(f"Replay failed {futures[f]}: {exc}", flush=True)
                else:
                    state["completed"] += 1
                    if state["completed"] % 10 == 0 or state["completed"] == len(keys):
                        print(f"Diagnostic replays {state['completed']}/{len(keys)}", flush=True)
                write(STATUS, state)
    if state["errors"]:
        state["status"] = "incomplete_replays"
        write(STATUS, state)
        raise RuntimeError(f"{len(state['errors'])} diagnostic replays could not be validated")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="all", choices=("inventory", "replay", "analyze", "all"))
    args = parser.parse_args()
    cross.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and torch.cuda.device_count() == 0, "CUDA must be invisible")
    data, tasks, index, entries = inventory()
    print(f"Inventory complete: {len(data['collisions'])} collisions, {len(tasks)} unique replay cases", flush=True)
    if args.mode == "inventory":
        return
    if args.mode in ("all", "replay"):
        state = run(data, tasks, index, entries)
        if args.mode == "replay":
            state["status"] = "replays_complete"
            write(STATUS, state)
            return
    else:
        state = dict(ticket=TICKET, completed=len(tasks), total=len(tasks), workers=WORKERS, cuda_visible_devices="")
        cross.require(all(trace_path(key).is_file() for key in tasks), "Missing verified diagnostic traces")
    from diag_analysis import analyze
    analyze(data, tasks, trace_path)
    state["status"] = "complete"
    write(STATUS, state)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
