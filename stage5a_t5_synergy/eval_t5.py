"""Run the 848 required CPU episodes with frozen navigation and native Clarabel."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import multiprocessing
import os
from pathlib import Path
import traceback

import numpy as np
import pybullet as bullet
import torch

import evaluate_cross_layer as cross
from dynamic_v22 import DynamicAgent, DynamicBuilder
from eval_stage5a import FIXED_ROSTER, adaptation_contract, fixed_id
from experiments.rv1_range_cnn.lidar import LidarConfig
from stage5_paths import sha
from t5_wiring import BRAKE, GROUP, HERE, NODES, RUN, TICKET, attach_frame_observer
from wiring_environment import read, write


WORKERS = 9
TOTAL = 848
FIXED_NODES = NODES[1:]
SEALED_NODES = NODES[-2:]
STATUS = HERE / "run_status.json"
ACTORS = {}
ENV_CONTRACT = None


class FlightTap(cross.EpisodeTap):
    def __init__(self):
        super().__init__(cross.LAT)
        self.first_contact = None
        self.physics_ticks = []
        self.modulation_timeline = []

    def install(self, env, _):
        super().install(env, False)
        attach_frame_observer(env)
        base = env.base_env
        physics, step = base._physics, base.step
        qp = env.controller.layer
        cross.require(qp.settings.time_limit == 1/15 and qp.h == 4, "Solver clock or horizon changed")

        def probe_contact():
            if self.first_contact is None and base.physics_ticks > 0:
                drone = int(base.DRONE_IDS[0])
                points = bullet.getContactPoints(bodyA=drone, physicsClientId=base.CLIENT)
                if any(contact[2] != drone for contact in points):
                    self.first_contact = base.physics_ticks

        def tracked_physics(*args):
            probe_contact()
            return physics(*args)

        def tracked_step(*args):
            result = step(*args)
            probe_contact()
            self.physics_ticks.append(base.physics_ticks)
            return result

        base._physics, base.step = tracked_physics, tracked_step
        return env

    def build(self, builder, obs):
        base = self.env.base_env
        self.modulation_timeline.append([base.physics_ticks, *base.pos[0].tolist(), *obs["modulation"].tolist()])
        return super().build(builder, obs)

    def motion_before_contact(self):
        cross.require(len(self.physics_ticks) == len(self.velocity), "Incomplete 120 Hz velocity timeline")
        count = len(self.physics_ticks) if self.first_contact is None else int(
            np.searchsorted(self.physics_ticks, self.first_contact, side="left"))
        if count == 0:
            return dict(jerk_squared_sum=0., jerk_samples=0)
        return cross.scalar_motion(np.asarray(self.velocity[:count]), self.initial_velocity)


def load_candidate(node, path):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    contract = state["contract"]
    expected = ENV_CONTRACT
    cross.require(contract["ticket"] == TICKET and contract["seed"] == 43 and contract["group"] == GROUP
                  and contract["pool"] == expected["pool_fingerprint"] and contract["td3"] == expected["td3"]
                  and contract["d_brake_0p8_m"] == BRAKE and state["core"]["step"] == node,
                  "T5 candidate checkpoint contract differs")
    agent = DynamicAgent(expected["td3"], True, "cpu")
    agent.actor.load_state_dict(state["agent"]["actor"])
    agent.actor.eval().requires_grad_(False)
    cross.require(all(p.device.type == "cpu" for p in agent.actor.parameters()), "Evaluation Actor is not CPU-only")
    return agent, DynamicBuilder("cpu", LidarConfig(**expected["sensor"]))


def run_episode(task):
    node, suite, case, entry, path, binding = task
    actor, builder = ACTORS[node]
    tap = FlightTap()
    abc = cross.ABC
    abc.base.agent, abc.base.contract, abc.base.step = actor, ENV_CONTRACT, node
    abc.base.builder = lambda obs: tap.build(builder, obs)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), torch.inference_mode():
        if suite.startswith("D"):
            runner = cross.D_RUNNER
            make = runner.make_env
            with (cross.bind_attribute(runner, "make_env", lambda *args: tap.install(make(*args), False)),
                  cross.bind_attribute(runner, "replace_json", lambda *_: None)):
                nav = runner.evaluate_case(case, path.parent / "_unwritten", entry, cross.MANIFEST_D["fingerprint"])
            nav.pop("trace")
        elif suite == "fixed80":
            make = abc.base.make_validation_env
            with cross.bind_attribute(abc.base, "make_validation_env", lambda cfg: tap.install(make(cfg), False)):
                nav, = abc.fixed_forest(case["stage"], [case["case"]])
            nav["id"] = case["id"]
        else:
            make = abc.RangeImageEnv
            with cross.bind_attribute(abc, "RangeImageEnv", lambda **kwargs: tap.install(make(**kwargs), False)):
                nav = abc.heldout_case(case)
    metrics = tap.results()
    cross.require(len(tap.modulation_timeline) == metrics["decisions"]
                  and np.isfinite(tap.modulation_timeline).all(), "Invalid T5 modulation timeline")
    metrics["solver_fallback_events"] = [
        dict(decision_frame_zero_based=frame, physics_tick=row["physics_tick"], halfspaces_M=row["raw_M"],
             residual=row["residual"], status=row["status"])
        for frame, row in enumerate(tap.env.controller.records) if row["fallback"]
    ]
    if nav.get("terminal", nav.get("terminal_class")) == "collision":
        cross.require(tap.first_contact is not None, f"Missing physical contact time for {case['id']}")
    cross.save_episode(path, dict(binding=binding, model=GROUP, seed=43, checkpoint=node,
                                 source_checkpoint=node, chain=GROUP, suite=suite, navigation=nav,
                                 execution=metrics, modulation=tap.modulation, pre_contact=tap.motion_before_contact(),
                                 first_contact_tick=tap.first_contact, modulation_timeline=tap.modulation_timeline))
    return path.parent


def evaluate(state):
    global ACTORS
    fixed_cases = [dict(id=fixed_id(stage, case), stage=stage, case=case) for stage, case in FIXED_ROSTER]
    layouts, shards, tasks, pending, entries = {}, {}, [], Counter(), {}
    adapter = cross.digest({name: sha(HERE / name) for name in ("eval_t5.py", "t5_wiring.py")})
    for node in FIXED_NODES:
        checkpoint = RUN / f"checkpoint_{node:06d}.pt"
        entry = dict(id=f"dynamic_ukqp_43_{node}", model="dynamic", seed=43,
                     checkpoint=node, path=str(checkpoint), sha256=sha(checkpoint))
        entries[node] = entry
        cases_by_suite = dict(fixed80=fixed_cases)
        if node in SEALED_NODES:
            cases_by_suite.update(cross.CASES)
        for suite, cases in cases_by_suite.items():
            folder = HERE / "shards" / str(node) / suite
            folder.mkdir(parents=True, exist_ok=True)
            binding = cross.digest(dict(ticket=TICKET, benchmark=cross.RUN_BINDING, adapter=adapter,
                                        sha256=entry["sha256"], node=node, suite=suite))
            ids = [case["id"] for case in cases]
            shards[folder] = binding, ids
            layouts[node, suite] = folder
            if cross.validate_shard(folder, binding, ids):
                continue
            for case in cases:
                target = folder / f"{case['id']}.json.gz"
                if target.exists():
                    cross.load_episode(target, binding, case["id"])
                else:
                    tasks.append((node, suite, case, entry, target, binding))
                    pending[folder] += 1
            if not pending[folder]:
                cross.finish_shard(folder, binding, ids)
    cross.require(sum(len(ids) for _, ids in shards.values()) == TOTAL, "Evaluation roster drift")
    state.update(status="evaluating", evaluation_completed=TOTAL-len(tasks), evaluation_total=TOTAL,
                 workers=WORKERS, cuda_visible_devices="", solver_retries=0, updated_at=cross.now())
    write(STATUS, state)
    if tasks:
        ACTORS = {node: load_candidate(node, Path(entries[node]["path"])) for node in {task[0] for task in tasks}}
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
            for future in as_completed(pool.submit(run_episode, task) for task in tasks):
                folder = future.result()
                state["evaluation_completed"] += 1
                pending[folder] -= 1
                if not pending[folder]:
                    cross.finish_shard(folder, *shards[folder])
                done = state["evaluation_completed"]
                if done % 18 == 0 or not pending[folder]:
                    state.update(updated_at=cross.now(), latest_shard=folder.relative_to(HERE).as_posix())
                    write(STATUS, state)
                    print(f"T5 CPU evaluation {done}/{TOTAL}", flush=True)
        ACTORS.clear()
    episodes = {}
    for key, folder in layouts.items():
        binding, ids = shards[folder]
        cross.require(cross.validate_shard(folder, binding, ids), f"Incomplete shard: {folder}")
        episodes[key] = [cross.load_episode(folder / f"{case}.json.gz", binding, case) for case in ids]
    return episodes, entries


def main():
    global ENV_CONTRACT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-only", action="store_true")
    args = parser.parse_args()
    state = dict(ticket=TICKET) if args.archives_only else read(STATUS)
    audit = {}
    try:
        if not args.archives_only:
            completed = read(RUN / "completed.json")
            cross.require(completed["transitions"] == 240000 and completed["group"] == GROUP, "Training is incomplete")
            state.update(status="preparing_evaluation", updated_at=cross.now())
            write(STATUS, state)
        cross.setup(audit)
        from report_t5 import load_archives, generate_report

        ENV_CONTRACT = adaptation_contract()
        fixed, sealed, archive_info = load_archives()
        write(HERE / "archive_preflight.json", dict(**audit, **archive_info, workers=WORKERS,
                                                   cuda_visible_devices="", archived_runs_repeated=0))
        if args.archives_only:
            return
        episodes, entries = evaluate(state)
        state.update(status="summarizing", updated_at=cross.now())
        write(STATUS, state)
        generate_report(episodes, entries, fixed, sealed, {**audit, **archive_info})
        state.update(status="complete", updated_at=cross.now())
        write(STATUS, state)
    except Exception as exc:
        if not args.archives_only:
            state.update(status="evaluation_paused", reason=str(exc), traceback=traceback.format_exc(),
                         updated_at=cross.now())
            write(STATUS, state)
        raise


if __name__ == "__main__":
    main()
