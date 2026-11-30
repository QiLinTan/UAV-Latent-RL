"""Paired frozen Seed43 replays with local telemetry and the verified ±Z patch."""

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

import decoupled_execution as native
import eval_stage5a as tier1
import eval_t5 as tier2
import evaluate_cross_layer as cross
from patched_halfspace import PatchedLat
from report_t5 import attach_contact_archive, load_tier1
from stage5_paths import DIFF, checkpoint_path, sha
from summarize_cross_layer import pair_rollouts, passed_opening, terminal
from t2_diag_traces import xy_bounds
from t5_wiring import GROUP, RUN, attach_frame_observer
from template_timer import RESET_INTERVAL, TemplateTimer
from wiring_environment import read, write


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parent
WORKERS = 9
STATUS = HERE / "run_status.json"
BASE = "T5-frozen"
BASE3 = "T3-frozen"
TRACE = "T5-trace"
PATCH = "T5-Z"
NEUTRAL = "T5-Z-alpha05"
PATCH3 = "T3-Z"


class DiagnosticTap(cross.EpisodeTap):
    def __init__(self, arm, detail):
        super().__init__(cross.LAT)
        self.arm, self.detail = arm, detail
        self.first_contact = None
        self.contacts = []
        self.physics_ticks = []
        self.trajectory = []
        self.decisions = []
        self.vertical = []
        self.resets = []

    def tap_activity(self, qp):
        self.timer = TemplateTimer(qp, qp.solve, on_reset=self.resets.append)
        self.timer.reset("restore_boundary")
        qp.solve = self.timer.solve
        super().tap_activity(qp)
        instrumented = qp.solve

        def trace(target, v0, a0, normals, caps, weight):
            plan = instrumented(target, v0, a0, normals, caps, weight)
            if self.detail:
                d = plan.diagnostic
                horizon = None
                if not d["fallback"]:
                    x = np.asarray(qp.templates[len(caps)].solver.get_solution().x)
                    horizon = plan.velocity + qp.steps[-1]/15 * plan.acceleration + qp.vel_map[-3:] @ x[:qp.nj]
                    cross.require(np.isfinite(horizon).all(), "Nonfinite diagnostic terminal velocity")
                self.decisions.append(dict(
                    physics_tick=int(self.env.base_env.physics_ticks), pos=self.env.base_env.pos[0].tolist(),
                    v_rl=self.command.tolist(), v_h=None if horizon is None else horizon.tolist(),
                    mod=self.frame_modulation, active=self.solver_activity[-1], max_xi=d["max_xi"],
                    M=d["raw_M"], status=d["status"]))
            return plan

        qp.solve = trace

    def install(self, env):
        if self.arm in (PATCH, PATCH3, NEUTRAL):
            with cross.bind_attribute(native, "DecoupledExecution", PatchedLat):
                super().install(env, False)
        else:
            super().install(env, False)
        if self.arm != PATCH3:
            attach_frame_observer(env)
        base = env.base_env
        qp = env.controller.layer
        cross.require(qp.h == 4 and qp.settings.time_limit == 1/15, "Frozen QP horizon/deadline changed")
        physics, step, update = base._physics, base.step, env.controller.update

        def contact():
            if self.first_contact is not None or base.physics_ticks <= 0:
                return
            drone = int(base.DRONE_IDS[0])
            points = [p for p in bullet.getContactPoints(bodyA=drone, physicsClientId=base.CLIENT) if p[2] != drone]
            if points:
                self.first_contact = int(base.physics_ticks)
                self.contacts = [dict(body=int(p[2]), point=list(p[6]), normal=list(p[7]),
                                      force_n=float(p[9]), center_z=float(base.pos[0,2])) for p in points]

        def physics_wrapped(*args):
            contact()
            return physics(*args)

        def step_wrapped(*args):
            result = step(*args)
            contact()
            self.physics_ticks.append(int(base.physics_ticks))
            return result

        def update_wrapped(packet, state):
            result = update(packet, state)
            if packet is not None and hasattr(env.controller, "z_probe"):
                self.vertical.append(env.controller.z_probe)
            return result

        base._physics, base.step = physics_wrapped, step_wrapped
        env.controller.update = update_wrapped
        if self.detail:
            original = env.step

            def trajectory_step(action):
                result = original(action)
                self.trajectory.extend([int(row["physics_tick"]), *row["position"], *row["velocity"]]
                                       for row in env.last_ticks)
                return result

            env.step = trajectory_step
        return env

    def build(self, builder, obs):
        if self.detail and not self.trajectory:
            base = self.env.base_env
            self.trajectory.append([int(base.physics_ticks), *base.pos[0].tolist(), *base.vel[0].tolist()])
        if self.arm == NEUTRAL:
            obs = dict(obs, modulation=obs["modulation"].copy())
            obs["modulation"][4] = .5
        self.frame_modulation = obs["modulation"].tolist() if "modulation" in obs else None
        return super().build(builder, obs)

    def evidence(self):
        execution = self.results()
        cross.require(len(self.physics_ticks) == len(self.velocity) and self.timer.calls == execution["decisions"],
                      "Incomplete physics trace or unintended solve retries")
        cross.require(max(execution["halfspaces"], default=0) <= 36, "Halfspace width exceeded")
        if self.detail:
            cross.require(len(self.decisions) == execution["decisions"]
                          and len(self.trajectory) == len(self.velocity) + 1, "Incomplete decision telemetry")
        count = len(self.velocity) if self.first_contact is None else int(
            np.searchsorted(self.physics_ticks, self.first_contact, side="left"))
        motion = (cross.scalar_motion(np.asarray(self.velocity[:count]), self.initial_velocity)
                  if count else dict(jerk_squared_sum=0., jerk_samples=0))
        base = self.env.base_env
        execution.update(full_decision_over_66_67_ms=sum(ms > 66.67 for ms in execution["full_decision_ms"]),
                         solver_fallback_events=[dict(physics_tick=int(row["physics_tick"]), status=row["status"],
                                                      M=row["raw_M"], residual=row["residual"])
                                                 for row in self.env.controller.records if row["fallback"]],
                         template_resets=self.resets)
        return dict(execution=execution, modulation=self.modulation if self.arm != PATCH3 else None,
                    first_contact_tick=self.first_contact, first_contacts=self.contacts, pre_contact=motion,
                    vertical=dict(frames_with_rows=sum(row["kept_z"] > 0 for row in self.vertical),
                                  vertical_rows=sum(row["kept_z"] for row in self.vertical),
                                  dropped_rows=sum(row["dropped_rows"] for row in self.vertical)),
                    trajectory=self.trajectory, decisions=self.decisions, bounds=xy_bounds(base).tolist(),
                    goal_tolerance=float(base.GOAL_TOLERANCE))


def run_case(task):
    arm, node, suite, case, entry, path, binding = task
    abc, runner = cross.ABC, cross.D_RUNNER
    actor, builder = POLICIES[arm == PATCH3, node]
    tap = DiagnosticTap(arm, detail=arm == TRACE)
    abc.base.agent, abc.base.contract, abc.base.step = actor, tier2.ENV_CONTRACT, node
    abc.base.builder = lambda obs: tap.build(builder, obs)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), torch.inference_mode():
        if suite.startswith("D"):
            make = runner.make_env
            with (cross.bind_attribute(runner, "make_env", lambda *args: tap.install(make(*args))),
                  cross.bind_attribute(runner, "replace_json", lambda *_: None)):
                nav = runner.evaluate_case(case, HERE / "_unwritten", entry, cross.MANIFEST_D["fingerprint"])
            nav.pop("trace")
        else:
            make = abc.RangeImageEnv
            with cross.bind_attribute(abc, "RangeImageEnv", lambda **kwargs: tap.install(make(**kwargs))):
                nav = abc.heldout_case(case)
    row = dict(model=DIFF if arm == PATCH3 else GROUP, seed=43, checkpoint=node, chain=arm, suite=suite,
               navigation=nav, binding=binding, **tap.evidence())
    cross.require(terminal(row) != "collision" or row["first_contact_tick"] is not None, "Collision lacks a contact sample")
    cross.save_episode(path, row)
    return path


def load_t5_archive(node, suite, ids):
    folder = STAGE / "shards" / str(node) / suite
    binding = read(folder / "complete.json")["binding"]
    cross.require(cross.validate_shard(folder, binding, ids), f"Invalid frozen shard {folder}")
    return {item: cross.load_episode(folder / f"{item}.json.gz", binding, item) for item in ids}


def main():
    global POLICIES
    state = dict(status="preparing", workers=WORKERS, cuda_visible_devices="", training_steps=0, solver_retries=0)
    write(STATUS, state)
    try:
        runtime = {}
        cross.setup(runtime)
        tier2.ENV_CONTRACT = tier1.ENV_CONTRACT = tier1.adaptation_contract()
        formal_t5 = STAGE / "stage5a_t5_seed43_summary.json"
        formal_t3 = ROOT / "stage5a_t3_synergy/stage5a_tier1_summary.json"
        protected = {p: sha(p) for p in (formal_t5, formal_t3, STAGE / "master_t5_vs_t3_seed43.csv",
                                          *sorted((STAGE / "plots").glob("*.png")))}
        summary = read(formal_t5)
        check = cross.require
        check(summary["status"] == "complete", "Tier 2 evaluation is incomplete")
        entries = {(False,node): summary["evaluation"]["checkpoint_entries"][str(node)] for node in (200000, 240000)}
        entries[True,240000] = next(e for e in read(formal_t3)["evaluations"]["new_checkpoints"]
                                   if e["id"] == f"{DIFF}_seed43_240000")
        for (t3,node), entry in entries.items():
            path = checkpoint_path(DIFF, node) if t3 else RUN / f"checkpoint_{node:06d}.pt"
            protected[path] = sha(path)
            check(str(path) == entry["path"] and protected[path] == entry["sha256"], "Frozen checkpoint digest differs")
        cases = {c["id"]: (s,c) for s, cohort in cross.CASES.items() for c in cohort}
        baseline, earlier, baseline3 = {}, {}, {}
        for suite, cohort in cross.CASES.items():
            ids = [c["id"] for c in cohort]
            baseline.update(load_t5_archive(240000, suite, ids))
            old_t3 = load_tier1(DIFF, 240000, suite, ids, entries[True,240000])
            attach_contact_archive(old_t3, DIFF, 240000, suite)
            baseline3.update({r["navigation"]["id"]: r for r in old_t3})
            if suite in ("A_aperture","D2"):
                earlier.update(load_t5_archive(200000, suite, ids))
        exits = sorted(key for key, row in baseline.items() if terminal(row) == "xy_bound")
        check(Counter(cases[key][0] for key in exits) == {"D1":10, "A_aperture":6, "B":1}, "XY roster drift")
        flips = sorted(key for key, row in earlier.items() if passed_opening(row) is True
                       and passed_opening(baseline[key]) is False)
        patch_file = Path(__import__("patched_halfspace").__file__)
        binding = cross.digest(dict(sources=[sha(Path(__file__)), sha(patch_file), sha(STAGE / "template_timer.py")],
                                    benchmark=runtime["binding"], entries=list(entries.values())))
        tasks = []

        def enroll(arm, node, keys):
            for key in keys:
                suite, case = cases[key]
                path = HERE / "replays" / arm / str(node) / suite / (key+".json.gz")
                path.parent.mkdir(parents=True, exist_ok=True)
                tasks.append((arm,node,suite,case,entries[arm == PATCH3,node],path,binding))

        enroll(TRACE, 240000, sorted(set(exits) | set(flips)))
        enroll(TRACE, 200000, flips)
        enroll(PATCH, 240000, cases)
        enroll(NEUTRAL, 240000, [c["id"] for c in cross.CASES["D4"]])
        enroll(PATCH3, 240000, [c["id"] for s in ("D3","D4") for c in cross.CASES[s]])
        check(sum(task[0] != TRACE for task in tasks) == 284, "Patch cohort count drift")
        for task in tasks:
            if task[5].exists():
                cross.load_episode(task[5], binding, task[3]["id"])
        missing = [task for task in tasks if not task[5].exists()]
        state.update(status="evaluating", total=len(tasks), completed=len(tasks)-len(missing),
                     xy_cases=len(exits), flip_cases=len(flips), patch_cases=284)
        write(STATUS, state)
        print(f"Coverage: {len(exits)} XY, {len(flips)} true-opening losses, {len(tasks)-284} trace replays, 284 patch cases", flush=True)
        if missing:
            POLICIES = {(t3,node): (tier1.load_candidate(DIFF,node,Path(entry["path"])) if t3 else
                                   tier2.load_candidate(node,Path(entry["path"])))
                        for (t3,node), entry in entries.items()}
            with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
                for future in as_completed(pool.submit(run_case, task) for task in missing):
                    future.result()
                    state["completed"] += 1
                    if state["completed"] % 15 == 0 or state["completed"] == len(tasks):
                        write(STATUS, state)
                        print(f"Diagnostic replays {state['completed']}/{len(tasks)}", flush=True)
        replays = {}
        for arm,node,suite,case,entry,path,bind in tasks:
            row = cross.load_episode(path, bind, case["id"])
            original = (earlier if node==200000 else baseline3 if arm==PATCH3 else baseline)[case["id"]]
            pair_rollouts([row], [original])
            if arm == TRACE:
                check(terminal(row) == terminal(original) and row["execution"]["decisions"] == original["execution"]["decisions"],
                      f"Unpatched trace failed to reproduce: {node}/{case['id']}")
                archived = np.asarray(original["modulation_timeline"], dtype=float)
                traced = np.asarray([[d["physics_tick"], *d["pos"], *d["mod"]] for d in row["decisions"]], dtype=float)
                check(np.array_equal(archived,traced), f"Archived trajectory or modulation drift: {node}/{case['id']}")
            replays[arm,node,case["id"]] = row
        check(all(sha(path)==digest for path,digest in protected.items()), "Protected archive changed")
        state.update(status="summarizing")
        write(STATUS, state)
        # Import the reporter after the original suite modules have been initialized.
        from diagnostic_report import report
        report(state, cases, baseline, earlier, baseline3, replays, exits, flips,
               dict(patch_path=str(patch_file), patch_sha256=sha(patch_file), interval=RESET_INTERVAL,
                    checkpoint_sha256={e["id"]:e["sha256"] for e in entries.values()}))
        state.update(status="complete")
        write(STATUS, state)
    except Exception as exc:
        state.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        write(STATUS, state)
        raise


if __name__ == "__main__":
    main()
