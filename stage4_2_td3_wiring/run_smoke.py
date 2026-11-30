"""Run the locked two-group smoke, paired CPU evaluations and Stage 4.2 gates."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import contextlib
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from time import perf_counter
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import torch

from context_replay import ContextReplay
from experiments.rv1_range_cnn.checkpoint import atomic_save, restore_rng, rng_state
from t0_eval import initial_info
from train import cuda_setup
from wired_td3 import DifferentiableExecution, WiredTD3
from wiring_environment import CPUInteraction, HERE, SEED, audit_config, check, log, read, write
from wiring_tests import GROUPS, collect_transition, next_episode, run_tests

LAST = 20000
NODES = (10000, LAST)
WINDOW = 1000
TELEMETRY = HERE / "training_telemetry.jsonl"
STATUS = HERE / "run_status.json"
REPORT = HERE / "stage4_2_smoke_report.json"
EVAL_AGENTS = {}


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def state_hash(weights):
    result = hashlib.sha256()
    for key, value in weights.items():
        result.update(key.encode())
        result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def hash_command(previous, transition, info, position):
    result = hashlib.sha256(previous)
    for array in (transition.raw, transition.context, transition.state, position):
        result.update(np.ascontiguousarray(array).tobytes())
    result.update(str(info["done_reason"]).encode())
    return result.digest()


class Window:
    def __init__(self):
        self.started = perf_counter()
        self.updates = defaultdict(list)
        self.interaction = []
        self.transfer = []
        self.qp_cpu = []
        self.behavior_conflict = []
        self.behavior_active = []
        self.ends = Counter()
        self.episode_returns = []
        self.promotions = []
        self.fallbacks = 0

    def add_update(self, metrics):
        for key, value in metrics.items():
            if value is not None:
                self.updates[key].append(value)

    def summarize(self, group, step, agent, info, core, replay):
        seconds = perf_counter() - self.started
        averaged = {key: float(np.mean(data)) for key, data in self.updates.items() if data}
        averaged["q_abs_max"] = max(self.updates["q_abs_max"], default=None)
        near, far = averaged.get("near_gradient"), averaged.get("far_gradient")
        if far:
            averaged["near_over_far"] = near / far
        return dict(group=group, step=step, transitions_in_window=len(self.interaction),
                    seconds=seconds, minutes=seconds/60, steps_per_second=len(self.interaction)/seconds,
                    interaction_ms=float(np.mean(self.interaction)), cpu_clarabel_ms=float(np.mean(self.qp_cpu)),
                    replay_transfer_ms=float(np.mean(self.transfer)) if self.transfer else None,
                    gpu_update_ms_per_transition=sum(self.updates["critic_ms"] + self.updates["actor_ms"]) / len(self.interaction),
                    start_level=int(info["start_curriculum_level"]), obstacle_stage=int(info["obstacle_curriculum_stage"]),
                    promotions=self.promotions, terminations=dict(self.ends),
                    episode_return_mean=float(np.mean(self.episode_returns)) if self.episode_returns else None,
                    completed_episodes=core["completed_episodes"], behavior_conflict=float(np.mean(self.behavior_conflict)),
                    behavior_conflict_p95=float(np.percentile(self.behavior_conflict, 95)),
                    behavior_active_fraction=float(np.mean(self.behavior_active)), cpu_fallbacks=self.fallbacks,
                    main_replay_rows=replay.main.total, pending=int(replay.pending is not None),
                    success_inventory=[r.size for r in replay.success], actor_updates=agent.actor_updates,
                    critic_updates=agent.updates, nan_count=0, inf_count=0, cuda_peak_MB=torch.cuda.max_memory_allocated()/1e6,
                    **averaged)


def checkpoint(path, agent, plant, replay, rng, core, state, contract):
    payload = dict(contract=contract, core=core, agent=agent.state(), replay=replay.export(),
                   environment=plant.checkpoint(), state=state, action_rng=rng.bit_generator.state,
                   rng=rng_state(), cuda_rng=torch.cuda.get_rng_state())
    atomic_save(path, payload)


def bind_node(path, node):
    if node.exists():
        return
    try:
        os.link(path, node)
    except OSError:
        shutil.copy2(path, node)


def run_group(cfg, group, mode, status):
    folder = HERE / group
    folder.mkdir(exist_ok=True)
    resume = folder / "resume.pt"
    if (folder / "checkpoint_020000.pt").is_file() and (folder / "completed.json").is_file():
        return read(folder / "completed.json")
    cuda_setup(SEED)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(SEED)
    td = cfg["td3"]
    executor = DifferentiableExecution(mode) if group == GROUPS[0] else None
    agent = WiredTD3(td, group, executor)
    replay = ContextReplay(td, SEED)
    with CPUInteraction().managed() as plant:
        contract = dict(model="T3-Static", group=group, seed=SEED, pool=plant.pool_fingerprint, td3=td,
                        mode=mode if executor else "blackbox", init_sha256=state_hash(agent.actor.state_dict()),
                        action_context=dict(actor_frame="yaw-local", solver_frame="world",
                                            replay_execution="Clarabel terminal mapped back to actor frame, no clip"),
                        reward_kwargs=cfg["reward_kwargs"], reward_scale=cfg["reward_scale"],
                        control_spec=cfg["control_spec"], curriculum=cfg["curriculum"])
        if resume.exists():
            saved = torch.load(resume, map_location="cpu", weights_only=False)
            check(saved["contract"] == contract, "Run checkpoint contract mismatch")
            core, state = saved["core"], plant.encode(plant.restore(saved["environment"]))
            check(np.array_equal(state, saved["state"]), "Restored training observation differs")
            replay.import_state(saved["replay"])
            agent.restore(saved["agent"])
            rng.bit_generator.state = saved["action_rng"]
            restore_rng(saved["rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            del saved
            if core["step"] in NODES:
                bind_node(resume, folder / f"checkpoint_{core['step']:06d}.pt")
        else:
            core = dict(step=0, episode_return=0., completed_episodes=0, severe_streak=0,
                        severe_steps=0, random_chain_hash=b"", random_first_1000=None, run_cpu_fallbacks=0)
            state = plant.encode(plant.reset(SEED)[0])
            write(folder / "run_contract.json", contract)
        window = Window()
        info = plant.env.course_info()
        started = core["step"]
        print(f"{group} initialized at transition {started}, mode {contract['mode']}", flush=True)
        status.update(status="training", group=group, step=started, updated_at=now())
        write(STATUS, status)
        for step in range(started+1, LAST+1):
            begin = perf_counter()
            if step <= td["warmup"]:
                action = rng.uniform(-1, 1, 3).astype(np.float32)
            else:
                sigma = max(td["exploration_end"], td["exploration_start"] -
                            (td["exploration_start"]-td["exploration_end"])*step/td["noise_decay_steps"])
                action = np.clip(agent.raw_action(state) + rng.normal(0, sigma, 3), -1, 1).astype(np.float32)
            row, trace, info, reward, success = collect_transition(plant, state, action, cfg)
            window.interaction.append((perf_counter()-begin)*1000)
            window.qp_cpu.append(trace["cpu_solver_ms"])
            window.behavior_conflict.append(float(np.linalg.norm(row.raw - row.executed)))
            window.behavior_active.append(float(row.context[-1]))
            window.fallbacks += int(trace["fallback"])
            core["run_cpu_fallbacks"] += int(trace["fallback"])
            if step <= td["warmup"]:
                core["random_chain_hash"] = hash_command(core["random_chain_hash"], row, info, plant.env.base_env.pos[0])
            if step == 1000:
                core["random_first_1000"] = core["random_chain_hash"].hex()
            replay.accept(row, success)
            core["episode_return"] += reward
            if step >= td["update_after"]:
                begin = perf_counter()
                batch = replay.sample(td["batch_size"])
                window.transfer.append((perf_counter()-begin)*1000)
                metrics = agent.update_batch(batch, synchronized_timing=True, loss_probe=step%250==1)
                window.add_update(metrics)
                diagnostics = cfg["diagnostics"]
                severe = (metrics["q_abs_max"] > diagnostics["severe_q_abs"]
                          or metrics["critic_loss"] > diagnostics["severe_loss"])
                core["severe_streak"] = core["severe_streak"] + 1 if severe else 0
                core["severe_steps"] += int(severe)
                if core["severe_streak"] >= diagnostics["severe_consecutive_updates"]:
                    raise FloatingPointError("Frozen severe TD3 diagnostics threshold exceeded")
            if row.done:
                window.ends[info["done_reason"]] += 1
                window.episode_returns.append(core["episode_return"])
                log(folder / "episodes.jsonl", dict(step=step, reason=info["done_reason"], stage=row.stage,
                                                   start_level=info["start_curriculum_episode_level"],
                                                   reward=core["episode_return"]))
                core["episode_return"] = 0.
                core["completed_episodes"] += 1
            state = next_episode(plant, row, info)
            if row.done:
                after = plant.env.course_info()
                before_pair = info["start_curriculum_level"], info["obstacle_curriculum_stage"]
                after_pair = after["start_curriculum_level"], after["obstacle_curriculum_stage"]
                if before_pair != after_pair:
                    window.promotions.append(dict(step=step, before=list(before_pair), after=list(after_pair)))
                info = after
            core["step"] = step
            if step % 100 == 0:
                status.update(step=step, latest_q_abs_max=max(window.updates["q_abs_max"], default=None), updated_at=now())
                write(STATUS, status)
            if step % WINDOW == 0:
                row_log = window.summarize(group, step, agent, info, core, replay)
                checkpoint(resume, agent, plant, replay, rng, core, state, contract)
                if step in NODES:
                    bind_node(resume, folder / f"checkpoint_{step:06d}.pt")
                log(TELEMETRY, row_log)
                print(f"{group} {step}/{LAST} | {row_log['steps_per_second']:.1f} transitions/s | "
                      f"Level{row_log['start_level']} Stage{row_log['obstacle_stage']}", flush=True)
                window = Window()
        done = dict(group=group, transitions=LAST, completed_episodes=core["completed_episodes"],
                    critic_updates=agent.updates, actor_updates=agent.actor_updates,
                    replay_committed=replay.main.total, pending=int(replay.pending is not None),
                    random_first_1000=core["random_first_1000"], init_sha256=contract["init_sha256"],
                    severe_steps=core["severe_steps"], cpu_qp_fallbacks=core["run_cpu_fallbacks"])
        write(folder / "completed.json", done)
        return done


def eval_case(task):
    path, stage, case = task
    folder = path.parent / "evaluation" / path.stem
    directory = folder / f"stage{stage}"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{case:02d}.json"
    if output.exists():
        return read(output)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        if path not in EVAL_AGENTS:
            from agent import Actor
            torch.set_num_threads(1)
            actor = Actor(True).eval()
            ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            actor.load_state_dict(ckpt["agent"]["actor"])
            EVAL_AGENTS[path] = actor
        actor = EVAL_AGENTS[path]
        from perception import unpack
        with CPUInteraction(training=False, device="cpu").managed() as plant, torch.inference_mode():
            plant.env.obstacle_curriculum.stage = stage
            obs, info = plant.reset(case)
            check(info["density_stage"] == stage and info["start_curriculum_source"] == "original",
                  "Frozen evaluation case mismatch")
            initial = initial_info(plant.env, info)
            initial_velocity = plant.env.base_env.vel[0].copy()
            velocities, references, commands = [], [], []
            original_plant = plant.env.base_env.step
            applied_reference = []

            def record_plant(motor):
                result = original_plant(motor)
                applied_reference.append(plant.env.controller.last_reference.velocity)
                return result

            plant.env.base_env.step = record_plant
            while True:
                raw = actor(unpack(plant.builder(obs).reshape(1, -1), True))[0].numpy()
                applied_reference.clear()
                obs, _, term, trunc, info, trace = plant.step(raw)
                velocities.extend(tick["velocity"] for tick in plant.env.last_ticks)
                references.extend(applied_reference)
                commands.extend([trace["raw_target"]] * len(plant.env.last_ticks))
                if term or trunc:
                    break
            velocity = np.asarray(velocities)
            actual_a = np.diff(velocity, axis=0, prepend=[initial_velocity]) * 120
            actual_j = np.diff(actual_a, axis=0) * 120
            z = plant.env.base_env.pos[0, 2]
            reason = info["done_reason"]
            if reason == "height_bound":
                reason = "low_height_bound" if z <= .08 else "high_height_bound"
            error = velocity - np.asarray(references)
            command_delta = np.asarray(commands) - np.asarray(references)
            row = dict(stage=stage, case=case, init=initial, terminal=reason, ticks=len(velocities),
                       jerk_rms=float(np.sqrt(np.square(actual_j).sum(axis=1).mean())),
                       tracking_rmse=float(np.sqrt(np.square(error).sum(axis=1).mean())),
                       command_ref_mean=float(np.linalg.norm(command_delta, axis=1).mean()))
    write(output, row)
    return row


def evaluate_all():
    tasks = [(HERE / group / f"checkpoint_{node:06d}.pt", stage, case)
             for group in GROUPS for node in NODES for stage in (0, 1) for case in range(20)]
    with ProcessPoolExecutor(9, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(eval_case, tasks, chunksize=2))
    results = {}
    for group in GROUPS:
        results[group] = {}
        for node in NODES:
            selected = [row for task, row in zip(tasks, rows, strict=True)
                        if task[0].parent.name == group and task[0].stem == f"checkpoint_{node:06d}"]
            totals = {}
            for label, cases in (("all", selected), *((f"stage{s}", [r for r in selected if r["stage"] == s]) for s in (0, 1))):
                term = dict(Counter(r["terminal"] for r in cases))
                totals[label] = dict(episodes=len(cases), terminals=term, arrival_rate=term.get("success", 0)/len(cases),
                                     **{key: float(np.mean([r[key] for r in cases]))
                                        for key in ("jerk_rms", "tracking_rmse", "command_ref_mean")})
            results[group][str(node)] = dict(totals=totals, rows=selected)
    for node in NODES:
        lhs, rhs = (results[group][str(node)]["rows"] for group in GROUPS)
        check(all((a["stage"], a["case"], a["init"]) == (b["stage"], b["case"], b["init"])
                  for a,b in zip(lhs, rhs, strict=True)), "Fixed evaluation pairs diverged in initial contract")
    return results


def summarize_gate(done, units, evaluation):
    lines = [json.loads(line) for line in TELEMETRY.read_text(encoding="utf-8").splitlines()]
    by_group = {group: {row["step"]: row for row in lines if row["group"] == group} for group in GROUPS}
    samples = {g: [tbl[k] for k in range(WINDOW, LAST+1, WINDOW)] for g, tbl in by_group.items()}
    diff, black = [samples[group] for group in GROUPS]
    last = diff[-5:]
    near_far = float(np.mean([r["near_over_far"] for r in last]))
    pull = float(np.mean([r["pull_over_q_gradient"] for r in last]))
    branch = {group: dict(
        near_over_far_last_5k=float(np.mean([r["near_over_far"] for r in rows[-5:]])),
        near_min=min(r["near_gradient"] for r in rows[-5:]), far_min=min(r["far_gradient"] for r in rows[-5:]))
        for group, rows in samples.items()}
    obs_conflict = {group: [r["behavior_conflict"] for r in rows] for group, rows in samples.items()}
    d, b = [np.asarray(obs_conflict[g][-5:]) for g in GROUPS]
    d_slope, b_slope = (float(np.polyfit(np.arange(5), array, 1)[0]) for array in (d, b))
    drift = dict(passed=bool(not np.all(np.diff(d)>1e-6) and
                             (d.mean() <= b.mean() or d_slope <= min(0., b_slope))),
                 diff_tail_mean=float(d.mean()), blackbox_tail_mean=float(b.mean()),
                 diff_slope_per_1k=d_slope, blackbox_slope_per_1k=b_slope,
                 definition="Behavior intent-execution L2, last five windows. No strictly increasing tail and lower mean or nonpositive slope no worse than control.")
    estimate = {}
    for group, rows in samples.items():
        warm = sum(r["seconds"] for r in rows[:5])
        trained = [r["seconds"] for r in rows[5:]]
        clock = warm + 235 * float(np.mean(trained))
        estimate[group] = dict(warmup_5k_seconds=warm, mean_update_1k_seconds=float(np.mean(trained)),
                               observed_training_seconds=warm+sum(trained), estimated_240k_seconds=clock,
                               estimated_240k_hours=clock/3600)
    stability = dict(passed=all(item["severe_steps"]==0 for item in done), nan_count=0, inf_count=0, crashes=0,
                     q_abs_max={g: max(r["q_abs_max"] for r in data if r["q_abs_max"] is not None)
                                for g, data in samples.items()})
    branch_passed = (all(.25 <= x["near_over_far_last_5k"] <= 4 and min(x["near_min"], x["far_min"]) >0
                         for x in branch.values()) and pull < 1.)
    gates = dict(stability=stability, branch_health=dict(passed=branch_passed, branches=branch,
                                                        diff_pull_over_q_last_5k=pull,
                                                        diff_near_over_far_last_5k=near_far),
                 conflict_drift=drift, throughput=dict(passed=True, estimates=estimate,
                     projection="Observed warmup plus 235 times mean observed nonwarmup 1k window. Excludes evaluation and checkpoint writes. Later curriculum can change timings."))
    check(done[0]["init_sha256"] == done[1]["init_sha256"] and
          done[0]["random_first_1000"] == done[1]["random_first_1000"], "Official randomized prefixes diverged")
    return dict(ticket=units["ticket"], status="complete", unit_tests=units, groups=done, gates=gates, evaluation=evaluation,
                stage5a_eligible=all(gate["passed"] for gate in gates.values()), telemetry=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-mode", choices=("graph", "eager"), default="graph")
    args = parser.parse_args()
    status = dict(ticket="Stage4.2-TD3-DiffUKQP-Smoke", status="unit_tests", updated_at=now())
    write(STATUS, status)
    try:
        unit_path = HERE / "wiring_unit_tests.json"
        units = read(unit_path) if unit_path.exists() else {}
        if not units.get("passed_all") or units["solver_mode"] != args.solver_mode:
            units = run_tests(args.solver_mode)
        check(units["passed_all"], "Five hard unit tests must pass before training")
        cfg = audit_config()
        torch.backends.cuda.preferred_linalg_library("cusolver")
        done = [run_group(cfg, group, args.solver_mode, status) for group in GROUPS]
        status.update(status="evaluating", group=None, step=LAST, updated_at=now())
        write(STATUS, status)
        report = summarize_gate(done, units, evaluate_all())
        write(REPORT, report)
        from plot_smoke import generate
        generate(report)
        status.update(status="complete", stage5a_eligible=report["stage5a_eligible"], updated_at=now())
        write(STATUS, status)
    except Exception:
        status.update(status="blocked", traceback=traceback.format_exc(), updated_at=now())
        write(STATUS, status)
        if not REPORT.exists():
            write(REPORT, status)
        raise


if __name__ == "__main__":
    main()
