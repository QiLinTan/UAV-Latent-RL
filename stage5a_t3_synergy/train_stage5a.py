"""Schedule the frozen Stage 4.2 updates for two serial 240k arms."""

import argparse
from collections import deque
from time import perf_counter
import traceback

import numpy as np
import torch

from context_replay import ContextReplay
from experiments.rv1_range_cnn.checkpoint import restore_rng
from fallback_interaction import FallbackInteraction
from run_smoke import Window, bind_node, checkpoint, hash_command, now, state_hash
from train import cuda_setup
from wired_td3 import DifferentiableExecution, WiredTD3
from wiring_environment import audit_config, check
from wiring_tests import GROUPS, collect_transition, next_episode

from stage5_paths import (BLACKBOX, DIFF, LAST, NODES, ROOT, RUNS, SEED, STATUS, TICKET, checkpoint_path,
                          read, run_folder, sha, write, write_lines)


WINDOW = 2000
FALLBACK_SPAN = 10000
FALLBACK_LIMIT = 100


class TrainingGate(RuntimeError):
    pass


def frozen_contract():
    folder = ROOT / "stage4_2_td3_wiring"
    units = read(folder / "wiring_unit_tests.json")
    smoke = read(folder / "stage4_2_smoke_report.json")
    check(units["passed_all"] and units["solver_mode"] == "graph" and len(units["tests"]) == 5
          and all(test["passed"] for test in units["tests"].values()), "Frozen CUDA Graph unit tests unavailable")
    check(len(smoke["groups"]) == 2 and smoke["groups"][0]["random_first_1000"] == smoke["groups"][1]["random_first_1000"],
          "Frozen random prefix unavailable")
    paths = [folder / name for name in ("context_replay.py", "wired_td3.py", "wiring_environment.py", "wiring_tests.py",
              "run_smoke.py", "wiring_unit_tests.json", "stage4_2_smoke_report.json")]
    paths += [ROOT / name for name in ("stage4_diff_ukqp/stage4_1b_fast/fused_runtime.py",
              "stage4_diff_ukqp/stage4_1b_fast/fused_uk_qp_cuda.cu",
              "stage4_diff_ukqp/stage4_1b_fast/stage4_1b_gate_report.json",
              "stage3_5_cross_layer_eval/cross_repo_audit.json")]
    return dict(hashes={p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
                initial_actor=smoke["groups"][0]["init_sha256"],
                expected_prefix=smoke["groups"][0]["random_first_1000"])


def record_fallback(core, step, used, progress):
    frames = core["recent_fallback_steps"]
    while frames and frames[0] <= step - FALLBACK_SPAN:
        frames.popleft()
    if used:
        frames.append(step)
        core["run_cpu_fallbacks"] += 1
    progress["total_fallbacks"] = core["run_cpu_fallbacks"]
    if step >= FALLBACK_SPAN:
        progress["rolling_cpu_fallbacks_10k"] = len(frames)
        core["max_fallbacks_10k"] = max(core["max_fallbacks_10k"], len(frames))
        if len(frames) > FALLBACK_LIMIT:
            raise TrainingGate(f"CPU fallback rate {len(frames)}/{FALLBACK_SPAN} exceeds 1.0% at step {step}")


def update_window_gate(core, row):
    loss = row.get("critic_loss")
    if loss is None:
        return
    tail = core["loss_windows"]
    tail.append((loss, row["q_abs_max"]))
    if len(tail) == 3 and row["q_abs_max"] > 500 and tail[0][0] < tail[1][0] < tail[2][0]:
        raise TrainingGate(f"|Q|max {row['q_abs_max']:.6g} exceeds 500 and loss rose over three windows: {list(tail)}")


def record_timing(started, step, window, first_index, critic_ms, actor_ms):
    interaction = window.interaction[first_index:]
    count = len(interaction)
    transfer = window.transfer[-count:] if window.transfer else []
    elapsed = perf_counter() - started
    return dict(end_step=step, transitions=count, wall_seconds=elapsed, steps_per_second=count/elapsed,
                interaction_ms_per_step=sum(interaction)/count, replay_transfer_ms_per_step=sum(transfer)/count,
                gpu_update_ms_per_step=(sum(window.updates["critic_ms"][critic_ms:]) +
                                        sum(window.updates["actor_ms"][actor_ms:]))/count)


def checkpoint_events(folder, core):
    write_lines(folder / "training_telemetry.jsonl", core["telemetry"])
    write_lines(folder / "episodes.jsonl", core["episodes"])


def run_group(cfg, group, frozen, progress, *, minimum_resume=None):
    folder = run_folder(group)
    folder.mkdir(parents=True, exist_ok=True)
    resume = folder / "resume.pt"
    completed = folder / "completed.json"
    if completed.exists():
        result = read(completed)
        check(result["transitions"] == LAST and all(checkpoint_path(group, node).is_file() for node in NODES),
              "Completed arm is missing a frozen checkpoint")
        check(read(folder / "run_contract.json")["sources"] == frozen["hashes"], "Frozen sources differ from completed arm")
        return result
    if minimum_resume is not None:
        check(resume.is_file(), f"Required {group} resume checkpoint is missing")

    began = perf_counter()
    cuda_setup(SEED)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(SEED)
    td = cfg["td3"]
    executor = DifferentiableExecution("graph") if group == DIFF else None
    agent = WiredTD3(td, GROUPS[group != DIFF], executor)
    replay = ContextReplay(td, SEED)
    with FallbackInteraction(group, executor=executor, retry_maxtime=group == BLACKBOX).managed() as plant:
        contract = dict(ticket=TICKET, model="T3-Static", group=group, seed=SEED, pool=plant.pool_fingerprint,
                        td3=td, mode="graph" if executor else "blackbox", init_sha256=state_hash(agent.actor.state_dict()),
                        critic_init_sha256=state_hash(agent.critic.state_dict()), sources=frozen["hashes"],
                        action_context=dict(actor_frame="yaw-local", solver_frame="world", k_ff=.8,
                                            envelope_mps=[.8, .8, .3], beta_pull=.03 if executor else None,
                                            K=36, replay_execution=bool(executor)),
                        reward_kwargs=cfg["reward_kwargs"], reward_scale=cfg["reward_scale"],
                        control_spec=cfg["control_spec"], curriculum=cfg["curriculum"])
        check(contract["init_sha256"] == frozen["initial_actor"], "Stage 4.2 initial Actor hash differs")
        if resume.exists():
            saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=False)
            check(saved["contract"] == contract, "Run checkpoint contract mismatch")
            core = saved["core"]
            if minimum_resume is not None:
                check(core["step"] >= minimum_resume, "Blackbox checkpoint precedes the authorized resume point")
                if core["step"] == minimum_resume:
                    bind_node(resume, folder / f"checkpoint_{minimum_resume:06d}_recovery.pt")
            if group == DIFF and core["step"] == 116000:
                bind_node(resume, folder / "checkpoint_116000_recovery.pt")
            state = plant.encode(plant.restore(saved["environment"]))
            check(np.array_equal(state, saved["state"]), "Restored training observation differs")
            replay.import_state(saved["replay"])
            agent.restore(saved["agent"])
            rng.bit_generator.state = saved["action_rng"]
            restore_rng(saved["rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            del saved
            if core["step"] in NODES:
                bind_node(resume, checkpoint_path(group, core["step"]))
            checkpoint_events(folder, core)
        else:
            core = dict(step=0, episode_return=0., completed_episodes=0, random_chain_hash=b"",
                        random_first_1000=None, run_cpu_fallbacks=0, recent_fallback_steps=deque(),
                        max_fallbacks_10k=0, loss_windows=deque(maxlen=3), telemetry=[], episodes=[],
                        wall_seconds=0., solver_calls=dict(inference=0, training=0))
            state = plant.encode(plant.reset(SEED)[0])
            write(folder / "run_contract.json", contract)
        core.setdefault("cpu_solver_retries", 0)
        core.setdefault("cpu_solver_retries_recovered", 0)
        prior_wall = core["wall_seconds"]
        previous_calls = core["solver_calls"].copy()
        window = Window()
        retries_in_window = 0
        half_began = perf_counter()
        timing = []
        timing_offsets = (0, 0, 0)
        info = plant.env.course_info()
        progress.update(status="training", group=group, step=core["step"], checkpoint_step=core["step"],
                        updated_at=now(), random_first_1000=core["random_first_1000"])
        write(STATUS, progress)
        print(f"{group} initialized at transition {core['step']}", flush=True)

        for step in range(core["step"]+1, LAST+1):
            progress["step"] = step
            plant.step_number = step
            begin = perf_counter()
            if step <= td["warmup"]:
                action = rng.uniform(-1, 1, 3).astype(np.float32)
            else:
                sigma = max(td["exploration_end"], td["exploration_start"] -
                            (td["exploration_start"]-td["exploration_end"])*step/td["noise_decay_steps"])
                action = np.clip(agent.raw_action(state) + rng.normal(0, sigma, 3), -1, 1).astype(np.float32)
            row, trace, info, reward, success = collect_transition(plant, state, action, cfg)
            if not np.isfinite(row.next_state).all() or not np.isfinite(row.context).all() or not np.isfinite(row.executed).all():
                raise FloatingPointError("Nonfinite observation or replay capture")
            window.interaction.append((perf_counter()-begin)*1000)
            window.qp_cpu.append(trace["cpu_solver_ms"])
            window.behavior_conflict.append(float(np.linalg.norm(row.raw - row.executed)))
            window.behavior_active.append(float(row.context[-1]))
            window.fallbacks += int(trace["fallback"])
            retries_in_window += trace["retry_count"]
            core["cpu_solver_retries"] += trace["retry_count"]
            core["cpu_solver_retries_recovered"] += int(trace["retry_count"] and not trace["fallback"])
            record_fallback(core, step, trace["fallback"], progress)
            if step <= td["warmup"]:
                core["random_chain_hash"] = hash_command(core["random_chain_hash"], row, info, plant.env.base_env.pos[0])
            if step == 1000:
                core["random_first_1000"] = core["random_chain_hash"].hex()
                check(core["random_first_1000"] == frozen["expected_prefix"], "Random trajectory prefix differs from Stage 4.2")
                progress["random_first_1000"] = core["random_first_1000"]
            replay.accept(row, success)
            core["episode_return"] += reward

            if step >= td["update_after"]:
                begin = perf_counter()
                batch = replay.sample(td["batch_size"])
                window.transfer.append((perf_counter()-begin)*1000)
                window.add_update(agent.update_batch(batch, synchronized_timing=True, loss_probe=step%250==1))

            if row.done:
                window.ends[info["done_reason"]] += 1
                window.episode_returns.append(core["episode_return"])
                core["episodes"].append(dict(step=step, reason=info["done_reason"], stage=row.stage,
                                             start_level=info["start_curriculum_episode_level"], reward=core["episode_return"]))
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

            if step % 1000 == 0:
                timing.append(record_timing(half_began, step, window, *timing_offsets))
                timing_offsets = (len(window.interaction), len(window.updates["critic_ms"]), len(window.updates["actor_ms"]))
                half_began = perf_counter()
            if step % WINDOW == 0:
                row_log = window.summarize(group, step, agent, info, core, replay)
                row_log.update(timing_1k=timing, rolling_cpu_fallbacks_10k=len(core["recent_fallback_steps"]),
                               max_cpu_fallbacks_10k=core["max_fallbacks_10k"], cpu_solver_retries=retries_in_window)
                update_window_gate(core, row_log)
                core["telemetry"].append(row_log)
                core["wall_seconds"] = prior_wall + perf_counter()-began
                if executor is not None:
                    core["solver_calls"] = {key: value + previous_calls[key] for key, value in executor.calls.items()}
                checkpoint(resume, agent, plant, replay, rng, core, state, contract)
                if step in NODES:
                    bind_node(resume, checkpoint_path(group, step))
                checkpoint_events(folder, core)
                progress["checkpoint_step"] = step
                print(f"{group} {step}/{LAST} | {row_log['steps_per_second']:.1f} transitions/s | "
                      f"Level{row_log['start_level']} Stage{row_log['obstacle_stage']}", flush=True)
                window = Window()
                retries_in_window = 0
                half_began = perf_counter()
                timing = []
                timing_offsets = (0, 0, 0)
            if step % 200 == 0:
                progress.update(updated_at=now(), latest_q_abs_max=max(window.updates["q_abs_max"], default=None),
                                start_level=int(info["start_curriculum_level"]),
                                obstacle_stage=int(info["obstacle_curriculum_stage"]),
                                total_fallbacks=core["run_cpu_fallbacks"], total_solver_retries=core["cpu_solver_retries"])
                write(STATUS, progress)

        done = dict(group=group, transitions=LAST, completed_episodes=core["completed_episodes"],
                    critic_updates=agent.updates, actor_updates=agent.actor_updates, wall_seconds=prior_wall+perf_counter()-began,
                    replay_committed=replay.main.total, pending=int(replay.pending is not None),
                    random_first_1000=core["random_first_1000"], init_sha256=contract["init_sha256"],
                    critic_init_sha256=contract["critic_init_sha256"], gpu_qp_calls=core["solver_calls"],
                    nan_count=0, inf_count=0, crashes=0, cpu_qp_fallbacks=core["run_cpu_fallbacks"],
                    cpu_solver_retries=core["cpu_solver_retries"], cpu_solver_retries_recovered=core["cpu_solver_retries_recovered"],
                    max_cpu_fallbacks_10k=core["max_fallbacks_10k"])
        write(completed, done)
        return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-blackbox", action="store_true")
    args = parser.parse_args()
    progress = dict(ticket=TICKET, status="preparing_training", updated_at=now())
    write(STATUS, progress)
    try:
        cfg = audit_config()
        frozen = frozen_contract()
        torch.backends.cuda.preferred_linalg_library("cusolver")
        if args.resume_blackbox:
            check((run_folder(DIFF) / "completed.json").is_file(), "Diff arm must already be complete")
        results = []
        for group in RUNS:
            results.append(run_group(cfg, group, frozen, progress,
                                     minimum_resume=178000 if args.resume_blackbox and group == BLACKBOX else None))
            progress["completed_groups"] = [row["group"] for row in results]
            torch.cuda.empty_cache()
        for key in ("init_sha256", "critic_init_sha256", "random_first_1000"):
            check(results[0][key] == results[1][key], f"Two-arm training control mismatch: {key}")
        check(sum(results[1]["gpu_qp_calls"].values()) == 0, "Blackbox GPU QP isolation violation")
        check(frozen_contract() == frozen, "Frozen artifacts changed during training")
        progress.update(status="training_complete", updated_at=now())
        write(STATUS, progress)
    except Exception as exc:
        training_active = progress["status"] == "training"
        gate = ("configured_training_gate" if isinstance(exc, TrainingGate) else
                "runtime_crash" if training_active else None)
        progress.update(status="paused", reason=str(exc), exception=type(exc).__name__,
                        gate_triggered=gate is not None, pause_gate=gate,
                        traceback=traceback.format_exc(), updated_at=now())
        write(STATUS, progress)
        raise


if __name__ == "__main__":
    main()
