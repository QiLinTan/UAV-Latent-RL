"""Train the aligned T5 arm with the Tier 1 transition and checkpoint schedule."""

from collections import deque
from time import perf_counter
import traceback

import numpy as np
import torch

import dynamic_v22
import modulation_v22
from experiments.rv1_range_cnn.checkpoint import restore_rng
from run_smoke import Window, bind_node, checkpoint, hash_command, now, state_hash
from stage5_paths import LAST, SEED, sha
from t5_wiring import (BRAKE, GROUP, HERE, NODES, PREFLIGHT, ROOT, RUN, TICKET,
                       T5Agent, T5Interaction, T5Replay, modulation_summary)
from train import cuda_setup
from train_stage5a import (WINDOW, TrainingGate, checkpoint_events, frozen_contract,
                           record_fallback, record_timing, update_window_gate)
from wired_td3 import DifferentiableExecution
from wiring_environment import audit_config, check, read, write
from wiring_tests import GROUPS, collect_transition, next_episode


STATUS = HERE / "run_status.json"


def checkpoint_path(step):
    return RUN / f"checkpoint_{step:06d}.pt"


def contract_sources():
    frozen = frozen_contract()
    for path in (HERE / "t5_wiring.py", HERE / "train_t5.py", PREFLIGHT, ROOT / "stage5a_t3_synergy/fallback_interaction.py",
                 ROOT / "uk_qp_stage3_speed_calib/envelope_derivation.json",
                 ROOT / "uk_qp_stage3_speed_calib/summary_report.json"):
        frozen["hashes"][path.relative_to(ROOT).as_posix()] = sha(path)
    for module in (dynamic_v22, modulation_v22):
        frozen["hashes"][module.__name__] = sha(module.__file__)
    return frozen


def run_group(cfg, frozen, progress):
    group = GROUP
    folder = RUN
    folder.mkdir(parents=True, exist_ok=True)
    resume = folder / "resume.pt"
    completed = folder / "completed.json"
    if completed.exists():
        result = read(completed)
        check(result["transitions"] == LAST and all(checkpoint_path(node).is_file() for node in NODES),
              "Completed arm is missing a frozen checkpoint")
        check(read(folder / "run_contract.json")["sources"] == frozen["hashes"], "Frozen sources differ from completed arm")
        return result
    began = perf_counter()
    cuda_setup(SEED)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(SEED)
    td = cfg["td3"]
    executor = DifferentiableExecution("graph")
    agent = T5Agent(td, GROUPS[0], executor)
    replay = T5Replay(td, SEED)
    with T5Interaction(group, executor=executor).managed() as plant:
        contract = dict(ticket=TICKET, model="T5-Dynamic-v2.2-Aligned", group=group, seed=SEED, pool=plant.pool_fingerprint,
                        td3=td, mode="graph", modulation_fields=["u_kin", "u_clear", "u_corridor", "u_goal", "alpha_t", "s_t"], d_brake_0p8_m=BRAKE, init_sha256=state_hash(agent.actor.state_dict()),
                        critic_init_sha256=state_hash(agent.critic.state_dict()), sources=frozen["hashes"],
                        action_context=dict(actor_frame="yaw-local", solver_frame="world", k_ff=.8,
                                            envelope_mps=[.8, .8, .3], beta_pull=.03,
                                            K=36, replay_execution=True, cpu_maxtime_retry=1),
                        reward_kwargs=cfg["reward_kwargs"], reward_scale=cfg["reward_scale"],
                        control_spec=cfg["control_spec"], curriculum=cfg["curriculum"])
        check(contract["init_sha256"] == frozen["initial_actor"], "Stage 4.2 initial Actor hash differs")
        if resume.exists():
            saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=False)
            check(saved["contract"] == contract, "Run checkpoint contract mismatch")
            core = saved["core"]
            state = plant.encode(plant.restore(saved["environment"]))
            check(np.array_equal(state, saved["state"]), "Restored training observation differs")
            replay.import_state(saved["replay"])
            agent.restore(saved["agent"])
            rng.bit_generator.state = saved["action_rng"]
            restore_rng(saved["rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            del saved
            if core["step"] in NODES:
                bind_node(resume, checkpoint_path(core["step"]))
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
        modulation = []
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
            modulation.append(state[-6:].copy())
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
                core["random_chain_hash"] = hash_command(core["random_chain_hash"], row._replace(state=row.state[:-6]), info, plant.env.base_env.pos[0])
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
                row_log.update(modulation=modulation_summary(modulation), timing_1k=timing, rolling_cpu_fallbacks_10k=len(core["recent_fallback_steps"]),
                               max_cpu_fallbacks_10k=core["max_fallbacks_10k"], cpu_solver_retries=retries_in_window)
                update_window_gate(core, row_log)
                core["telemetry"].append(row_log)
                core["wall_seconds"] = prior_wall + perf_counter()-began
                core["solver_calls"] = {key: value + previous_calls[key] for key, value in executor.calls.items()}
                checkpoint(resume, agent, plant, replay, rng, core, state, contract)
                if step in NODES:
                    bind_node(resume, checkpoint_path(step))
                checkpoint_events(folder, core)
                progress["checkpoint_step"] = step
                print(f"{group} {step}/{LAST} | {row_log['steps_per_second']:.1f} transitions/s | "
                      f"Level{row_log['start_level']} Stage{row_log['obstacle_stage']}", flush=True)
                window = Window()
                modulation.clear()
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
    progress = dict(ticket=TICKET, status="preparing_training", updated_at=now())
    write(STATUS, progress)
    try:
        report = read(PREFLIGHT)
        check(report["passed_all"] and len(report["tests"]) == 4
              and all(result["passed"] for result in report["tests"].values()), "T5 preflight did not pass")
        check("RTX 4080 SUPER" in torch.cuda.get_device_name(), "Unexpected CUDA device")
        torch.backends.cuda.preferred_linalg_library("cusolver")
        frozen = contract_sources()
        run_group(audit_config(), frozen, progress)
        check(contract_sources() == frozen, "Frozen artifacts changed during training")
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
