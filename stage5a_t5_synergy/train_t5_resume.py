"""Resume the frozen T5 arm with an offline-only Clarabel template timer guard."""

from time import perf_counter
import traceback

import numpy as np
import torch

from experiments.rv1_range_cnn.checkpoint import restore_rng
from fallback_interaction import rigid_state
from run_smoke import Window, bind_node, checkpoint, hash_command, now, state_hash
from stage5_paths import LAST, SEED, sha
from t5_wiring import (BRAKE, GROUP, HERE, NODES, PREFLIGHT, RUN, TICKET, T5Agent, T5Interaction,
                       T5Replay, modulation_summary)
from template_timer import RESET_INTERVAL, TemplateTimer, append_record
from train import cuda_setup
from train_stage5a import (WINDOW, TrainingGate, checkpoint_events, record_fallback, record_timing,
                           update_window_gate)
from train_t5 import STATUS, checkpoint_path, contract_sources
from wired_td3 import DifferentiableExecution
from wiring_environment import audit_config, check, read, write
from wiring_tests import GROUPS, collect_transition, next_episode


SOURCE_STEP = 172000
SOURCE_SHA = "d0be5fd8b6f226d5e213d0a88936111a451cbae62ad03a998ebe3a0917dd906e"
SOURCE_WALL_SECONDS = 5754.568699081


class OfflineT5Interaction(T5Interaction):
    def __init__(self, group, *, executor):
        super().__init__(group, executor=executor)
        self.events = HERE / "solver_fallback_resume_events.jsonl"
        self.retry_events = HERE / "solver_retry_resume_events.jsonl"
        self.timer = TemplateTimer(self.layer.layer, self.native_solve, on_reset=self.log_reset)
        self.native_solve = self.solve_with_timer

    def log_reset(self, event):
        append_record(HERE / "solver_template_reset_events.jsonl",
                      dict(group=self.group, step=self.step_number, **event))

    def restore(self, data):
        try:
            return super().restore(data)
        except RuntimeError as exc:
            if str(exc) not in ("Checkpoint controller drift exceeds reconstruction roundoff",
                                "Checkpoint applied reference drift", "sensor reconstruction mismatch") and not (
                                    str(exc).startswith("Checkpoint rigid-body ") or
                                    str(exc).startswith("physical reconstruction mismatch:")):
                raise
            errors = {key: float(np.max(np.abs(value-data[key])))
                      for key, value in rigid_state(self.env.base_env).items()}
            observation = self.restore_bullet_boundary(data)
            append_record(HERE / "timer_reset_restore_events.jsonl",
                          dict(step=self.step_number, tape_check=str(exc), tape_rigid_errors=errors,
                               restored_bullet_exact=True, restored_controller_exact=True,
                               restored_lidar_exact=True))
            return observation

    def solve_with_timer(self, target, v0, a0, normals, caps, weight):
        if self.flags is None:
            return self.timer.native(target, v0, a0, normals, caps, weight)
        retry = self.retry_diagnostic
        plan = self.timer.solve(target, v0, a0, normals, caps, weight, retry=retry is not None)
        if retry is not None:
            retry.update(retry_reused_solver=bool(plan.diagnostic["reused_solver"]),
                         retry_recovery=not plan.diagnostic["fallback"], template_resets=self.timer.resets)
        return plan


def resumed_sources(frozen):
    sources = dict(frozen["hashes"])
    for path in (HERE / "template_timer.py", HERE / "train_t5_resume.py"):
        sources[path.relative_to(HERE.parent).as_posix()] = sha(path)
    return sources


def run_group(cfg, frozen, progress):
    group = GROUP
    folder = RUN
    folder.mkdir(parents=True, exist_ok=True)
    resume = folder / "resume_timer_reset.pt"
    source = folder / "resume.pt"
    timer_contract_path = folder / "resume_timer_reset_contract.json"
    completed = folder / "completed.json"
    if completed.exists():
        result = read(completed)
        check(result["transitions"] == LAST and all(checkpoint_path(node).is_file() for node in NODES),
              "Completed arm is missing a frozen checkpoint")
        check(read(timer_contract_path)["sources"] == resumed_sources(frozen), "Sources differ from completed arm")
        return result
    began = perf_counter()
    cuda_setup(SEED)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(SEED)
    td = cfg["td3"]
    executor = DifferentiableExecution("graph")
    agent = T5Agent(td, GROUPS[0], executor)
    replay = T5Replay(td, SEED)
    with OfflineT5Interaction(group, executor=executor).managed() as plant:
        contract = dict(ticket=TICKET, model="T5-Dynamic-v2.2-Aligned", group=group, seed=SEED, pool=plant.pool_fingerprint,
                        td3=td, mode="graph", modulation_fields=["u_kin", "u_clear", "u_corridor", "u_goal", "alpha_t", "s_t"], d_brake_0p8_m=BRAKE, init_sha256=state_hash(agent.actor.state_dict()),
                        critic_init_sha256=state_hash(agent.critic.state_dict()), sources=frozen["hashes"],
                        action_context=dict(actor_frame="yaw-local", solver_frame="world", k_ff=.8,
                                            envelope_mps=[.8, .8, .3], beta_pull=.03,
                                            K=36, replay_execution=True, cpu_maxtime_retry=1),
                        reward_kwargs=cfg["reward_kwargs"], reward_scale=cfg["reward_scale"],
                        control_spec=cfg["control_spec"], curriculum=cfg["curriculum"])
        check(contract["init_sha256"] == frozen["initial_actor"], "Stage 4.2 initial Actor hash differs")
        check(contract == read(folder / "run_contract.json"), "Original training contract differs")
        source_sha = sha(source)
        check(source_sha == SOURCE_SHA, "Original 172k checkpoint SHA256 mismatch")
        contract["sources"] = resumed_sources(frozen)
        contract["timer_reset"] = dict(interval=RESET_INTERVAL, retry_rebuilds_clarabel=True,
                                       source_step=SOURCE_STEP, source_sha256=source_sha)
        continued = resume.exists()
        saved = torch.load(resume if continued else source, map_location="cpu", mmap=True, weights_only=False)
        check(saved["contract"] == (contract if continued else read(folder / "run_contract.json")),
              "Resume checkpoint contract mismatch")
        core = saved["core"]
        check(core["step"] >= SOURCE_STEP if continued else core["step"] == SOURCE_STEP, "Unexpected recovery step")
        plant.step_number = core["step"]
        progress.update(step=core["step"], checkpoint_step=core["step"])
        state = plant.encode(plant.restore(saved["environment"]))
        check(np.array_equal(state, saved["state"]), "Restored training observation differs")
        replay.import_state(saved["replay"])
        check(replay.pending is None or np.array_equal(replay.pending.next_state, state), "Restored Pending state differs")
        agent.restore(saved["agent"])
        rng.bit_generator.state = saved["action_rng"]
        restore_rng(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        if core["step"] in NODES:
            bind_node(resume, checkpoint_path(core["step"]))
        write(timer_contract_path, contract)
        checkpoint_events(folder, core)
        plant.step_number = core["step"]
        plant.timer.reset("restore_boundary")
        core.setdefault("cpu_solver_retries", 0)
        core.setdefault("cpu_solver_retries_recovered", 0)
        core.setdefault("template_resets", 0)
        core.setdefault("cpu_clarabel_attempts", 0)
        base_attempts = core["cpu_clarabel_attempts"]
        base_resets = core["template_resets"]
        window_resets = base_resets
        window_recoveries = 0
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
            window_recoveries += int(trace["retry_count"] and not trace["fallback"])
            core["template_resets"] = base_resets + plant.timer.resets
            core["cpu_clarabel_attempts"] = base_attempts + plant.timer.calls
            if trace["fallback"]:
                progress.update(total_solver_retries=core["cpu_solver_retries"],
                                template_resets=core["template_resets"])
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
                               max_cpu_fallbacks_10k=core["max_fallbacks_10k"], cpu_solver_retries=retries_in_window,
                               template_resets=core["template_resets"]-window_resets,
                               template_resets_total=core["template_resets"], retry_recoveries=window_recoveries,
                               cpu_clarabel_attempts_since_172k=core["cpu_clarabel_attempts"])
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
                window_recoveries = 0
                window_resets = core["template_resets"]
                half_began = perf_counter()
                timing = []
                timing_offsets = (0, 0, 0)
            if step % 200 == 0:
                progress.update(updated_at=now(), latest_q_abs_max=max(window.updates["q_abs_max"], default=None),
                                start_level=int(info["start_curriculum_level"]),
                                obstacle_stage=int(info["obstacle_curriculum_stage"]),
                                total_fallbacks=core["run_cpu_fallbacks"], total_solver_retries=core["cpu_solver_retries"],
                                template_resets=core["template_resets"],
                                retry_recoveries=core["cpu_solver_retries_recovered"])
                write(STATUS, progress)

        done = dict(group=group, transitions=LAST, completed_episodes=core["completed_episodes"],
                    critic_updates=agent.updates, actor_updates=agent.actor_updates, wall_seconds=prior_wall+perf_counter()-began,
                    replay_committed=replay.main.total, pending=int(replay.pending is not None),
                    random_first_1000=core["random_first_1000"], init_sha256=contract["init_sha256"],
                    critic_init_sha256=contract["critic_init_sha256"], gpu_qp_calls=core["solver_calls"],
                    nan_count=0, inf_count=0, crashes=0, cpu_qp_fallbacks=core["run_cpu_fallbacks"],
                    cpu_solver_retries=core["cpu_solver_retries"], cpu_solver_retries_recovered=core["cpu_solver_retries_recovered"],
                    max_cpu_fallbacks_10k=core["max_fallbacks_10k"], template_resets=core["template_resets"],
                    retry_recoveries=core["cpu_solver_retries_recovered"],
                    cpu_clarabel_attempts_since_172k=core["cpu_clarabel_attempts"],
                    continuation_seconds=core["wall_seconds"]-SOURCE_WALL_SECONDS,
                    template_timer_policy=contract["timer_reset"])
        check(sha(source) == SOURCE_SHA, "Protected 172k checkpoint changed")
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
