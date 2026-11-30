"""Train one stage of one Seed44/45 arm using the frozen Stage 5A contract."""

import argparse
from time import perf_counter

import numpy as np
import torch

from checkpoint_archive import freeze_checkpoint
from closure_eval import ARMS, HERE, NODES, T5, observer, run_folder
from context_replay import ContextReplay
from dynamic_v22 import DynamicBuilder
from experiments.rv1_range_cnn.checkpoint import restore_rng
from fallback_interaction import FallbackInteraction, rigid_state
from run_smoke import Window, checkpoint, hash_command, now, state_hash
from stage5_paths import BLACKBOX, sha
from t5_wiring import BRAKE, T5Agent, T5Replay, bind, modulation_summary
from template_timer import RESET_INTERVAL, TemplateTimer, append_record
from train import cuda_setup
from train_stage5a import checkpoint_events, frozen_contract
from wired_td3 import DifferentiableExecution, WiredTD3
from wiring_environment import audit_config, check, read, write
from wiring_tests import GROUPS, collect_transition, next_episode


class TrainingPlant(FallbackInteraction):
    def __init__(self,arm,executor,folder,brake):
        super().__init__(arm,executor=executor,retry_maxtime=True,
                         events=folder/"solver_fallback_events.jsonl",retry_events=folder/"solver_retry_events.jsonl",
                         recovery=folder/"solver_probe_frame_117099.json")
        self.folder=folder
        self.timer=TemplateTimer(self.layer.layer,self.native_solve,on_reset=self.record_reset)
        self.native_solve=self.guard
        if arm==T5:
            self.builder=DynamicBuilder("cuda",self.env.lidar.config,True)
            observer(brake)(self.env)

    def record_reset(self,event):
        append_record(self.folder/"solver_template_reset_events.jsonl",dict(step=self.step_number,**event))

    def guard(self,target,v0,a0,normals,caps,weight):
        args=(target,v0,a0,normals,caps,weight)
        if self.flags is None:
            return self.timer.native(*args)
        retry=self.retry_diagnostic
        plan=self.timer.solve(*args,retry=retry is not None)
        if retry is not None:
            retry.update(retry_reused_solver=plan.diagnostic["reused_solver"],
                         retry_recovery=not plan.diagnostic["fallback"])
        return plan

    restore_bullet_boundary=bind(FallbackInteraction.restore_bullet_boundary,HERE=HERE)

    def restore(self,data):
        local=bind(FallbackInteraction.restore,BLACKBOX=self.group)
        try:
            return local(self,data)
        except RuntimeError as exc:
            error=str(exc)
            if not (error in ("Checkpoint controller drift exceeds reconstruction roundoff",
                              "Checkpoint applied reference drift","sensor reconstruction mismatch") or
                    error.startswith(("Checkpoint rigid-body ","physical reconstruction mismatch:"))):
                raise
            diff={k:float(np.max(np.abs(value-data[k]))) for k,value in rigid_state(self.env.base_env).items()}
            obs=self.restore_bullet_boundary(data)
            append_record(self.folder/"restore_events.jsonl",dict(step=self.step_number,errors=diff,restored_exactly=True))
            return obs


def hashes():
    result=frozen_contract()["hashes"]
    for name in ("closure_train.py","closure_eval.py","checkpoint_archive.py","timer_selfcheck.py"):
        result[name]=sha(HERE/name)
    for path in (HERE.parent/"stage5a_t5_synergy/template_timer.py",
                 HERE.parent/"stage5a_t5_synergy/t5_wiring.py",
                 HERE.parent/"stage5a_t3_synergy/fallback_interaction.py"):
        result[path.name]=sha(path)
    return result


def train_group(arm, seed, limit, brake, folder, state_record):
    gpu=torch.cuda.get_device_name()
    check("RTX 4080 SUPER" in gpu,"Required GPU unavailable")
    cfg=audit_config()
    source=hashes()
    td=cfg["td3"]
    cuda_setup(seed)
    torch.backends.cuda.preferred_linalg_library("cusolver")
    torch.cuda.reset_peak_memory_stats()
    diff=arm!=BLACKBOX
    executor=DifferentiableExecution("graph") if diff else None
    agent=(T5Agent if arm==T5 else WiredTD3)(td,GROUPS[not diff],executor)
    replay=(T5Replay if arm==T5 else ContextReplay)(td,seed)
    rng=np.random.default_rng(seed)
    resume=folder/"resume.pt"
    status=folder/"training_status.json"
    wall_start=perf_counter()
    with TrainingPlant(arm,executor,folder,brake).managed() as plant:
        contract=dict(ticket="Stage5A-3Seed-Closure",group=arm,seed=seed,pool=plant.pool_fingerprint,td3=td,
                      control_spec=cfg["control_spec"],curriculum=cfg["curriculum"],reward_kwargs=cfg["reward_kwargs"],
                      reward_scale=cfg["reward_scale"],sources=source,d_brake_0p8_m=brake if arm==T5 else None,
                      init_sha256=state_hash(agent.actor.state_dict()),critic_init_sha256=state_hash(agent.critic.state_dict()),
                      chain="UK-QP-V2.2-Lat",ff=.8,solver_time_limit_s=1/15,template_interval=RESET_INTERVAL,
                      mode="track_b_graph" if diff else "blackbox",beta_pull=.03 if diff else None,K=36)
        if resume.exists():
            saved=torch.load(resume,map_location="cpu",mmap=True,weights_only=False)
            check(saved["contract"]==contract,"Training checkpoint contract differs")
            core=saved["core"]
            plant.step_number=core["step"]
            if core["step"] >= limit:
                if core["step"] == limit and limit in NODES:
                    freeze_checkpoint(resume,limit)
                if core["step"] != 240000 or (folder/"completed.json").exists():
                    return
            state=plant.encode(plant.restore(saved["environment"]))
            check(np.array_equal(state,saved["state"]),"Restored decision observation differs")
            replay.import_state(saved["replay"])
            check(replay.pending is None or np.array_equal(replay.pending.next_state,state),"Restored Pending differs")
            agent.restore(saved["agent"])
            rng.bit_generator.state=saved["action_rng"]
            restore_rng(saved["rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            del saved
            checkpoint_events(folder,core)
        else:
            core=dict(step=0,episode_return=0.,completed_episodes=0,random_chain_hash=b"",
                      random_first_1000=None,telemetry=[],episodes=[],wall_seconds=0.,template_resets=0,
                      cpu_solver_retries=0,retry_recoveries=0,solver_calls=dict(inference=0,training=0))
            state=plant.encode(plant.reset(seed)[0])
            write(folder/"run_contract.json",contract)
        prior_wall=core["wall_seconds"]
        prior_calls=core["solver_calls"].copy()
        prior_resets=core["template_resets"]
        plant.step_number=core["step"]
        plant.timer.reset("restore_boundary")
        window,modulation=Window(),[]
        state_record.update(status="training",step=core["step"],checkpoint_step=core["step"])
        write(status,state_record)
        print(f"{arm} Seed{seed} starting at {core['step']}, target {limit}",flush=True)
        base_resets=prior_resets
        last_retries=core["cpu_solver_retries"]
        last_recovered=core["retry_recoveries"]
        info=plant.env.course_info()
        for step in range(core["step"]+1,limit+1):
            state_record["step"]=plant.step_number=step
            began=perf_counter()
            if step <= td["warmup"]:
                action=rng.uniform(-1,1,3).astype(np.float32)
            else:
                sigma=max(td["exploration_end"],td["exploration_start"]-
                          (td["exploration_start"]-td["exploration_end"])*step/td["noise_decay_steps"])
                action=np.clip(agent.raw_action(state)+rng.normal(0,sigma,3),-1,1).astype(np.float32)
            row,trace,info,reward,success=collect_transition(plant,state,action,cfg)
            if trace["fallback"]:
                state_record.update(solver_fallback=1)
                raise RuntimeError(f"Native Clarabel fallback at transition {step}")
            check(np.isfinite(row.next_state).all() and np.isfinite(row.context).all()
                  and np.isfinite(row.executed).all(),"NaN/Inf in replay capture")
            window.interaction.append((perf_counter()-began)*1000)
            window.qp_cpu.append(trace["cpu_solver_ms"])
            window.behavior_conflict.append(float(np.linalg.norm(row.raw-row.executed)))
            window.behavior_active.append(float(row.context[-1]))
            core["cpu_solver_retries"]+=trace["retry_count"]
            core["retry_recoveries"]+=trace["retry_count"]
            if arm==T5:
                modulation.append(state[-6:].copy())
            if step<=1000:
                core["random_chain_hash"]=hash_command(core["random_chain_hash"],row._replace(state=row.state[:784]),
                                                       info,plant.env.base_env.pos[0])
            if step==1000:
                core["random_first_1000"]=core["random_chain_hash"].hex()
                prefix=HERE/f"seed{seed}_random_prefix.json"
                if prefix.exists():
                    check(read(prefix)["sha256"]==core["random_first_1000"],"Random prefix differs across same-seed arms")
                else:
                    write(prefix,dict(seed=seed,sha256=core["random_first_1000"],initial_arm=arm))
            replay.accept(row,success)
            core["episode_return"]+=reward
            if step>=td["update_after"]:
                tick=perf_counter()
                batch=replay.sample(td["batch_size"])
                window.transfer.append((perf_counter()-tick)*1000)
                window.add_update(agent.update_batch(batch,synchronized_timing=True,loss_probe=step%250==1))
            if row.done:
                reason=info["done_reason"]
                window.ends[reason]+=1
                window.episode_returns.append(core["episode_return"])
                core["episodes"].append(dict(step=step,reason=reason,stage=row.stage,
                                             start_level=info["start_curriculum_episode_level"],reward=core["episode_return"]))
                core["episode_return"]=0.
                core["completed_episodes"]+=1
            state=next_episode(plant,row,info)
            if row.done:
                after=plant.env.course_info()
                fields=("start_curriculum_level","obstacle_curriculum_stage")
                left=[info[key] for key in fields]
                right=[after[key] for key in fields]
                if left!=right:
                    window.promotions.append(dict(step=step,before=left,after=right))
                info=after
            core["step"]=step
            if step%2000==0:
                core["template_resets"]=prior_resets+plant.timer.resets
                metrics=window.summarize(arm,step,agent,info,core,replay)
                metrics.update(template_resets=core["template_resets"]-base_resets,
                               cpu_solver_retries=core["cpu_solver_retries"]-last_retries,
                               retry_recoveries=core["retry_recoveries"]-last_recovered,
                               modulation=modulation_summary(modulation) if modulation else None)
                core["telemetry"].append(metrics)
                core["wall_seconds"]=prior_wall+perf_counter()-wall_start
                if executor:
                    core["solver_calls"]={key:prior_calls[key]+value for key,value in executor.calls.items()}
                checkpoint(resume,agent,plant,replay,rng,core,state,contract)
                if step in NODES:
                    freeze_checkpoint(resume,step)
                checkpoint_events(folder,core)
                base_resets=core["template_resets"]
                last_retries=core["cpu_solver_retries"]
                last_recovered=core["retry_recoveries"]
                state_record.update(step=step,checkpoint_step=step,updated_at=now(),
                                    level=metrics["start_level"],stage=metrics["obstacle_stage"],
                                    solver_fallback=0,nan_count=0,inf_count=0,template_resets=base_resets,
                                    cpu_solver_retries=last_retries)
                write(status,state_record)
                print(f"{arm} Seed{seed} {step}/{limit} | Level{metrics['start_level']} Stage{metrics['obstacle_stage']}"
                      f" | {metrics['steps_per_second']:.1f} steps/s",flush=True)
                window=Window()
                modulation=[]
        check(hashes()==source,"Frozen training source changed")
        if limit==240000:
            check(diff or sum(core["solver_calls"].values())==0,"Blackbox called Diff-UKQP")
            write(folder/"completed.json",dict(arm=arm,seed=seed,transitions=limit,
                  wall_seconds=core["wall_seconds"],random_first_1000=core["random_first_1000"],
                  critic_updates=agent.updates,actor_updates=agent.actor_updates,gpu_calls=core["solver_calls"],
                  template_resets=core["template_resets"],cpu_solver_retries=core["cpu_solver_retries"],
                  retry_recoveries=core["retry_recoveries"],solver_fallback=0,nan_count=0,inf_count=0))
        state_record.update(status="complete" if limit==240000 else "waiting_for_160k_gate")
        write(status,state_record)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("seed",type=int,choices=(44,45))
    parser.add_argument("limit",type=int,choices=(160000,240000))
    parser.add_argument("--brake",type=float,required=True)
    args=parser.parse_args()
    folder=run_folder(args.arm,args.seed)
    folder.mkdir(parents=True,exist_ok=True)
    status=folder/"training_status.json"
    if status.exists():
        check(read(status)["status"]!="paused","Group remains paused at its recorded gate")
    if args.limit==240000:
        check(read(folder/"evaluation/gate160_status.json")["passed"],"160k fixed80 gate did not pass")
    progress=dict(arm=args.arm,seed=args.seed,goal=args.limit,status="preparing",started_at=now())
    try:
        train_group(args.arm,args.seed,args.limit,args.brake,folder,progress)
    except Exception as exc:
        progress.update(status="paused",error=str(exc),exception=type(exc).__name__,updated_at=now())
        write(status,progress)
        raise


if __name__=="__main__":
    main()
