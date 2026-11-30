"""CPU-only frozen/closure policy evaluation and checkpoint gates."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch

from agent import MSGPAgent
from checkpoint_archive import unpack_checkpoint
import eval_stage5a as tier1
import evaluate_cross_layer as cross
from dynamic_v22 import DynamicAgent, DynamicBuilder
from experiments.rv1_range_cnn.lidar import LidarConfig
from perception import ObservationBuilder
import run_diagnostic as diag
from diagnostic_report import wall_route, xy_row
from report_t5 import load_tier1
from resume_tier2 import diagnostic_binding
from stage5_paths import BLACKBOX, DIFF, checkpoint_path, sha
from summarize_cross_layer import pair_rollouts, terminal
from t5_wiring import BRAKE, GROUP as T5, bind, archived_observer, v22
from wiring_environment import read, write


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATCH_SHA = "951645ba074e41e3fce52a08dd874c5b5802bee2f243765145cf1bc280ea0f6a"
WORKERS = 9
NODES = (80000,120000,160000,200000,240000)
ARMS = (T5,DIFF,BLACKBOX)
LABELS = {T5:"t5_diff",DIFF:"t3_diff",BLACKBOX:"t3_blackbox"}


def run_folder(arm, seed):
    return HERE / "runs" / f"{LABELS[arm]}_seed{seed}"


def observer(brake):
    risk = bind(v22.motion_risk, BRAKE=brake)
    floor = bind(v22.ground_risk, motion_risk=risk)
    scores = bind(v22.scores, motion_risk=risk, ground_risk=floor)
    return bind(archived_observer, state_scores=bind(v22.state_scores, scores=scores))


class Tap(diag.DiagnosticTap):
    def __init__(self, arm, patch, brake):
        super().__init__((diag.PATCH if patch else diag.TRACE) if arm==T5 else diag.PATCH3, detail=True)
        self.arm_name, self.patch, self.brake = arm, patch, brake

    def install(self, env):
        if self.arm_name != T5 and not self.patch:
            with cross.bind_attribute(diag,"PatchedLat",diag.native.DecoupledExecution):
                return super().install(env)
        if self.arm_name == T5:
            with cross.bind_attribute(diag,"attach_frame_observer",observer(self.brake)):
                return super().install(env)
        return super().install(env)

    def build(self, builder, obs):
        result = super().build(builder, obs)
        if self.arm_name != T5:
            self.frame_modulation = [None]*6
        return result


def run_case(task):
    arm,seed,node,mode,suite,case,entry,path,binding = task
    actor,builder,brake = POLICIES[arm,seed,node]
    tap = Tap(arm,mode=="zpatch",brake)
    abc, runner = cross.ABC,cross.D_RUNNER
    abc.base.agent, abc.base.contract, abc.base.step = actor, ENV, node
    abc.base.builder = lambda obs:tap.build(builder,obs)
    with open(os.devnull,"w") as quiet, contextlib.redirect_stdout(quiet), torch.inference_mode():
        if suite.startswith("D"):
            make = runner.make_env
            with (cross.bind_attribute(runner,"make_env",lambda *args:tap.install(make(*args))),
                  cross.bind_attribute(runner,"replace_json",lambda *_:None)):
                nav = runner.evaluate_case(case,HERE/"_unwritten",entry,cross.MANIFEST_D["fingerprint"])
            nav.pop("trace")
        elif suite=="fixed80":
            make = abc.base.make_validation_env
            with cross.bind_attribute(abc.base,"make_validation_env",lambda cfg:tap.install(make(cfg))):
                nav, = abc.fixed_forest(case["stage"],[case["case"]])
            nav["id"] = case["id"]
        else:
            make=abc.RangeImageEnv
            with cross.bind_attribute(abc,"RangeImageEnv",lambda **kw:tap.install(make(**kw))):
                nav=abc.heldout_case(case)
    row=dict(binding=binding,model=arm,seed=seed,suite=suite,chain=mode,checkpoint=node,navigation=nav,**tap.evidence())
    result = terminal(row)
    cross.require(result!="collision" or row["first_contact_tick"] is not None, "Collision contact sample missing")
    if suite != "fixed80":
        points=np.asarray(row["trajectory"])[:,1:4]
        goal=np.asarray(case["map"]["target_pos"])
        i=int(np.linalg.norm(points-goal,axis=1).argmin())
        delta=points[i]-goal
        row["bias"]=dict(min_dist_to_goal_ever=float(np.linalg.norm(delta)),closest_dy_m=float(delta[1]),
                         closest_dz_m=float(delta[2]),xy=None,wall_route=None)
        if result=="xy_bound":
            try:
                row["bias"]["xy"]=xy_row(case,row)
            except RuntimeError as exc:
                row["bias"]["xy"]=dict(bucket="unclassified",reason=str(exc))
        if suite in ("D2","A_aperture"):
            route,crossing=wall_route(points,suite,case,row)
            row["bias"].update(wall_route={"negative_y_outer_edge":"-Y_outer","positive_y_outer_edge":"+Y_outer"}.get(route,route),
                               wall_crossing=crossing)
    cross.save_episode(path,row)
    e=row["execution"]
    invalid={key:value for key,value in dict(
        fallback=e["fallback_count"],MaxTime=e["solver_statuses"].get("MaxTime",0),
        deadline=e["full_decision_over_66_67_ms"],numerical=e["numerical_anomalies"]).items() if value}
    return path,invalid


def policy(arm,seed,node,entry):
    with unpack_checkpoint(entry) as path:
        checkpoint=torch.load(path,map_location="cpu",mmap=True,weights_only=False)
    con=checkpoint["contract"]
    cross.require(con["seed"]==seed and con["group"]==arm and checkpoint["core"]["step"]==node,
                  "Wrong checkpoint model/seed/step")
    cross.require(con["td3"]==ENV["td3"] and con["pool"]==ENV["pool_fingerprint"],"Policy contract drift")
    sensor=LidarConfig(**ENV["sensor"])
    if arm==T5:
        agent=DynamicAgent(con["td3"],True,"cpu")
        builder=DynamicBuilder("cpu",sensor)
    else:
        agent=MSGPAgent(con["td3"],True,"cpu")
        builder=ObservationBuilder("cpu",sensor,True)
    agent.actor.load_state_dict(checkpoint["agent"]["actor"])
    agent.actor.eval().requires_grad_(False)
    return agent,builder,con.get("d_brake_0p8_m",BRAKE)


def archived_entry(arm):
    summary=read(ROOT/"stage5a_t3_synergy/stage5a_tier1_summary.json")
    return next(row for row in summary["evaluations"]["new_checkpoints"] if row["id"]==f"{arm}_seed43_240000")


def new_entry(arm,seed,node):
    folder=run_folder(arm,seed)
    manifest=read(folder/"checkpoint_sha256.json")
    checkpoint=manifest[str(node)]
    path=folder/checkpoint["file"]
    return dict(id=f"{LABELS[arm]}_{seed}_{node}",model=LABELS[arm],seed=seed,checkpoint=node,
                path=str(path),sha256=checkpoint["storage_sha256"],checkpoint_sha256=checkpoint["checkpoint_sha256"])


def index_archives():
    records=[]
    def index(model,seed,dataset,node,path):
        if path.is_file():
            records.append(dict(model=model,seed=seed,dataset=dataset,checkpoint=node,path=str(path),sha256=sha(path)))
    for seed in (43,44,45):
        for family, model, prefix, source in (("T3","T3-Direct","t3",cross.T4),
                                              ("T5","T5-Direct","dynamic",cross.T5)):
            audit=cross.ENTRIES[family,seed]
            index(model,seed,"checkpoint",240000,Path(audit["path"]))
            for node in NODES:
                index(model,seed,"fixed80",node,source/f"standard_results/{prefix}_{seed}_{node}.json")
            for node in NODES[-2:]:
                index(model,seed,"sealed_ABC",node,source/f"heldout_results/{prefix}_{seed}_{node}.json")
                d=(cross.D/"results_verified" if family=="T3" else cross.T5/"suite_d_results")/f"{prefix}_{seed}_{node}"
                for suite,cohort in cross.CASES.items():
                    if not suite.startswith("D"):
                        continue
                    for case in cohort:
                        path=d/f"{case['id']}.json"
                        index(model,seed,suite,node,path)
                        if path.is_file():
                            index(model,seed,suite+"_trace",node,d/read(path)["trace"])
            for suite,cases in cross.CASES.items():
                folder=cross.episode_path(family,seed,cross.LAT,suite,cases[0]).parent
                binding=diagnostic_binding(family,seed,cross.LAT,suite)
                cross.require(cross.validate_shard(folder,binding,[case["id"] for case in cases]),"ZeroShot shard differs")
                index(f"{family}-ZeroShot-Lat",seed,suite,240000,folder/"complete.json")
    write(HERE/"seed43_backfill/frozen_baseline_index.json",records)
    return len(records)


def validate_episode(row):
    e=row["execution"]
    cross.require(not any((e["fallback_count"],e["solver_statuses"].get("MaxTime",0),
                          e["full_decision_over_66_67_ms"],e["numerical_anomalies"])),
                  f"CPU episode numerical gate {row['model']}/{row['seed']}/{row['navigation']['id']}")
    cross.require(row["pre_contact"]["jerk_samples"]>0 and e["jerk_samples"]>0,"Incomplete Jerk coverage")


def evaluate(arm=None,seed=None,gate=False):
    global POLICIES, ENV
    saved_status=HERE/"seed43_backfill/run_status.json"
    if arm is None and saved_status.is_file() and read(saved_status)["status"]=="complete":
        cross.require(len(list((HERE/"seed43_backfill").rglob("*.json.gz")))==896,"Completed backfill is incomplete")
        return 0
    runtime={}
    cross.setup(runtime)
    ENV=tier1.adaptation_contract()
    cross.require(sha(Path(diag.__file__).parent.parent.parent/"stage5a_t3_synergy/diag_z_halfspace_patch/patched_halfspace.py")
                  ==PATCH_SHA,"±Z patch SHA256 differs")
    jobs=[]
    archived={}
    entries={}
    fixed=[dict(id=tier1.fixed_id(stage,case),stage=stage,case=case) for stage,case in tier1.FIXED_ROSTER]
    if arm is None:
        target=HERE/"seed43_backfill"
        target.mkdir(exist_ok=True)
        count=index_archives()
        roster=[(model,43,240000,mode,suite,case) for model in (DIFF,BLACKBOX) for mode in ("native","zpatch")
                for suite,cases in cross.CASES.items() for case in cases]
    else:
        target=run_folder(arm,seed)/"evaluation"
        target.mkdir(parents=True,exist_ok=True)
        count=None
        steps=(160000,) if gate else NODES
        roster=[(arm,seed,node,"native","fixed80",case) for node in steps for case in fixed]
        if not gate:
            roster.extend((arm,seed,node,mode,suite,case) for node,mode in
                          ((200000,"native"),(240000,"native"),(240000,"zpatch"))
                          for suite,cases in cross.CASES.items() for case in cases)
    source={"script":sha(Path(__file__)),"diagnostic_tap":sha(Path(diag.__file__)),"patch":PATCH_SHA,"suite":runtime["binding"]}
    for model,s,n,mode,suite,case in roster:
        key=(model,s,n)
        if key not in entries:
            entry=archived_entry(model) if s==43 else new_entry(model,s,n)
            cross.require(sha(Path(entry["path"]))==entry["sha256"],"Actor checkpoint hash mismatch")
            entries[key]=entry
        entry=entries[key]
        folder=target/LABELS[model]/f"{n:06d}"/mode/suite
        folder.mkdir(parents=True,exist_ok=True)
        binding=cross.digest(dict(sources=source,arm=model,seed=s,node=n,mode=mode,suite=suite,ck=entry["sha256"]))
        jobs.append((model,s,n,mode,suite,case,entry,folder/f"{case['id']}.json.gz",binding))
        if s==43 and (model,suite) not in archived:
            ids=[c["id"] for c in cross.CASES[suite]]
            old=load_tier1(model,n,suite,ids,entry)
            archived[model,suite]={r["navigation"]["id"]:r for r in old}
    state=dict(status="evaluating",total=len(jobs),workers=WORKERS,cuda_visible_devices="",training_steps=0,
               archived_index_rows=count)
    missing=[j for j in jobs if not j[-2].exists()]
    state["completed"]=len(jobs)-len(missing)
    status=target/("gate160_status.json" if gate else "run_status.json")
    write(status,state)
    print(f"CPU roster {len(jobs)} episodes ({len(missing)} pending), seed={seed or 43}, arm={arm or 'backfill'}",flush=True)
    try:
        if missing:
            needed={(a,s,n) for a,s,n,*_ in missing}
            POLICIES={key:policy(*key,entries[key]) for key in needed}
            with ProcessPoolExecutor(WORKERS,mp_context=multiprocessing.get_context("fork")) as pool:
                futures=[pool.submit(run_case,j) for j in missing]
                for future in as_completed(futures):
                    path,bad=future.result()
                    state["completed"]+=1
                    if bad:
                        write(target/"numerical_gate.json",dict(path=str(path),invalid=bad))
                        for item in futures:
                            item.cancel()
                        raise RuntimeError(f"CPU numerical gate {path}: {bad}")
                    if state["completed"] % 36 == 0 or state["completed"]==len(jobs):
                        print(f"CPU {state['completed']}/{len(jobs)}",flush=True)
                        write(status,state)
        counters={}
        for model,s,n,mode,suite,case,entry,path,binding in jobs:
            row=cross.load_episode(path,binding,case["id"])
            validate_episode(row)
            key=f"{model}/{s}/{n}/{mode}/{suite}"
            counters.setdefault(key,Counter())[terminal(row)]+=1
            if s==43:
                old=archived[model,suite][case["id"]]
                pair_rollouts([row],[old])
                if mode=="native":
                    cross.require(terminal(row)==terminal(old),"Seed43 individual terminal drift")
                    cross.require(row["execution"]["decisions"]==old["execution"]["decisions"],"Seed43 decision count drift")
                    cross.require(np.isclose(row["execution"]["jerk_squared_sum"],old["execution"]["jerk_squared_sum"],
                                             rtol=1e-8,atol=1e-7),"Seed43 full Jerk drift")
        state.update(status="complete",terminals=counters)
        if gate:
            wins=counters[f"{arm}/{seed}/160000/native/fixed80"]["success"]
            state["arrivals"]=wins
            state["passed"]=wins>=60
            if wins<60:
                state["status"]="paused"
        write(status,state)
        return 0 if state.get("passed",True) else 3
    except Exception as exc:
        state.update(status="paused",error=str(exc))
        write(status,state)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--seed",type=int,choices=(44,45))
    parser.add_argument("--gate160",action="store_true")
    args=parser.parse_args()
    raise SystemExit(evaluate(args.arm,args.seed,args.gate160))
