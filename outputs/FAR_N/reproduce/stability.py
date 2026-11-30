"""Synchronous 1k stability experiment against the unchanged historical parent."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common import PARENT,SEED,environment,setup,course_reset,take_step,noise_action,SEVERE
from evaluate import WE,init_eval,quantify,matrix
from experiments.direct_velocity_full_v1.rl.td3_adapter import project
from experiments.rv1_range_cnn.checkpoint import atomic_save
from experiments.rv1_range_cnn.replay import SuccessReplay
from features import MixedReplay,SharedReplay
from network import FeatureTD3,verify_migration
from vc_rg_async_td3.evaluate import episode,sha


def json_out(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def emit(path,value):
    with path.open('a') as f:
        f.write(json.dumps(value,allow_nan=False)+'\n')


class State18Sink:
    def __init__(self,replay):
        self.replay=replay

    @staticmethod
    def strip(obs):
        return {k:v for k,v in obs.items() if k!='extra'}

    def add(self,obs,action,nxt,*args,**kwargs):
        self.replay.add(self.strip(obs),action,self.strip(nxt),*args,**kwargs)

    def finish(self,*args):
        self.replay.finish(*args)


def eval_case(case):
    stage,seed=case
    env,_=environment(WE['cfg'],False)
    agent=WE['agent']
    base=env.base_env
    before=[]
    @torch.no_grad()
    def act(obs):
        before.append(np.linalg.norm(base.TARGET_POS-base.pos[0]))
        raw=agent.actor(agent.tensor_observation(obs)).cpu().reshape(3)
        return raw.numpy(),project(raw).numpy()
    try:
        stats,rows=episode(env,f'stage{stage}_original',seed,act,stage=stage,level=4)
        q=quantify(rows,env.predictive_records)
        if q['solver_bad']:
            raise RuntimeError('native P fallback in benchmark')
        ends={}
        for row in rows:
            ends[row['decision']]=row
        streak=longest=0
        for i,row in ends.items():
            progress=before[i]-(before[i+1] if i+1<len(before) else stats['final_distance'])
            cmd=np.hypot(row['cmd_x'],row['cmd_y'])
            actual=np.hypot(row['v_x'],row['v_y'])
            streak=streak+1 if cmd>=.20 and actual<.10 and progress<.005 else 0
            longest=max(longest,streak)
        score=dict(stage=stage,seed=seed,outcome=stats['done_reason'],seconds=stats['seconds'],
                   path=stats['path_m'],geometry=stats['geometry'],map_id=stats['map_id'],
                   initial=[stats[k] for k in ('position','quaternion','velocity','target')],
                   longest_stall_s=longest/15,final_distance=stats['final_distance'],
                   intervention=sum(c>.05 for c in q['correction']),**q)
        return score
    finally:
        env.close()


def evaluate(out,model,previous):
    cases=[(stage,seed) for stage in (0,3) for seed in range(20)]
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('spawn'),initializer=init_eval,initargs=('E0',str(model))) as pool:
        rows=list(pool.map(eval_case,cases))
    base=[]
    for stage,seed in cases:
        payload=json.loads((previous/f'm0/data/frozen/PT_s{stage}_{seed:02d}_upper.json').read_text())
        base.append(payload['stats'])
    for a,b in zip(rows,base,strict=True):
        assert a['geometry']==b['geometry'] and a['map_id']==b['map_id'] and a['initial']==[b[k] for k in ('position','quaternion','velocity','target')]
    common=[(a,b) for a,b in zip(rows,base) if a['outcome']==b['done_reason']=='success']
    total_s=sum(a['seconds'] for a in rows)
    mr0=json.loads((previous/'m0/metrics.json').read_text())['frozen']
    counts=Counter(a['outcome'] for a in rows)
    rate=sum(a['intervention'] for a in rows)/sum(a['decisions'] for a in rows)
    p0=mr0['metrics']['PT/all']['projection']['over_threshold']
    longest=max(a['longest_stall_s'] for a in rows)
    base_stall=mr0['low_motion_runs']['PT']['max']
    from statistics import mean
    change=mean(a['seconds'] for a,b in common)/mean(b['seconds'] for a,b in common)-1 if common else None
    reasons=[]
    if counts['success']<39: reasons.append('arrivals_below_39')
    if any(counts[x] for x in SEVERE): reasons.append('new_severe')
    if change is None or change>.05: reasons.append('paired_time_increase_above_5_percent')
    if rate>p0+.02: reasons.append('intervention_increase_above_2pp')
    if longest>base_stall+.50: reasons.append('longest_stall_increase_above_0_50_s')
    s=dict(outcomes=counts,success=counts['success'],common=len(common),paired_time_change=change,
           intervention_rate=rate,interventions_per_flight_s=sum(a['intervention'] for a in rows)/total_s,
           turn_events_per_flight_s=sum(a['flips'] for a in rows)/total_s,
           jerk_mean=mean(a['actual_jerk_rms'] for a in rows),longest_stall_s=longest,
           parent_intervention_rate=p0,parent_longest_stall_s=base_stall,failed_gate=reasons)
    json_out(out,dict(summary=s,rows=rows))
    return s


def main():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=('MR1','MR2','MR3'))
    p.add_argument('directory',type=Path)
    p.add_argument('previous',type=Path)
    p.add_argument('--through',type=int,choices=(1000,5000),default=5000)
    args=p.parse_args()
    out=args.directory
    out.mkdir(parents=True,exist_ok=False)
    cfg,contract,parent=setup()
    td=cfg['td3']
    agent=FeatureTD3(td,contract,parent['agent'],'E0','cuda')
    base=FeatureTD3(td,contract,parent['agent'],'E0','cpu')
    check=FeatureTD3(td,contract,parent['agent'],'E0','cpu')
    rp=args.previous/'m1m2'
    if args.group=='MR2':
        left,right=(SuccessReplay.load(PARENT.parent/parent['r'+n],contract) for n in ('0','3'))
        past_pending=len(right.pending)
        right.pending=[]
        sink=State18Sink(right)
    else:
        left,right=(SharedReplay.from_payload(torch.load(rp/f'replay_{n}.pt',map_location='cpu',weights_only=False)['replay'],contract)
                    for n in ('left','right'))
        sink=right
        past_pending=0
    exact=verify_migration(base,{'working':check},left.sample(32))
    del check
    if args.group=='MR3':
        agent.actor_optimizer.param_groups[0]['lr'] *= .1
    torch.manual_seed(SEED)
    diag_file=torch.load(rp/'replay_right.pt',map_location='cpu',weights_only=False)['replay']
    diag_ring=SharedReplay.from_payload(diag_file,contract).main
    del diag_file
    obs_cpu=diag_ring._batch(np.linspace(8,diag_ring.size-1,128,dtype=int))
    del diag_ring
    with torch.no_grad():
        parent_action=project(base.actor(obs_cpu)).cpu().numpy()
    del base
    probe={k:v.to(agent.device) for k,v in obs_cpu.items()}
    initial_updates=(agent.updates,agent.actor_updates)
    json_out(out/'registered_config.json',dict(group=args.group,parent_sha256=sha(PARENT),script_sha256=sha(Path(__file__)),
           initial=exact,seed=SEED,actor_lr=agent.actor_optimizer.param_groups[0]['lr'],
           critic_lr=agent.critic_optimizer.param_groups[0]['lr'],historical_sample_banks=args.group=='MR2',
           pending_prior_episode_dropped=past_pending,initial_main=[left.main.size,right.main.size],
           capacity=[left.main.capacity,right.main.capacity],buffer_fraction=[left.fraction,right.fraction],
           resume_optimizer=True,first_phase_cnn_frozen=True,batch=td['batch_size']))
    env,lim=environment(cfg,True)
    env.start_curriculum.level=parent['environment']['course']['start_scheduler']['level']
    agent.freeze_sensor(True)
    obs=course_reset(env,lim,3,SEED)
    rng=np.random.default_rng(SEED)
    mixed=MixedReplay(left,right)
    counts=Counter()
    ep=0
    begin=perf_counter()
    def checkpoint(step):
        with torch.no_grad():
            a=project(agent.actor(probe))
            old=torch.as_tensor(parent_action,device=agent.device)
            qold=agent.critic.Q1(probe,old)
            qnew=agent.critic.Q1(probe,a)
            ds=np.linalg.norm((a-old).cpu().numpy()*[.8,.8,.3],axis=1)
        checks=dict(step=step,actual_critic_updates=agent.updates-initial_updates[0],
                    actual_actor_updates=agent.actor_updates-initial_updates[1],action_difference_mps_mean=float(ds.mean()),
                    action_difference_mps_p95=float(np.percentile(ds,95)),q1_current_minus_parent=float((qnew-qold).mean()),
                    left_counts=left.last_sample_counts,right_counts=right.last_sample_counts)
        ck=out/f'model_{step:05d}.pt'
        state=agent.state()
        atomic_save(ck,dict(group=args.group,step=step,**state))
        json_out(out/f'node_{step:05d}.json',checks)
        print(args.group,step,round(perf_counter()-begin,1),flush=True)
        return ck
    try:
        checkpoint(0)
        for step in range(1,args.through+1):
            if step==1001:
                agent.freeze_sensor(False)
            action=noise_action(agent.action(obs),rng,cfg)
            obs,reward,done,info,projection=take_step(env,lim,action,obs,step,ep,sink,cfg['reward_scale'])
            stage=int(info['density_stage'])
            counts[stage]+=1
            diag=agent.update(mixed)
            emit(out/'updates.jsonl',dict(step=step,stage=stage,result=info['done_reason'],
                                         actor_lr=agent.actor_optimizer.param_groups[0]['lr'],
                                         reward=reward,pre_P=projection['raw'],post_P=projection['corrected'],
                                         actual=projection['actual'],reference=projection['previous_reference'],
                                         **diag))
            if done:
                ep+=1
                obs=course_reset(env,lim,3 if counts[3]<.35*step else ep%3)
            if step in (100,250,500,1000,5000):
                ck=checkpoint(step)
                if step>=1000:
                    json_out(out/'status.json',dict(status='VALIDATING',step=step))
                    s=evaluate(out/f'eval_{step:05d}.json',ck,args.previous)
                    json_out(out/'status.json',dict(status='STOPPED_GATE' if s['failed_gate'] else 'PASS',step=step,summary=s))
                    if s['failed_gate'] or args.group=='MR1':
                        return
    except BaseException as e:
        json_out(out/'status.json',dict(status='ERROR',step=locals().get('step',0),error=repr(e)))
        raise
    finally:
        env.close()


if __name__=='__main__':
    main()

