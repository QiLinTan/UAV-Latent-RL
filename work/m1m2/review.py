"""Frozen M1/M2 failure replay and same-state feature-intervention audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common import PARENT, environment, setup
from features import OK, observe
from network import FeatureTD3
from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world, yaw_from_quaternion
from vc_rg_async_td3.evaluate import episode, matrix

CHECKS = {
    'M1': ([(3,0),(3,9),(3,11),(3,13),(3,16)],('parent','E0_1k','E1_1k'),'E1_1k'),
    'M2': ([(0,2),(0,3),(0,8),(0,18),(0,19),(3,1),(3,10),(0,10)],('parent','E0_5k','E2_1k','E2_5k'),'E2_5k'),
}
W = {}


def init(previous):
    cfg,contract,parent=setup()
    W['cfg']=cfg
    agents={}
    for name in ('parent','E0_1k','E1_1k','E0_5k','E2_1k','E2_5k'):
        group='E0' if name=='parent' else name.split('_')[0]
        agent=FeatureTD3(cfg['td3'],contract,parent['agent'],group,'cpu')
        if name!='parent':
            step=1000 if name.endswith('1k') else 5000
            payload=torch.load(previous/group/f'model_{step:05d}.pt',weights_only=False,map_location='cpu')
            agent.actor.load_state_dict(payload['actor'])
        agents[name]=agent
    W['agents']=agents


def world_action(agent,obs,yaw,disable=False):
    view=dict(obs,extra=np.zeros_like(obs['extra'])) if disable else obs
    return normalized_action_to_world(agent.action(view),yaw)


def angle(a,b):
    a,b=np.asarray(a)[:2],np.asarray(b)[:2]
    d=np.linalg.norm(a)*np.linalg.norm(b)
    if d<.04:
        return None
    return float(np.degrees(np.arccos(np.clip(a@b/d,-1,1))))


def locate(rows):
    candidates=[]
    for i in range(15,len(rows)-14):
        window=rows[i:i+15]
        if rows[i]['remaining']<.5:
            continue
        progress=window[0]['remaining']-window[-1]['end_remaining']
        if progress<.05:
            candidates.append((i,progress))
    return candidates[0] if candidates else (None,None)


def execute(task):
    study,stage,seed,arm,output=task
    env,lim=environment(W['cfg'],False)
    agent=W['agents'][arm]
    pre=[]
    focus=arm==CHECKS[study][2]
    b=env.base_env
    @torch.no_grad()
    def act(obs):
        frame=observe(env,lim,obs,include_feasible=study=='M2')
        ref=env.controller.rg.snapshot()
        yaw=yaw_from_quaternion(b.quat[0])
        args=(b.pos[0].copy(),b.vel[0].copy(),ref.velocity,ref.acceleration,env.lidar.cache,
              b.physics_ticks/240.,b.COLLISION_R,b.COLLISION_H/2)
        goal=b.TARGET_POS-b.pos[0]
        record=dict(goal=goal.tolist(),remaining=float(np.linalg.norm(goal)),position=b.pos[0].tolist(),
                    actual=b.vel[0].tolist(),reference=ref.velocity,reference_acceleration=ref.acceleration,
                    yaw=yaw,extra=frame['extra'].tolist(),scan_s=env.lidar.cache.timestamp_s)
        if focus:
            record['_frame'],record['_args']=frame,args
        pre.append(record)
        from experiments.direct_velocity_full_v1.rl.td3_adapter import project
        raw=agent.actor(agent.tensor_observation(frame)).cpu().reshape(3)
        return raw.numpy(),project(raw).numpy()
    try:
        stats,ticks=episode(env,f'stage{stage}_original',seed,policy=act,stage=stage,level=4)
        logs=env.predictive_records
        if len(pre)!=len(logs) or any(p['reason'] not in OK for p in logs):
            raise RuntimeError('rollout alignment or native P failure')
        tail={}
        for r in ticks:
            tail[int(r['decision'])]=r
        for i,(r,p) in enumerate(zip(pre,logs,strict=True)):
            final=tail[i]
            r.update(decision=i,time_s=p['physics_tick']/240.,raw_world=p['raw'],safe_world=p['corrected'],
                     projection_mps=float(np.linalg.norm(np.asarray(p['raw'])-p['corrected'])),
                     end_remaining=pre[i+1]['remaining'] if i+1<len(pre) else stats['final_distance'],
                     end_reference=[final[f'ref_{axis}'] for axis in 'xyz'],
                     end_actual=[final[f'v_{axis}'] for axis in 'xyz'],clearance=final['clearance'],
                     constraints=p['constraints'],projection_reason=p['reason'])
            for name in ('raw_action','env_action'):
                r[name]=[final[f'{name}_{axis}'] for axis in 'xyz']
        first,progress=locate(pre)
        counter=[]
        if focus:
            center=first if first is not None else max(15,len(pre)//2)
            choices=range(max(0,center-15),min(len(pre),center+30))
            for i in choices:
                r=pre[i]
                frame,args=r['_frame'],r['_args']
                yaw=r['yaw']
                vector=np.asarray(r['goal'])
                direction=vector/max(np.linalg.norm(vector),1e-9)
                aliases={}
                for label in (*CHECKS[study][1],arm+'_off'):
                    test=W['agents'][arm if label.endswith('_off') else label]
                    raw=world_action(test,frame,yaw,disable=label.endswith('_off'))
                    safe,what=lim.constrain(raw,*args)
                    if what['reason'] not in OK:
                        raise RuntimeError('counterfactual solver failure')
                    aliases[label]=dict(raw=raw.tolist(),safe=safe.tolist(),raw_toward_goal=float(raw@direction),
                                        safe_toward_goal=float(safe@direction),correction=float(np.linalg.norm(raw-safe)),
                                        reason=what['reason'])
                na=aliases[arm]
                off=aliases[arm+'_off']
                r['off_delta']=float(np.linalg.norm(np.asarray(na['raw'])-off['raw']))
                r['off_angle_deg']=angle(na['raw'],off['raw'])
                extra=np.asarray(r['extra'])
                if study=='M2':
                    raw=np.asarray(na['raw'])
                    world_heading=np.arctan2(raw[1],raw[0])
                    local_heading=(world_heading-yaw)%(2*np.pi)
                    axis=round(local_heading/(np.pi/4))%8
                    r['closest_ray_gap_deg']=float(np.degrees(abs((local_heading-axis*np.pi/4+np.pi)%(2*np.pi)-np.pi)))
                    r['closest_ray_cap_mps']=.8*float(extra[3+axis])
                    r['direction_sample_mismatch']=bool(abs(raw[2])>=.05 and
                        np.linalg.norm(raw[:2]) <= r['closest_ray_cap_mps']+1e-4 and na['correction']>.05)
                counter.append(dict(decision=i,models=aliases,off_delta=r['off_delta'],off_angle_deg=r['off_angle_deg'],
                                    direction_sample_mismatch=r.get('direction_sample_mismatch'),
                                    closest_ray_gap_deg=r.get('closest_ray_gap_deg')))
        for r in pre:
            for k in ('_frame','_args'):
                r.pop(k,None)
        quarter=pre[first:first+15] if first is not None else []
        summary=dict(study=study,stage=stage,seed=seed,arm=arm,outcome=stats['done_reason'],
                     elapsed=stats['seconds'],final_distance=stats['final_distance'],geometry=stats['geometry'],
                     initial={k:stats[k] for k in ('position','quaternion','map_id','target')},
                     decisions=len(pre),mean_correction=float(np.mean([r['projection_mps'] for r in pre])),
                     fraction_corrected=float(np.mean([r['projection_mps']>.05 for r in pre])),
                     first_low_progress=first,low_progress=progress,
                     first_window=None if not quarter else dict(correction=float(np.mean([r['projection_mps'] for r in quarter])),
                        active=sum(r['projection_mps']>.05 for r in quarter),
                        raw_speed=float(np.mean([np.linalg.norm(r['raw_world'][:2]) for r in quarter])),
                        safe_speed=float(np.mean([np.linalg.norm(r['safe_world'][:2]) for r in quarter])),
                        actual_speed=float(np.mean([np.linalg.norm(r['end_actual'][:2]) for r in quarter])),
                        turns=sum((angle(a['raw_world'],d['raw_world']) or 0)>90 for a,d in zip(quarter,quarter[1:]))))
        name=f'{study}_s{stage}_{seed:02d}_{arm}'
        with (output/(name+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=sorted({k for r in pre for k in r if k!='constraints'}))
            writer.writeheader()
            writer.writerows({k:v for k,v in r.items() if k!='constraints'} for r in pre)
        output.joinpath(name+'.json').write_text(json.dumps(dict(summary=summary,steps=pre,same_state=counter),
                                                            allow_nan=False,default=lambda value:value.item())+'\n')
        return summary
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('previous',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=5)
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    tasks=[(study,stage,seed,arm,a.output) for study,(cases,arms,_) in CHECKS.items()
           for stage,seed in cases for arm in arms]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.previous,)) as pool:
        results=list(pool.map(execute,tasks))
    for study,(cases,arms,_) in CHECKS.items():
        for stage,seed in cases:
            subset=[r for r in results if (r['study'],r['stage'],r['seed'])==(study,stage,seed)]
            assert len(subset)==len(arms) and all((r['geometry'],r['initial'])==(subset[0]['geometry'],subset[0]['initial']) for r in subset)
    a.output.joinpath('index.json').write_text(json.dumps(results,indent=2,allow_nan=False,default=lambda value:value.item())+'\n')
    print('Frozen review complete',len(results),flush=True)


if __name__=='__main__':
    main()

