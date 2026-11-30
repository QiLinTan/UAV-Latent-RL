"""Fixed-map and obstacle challenge evaluation with the M0 metrics."""
from collections import Counter
from time import perf_counter_ns

import numpy as np
import torch

from experiments.direct_velocity_full_v1.rl.td3_adapter import project
from experiments.rv1_range_cnn.environment import RangeImageEnv
from envs.map_atlas.spec import MapSpec,StaticObstacleSpec
from predictive_braking import PredictiveBraking, install_predictive
from vc_rg_async_td3.evaluate import episode, matrix
from vc_rg_async_td3.execution import install

from common import MODEL, SEVERE, environment, setup
from features import OK, observe
from network import FeatureTD3

WE = {}


def init_eval(group,network_path):
    cfg,contract,parent = setup()
    agent = FeatureTD3(cfg['td3'],contract,parent['agent'],group,'cpu')
    state = torch.load(network_path,weights_only=False,map_location='cpu')
    agent.actor.load_state_dict((state['actor'] if 'actor' in state else state['agent']['actor']))
    agent.actor.eval()
    WE.update(agent=agent,cfg=cfg,group=group)


def norms(arr):
    return np.linalg.norm(arr,axis=-1)


def quantify(rows,logs):
    cmd,v,ref,clear = matrix(rows,'cmd'),matrix(rows,'v'),matrix(rows,'ref'),np.asarray(
        [np.inf if r['clearance'] is None else r['clearance'] for r in rows])
    decisions = np.asarray([r['decision'] for r in rows])
    starts = np.r_[0,np.flatnonzero(np.diff(decisions))+1]
    ends = np.r_[starts[1:]-1,len(rows)-1]
    if len(starts)!=len(logs):
        raise ValueError('eval decision/log misalignment')
    correction = norms(np.asarray([p['raw'] for p in logs])-np.asarray([p['corrected'] for p in logs]))
    near = clear[np.maximum(starts-1,0)]<.3
    c = cmd[starts,:2]
    flip = (norms(c[1:])>=.20)&(norms(c[:-1])>=.20)&(np.sum(c[:-1]*c[1:],axis=1)<0.)
    ref_end = ref[ends[1:],:2]
    act_end = v[ends[1:],:2]
    missed_ref = (norms(ref_end)<.10)|(np.sum(ref_end*c[1:],axis=1)<=0.)
    missed_act = (norms(act_end)<.10)|(np.sum(act_end*c[1:],axis=1)<=0.)
    reverse_again = np.zeros_like(flip)
    if len(c)>3:
        reverse_again[:-2] = (np.sum(c[:-3]*c[2:-1],axis=1)>0.)|(np.sum(c[:-3]*c[3:],axis=1)>0.)
    near_values = correction[near]
    correction_values = correction.tolist()
    return dict(decisions=len(starts),near=int(near.sum()),interventions=int((correction>.05).sum()),
                near_interventions=int((near_values>.05).sum()),correction=correction_values,
                near_correction=near_values.tolist(),flips=int(flip.sum()),ref_misses=int((flip&missed_ref).sum()),
                actual_misses=int((flip&missed_act).sum()),quick_flip_returns=int((flip&reverse_again).sum()),
                actual_jerk_rms=float(np.sqrt(np.mean(np.sum(matrix(rows[1:],'j')**2,axis=1)))),
                min_clearance=float(clear.min()) if np.isfinite(clear.min()) else None,
                solver_bad=sum(p['reason'] not in OK for p in logs))


def sample_fixed(case):
    stage,seed = case
    env,lim = environment(WE['cfg'],False)
    telemetry = []
    @torch.no_grad()
    def act(raw):
        data = {}
        if WE['group']!='E0':
            s = observe(env,lim,raw,include_feasible=WE['group'] in ('E2','E3'),telemetry=data)
        else:
            s = raw
        begin = perf_counter_ns()
        agent = WE['agent']
        raw = agent.actor(agent.tensor_observation(s)).cpu().reshape(3)
        data['actor_us'] = (perf_counter_ns()-begin)/1000
        telemetry.append(data)
        return raw.numpy(),project(raw).numpy()
    try:
        stats,rows = episode(env,f'stage{stage}_original',seed,policy=act,stage=stage,level=4)
        result = quantify(rows,env.predictive_records)
        result.update(stage=stage,seed=seed,outcome=stats['done_reason'],path=stats['path_m'],seconds=stats['seconds'],
                      tracking_rmse=stats['tracking_rmse'],
                      geometry=stats['geometry'],map_id=stats['map_id'],position=stats['position'],
                      quaternion=stats['quaternion'],target=stats['target'],
                      timing=telemetry)
        return result
    finally:
        env.close()


def sample_challenge(case):
    name,variant = case
    def cylinder(x,y,r):
        return StaticObstacleSpec('cylinder',(x,y,1.5),radius=r,height=3.)
    obstacles,anchor = {
        'front':((cylinder(1.25,0.,.18),),16),
        'side':((cylinder(1.,.4,.16),),16),
        'narrow':((cylinder(1.,.32,.14),cylinder(1.,-.32,.14)),16),
        'turns':((),18),
    }[name]
    target = (1.4,-2.4,1.5) if name=='turns' else (5.,0.,1.5)
    fixture = MapSpec(f'm1m2_{name}_{variant}','m1m2','forest','validation',
                      (0.,(variant-1)*.025,1.5),target,8.,8.,obstacles)
    template,lim = environment(WE['cfg'],False)
    limits = template.controller.rg.limits
    template.close()
    env = install_predictive(install(RangeImageEnv(map_spec=fixture),'jerk_limited',limits),lim,
                             predictive_braking_enabled=True)
    corrections,metrics = [],[]
    raw,_ = env.reset(seed=variant)
    start = None
    slow = longest = 0
    try:
        for i in range(anchor+60):
            if i<anchor:
                action = np.asarray((0.,1.,0.) if name=='turns' and i>=10 else (1.,0.,0.))
            else:
                if start is None:
                    start = env.base_env.pos[0].copy()
                obs = observe(env,lim,raw,include_feasible=WE['group'] in ('E2','E3')) if WE['group']!='E0' else raw
                action = WE['agent'].action(obs)
            raw,_,terminated,truncated,info = env.step(action)
            if i>=anchor:
                log = env.predictive_records[-1]
                corrections.append(float(np.linalg.norm(np.asarray(log['raw'])-log['corrected'])))
                speed = np.linalg.norm(env.base_env.vel[0,:2])
                slow = slow+1 if speed<.1 else 0
                longest = max(longest,slow)
                metrics.append(float(info['min_tree_clearance']))
            if terminated or truncated:
                break
        initial = float(np.linalg.norm(np.asarray(target)-start)) if start is not None else None
        final = float(np.linalg.norm(np.asarray(target)-env.base_env.pos[0]))
        return dict(scene=name,variant=variant,outcome=info['done_reason'],count=len(corrections),
                    interventions=sum(x>.05 for x in corrections),correction=corrections,
                    longitudinal_progress=None if start is None else float(env.base_env.pos[0,0]-start[0]),
                    progress=None if initial is None else initial-final,max_slow_s=longest/15,
                    clear=min((x for x in metrics if np.isfinite(x)),default=None))
    finally:
        env.close()


def aggregate(rows,challenges):
    values = lambda key: sum(r[key] for r in rows)
    correction = [x for r in rows for x in r['correction']]
    near_correction = [x for r in rows for x in r['near_correction']]
    outcomes = Counter(r['outcome'] for r in rows)
    timing = [x for r in rows for x in r['timing']]
    timings = {}
    for key in ('actor_us','feature_us'):
        ts = [r[key] for r in timing if key in r]
        timings[key] = None if not ts else dict(p50=float(np.percentile(ts,50)),p95=float(np.percentile(ts,95)),
                                                p99=float(np.percentile(ts,99)),maximum=max(ts))
    per_scene = {}
    for scene in sorted({q['scene'] for q in challenges}):
        group = [q for q in challenges if q['scene']==scene]
        samples = sum(q['count'] for q in group)
        per_scene[scene] = dict(cases=len(group),severe=sum(q['outcome'] in SEVERE for q in group),
                               progress=float(np.mean([q['progress'] for q in group if q['progress'] is not None])),
                               intervention_rate=sum(q['interventions'] for q in group)/max(1,samples),
                               correction_mean=float(np.mean([x for q in group for x in q['correction']])),
                               max_slow_s=max(q['max_slow_s'] for q in group))
    return dict(cases=len(rows),outcomes=dict(outcomes),success=outcomes['success'],
                severe=sum(outcomes[k] for k in SEVERE),solver_bad=values('solver_bad'),
                jerk_mean=float(np.mean([r['actual_jerk_rms'] for r in rows])),
                tracking_rmse_mean=float(np.mean([r['tracking_rmse'] for r in rows])),
                mean_success_seconds=float(np.mean([r['seconds'] for r in rows if r['outcome']=='success'])) if outcomes['success'] else None,
                near=values('near'),decisions=values('decisions'),intervention_rate=values('interventions')/len(correction),
                near_intervention_rate=values('near_interventions')/len(near_correction) if near_correction else None,
                correction_mean=float(np.mean(correction)),correction_p95=float(np.percentile(correction,95)),
                near_correction_mean=float(np.mean(near_correction)) if near_correction else None,
                flips=values('flips'),ref_misses=values('ref_misses'),actual_misses=values('actual_misses'),
                quick_flip_returns=values('quick_flip_returns'),timing=timings,
                feature_reasons=dict(Counter(r.get('validity_reason') for r in timing if r.get('validity_reason'))),
                challenges=per_scene)

