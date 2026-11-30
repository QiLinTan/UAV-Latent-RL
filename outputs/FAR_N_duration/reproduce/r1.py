"""FAR-N frozen short-horizon responses through native P, Jerk and PyBullet."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from common import MODEL,environment,setup
from envs.map_atlas.spec import MapSpec, StaticObstacleSpec
from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world,yaw_from_quaternion,yaw_rotation
from experiments.direct_velocity_full_v1.rl.td3_adapter import project
from experiments.rv1_range_cnn.environment import RangeImageEnv
from experiments.rv1_range_cnn.td3 import RangeTD3
from features import OK,axis_envelope
from predictive_braking import PredictiveBraking,install_predictive
from vc_rg_async_td3.execution import install

SCENES=('cruise','front','side','narrow','turns','terminal')
HORIZONS=(24,60,120)
HAZARD=('front','side','narrow','turns')
SEVERE={'collision','xy_bound','height_bound','attitude_bound'}
SCALE=np.array([.8,.8,.3])
COLUMNS=('raw_x','raw_y','raw_z','safe_x','safe_y','safe_z','ref_x','ref_y','ref_z',
         'v_x','v_y','v_z','p_x','p_y','p_z','clearance')
W={}


def setup_worker():
    cfg,contract,parent=setup()
    agent=RangeTD3(cfg['td3'],contract,device='cpu')
    agent.restore(parent['agent'])
    agent.actor.requires_grad_(False).eval()
    env,lim=environment(cfg,False)
    limits=env.controller.rg.limits
    env.close()
    W.update(agent=agent,lim=lim,limits=limits)


def prepare(scene,split,i):
    family=0 if split=='train' else 1
    rng=np.random.default_rng([73019,family,SCENES.index(scene),i])
    offset=float(rng.uniform(-.05,.05))
    slope=float(rng.uniform(-.04,.04))
    def cyl(x,y,r):
        return StaticObstacleSpec('cylinder',(float(x),float(y),1.5),radius=float(r),height=3.)
    height=1.45+float(rng.uniform(-.06,.06))
    target={
        'cruise':(5.,.25,1.55),'front':(5.,.12,1.55),'side':(4.8,-.26,1.55),
        'narrow':(4.8,.0,1.55),'turns':(1.5,-2.5,1.50),'terminal':(2.,.12,1.5)
    }[scene]
    target=tuple(float(x) for x in np.asarray(target)+np.r_[rng.uniform(-.07,.07,2),0.])
    shift=.09*family+slope
    obstacles={
        'front':(cyl(1.19+shift,.03,.17),),
        'side':(cyl(1.02+shift,.39,.16),cyl(1.88+shift,-.46,.14)),
        'narrow':(cyl(1.04+shift,.345,.14),cyl(1.04+shift,-.345,.14),
                  cyl(1.56+shift,.42,.13),cyl(1.65+shift,-.43,.13)),
        'turns':(cyl(1.7+shift,-.8,.13),),
    }.get(scene,())
    name=f'{split}_{scene}_{i:03d}'
    spec=MapSpec(name,'far_n_disjoint_fixture','forest','train' if split=='train' else 'validation',
                 (0.,offset,height),target,8.,8.,obstacles)
    count={'cruise':14,'front':16,'side':15,'narrow':16,'turns':18,'terminal':34}[scene]
    count+=int(rng.integers(-2,3))
    tape=[(.94,0.,0.) if scene!='turns' or j<10 else (.04,.92,0.) for j in range(count)]
    return name,spec,tape


def fresh(spec,seed):
    lim=W['lim']
    env=install_predictive(install(RangeImageEnv(map_spec=spec),'jerk_limited',W['limits']),lim,
                           predictive_braking_enabled=True)
    return env


def env_fingerprint(env,obs):
    b=env.base_env
    ref=env.controller.rg.snapshot()
    h=sha256()
    arrays=(b._getDroneStateVector(0),env.controller.pi.integral,env.controller.adapter.integral,
            obs['state'],obs['range_m'],obs['hit_mask'],obs['scanned_mask'])
    for value in arrays:
        h.update(np.asarray(value).tobytes())
    h.update(repr(ref).encode())
    return h.hexdigest()


def prepatch(env,tape,seed,expected=None):
    env.predictive_records.clear()
    obs,_=env.reset(seed=seed)
    for a in tape:
        obs,_,term,trunc,_=env.step(np.asarray(a))
        if term or trunc:
            raise ValueError('anchor prefix terminated')
    h=env_fingerprint(env,obs)
    if expected is not None and h!=expected:
        raise RuntimeError('pre-action state restoration mismatch')
    return obs,h


def constraint_args(env):
    b=env.base_env
    ref=env.controller.rg.snapshot()
    return (b.pos[0].copy(),b.vel[0].copy(),ref.velocity,ref.acceleration,env.lidar.cache,
            b.physics_ticks/240.,b.COLLISION_R,b.COLLISION_H/2)


def rotate(a,degrees):
    q=np.deg2rad(degrees)
    out=a.copy()
    out[:2]=np.array([[np.cos(q),-np.sin(q)],[np.sin(q),np.cos(q)]])@a[:2]
    return out


def legal(a):
    return project(torch.as_tensor(a,dtype=torch.float32)).numpy()


def actions(parent,scheduled_projection,yaw):
    result={'parent':parent,'speed75':.75*parent,'speed50':.5*parent}
    for d in (-30,-15,15,30):
        result[f'rotate{d:+d}']=rotate(parent,d)
    norm=np.linalg.norm(parent[:2])
    tangent=np.r_[[-parent[1],parent[0]]/max(norm,1e-6),0.]
    for side,sign in (('left',1.),('right',-1.)):
        result[f'tangent_{side}']=parent+sign*.15*tangent
    result['vertical50']=parent*np.array([1,1,.5])
    result['vertical0']=parent*np.array([1,1,0])
    result['p_target']=(yaw_rotation(yaw).T@scheduled_projection)/SCALE
    result['brake']=np.zeros(3)
    return {k:legal(x) for k,x in result.items()}


def take(env,obs,anchor_world,protocol,steps):
    b=env.base_env
    native=b.step
    clear=[]
    array=[]
    reasons=[]
    outcome='running'
    def plant_step(a):
        data=native(a)
        depth=float(data[4]['min_tree_clearance'])
        clear.append(depth if np.isfinite(depth) else np.inf)
        return data
    b.step=plant_step
    try:
        stop=False
        for j in range(steps):
            yaw=yaw_from_quaternion(b.quat[0])
            if j==0 or protocol=='A':
                action=legal((yaw_rotation(yaw).T@anchor_world)/SCALE)
            else:
                action=W['agent'].action(obs)
            start=len(clear)
            obs,_,term,trunc,info=env.step(action)
            p=env.predictive_records[-1]
            outcome=info['done_reason']
            if p['reason'] not in OK:
                reasons.append(p['reason'])
            for tick,depth in zip(env.last_ticks,clear[start:],strict=True):
                array.append(p['raw']+p['corrected']+tick['command_world']+tick['velocity']+tick['position']+[depth])
            if term or trunc:
                break
    finally:
        b.step=native
    return np.asarray(array,dtype=np.float64),outcome,reasons


def metric(array,h,pos,target,initial_velocity,outcome,reasons):
    a=array[:h]
    location=a[:,12:15]
    d=np.linalg.norm(location-target,axis=1)
    dt=1/120
    v=a[:,9:12]
    accel=np.diff(v,axis=0,prepend=[initial_velocity])/dt
    jerk=np.diff(accel,axis=0)/dt
    clear=float(a[:,15].min())
    cnt=int(np.count_nonzero(np.linalg.norm(a[::8,:3]-a[::8,3:6],axis=1)>.05))
    heading=(target-pos)/max(np.linalg.norm(target-pos),1e-9)
    return dict(ticks=len(a),progress=float(np.linalg.norm(target-pos)-d[-1]),
                displacement=float(np.linalg.norm(location[-1]-pos)),
                final_forward=float(v[-1]@heading),
                min_clearance=clear if np.isfinite(clear) else None,
                terminal=outcome if len(array)<=h else 'running',
                invalid=bool(reasons),jerk=float(np.sqrt(np.mean(np.sum(jerk*jerk,axis=1)))) if len(jerk) else None,
                tracking=float(np.sqrt(np.mean(np.sum((a[:,6:9]-v)**2,axis=1)))),
                correction=float(np.linalg.norm(a[:,:3]-a[:,3:6],axis=1).mean()),
                intervention_events=cnt,interventions_per_flight_s=cnt/(len(a)*dt),
                stall_s=float(np.count_nonzero(np.linalg.norm(v[:,:2],axis=1)<.1)*dt))


def acceptable(c,p):
    return (c['terminal'] not in SEVERE and not c['invalid'] and
            (c['min_clearance'] is None or c['min_clearance']>=.10) and
            (p['min_clearance'] is None or c['min_clearance'] is None or c['min_clearance']>=p['min_clearance']-.025))


def single(case,root):
    scene,split,i=case
    name,spec,tape=prepare(scene,split,i)
    seed=4000+i
    env=fresh(spec,seed)
    lim=W['lim']
    try:
        obs,h=prepatch(env,tape,seed)
        args=constraint_args(env)
        b=env.base_env
        yaw=yaw_from_quaternion(b.quat[0])
        pos=b.pos[0].copy()
        vel=b.vel[0].copy()
        target=b.TARGET_POS.copy()
        state=obs['state'].copy()
        par=W['agent'].action(obs)
        par_world=normalized_action_to_world(par,yaw)
        safe,detail=lim.constrain(par_world,*args)
        feasibility,status=axis_envelope(lim,yaw_rotation(yaw),args)
        cand=actions(par,safe,yaw)
        summary=dict(id=name,scene=scene,split=split,index=i,anchor_decision=len(tape),seed=seed,
                     geometry=repr(spec),fingerprint=h,initial_position=pos.tolist(),goal=target.tolist(),
                     initial_velocity=vel.tolist(),state18=state.tolist(),feasibility=feasibility.tolist(),
                     acceleration=list(args[3]),reference=list(args[2]),yaw=yaw,preview_status=detail['reason'],
                     feature_status=status,preview_correction=float(np.linalg.norm(par_world-safe)),
                     scan_time=args[4].timestamp_s,controller_integrals=[env.controller.pi.integral.tolist(),env.controller.adapter.integral.tolist()],
                     initial_actions=tape,columns=COLUMNS,protocols={})
        store=dict(state18=state,range_m=obs['range_m'],hit_mask=obs['hit_mask'],scanned_mask=obs['scanned_mask'],
                   physical=b._getDroneStateVector(0).copy())
        for protocol in ('A','B'):
            rows={}
            for label,a in cand.items():
                obs,_=prepatch(env,tape,seed,h)
                world=normalized_action_to_world(a,yaw)
                steps=45 if protocol=='B' and label=='parent' and scene in HAZARD else 15
                arr,outcome,why=take(env,obs,world,protocol,steps)
                store[protocol+'_'+label]=arr.astype(np.float32)
                rows[label]=dict(action=a.tolist(),world=world.tolist(),times={str(d):metric(arr,d,pos,target,vel,outcome,why) for d in HORIZONS})
                parent=rows['parent']['times']['120']
                end=rows[label]['times']['120']
                advance=end['progress']-parent['progress']
                if protocol=='B' and scene in HAZARD:
                    if label=='parent':
                        rows[label]['long']=metric(arr,360,pos,target,vel,outcome,why)
                    elif acceptable(end,parent) and advance>=.04 and label!='brake':
                        obs,_=prepatch(env,tape,seed,h)
                        ext,last,errors=take(env,obs,world,protocol,45)
                        if not np.array_equal(arr,ext[:len(arr)]):
                            raise RuntimeError(f'{name} candidate extension failed exact prefix check')
                        store[protocol+'_'+label+'_long']=ext.astype(np.float32)
                        rows[label]['long']=metric(ext,360,pos,target,vel,last,errors)
                rows[label]['gain_1s']=advance
            summary['protocols'][protocol]=rows
            obs,_=prepatch(env,tape,seed,h)
            repeat,_,_=take(env,obs,par_world,protocol,15)
            baseline=store[protocol+'_parent']
            if not np.array_equal(repeat.astype(np.float32),baseline[:len(repeat)]):
                raise RuntimeError(f'{name} parent determinism check failed')
        p=summary['protocols']['B']['parent']
        labels=[]
        for label,row in summary['protocols']['B'].items():
            if label in ('parent','brake') or row['gain_1s']<.04 or not acceptable(row['times']['120'],p['times']['120']):
                continue
            if scene in HAZARD and ('long' not in row or not acceptable(row['long'],p['long'])
                                   or row['long']['progress']-p['long']['progress']<.06):
                continue
            labels.append((row['gain_1s'],label))
        summary['teacher']=max(labels)[1] if labels else None
        summary['targets_found']=len(labels)
        (root/(name+'.json')).write_text(json.dumps(summary,allow_nan=False)+'\n')
        np.savez_compressed(root/(name+'.npz'),**store)
        return {k:summary[k] for k in ('id','scene','split','index','teacher','targets_found','preview_correction')}
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=10)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--only',choices=('train','dev'))
    p.add_argument('--expand',action='store_true')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    cases=[(s,g,i+(10 if a.expand else 0)) for s in SCENES for g in ([a.only] if a.only else ['train','dev'])
           for i in range(a.count)]
    rows=[]
    errors=[]
    with ProcessPoolExecutor(a.workers,initializer=setup_worker) as pool:
        tasks={pool.submit(single,c,a.output):c for c in cases}
        for f in as_completed(tasks):
            try:
                rows.append(f.result())
            except (RuntimeError,ValueError) as e:
                errors.append(dict(case=tasks[f],error=repr(e)))
            if (len(rows)+len(errors))%10==0:
                print('anchors',len(rows),len(errors),flush=True)
    result=dict(registered_cases=len(cases),rows=sorted(rows,key=lambda r:r['id']),failures=errors)
    (a.output/'index.json').write_text(json.dumps(result,indent=2)+'\n')
    if not rows:
        raise RuntimeError('no complete anchor')


if __name__=='__main__':
    main()

