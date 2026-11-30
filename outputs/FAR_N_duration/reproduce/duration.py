"""Frozen duration and geometry comparisons. All executed actions enter the native P."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
import torch

import r1
from common import PARENT,MODEL
from envs.map_atlas.spec import MapSpec,StaticObstacleSpec
from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world,yaw_from_quaternion,yaw_rotation
from features import observe,OK
from vc_rg_async_td3.evaluate import sha

K=(1,3,5,8,15)
TIMES=(24,60,120,240,360)
GROUPS={'side_single':10,'side_multi':10,'narrow':10,'front':6,'cruise':6}
TARGETS=('side_single','side_multi','narrow')
OPS=('rotate-30','rotate-15','rotate+15','rotate+30','tangent_left','tangent_right')
PARENT_HASH='7f7ecd856842707eb66ef86a253f268441e61dea0e9984ac6112e113adb62b76'
SCRIPT=(.94,0.,0.)


def init():
    if sha(PARENT)!=PARENT_HASH:
        raise RuntimeError('parent weight hash changed')
    r1.setup_worker()


def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def action_rule(a,name):
    if name.startswith('rotate'):
        return r1.legal(r1.rotate(a,int(name[6:])))
    if name.startswith('tangent'):
        p=np.asarray([-a[1],a[0]])
        offset=(.15 if name.endswith('left') else -.15)*p/max(np.linalg.norm(p),1e-6)
        return r1.legal(a+np.r_[offset,0.])
    if name=='parent':
        return a.copy()
    raise ValueError(name)


def fixture(group,split,index):
    pack=0 if split=='dev' else 1
    rng=np.random.default_rng([391177,pack,list(GROUPS).index(group),index])
    side=1 if index%2==0 else -1
    d=float(rng.uniform(-.07,.07))
    y=float(rng.uniform(-.05,.05))
    height=float(1.47+rng.uniform(-.08,.08))
    goal=(float(4.8+rng.uniform(-.12,.12)),float(side*(-.24+y)),1.55)
    if group=='side_single':
        obstacles=[(1.06+d,side*(.38+y),.154+float(rng.uniform(-.014,.015)))]
    elif group=='side_multi':
        obstacles=[(1.06+d,side*(.38+y),.154+float(rng.uniform(-.014,.015))),
                   (1.94+d-float(rng.uniform(-.10,.10)),-side*(.43-y),.143),
                   (2.47+d,side*(.39+y),.15)]
    elif group=='narrow':
        width=float(rng.uniform(.34,.43))
        obstacles=[(1.06+d,width+y,.14),(1.06+d,-width+y,.14),
                   (1.64+d,width+.067+y,.135),(1.70+d,-width-.07+y,.135)]
        goal=(goal[0],y,1.55)
    elif group=='front':
        obstacles=[(1.18+d,y,.17)]
    else:
        obstacles=[]
    pos=(0.,float(rng.uniform(-.03,.03)),height)
    name=f'{split}_{group}_{index:02}'
    trees=tuple(StaticObstacleSpec('cylinder',(x,z,1.5),radius=r,height=3.) for x,z,r in obstacles)
    spec=MapSpec(name,'far_n_duration_trials','forest','validation',pos,goal,8.,8.,trees)
    width=None
    if group=='narrow':
        width=obstacles[0][1]-obstacles[1][1]-obstacles[0][2]-obstacles[1][2]
    return spec,dict(name=name,scene=group,index=index,split=split,obstacles=obstacles,
                     nominal_gap_m=width,start=pos,target=goal,mirror=side,
                     seed=19000+1000*pack+100*list(GROUPS).index(group)+index)


def choose_tape(env,group,seed):
    if group=='cruise':
        return [SCRIPT]*15,'fixed_cruise'
    obs,_=env.reset(seed=seed)
    best=(-1.,None)
    for j in range(37):
        if j>=12:
            yaw=yaw_from_quaternion(env.base_env.quat[0])
            v=normalized_action_to_world(r1.W['agent'].action(obs),yaw)
            p,details=r1.W['lim'].constrain(v,*r1.constraint_args(env))
            if details['reason'] in OK:
                c=float(np.linalg.norm(v-p))
                if c>.075:
                    return [SCRIPT]*j,'first_conflict'
                if c>best[0]:
                    best=c,j
        obs,_,term,trunc,_=env.step(np.asarray(SCRIPT))
        if term or trunc:
            break
    if best[1] is None:
        raise RuntimeError('missing valid anchor')
    return [SCRIPT]*best[1],'largest_conflict'


def start_features(env,obs):
    agent=r1.W['agent']
    f=observe(env,r1.W['lim'],obs)
    parent=agent.action(obs)
    with torch.no_grad():
        latent=agent.actor.encoder(agent.tensor_observation(obs)['image']).reshape(-1).numpy()
    if latent.shape!=(64,):
        raise RuntimeError('unexpected encoder width')
    f0=np.r_[obs['state'],parent]
    f1=np.r_[f0,f['extra'][3:]]
    f2=np.r_[f1,f['extra'][:3]]
    f3=np.r_[f1,latent]
    return dict(F0=f0,F1=f1,F2=f2,F3=f3,range_m=obs['range_m'],hit=obs['hit_mask'],
                scanned=obs['scanned_mask'],physical=env.base_env._getDroneStateVector(0).copy(),
                controller=np.r_[env.controller.pi.integral,env.controller.adapter.integral])


def run(env,obs,kind,op,k,steps):
    b=env.base_env
    parent=r1.W['agent']
    yaw0=yaw_from_quaternion(b.quat[0])
    first=action_rule(parent.action(obs),op)
    world=normalized_action_to_world(first,yaw0)
    rows=[]
    reason='running'
    failures=[]
    pre_clear=[]
    native=b.step
    def plant(a):
        result=native(a)
        depth=float(result[4]['min_tree_clearance'])
        pre_clear.append(depth if np.isfinite(depth) else np.inf)
        return result
    b.step=plant
    try:
        for j in range(steps):
            if j>=k:
                command=parent.action(obs)
            elif j==0:
                command=r1.legal(yaw_rotation(yaw0).T@world/r1.SCALE)
            elif kind in ('fixed','sham'):
                yaw=yaw_from_quaternion(b.quat[0])
                command=r1.legal(yaw_rotation(yaw).T@world/r1.SCALE)
            else:
                command=action_rule(parent.action(obs),op)
            i=len(pre_clear)
            obs,_,term,trunc,info=env.step(command)
            p=env.predictive_records[-1]
            if p['reason'] not in OK:
                failures.append([len(rows),p['reason']])
            for tick,clear in zip(env.last_ticks,pre_clear[i:],strict=True):
                rows.append(p['raw']+p['corrected']+tick['command_world']+tick['velocity']+tick['position']+[clear])
            reason=info['done_reason']
            if term or trunc:
                break
    finally:
        b.step=native
    return np.asarray(rows,dtype=np.float64),reason,failures


def measure(result,anchor,hs):
    trace,reason,fail=result
    pos,goal,vel=(np.asarray(anchor[k]) for k in ('position','goal','velocity'))
    values={}
    for ticks in hs:
        used=trace[:ticks]
        if len(used)==0:
            raise RuntimeError('empty trajectory')
        m=r1.metric(trace,ticks,pos,goal,vel,reason,[f for f in fail if f[0]<ticks])
        path=np.diff(used[:,12:15],axis=0,prepend=pos.reshape(1,3))
        m['path_m']=float(np.linalg.norm(path,axis=1).sum())
        m['remaining_m']=float(np.linalg.norm(goal-used[-1,12:15]))
        velocity=used[:,9:11]
        low=np.linalg.norm(velocity,axis=1)<.10
        runs=np.diff(np.flatnonzero(np.diff(np.r_[False,low,False])))
        m['longest_low_s']=float(runs[::2].max()/120) if len(runs) else 0.
        target_dir=(goal-pos)/max(np.linalg.norm(goal-pos),1e-9)
        m['cross_track_m']=float(np.linalg.norm((used[-1,12:15]-pos)-((used[-1,12:15]-pos)@target_dir)*target_dir))
        values[str(ticks)]=m
    return values


def config(kind,op,k):
    if k==0:
        return ('parent','parent',0)
    if k==1 and op!='parent':
        return ('relative',op,1)
    return kind,op,k


def key(cfg):
    return '_'.join(map(str,cfg))


def configurations(stage,locked):
    options={('parent','parent',0)}
    if stage=='dev':
        options.update(('sham','parent',k) for k in K)
        options.update(config(mode,op,k) for mode in ('fixed','relative') for op in OPS for k in K)
    else:
        for c in (locked['primary'],locked['one_shot']):
            options.add(tuple(c))
            m,op,k=c
            options.add(config('relative',op,1))
            options.add(('sham','parent',k))
            options.add(config('fixed' if m=='relative' else 'relative',op,k))
            options.add(config(m,op,15))
    return sorted(options,key=key)


def process(item):
    stage,group,index,output,opts,long=item
    spec,anchor=fixture(group,stage,index)
    seed=anchor['seed']
    env=r1.fresh(spec,seed)
    try:
        tape,why=choose_tape(env,group,seed)
        obs,h=r1.prepatch(env,tape,seed)
        feat=start_features(env,obs)
        b=env.base_env
        yaw=yaw_from_quaternion(b.quat[0])
        raw=normalized_action_to_world(r1.W['agent'].action(obs),yaw)
        safe,diag=r1.W['lim'].constrain(raw,*r1.constraint_args(env))
        if diag['reason'] not in OK:
            raise RuntimeError('native preview fallback at anchor')
        r=env.controller.rg.snapshot()
        anchor.update(position=b.pos[0].tolist(),velocity=b.vel[0].tolist(),goal=b.TARGET_POS.tolist(),
                      yaw=yaw,reference=r.velocity,acceleration=r.acceleration,
                      fingerprint=h,prefix=tape,anchor_type=why,preview=float(np.linalg.norm(raw-safe)),
                      initial_safe=safe.tolist(),initial_raw=raw.tolist(),p_constraints=diag['constraints'],
                      body_radius=float(b.COLLISION_R),lidar_timestamp=env.lidar.cache.timestamp_s)
        results={}
        for c in opts:
            obs,_=r1.prepatch(env,tape,seed,h)
            res=run(env,obs,*c,steps=45)
            name=key(c)
            arr,reason,fail=res
            hs=sorted(set(TIMES+((c[2]+30)*8,)))
            results[name]=dict(cfg=c,metrics=measure(res,anchor,hs),failures=fail,terminal=reason,
                               handoff_tick=c[2]*8)
            feat[name]=arr.astype(np.float32)
        if long:
            full={}
            for c in long:
                obs,_=r1.prepatch(env,tape,seed,h)
                x=run(env,obs,*c,steps=1000)
                a,reason,fail=x
                name=key(c)
                earlier=feat[name]
                if not np.array_equal(a[:len(earlier)].astype(np.float32),earlier):
                    raise RuntimeError('long rollout disagrees with frozen 3-second prefix')
                full[name]=dict(metrics=measure(x,anchor,(len(a),))[str(len(a))],reason=reason,failures=fail)
                feat['full_'+name]=a.astype(np.float32)
        else:
            full={}
        name=anchor['name']
        np.savez_compressed(output/(name+'.npz'),**feat)
        write(output/(name+'.json'),dict(anchor=anchor,runs=results,full=full,columns=r1.COLUMNS))
        return dict(name=name,scene=group,full=bool(full),preview=anchor['preview'])
    finally:
        env.close()


def engine(old,out):
    source=[old/'R1_motion_response/dev_cruise_002.json',old/'R1_motion_response/dev_turns_002.json',
            old/'R1_conflict_supplement/dev_side_104.json',old/'R1_conflict_supplement/dev_side_108.json',
            old/'R1_conflict_supplement/dev_narrow_109.json',old/'R1_conflict_supplement/dev_front_101.json']
    init()
    vals=[]
    for path in source:
        d=json.loads(path.read_text())
        _,spec,_=r1.prepare(d['scene'],d['split'],d['index'])
        env=r1.fresh(spec,d['seed'])
        try:
            tape=d['initial_actions']
            def test(c,steps=45):
                obs,_=r1.prepatch(env,tape,d['seed'],d['fingerprint'])
                a,why,_=run(env,obs,*c,steps=steps)
                return a,why
            off,_=test(('parent','parent',0))
            # Reconstruct a plain parent rollout, with no duration or candidate logic.
            initial,_=r1.prepatch(env,tape,d['seed'],d['fingerprint'])
            plain=[]
            for j in range(45):
                initial,_,term,trunc,_=env.step(r1.W['agent'].action(initial))
                p=env.predictive_records[-1]
                for tick in env.last_ticks:
                    plain.append(p['raw']+p['corrected']+tick['command_world']+tick['velocity']+tick['position'])
                if term or trunc:
                    break
            ref=np.asarray(plain,dtype=np.float64)
            on,_=test(('fixed','rotate-30',1))
            rel,_=test(('relative','rotate-30',1))
            end,_=test(('fixed','rotate-30',15),15)
            with np.load(path.with_suffix('.npz')) as z:
                old_one=z['B_rotate-30']
                old_fixed=z['A_rotate-30']
            def diff(a,b):
                if a.shape!=b.shape:
                    return None
                m=np.isfinite(a)&np.isfinite(b)
                return float(np.max(np.abs(a[m]-b[m])))
            e1,e2,e3=diff(off[:,:15],ref),diff(on[:len(old_one)],old_one),diff(end,old_fixed)
            if not np.array_equal(on,rel) or e1!=0 or any(x is None or x>2e-5 for x in (e2,e3)):
                raise RuntimeError(f'{d["id"]} engineering mismatch: {e1,e2,e3}')
            vals.append(dict(case=d['id'],parent_chain_difference=e1,one_vs_archived_difference=e2,
                             fixed15_vs_archived_difference=e3,one_protocol_trace_exact=True))
        finally:
            env.close()
    write(out,dict(status='PASS',checks=vals,parent_sha256=sha(PARENT),model_sha256=sha(MODEL)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('stage',choices=('engineering','dev','confirm'))
    p.add_argument('--old',type=Path)
    p.add_argument('--locked',type=Path)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if a.stage=='engineering':
        engine(a.old,a.output)
        return
    locked=json.loads(a.locked.read_text()) if a.locked else None
    opts=configurations(a.stage,locked)
    a.output.mkdir(exist_ok=False)
    tasks=[]
    for g,n in GROUPS.items():
        for i in range(n):
            test_full=a.stage=='confirm' and i<(4 if g in TARGETS else 2)
            long=sorted({('parent','parent',0),tuple(locked['primary']),tuple(locked['one_shot'])},key=key) if test_full else ()
            tasks.append((a.stage,g,i,a.output,opts,long))
    items=[]
    errors=[]
    with ProcessPoolExecutor(a.workers,initializer=init) as pool:
        pending={pool.submit(process,x):x[1:3] for x in tasks}
        for f in as_completed(pending):
            try:
                items.append(f.result())
            except Exception as e:
                errors.append(dict(case=pending[f],error=repr(e)))
            if (len(items)+len(errors))%6==0:
                print(a.stage,len(items),'complete',len(errors),'errors',flush=True)
    write(a.output/'index.json',dict(stage=a.stage,expected=len(tasks),runs_per_map=len(opts),
                                    rows=sorted(items,key=lambda x:x['name']),errors=errors))
    if errors:
        raise RuntimeError(errors)


if __name__=='__main__':
    main()

