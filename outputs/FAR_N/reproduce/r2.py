"""FAR-N R2 gate engineering and physics audit. Enforces the R1 prerequisite."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter_ns
import sys

import numpy as np

import r1
from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world,yaw_from_quaternion,yaw_rotation
from features import axis_envelope


def activation(c):
    return float(np.clip((c-.05)/(.25-.05),0.,1.))


def work(item):
    sample,path=item
    x=json.loads((path/(sample+'.json')).read_text())
    _,spec,_=r1.prepare(x['scene'],x['split'],x['index'])
    env=r1.fresh(spec,x['seed'])
    lim=r1.W['lim']
    tape=x['initial_actions']
    try:
        obs,h=r1.prepatch(env,tape,x['seed'],x['fingerprint'])
        yaw=yaw_from_quaternion(env.base_env.quat[0])
        parent=r1.W['agent'].action(obs)
        world=normalized_action_to_world(parent,yaw)
        args=r1.constraint_args(env)
        baseline=float(np.linalg.norm(world))
        start=perf_counter_ns()
        effect,detail=lim.constrain(world,*args)
        preview=float(np.linalg.norm(world-effect))
        feat,reason=axis_envelope(lim,yaw_rotation(yaw),args)
        elapsed=(perf_counter_ns()-start)/1000.
        valid=detail['reason'] in r1.OK and reason=='valid' and feat[-1]==1.
        g=activation(preview) if valid else 0.
        if r1.env_fingerprint(env,obs)!=h or env.lidar.cache is not args[4] or len(env.predictive_records)!=len(tape):
            raise RuntimeError('risk preflight altered controller, plant or cache')
        stale=[*args]
        stale[5]+=lim.lookahead+1.
        _,p_bad=lim.constrain(world,*stale)
        f_bad,why=axis_envelope(lim,yaw_rotation(yaw),stale)
        invalid_gate=0. if p_bad['reason'] not in r1.OK or f_bad[-1]!=1 else activation(preview)
        if invalid_gate or why!='missing_or_stale_scan':
            raise RuntimeError('invalid preview gate')
        with np.load(path/(sample+'.npz')) as z:
            parent_reference=z['B_parent'][:120].copy()
        conservative,_,_ = r1.take(env,obs,world,'B',15)
        if not np.array_equal(conservative.astype(np.float32),parent_reference):
            raise RuntimeError('G0 changes parent physical response')
        data=dict(name=sample,split=x['split'],scene=x['scene'],teacher=x['teacher'],
                  pure_direction_features=feat.tolist(),preview_mps=preview,gate=g,valid=valid,
                  preview_and_features_us=elapsed,shadow_is_state_free=True,g0_physical_trace=True)
        if x['teacher']:
            choice=np.asarray(x['protocols']['B'][x['teacher']]['action'])
            gated=r1.legal(parent+g*(choice-parent))
            obs,_=r1.prepatch(env,tape,x['seed'],x['fingerprint'])
            initial=np.asarray(x['initial_position'])
            og=np.asarray(x['goal'])
            old=np.asarray(x['initial_velocity'])
            ticks=45 if x['scene'] in r1.HAZARD else 15
            trace,terminal,errors=r1.take(env,obs,normalized_action_to_world(gated,yaw),'B',ticks)
            metric=r1.metric(trace,120,initial,og,old,terminal,errors)
            parent_metrics=x['protocols']['B']['parent']
            parent_1=parent_metrics['times']['120']
            gain=metric['progress']-parent_1['progress']
            active=bool(g>0 and r1.acceptable(metric,parent_1) and gain>=.04)
            long=None
            if x['scene'] in r1.HAZARD:
                extended=r1.metric(trace,360,initial,og,old,terminal,errors)
                long=extended['progress']-parent_metrics['long']['progress']
                active=bool(active and r1.acceptable(extended,parent_metrics['long']) and long>=.06)
            data.update(g2_realized_gain_1s=gain,g2_realized_gain_3s=long,g1_valid=True,g2_keeps_valid_improvement=active,
                        gate_off_action=parent.tolist(),teacher_action=choice.tolist(),gated_action=gated.tolist(),
                        gating_adjustment_norm_mps=float(np.linalg.norm((gated-parent)*r1.SCALE)))
        return data
    finally:
        env.close()


def main(root):
    previous=json.loads((root/'reports/summary.json').read_text())['R1']
    if not previous['gate_pass']:
        raise RuntimeError('R1 prerequisite failed')
    cases=[]
    for folder in ('R1_motion_response','R1_conflict_supplement'):
        d=root/folder
        if not (d/'index.json').exists():
            continue
        cases.extend((v['id'],d) for v in json.loads((d/'index.json').read_text())['rows'] if v['split']=='dev')
    out=root/'R2_risk_gate'
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=6,initializer=r1.setup_worker) as pool:
        rows=list(pool.map(work,cases))
    y=[r for r in rows if r['teacher']]
    n=[r for r in rows if r['scene']=='cruise']
    covered=[r for r in y if r.get('g2_keeps_valid_improvement')]
    per_scene={s:sum(r['scene']==s for r in covered) for s in r1.SCENES if s!='cruise'}
    summary=dict(g1_eligible=len(y),missing_g2_due_to_low_conflict=sum(r['preview_mps']<=.05 for r in y),
                 g2_preserved=len(covered),preservation_rate=len(covered)/len(y),
                 cruise_exposures=len(n),cruise_activated=sum(r['gate']>0 for r in n),
                 positive_cases_by_scene=per_scene,
                 feature_p95_us=float(np.percentile([r['preview_and_features_us'] for r in rows],95)),
                 gate_pass=bool(len(covered)/len(y)>=.70 and sum(r['gate']>0 for r in n)/len(n)<=.10
                                and sum(count>=3 for count in per_scene.values())>=2))
    (out/'results.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))

