"""Check axis values against the native limiter on live, decision-time states."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.direct_velocity_full_v1.contracts import yaw_from_quaternion,yaw_rotation
from experiments.rv1_range_cnn.environment import RangeImageEnv
from envs.map_atlas.spec import MapSpec,StaticObstacleSpec
from predictive_braking import install_predictive
from vc_rg_async_td3.execution import install

from common import MODEL, PARENT, environment, setup
from features import OK, RAYS, SPEEDS, axis_envelope
from network import FeatureTD3
from vc_rg_async_td3.evaluate import sha


def evaluate_audit(output):
    cfg,contract,parent=setup()
    agent=FeatureTD3(cfg['td3'],contract,parent['agent'],'E0','cpu')
    probe,lim=environment(cfg,False)
    limits=probe.controller.rg.limits
    probe.close()
    report=Counter()
    duration=[]
    largest_error=0.
    max_boundary_residual=0.
    zero_bound_axes=0
    invalid_test=False
    cases=[('stage0',i) for i in (5,11)]+[('stage3',i) for i in (0,4,9,11)]
    cases += [('front',0),('narrow',0),('upper',0),('lower',0)]

    def cylinder(x,y,r):
        return StaticObstacleSpec('cylinder',(x,y,1.5),radius=r,height=3.)

    for name,seed in cases:
        if name.startswith('stage'):
            env,evaluator=environment(cfg,False)
            env.obstacle_curriculum.stage=int(name[-1])
            env.start_curriculum.level=4
        else:
            z={'upper':2.52,'lower':.31}.get(name,1.5)
            obstacles={'front':(cylinder(1.25,0.,.18),),
                       'narrow':(cylinder(1.,.32,.14),cylinder(1.,-.32,.14))}.get(name,())
            fixture=MapSpec(f'm2_audit_{name}','m2','forest','validation',(0.,0.,z),(5.,0.,1.5),8.,8.,obstacles)
            evaluator=lim
            env=install_predictive(install(RangeImageEnv(map_spec=fixture),'jerk_limited',limits),lim,
                                   predictive_braking_enabled=True)
        obs,_=env.reset(seed=seed)
        try:
            for i in range(46):
                rg=env.controller.rg
                snapshot=rg.snapshot()
                base=env.base_env
                args=(base.pos[0].copy(),base.vel[0].copy(),snapshot.velocity,snapshot.acceleration,
                      env.lidar.cache,base.physics_ticks/240.,base.COLLISION_R,base.COLLISION_H/2)
                if i%2==0:
                    rotation=yaw_rotation(yaw_from_quaternion(base.quat[0]))
                    start=perf_counter_ns()
                    values,reason=axis_envelope(evaluator,rotation,args)
                    duration.append((perf_counter_ns()-start)/1000)
                    if rg.snapshot()!=snapshot or base.physics_ticks!=int(round(args[5]*240)) or env.lidar.cache is not args[4]:
                        raise RuntimeError('observation changed simulation state')
                    if reason!='valid' or values[-1]!=1 or not np.all((values>=0)&(values<=1)):
                        raise RuntimeError('expected valid observed envelope')
                    for u,s,local in zip(values[:-1],SPEEDS,RAYS,strict=True):
                        ray=rotation@local
                        endpoint=ray*(float(u)*s)
                        _,boundary=evaluator.constrain(endpoint,*args)
                        excess=max([0.,*(float(np.dot(endpoint,k['direction']))-k['cap'] for k in boundary['constraints'])])
                        max_boundary_residual=max(max_boundary_residual,excess)
                        if excess>1e-7 or boundary['reason'] not in OK:
                            raise RuntimeError(f'axis endpoint violates native constraints by {excess}')
                        interior=ray*max(0.,float(u)*s-5e-7)
                        safe,d=evaluator.constrain(interior,*args)
                        error=float(np.linalg.norm(safe-interior))
                        largest_error=max(largest_error,error)
                        if d['reason'] not in OK or error>2e-6:
                            raise RuntimeError(f'axis endpoint disagreement {name} {i} {error}')
                        report['endpoints']+=1
                        if u<.97:
                            test=ray*min(s,float(u)*s+.02)
                            safe,d=evaluator.constrain(test,*args)
                            if d['reason'] not in OK or np.linalg.norm(safe-test)<1e-4:
                                raise RuntimeError(f'axis is not tight enough {name} {i} {u}')
                            report['outside_checks']+=1
                        zero_bound_axes+=int(u<1e-8)
                    stale=[*args]
                    stale[5]+=evaluator.lookahead+1
                    invalid,reason=axis_envelope(evaluator,rotation,stale)
                    invalid_test=invalid_test or (reason=='missing_or_stale_scan' and np.array_equal(invalid,np.zeros(11)))
                    report['states']+=1
                    report[f'{name}_states']+=1
                if name in ('front','narrow'):
                    action=np.asarray([1.,0.,0.])
                elif name in ('upper','lower'):
                    action=np.asarray([.4,0.,1. if name=='upper' else -1.])
                else:
                    action=agent.action(obs)
                obs,_,term,trunc,_=env.step(action)
                if term or trunc:
                    break
        finally:
            env.close()
    if not invalid_test or not report['outside_checks'] or not zero_bound_axes:
        raise RuntimeError('missing stale, active or zero-direction test')
    result=dict(status='PASS',counts=report,max_interior_probe_error=largest_error,max_float32_endpoint_residual=max_boundary_residual,zero_feasible_axis_count=zero_bound_axes,
                reported_invalid_for_stale_scan=invalid_test,
                feature_us=dict(p50=float(np.percentile(duration,50)),p95=float(np.percentile(duration,95)),
                                p99=float(np.percentile(duration,99)),maximum=max(duration)),
                parent_sha256=sha(PARENT),model_sha256=sha(MODEL))
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    import sys
    evaluate_audit(Path(sys.argv[1]))

