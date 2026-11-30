"""Supplement R1 obstacle anchors using measured, decision-time P conflict."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path

import numpy as np

import r1
from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world,yaw_from_quaternion

_original=r1.prepare


def triggered(scene,split,i):
    name,spec,tape=_original(scene,split,i)
    seed=4000+i
    env=r1.fresh(spec,seed)
    try:
        scan,_=env.reset(seed=seed)
        selected=None
        best=(-1.,None)
        for j in range(40):
            yaw=yaw_from_quaternion(env.base_env.quat[0])
            par=normalized_action_to_world(r1.W['agent'].action(scan),yaw)
            safe,meta=r1.W['lim'].constrain(par,*r1.constraint_args(env))
            correction=float(np.linalg.norm(par-safe))
            if j>=12 and meta['reason'] in r1.OK:
                if correction>best[0]:
                    best=correction,j
                if correction>.075:
                    selected=j
                    break
            scan,_,term,trunc,_=env.step(np.array([.94,0.,0.]))
            if term or trunc:
                break
        if selected is None:
            selected=best[1]
        if selected is None:
            raise ValueError('no usable trigger state')
        return name,spec,[(.94,0.,0.)]*selected
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    r1.prepare=triggered
    cases=[(s,g,i) for s in ('front','side','narrow') for g in ('train','dev') for i in range(100,110)]
    rows,errors=[],[]
    with ProcessPoolExecutor(a.workers,initializer=r1.setup_worker) as pool:
        tasks={pool.submit(r1.single,c,a.output):c for c in cases}
        for f in as_completed(tasks):
            try:
                rows.append(f.result())
            except (RuntimeError,ValueError) as e:
                errors.append(dict(case=tasks[f],error=repr(e)))
            if (len(rows)+len(errors))%10==0:
                print('event anchors',len(rows),len(errors),flush=True)
    (a.output/'index.json').write_text(json.dumps(dict(registered_cases=len(cases),
         rows=sorted(rows,key=lambda r:r['id']),failures=errors,
         selection='first P correction > 0.075 m/s after 12 decisions; otherwise max in 40 decision tape; no candidate result used'),
         indent=2)+'\n')


if __name__=='__main__':
    main()

