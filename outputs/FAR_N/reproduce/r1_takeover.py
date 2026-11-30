"""R1 three-second parent takeover check, including short-term neutral detours."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import argparse

import numpy as np

import r1
from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world


def check(item):
    filename,output=item
    data=json.loads(filename.read_text())
    name=data['id']
    _,spec,_=r1.prepare(data['scene'],data['split'],data['index'])
    env=r1.fresh(spec,data['seed'])
    tape=data['initial_actions']
    these=data['protocols']['B']
    parent_short=these['parent']['times']['120']
    def best(candidates):
        qualified=[p for p in candidates if r1.acceptable(these[p]['times']['120'],parent_short)]
        return max(qualified,key=lambda p:these[p]['gain_1s']) if qualified else None
    opts=[best([x for x in these if x not in ('parent','brake')]),
          best(['rotate-30','rotate-15','tangent_right']),
          best(['rotate+30','rotate+15','tangent_left'])]
    positions=(np.asarray(data['initial_position']),np.asarray(data['goal']),np.asarray(data['initial_velocity']))
    picked=list(dict.fromkeys(q for q in opts if q))
    results={}
    arrays={}
    try:
        for q in ['parent',*picked]:
            obs,_=r1.prepatch(env,tape,data['seed'],data['fingerprint'])
            world=normalized_action_to_world(np.asarray(these[q]['action'],dtype=np.float32),data['yaw'])
            v,reason,errors=r1.take(env,obs,world,'B',45)
            with np.load(filename.with_suffix('.npz')) as previous:
                original=previous['B_'+q]
                if not np.array_equal(v[:len(original)].astype(np.float32),original):
                    raise RuntimeError('original one-second result changed')
            arrays[q]=v.astype(np.float32)
            m=r1.metric(v,360,*positions,reason,errors)
            results[q]=m
        for q in picked:
            ours=results[q]
            parent=results['parent']
            ours['gain_3s']=ours['progress']-parent['progress']
            ours['gain_1s']=these[q]['gain_1s']
            ours['safe_gain_3s']=bool(r1.acceptable(ours,parent) and ours['gain_3s']>=.06)
        np.savez_compressed(output/(name+'.npz'),**arrays)
        return dict(id=name,scene=data['scene'],candidates=results)
    finally:
        env.close()


def main(root):
    out=root/'R1_takeover_3s'
    out.mkdir(exist_ok=False)
    a=root/'R1_conflict_supplement'
    b=root/'R1_motion_response'
    paths=sorted(a.glob('dev_*.json'))+sorted(b.glob('dev_turns_*.json'))
    if len(paths)!=40 or not (a/'index.json').is_file():
        raise ValueError('needs the complete primary registered anchors')
    with ProcessPoolExecutor(max_workers=5,initializer=r1.setup_worker) as pool:
        rows=list(pool.map(check,[(p,out) for p in paths]))
    (out/'index.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('completed three-second takeover',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    main(p.parse_args().root)

