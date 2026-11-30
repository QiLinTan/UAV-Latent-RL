"""Deterministically recover pre-P corrections for the identical shared M1/M2 Replay."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from common import PARENT, course_reset, environment, noise_action, setup
from features import OK, SharedReplay, observe
from vc_rg_async_td3.evaluate import sha
from experiments.rv1_range_cnn.td3 import RangeTD3
from reward import correction_cost


def recover(path,output):
    cfg,contract,parent=setup()
    source=torch.load(path,weights_only=False,map_location='cpu')
    meta=source['meta']
    assert sha(PARENT)==meta['parent_sha256']
    agent=RangeTD3(cfg['td3'],contract,device='cpu')
    agent.restore(parent['agent'])
    agent.actor.requires_grad_(False).eval()
    rng=np.random.default_rng(meta['seed'])
    bank=SharedReplay.from_payload(source['replay'],contract)
    rows=bank.main
    env,lim=environment(cfg,True)
    left=meta['bank']=='left'
    raw_rewards=[]
    costs=[]
    counts=Counter()
    key_index={}
    ep=0
    env.start_curriculum.level=parent['environment']['course']['start_scheduler']['level']
    obs=course_reset(env,lim,0 if left else 3,meta['seed'])

    def verify(current,prefix,i):
        state,ranges,masks=rows.encode_observation(current)
        expected=(getattr(rows,prefix+'states')[i],getattr(rows,prefix+'ranges')[i],getattr(rows,prefix+'masks')[i])
        if not all(np.array_equal(a,b) for a,b in zip((state,ranges,masks),expected,strict=True)):
            raise RuntimeError(f'original observation mismatch {path.name}:{i}:{prefix}')

    try:
        for i in range(rows.size):
            verify(obs,'',i)
            time=float(env.lidar.cache.timestamp_s)
            assert int(rows.episode_ids[i])==ep and rows.sensor_times[i,0]==time
            key_index[(ep,time)]=i
            action=noise_action(agent.action(obs),rng,cfg)
            raw,r,term,trunc,info=env.step(action)
            p=env.predictive_records.pop()
            assert p['reason'] in OK and np.array_equal(info['projected_action'],rows.actions[i])
            assert bool(rows.terminated[i,0])==term and bool(rows.truncated[i,0])==trunc
            assert rows.sensor_times[i,1]==env.lidar.cache.timestamp_s
            if np.float32(r*cfg['reward_scale'])!=rows.rewards[i,0]:
                raise RuntimeError('original reward is not reproducible')
            obs=observe(env,lim,raw,terminal_ref=env.final_ref if term or trunc else None)
            verify(obs,'next_',i)
            raw_rewards.append(r)
            costs.append(correction_cost(p))
            stage=int(info['density_stage'])
            counts[stage]+=1
            if term or trunc:
                env.record_episode_outcome(info['done_reason']=='success',collision=info['collision'],
                                           done_reason=info['done_reason'])
                ep+=1
                next_stage=0 if left else (3 if counts[3]<.35*(i+1) else ep%3)
                obs=course_reset(env,lim,next_stage)
            if (i+1)%1000==0:
                print('recovered',path.name,i+1,flush=True)
        assert dict(counts)==meta['stage_counts'] and rows.size==meta['steps']
        raw_rewards=np.asarray(raw_rewards,dtype=np.float64)
        costs=np.asarray(costs,dtype=np.float64)
        arrays={'main_raw':raw_rewards,'main_cost':costs}
        sizes={}
        for density,ring in bank.success.items():
            indexes=np.asarray([key_index[(int(e),float(t))] for e,t in
                                zip(ring.episode_ids[:ring.size],ring.sensor_times[:ring.size,0],strict=True)],dtype=int)
            for name in ('states','next_states','actions','ranges','next_ranges','masks','next_masks','rewards'):
                assert np.array_equal(getattr(ring,name)[:ring.size],getattr(rows,name)[indexes])
            arrays[f'{density}_raw']=raw_rewards[indexes]
            arrays[f'{density}_cost']=costs[indexes]
            sizes[str(density)]=len(indexes)
        np.savez_compressed(output,**arrays)
        report=dict(same_original_arrays=True,source_replay_sha256=sha(path),steps=rows.size,
                    success_sizes=sizes,cost_nonzero=int(np.count_nonzero(costs)),cost_mean=float(costs.mean()))
        output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    recover(a.source,a.output)

