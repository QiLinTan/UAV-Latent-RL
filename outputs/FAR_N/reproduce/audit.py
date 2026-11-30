"""Audit original RV1 240k integrity, E0 and historical Replay contracts."""
import gc
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from common import ARCHIVE,GATE,MODEL,PARENT,environment,setup
from features import SharedReplay
from experiments.direct_velocity_full_v1.task_factory import ROOT,CONFIG
from experiments.rv1_range_cnn.replay import SuccessReplay
from vc_rg_async_td3.evaluate import sha


def file_entry(path):
    return dict(path=str(path.resolve()),bytes=path.stat().st_size,sha256=sha(path))


def audit(out,old):
    config,contract,parent=setup()
    out.mkdir(parents=True,exist_ok=True)
    expected='7f7ecd856842707eb66ef86a253f268441e61dea0e9984ac6112e113adb62b76'
    assert sha(PARENT)==expected
    assert sha(PARENT.parent.parent/'trainer_240k.py')==parent['source_hash']
    meta=json.loads((old/'m1m2/E0/gate_a.json').read_text())['metadata']
    updated=torch.load(old/'m1m2/E0/model_01000.pt',map_location='cpu',weights_only=False)
    networks={name:len(parent['agent'][name]) for name in ('actor','actor_target','critic','critic_target')}
    assert set(parent['agent']['actor'])==set(updated['actor'])
    files=[PARENT,ARCHIVE,MODEL,GATE,CONFIG,PARENT.parent.parent/'trainer_240k.py',
           old/'m0/metrics.json',old/'m1m2/summary.json',old/'review_m3/summary.json',
           old/'m1m2/replay_left.pt',old/'m1m2/replay_right.pt',
           old/'m1m2/E0/model_01000.pt',old/'m1m2/E2/model_01000.pt']
    for namespace in ('predictive_braking','velocity_projection','vc_rg_async_td3.generator','vc_rg_async_td3.execution',
                      'experiments.rv1_range_cnn.environment','experiments.rv1_range_cnn.replay',
                      'experiments.direct_velocity_full_v1.rl.td3_adapter',
                      'experiments.direct_velocity_full_v1.controls.velocity_tracking'):
        files.append(Path(importlib.import_module(namespace).__file__))
    env,lim=environment(config,False)
    path=ROOT/config['forest_pool_path']
    if path.is_file():
        files.append(path)
    else:
        files.extend(p for p in sorted(path.glob('*.json')) if p.is_file())
    pool=dict(path=str(path),fingerprint=env.pool.fingerprint,
              counts={x:len(env.pool.entries(x)) for x in ('train','validation')})
    env.close()
    replays={}
    for n in ('0','3'):
        path=PARENT.parent/parent['r'+n]
        digest=sha(path)
        assert digest==parent['replay'+n+'_hash']
        r=SuccessReplay.load(path,contract)
        tensors=r.sample(16)
        assert tensors[0]['state'].shape==(16,18) and tensors[1].shape==(16,3)
        replays[n]=dict(path=str(path),sha256=digest,bytes=path.stat().st_size,
                        main_size=r.main.size,main_capacity=r.main.capacity,pending=len(r.pending),fraction=r.fraction,
                        success={str(d):dict(size=q.size,capacity=q.capacity) for d,q in r.success.items()},
                        observed_example_sample_counts=r.last_sample_counts)
        del r,tensors
        gc.collect()
    manifests=[file_entry(x) for x in files]
    scripts={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*')) if p.is_file() and p.suffix in ('.sh','.py')}
    (out/'hash_manifest.json').write_text(json.dumps(dict(files=manifests,original_replay=replays,map_pool=pool,
                                                          scripts_at_audit=scripts),indent=2)+'\n')
    cfg=parent['environment']['course']
    result=dict(status='PASS',replay_independently_compatible=True,network_keys=networks,parent_step=parent['step'],
                parent_actor_updates=parent['agent']['actor_updates'],parent_critic_updates=parent['agent']['updates'],
                historical_replay=replays,original_optimizer={
                    m:{'lr':parent['agent'][m+'_optimizer']['param_groups'][0]['lr'],
                       'moments_count':len(parent['agent'][m+'_optimizer']['state'])} for m in ('actor','critic')},
                shared_replay=[json.loads((old/f'm1m2/replay_{n}.json').read_text()) for n in ('left','right')],
                parent_course=dict(start_level=cfg['start_scheduler']['level'],parent_stage=parent['environment']['density'],
                                   visits=cfg['visits'],draws=cfg['draws'],stage_counts=parent['stage_counts']),
                adaptive_start=dict(seed=meta['seed'],stage=3,start_level=cfg['start_scheduler']['level'],global_adaptation_step=0),
                historical_loop=dict(actor_origin='P-T 240k checkpoint',input_dim=18,environment_replay_since_episode_start=True,
                                     sample_halves=[.5,.5],updates_per_upper_interaction=1,cnn_frozen=False,noise=config['td3']['exploration_end']),
                E0_loop=dict(sample_halves=[.5,.5],updates_per_upper_interaction=1,cnn_frozen_through=1000,
                             noise=meta['config']['exploration_end'],environment_restart_seed=meta['seed']),
                map_pool=pool)
    (out/'contract_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('contract audit passed',replays['0']['main_size'],replays['3']['main_size'],flush=True)


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]))

