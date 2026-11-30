"""Build shared real-interaction Replay from the frozen parent."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.rv1_range_cnn.checkpoint import atomic_save
from experiments.rv1_range_cnn.td3 import RangeTD3
from features import FEATURE_SCHEMA, SharedReplay
from common import MODEL, PARENT, SEED, course_reset, environment, noise_action, setup, take_step
from vc_rg_async_td3.evaluate import sha


def collect(output, steps, left_bank):
    cfg, contract, parent = setup(SEED)
    td = cfg['td3']
    agent = RangeTD3(td,contract,device='cpu')
    agent.restore(parent['agent'])
    agent.actor.requires_grad_(False).eval()
    env,lim = environment(cfg,True)
    seed = SEED+101 if left_bank else SEED+202
    rng = np.random.default_rng(seed)
    env.start_curriculum.level = parent['environment']['course']['start_scheduler']['level']
    replay = SharedReplay(contract,steps if left_bank else steps+10000,4000,td['success_replay_fraction'],seed)
    counts, outcomes = Counter(), Counter()
    episode = 0
    obs = course_reset(env,lim,0 if left_bank else 3,seed)
    try:
        for step in range(1,steps+1):
            action = noise_action(agent.action(obs),rng,cfg)
            obs,_,done,info,_ = take_step(env,lim,action,obs,step,episode,replay,cfg['reward_scale'])
            counts[int(info['density_stage'])] += 1
            if done:
                outcomes[info['done_reason']] += 1
                episode += 1
                stage = 0 if left_bank else (3 if counts[3] < .35*step else episode%3)
                obs = course_reset(env,lim,stage)
            if step%500 == 0:
                print('collected',output.name,step,dict(counts),flush=True)
        replay.pending = []
        report = dict(schema=FEATURE_SCHEMA,steps=steps,stage_counts=dict(counts),outcomes=dict(outcomes),
                      parent_sha256=sha(PARENT),model_sha256=sha(MODEL),seed=seed,bank='left' if left_bank else 'right')
        atomic_save(output,dict(meta=report,replay=replay.payload()))
        output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--left',action='store_true')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    collect(args.output,args.steps,args.left)

