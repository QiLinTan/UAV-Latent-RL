"""Immutable RV1 parent, course and transition construction shared by this experiment."""
import json
from pathlib import Path
import random

import numpy as np
import torch

from envs.map_atlas.forest_pool import ForestPool
from experiments.direct_velocity_full_v1.rl.td3_adapter import project
from experiments.direct_velocity_full_v1.task_factory import ROOT, load_config
from experiments.rv1_range_cnn.environment import make_course_env
from experiments.rv1_range_cnn.td3 import RangeTD3
from predictive_braking import PredictiveBraking, install_predictive
from vc_rg_async_td3.evaluate import sha
from vc_rg_async_td3.execution import install
from vc_rg_async_td3.generator import Limits

from features import capture_final_reference, observe, OK
from reward import correction_cost

BASE = Path('/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs')
ARCHIVE = Path('/mnt/e/Codex-UAV-Workspace/archives/rv1_240k_transfer/checkpoint_240000.pt')
PARENT = Path('/mnt/c/Users/admin/Documents/Codex/2026-11-15/rv1_p_long240k/run/checkpoint_240000.pt')
MODEL = BASE/'m2_vcrgp_formal/E1/model.json'
GATE = BASE/'vc_rg_async_td3_r1/gate_fast/metrics/gate_a.json'
SEVERE = {'collision','height_bound','xy_bound','attitude_bound'}
SENTINELS = [(0,n) for n in (0,1,5,14,16,19)]+[(3,n) for n in (0,1,2,4,9,11)]
SEED = 991


def setup(seed=SEED):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    config = load_config()
    source = torch.load(ARCHIVE,weights_only=False,map_location='cpu')
    parent = torch.load(PARENT,weights_only=False,map_location='cpu')
    if parent['step']!=240000 or parent['mode']!='P' or parent['model_hash']!=sha(MODEL):
        raise ValueError('parent checkpoint mismatch')
    return config, source['contract'], parent


def environment(config,training):
    pool = ForestPool(ROOT/config['forest_pool_path'])
    limits = Limits(**json.loads(GATE.read_text())['limits'])
    limiter = PredictiveBraking(MODEL)
    env = install_predictive(install(make_course_env(pool,training=training),'jerk_limited',limits),
                             limiter,predictive_braking_enabled=True)
    capture_final_reference(env)
    return env, limiter


def take_step(env,lim,action,obs,step,episode,replay,reward_scale,telemetry=None,weight=0.):
    before = env.lidar.cache.timestamp_s
    raw,reward,term,trunc,info = env.step(action)
    p = env.predictive_records.pop()
    if p['reason'] not in OK or abs(p['physics_tick']/240-before)>1e-8:
        raise RuntimeError('physical projection failed: '+str(p['reason']))
    if p.get('solver',{}).get('residual_mps',0.) is not None and p.get('solver',{}).get('residual_mps',0.)>1e-7:
        raise RuntimeError('projection residual exceeds envelope tolerance')
    if not np.allclose(action,info['projected_action'],atol=2e-7,rtol=0):
        raise RuntimeError('pre-projection Replay action mismatch')
    after = env.lidar.cache.timestamp_s
    next_obs = observe(env,lim,raw,terminal_ref=env.final_ref if term or trunc else None,telemetry=telemetry)
    cost = correction_cost(p)
    shaped_reward = reward-weight*cost
    if telemetry is not None:
        telemetry.update(intervention_cost=cost,intervention_penalty=weight*cost,shaped_reward=shaped_reward)
    replay.add(obs,info['projected_action'],next_obs,shaped_reward*reward_scale,term,trunc,
               episode_id=episode,timestamps=(before,after))
    stage = int(info['density_stage'])
    if term or trunc:
        replay.finish(info['done_reason']=='success',(10,20,30,40)[stage])
        env.record_episode_outcome(info['done_reason']=='success',collision=info['collision'],done_reason=info['done_reason'])
    return next_obs,reward,bool(term or trunc),info,p


def course_reset(env,lim,stage,seed=None):
    env.obstacle_curriculum.stage = stage
    obs,_ = env.reset(seed=seed)
    return observe(env,lim,obs)


def noise_action(action,rng,config):
    raw = action+rng.normal(0,config['td3']['exploration_end'],3)
    return project(torch.as_tensor(raw,dtype=torch.float32)).numpy()

