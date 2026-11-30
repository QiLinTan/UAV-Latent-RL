"""Bounded equal-budget M1/M2 continuation with fixed validation gates."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.rv1_range_cnn.checkpoint import capture,restore_environment,rng_state,restore_rng,atomic_save
from vc_rg_async_td3.evaluate import sha

from common import MODEL, PARENT, SEED, SENTINELS, SEVERE, course_reset, environment, noise_action, setup, take_step
from evaluate import init_eval,sample_fixed,sample_challenge,aggregate
from features import GROUPS, FEATURE_SCHEMA, MixedReplay, SharedReplay, observe
from network import FeatureTD3, verify_migration
from reward import shape_existing

LIMITS = (100,1000,5000,10000)
SOURCES = ('train.py','network.py','features.py','common.py','evaluate.py','reward.py')


def write(path,value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def log(path,value):
    with path.open('a') as stream:
        stream.write(json.dumps(value,allow_nan=False)+'\n')


def same_observation(a,b):
    if a.keys()!=b.keys() or any(not np.array_equal(a[k],b[k]) for k in a):
        raise RuntimeError('reconstructed policy observation differs')


def evaluate(path,group,full,jobs):
    cases = [(s,i) for s in (0,3) for i in range(20)] if full else SENTINELS
    probes = [(name,i) for name in ('front','side','narrow','turns') for i in range(3)] if full else []
    with ProcessPoolExecutor(max_workers=jobs,mp_context=get_context('spawn'),
                             initializer=init_eval,initargs=(group,str(path))) as pool:
        results = list(pool.map(sample_fixed,cases))
        challenges = list(pool.map(sample_challenge,probes))
    aggregate_result = aggregate(results,challenges)
    for row in results:
        if row['solver_bad']:
            raise RuntimeError('frozen evaluation encountered P fallback')
    return dict(summary=aggregate_result,rows=results,challenges=challenges)


def gate_reason(result,step,parent_probes):
    s = result['summary']
    severe = [q for q in result['challenges'] if q['outcome'] in SEVERE
              and parent_probes.get((q['scene'],q['variant'])) not in SEVERE]
    if s['severe']>=2:
        return 'at_least_two_new_severe_fixed_failures'
    if s['severe']==1:
        return 'one_new_severe_fixed_failure_requires_repeat'
    if severe:
        return 'challenge_severe_failure_requires_repeat'
    if step>=5000 and s['success'] < 38:
        return 'fixed_success_drop_gt_two'
    if step==1000 and s['success']<10:
        return 'sentinel_success_lt_10'
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('group',choices=tuple(GROUPS))
    parser.add_argument('--replay-dir',type=Path,required=True)
    parser.add_argument('--cost-dir',type=Path,required=True)
    parser.add_argument('--arm',choices=('weak','medium'),required=True)
    parser.add_argument('--until',type=int,choices=LIMITS,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--jobs',type=int,default=3)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    cfg,contract,parent = setup()
    td = cfg['td3']
    if args.group!='E0':
        raise ValueError('M3 uses the State18 control architecture')
    cost_calibration = json.loads((args.cost_dir/'m3_calibration.json').read_text())
    if cost_calibration['epsilon']!=.025 or cost_calibration['cap']!=1.:
        raise ValueError('incompatible calibration')
    weight = cost_calibration['weights'][args.arm]
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    metadata = dict(group=args.group,features=list(GROUPS[args.group]),seed=SEED,device=args.device,
                    feature_schema=FEATURE_SCHEMA,reward_arm=args.arm,weight=weight,
                    sidecars={name:sha(args.cost_dir/name) for name in ('cost_left.npz','cost_right.npz','m3_calibration.json')},agent_source={name:sha(Path(__file__).with_name(name)) for name in SOURCES},
                    parent=sha(PARENT),model=sha(MODEL),
                    replays={f:sha(args.replay_dir/f) for f in ('replay_left.pt','replay_right.pt')},
                    evaluation=dict(sentinels=SENTINELS,full_maps=40,challenge_cases=12),
                    cnn_frozen_through=1000,config=td)
    latest = root/'resume.pt'
    status = root/'status.json'
    action_rng = np.random.default_rng(SEED)
    env,lim = environment(cfg,True)
    agent = FeatureTD3(td,contract,parent['agent'],args.group,args.device)
    cnn_initial = {name:{k:v.detach().clone() for k,v in getattr(agent,name).encoder.state_dict().items()}
                   for name in ('actor','critic')}
    start = 0
    try:
        left_payload = torch.load(args.replay_dir/'replay_left.pt',weights_only=False,map_location='cpu')
        left = SharedReplay.from_payload(left_payload['replay'],contract)
        del left_payload
        shape_existing(left,args.replay_dir/'replay_left.pt',args.cost_dir/'cost_left.npz',weight,cfg['reward_scale'])
        if latest.exists():
            state = torch.load(latest,weights_only=False,map_location='cpu')
            if state['metadata']!=metadata:
                raise ValueError('resume manifest mismatch')
            current = json.loads(status.read_text())
            if current['status'] in ('STOPPED_GATE','FAILED'):
                raise RuntimeError('resume requested after stopped or failed gate')
            start,ep = state['step'],state['episode']
            counts,outcomes,episode_return = state['counts'],state['outcomes'],state['episode_return']
            agent.restore(state['agent'])
            right = SharedReplay.from_payload(state['right'],contract)
            raw = restore_environment(env,state['environment'])
            obs = observe(env,lim,raw)
            same_observation(obs,state['observation'])
            left_rng=state['left_rng']
            for k,ring in [('main',left.main),*((str(d),q) for d,q in left.success.items())]:
                ring.rng.bit_generator.state=left_rng[k]
            restore_rng(state['rng'])
            if args.device=='cuda':
                torch.cuda.set_rng_state_all(state['cuda_rng'])
            action_rng.bit_generator.state=state['action_rng']
            del state
        else:
            right_payload = torch.load(args.replay_dir/'replay_right.pt',weights_only=False,map_location='cpu')
            right = SharedReplay.from_payload(right_payload['replay'],contract)
            del right_payload
            shape_existing(right,args.replay_dir/'replay_right.pt',args.cost_dir/'cost_right.npz',weight,cfg['reward_scale'])
            base = FeatureTD3(td,contract,parent['agent'],'E0','cpu')
            candidate = FeatureTD3(td,contract,parent['agent'],args.group,'cpu')
            initial = verify_migration(base,{args.group:candidate},left.sample(32))
            del base,candidate
            # Reset all experimental sample/action RNG after the no-training check.
            torch.manual_seed(SEED)
            if not right.main.size or not left.main.size:
                raise ValueError('missing shared Replay')
            env.start_curriculum.level = parent['environment']['course']['start_scheduler']['level']
            obs = course_reset(env,lim,3,SEED)
            ep,episode_return,counts,outcomes = 0,0.,Counter(),Counter()
            write(root/'gate_a.json',dict(migration=initial,left_size=left.main.size,right_size=right.main.size,
                                          left_success=left.diagnostics()['success_sizes'],right_success=right.diagnostics()['success_sizes'],
                                          metadata=metadata))
        freeze = start<1000
        agent.freeze_sensor(freeze)
        mixed = MixedReplay(left,right)
        if start>=args.until:
            raise ValueError('target must exceed checkpoint')
        begin = perf_counter()
        for step in range(start+1,args.until+1):
            if step==1001:
                agent.freeze_sensor(False)
            current_action = agent.action(obs)
            action = noise_action(current_action,action_rng,cfg)
            telemetry = {}
            obs,reward,done,info,p = take_step(env,lim,action,obs,step,ep,right,cfg['reward_scale'],telemetry,weight=weight)
            counts[int(info['density_stage'])]+=1
            episode_return += reward
            update = agent.update(mixed)
            log(root/'updates.jsonl',dict(step=step,stage=int(info['density_stage']),outcome=info['done_reason'],
                                           correction=float(np.linalg.norm(np.array(p['raw'])-p['corrected'])),
                                           reward=reward,**telemetry,**update))
            if done:
                reason = info['done_reason']
                outcomes[reason]+=1
                log(root/'episodes.jsonl',dict(episode=ep,step=step,stage=int(info['density_stage']),
                                               outcome=reason,return_value=episode_return,severe=reason in SEVERE))
                ep+=1
                episode_return=0.
                obs=course_reset(env,lim,3 if counts[3]<.35*step else ep%3)
            if step%100==0:
                summary = dict(status='TRAINING',step=step,group=args.group,counts=counts,outcomes=outcomes,
                               steps_per_second=(step-start)/(perf_counter()-begin),feature_norms=agent.feature_norms())
                write(status,summary)
                print(json.dumps(summary),flush=True)
            if step not in LIMITS:
                continue
            if step<=1000:
                for name,state in cnn_initial.items():
                    for k,v in getattr(agent,name).encoder.state_dict().items():
                        torch.testing.assert_close(v,state[k],atol=0.,rtol=0.)
            if step==100 and args.group!='E0' and min(agent.feature_norms().values())<=0.:
                raise RuntimeError('feature weights did not receive an update')
            model_path = root/f'model_{step:05d}.pt'
            atomic_save(model_path,dict(group=args.group,step=step,actor=agent.actor.state_dict()))
            recovery = dict(metadata=metadata,step=step,episode=ep,episode_return=episode_return,
                            outcomes=outcomes,counts=counts,agent=agent.state(),
                            right=right.payload(),left_rng={k:copy.deepcopy(r.rng.bit_generator.state)
                            for k,r in [('main',left.main),*((str(d),q) for d,q in left.success.items())]},
                            environment=capture(env),observation=obs,rng=rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else None,
                            action_rng=copy.deepcopy(action_rng.bit_generator.state))
            atomic_save(latest,recovery)
            del recovery
            if step==100:
                clone,clone_lim=environment(cfg,True)
                saved=torch.load(latest,weights_only=False,map_location='cpu')
                raw=restore_environment(clone,saved['environment'])
                same_observation(obs,observe(clone,clone_lim,raw))
                clone.close()
                del saved
                write(root/'smoke_00100.json',dict(step=step,physics_and_observation_resume_exact=True,
                                                  feature_norms=agent.feature_norms(),training_outcomes=outcomes))
                continue
            write(status,dict(status='VALIDATING',step=step,group=args.group,training_outcomes=outcomes))
            full = step>=5000
            result=evaluate(model_path,args.group,full,args.jobs)
            write(root/f'eval_{step:05d}.json',result)
            parent_probes = {(r['scene'],r['variant']):r['outcome'] for r in json.loads(
                (args.replay_dir/'parent_challenges.json').read_text())} if step>=5000 else {}
            reason=gate_reason(result,step,parent_probes)
            if reason and 'requires_repeat' in reason:
                review=evaluate(model_path,args.group,step>=5000,args.jobs)
                write(root/f'review_{step:05d}.json',review)
                if gate_reason(review,step,parent_probes) is None:
                    reason=None
            print('gate',args.group,step,result['summary']['outcomes'],reason,flush=True)
            if reason:
                write(status,dict(status='STOPPED_GATE',step=step,group=args.group,reason=reason,
                                  result=result['summary'],training_outcomes=outcomes))
                return
        write(status,dict(status='PHASE_COMPLETE',step=args.until,group=args.group,training_outcomes=outcomes,
                          counts=counts,feature_norms=agent.feature_norms()))
    except BaseException as error:
        write(status,dict(status='FAILED',step=locals().get('step',start),group=args.group,error=repr(error)))
        raise
    finally:
        env.close()


if __name__=='__main__':
    main()

