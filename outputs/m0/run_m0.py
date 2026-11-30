"""M0 frozen RV1/Clarabel-P evaluation and paired PyBullet response tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from envs.map_atlas.forest_pool import ForestPool
from envs.map_atlas.spec import MapSpec, StaticObstacleSpec
from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world, yaw_from_quaternion, yaw_rotation
from experiments.direct_velocity_full_v1.rl.td3_adapter import project
from experiments.direct_velocity_full_v1.task_factory import ROOT, load_config
from experiments.rv1_range_cnn.environment import RangeImageEnv
from predictive_braking import PredictiveBraking, install_predictive
from vc_rg_async_td3.evaluate import episode, matrix, rv1_setup, sha, write_csv, write_json
from vc_rg_async_td3.execution import install
from vc_rg_async_td3.generator import Limits

OUTPUT_ARCHIVE = Path('/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs')
ARCHIVE = Path('/mnt/e/Codex-UAV-Workspace/archives/rv1_240k_transfer/checkpoint_240000.pt')
LONG_RUN = Path('/mnt/c/Users/admin/Documents/Codex/2026-11-15/rv1_p_long240k')
PARENT = LONG_RUN / 'run/checkpoint_240000.pt'
MODEL = OUTPUT_ARCHIVE / 'm2_vcrgp_formal/E1/model.json'
GATE = OUTPUT_ARCHIVE / 'vc_rg_async_td3_r1/gate_fast/metrics/gate_a.json'
EXPECTED = (OUTPUT_ARCHIVE / 'm2_vcrgp_projection/paired_44/episodes.json')
TAPE_TICKS = 3
SCALE = np.array([.8, .8, .3])
W = {}


def initialize():
    torch.set_num_threads(1)
    config = load_config()
    pool = ForestPool(ROOT / config['forest_pool_path'])
    archived = torch.load(ARCHIVE, map_location='cpu', weights_only=False)
    original, encode, make, _ = rv1_setup(archived, pool, ROOT)
    original.load_state_dict(archived['agent']['actor'], strict=True)
    original.requires_grad_(False).eval()
    parent, _, _, _ = rv1_setup(archived, pool, ROOT)
    parent.load_state_dict(torch.load(PARENT, map_location='cpu', weights_only=False)['agent']['actor'])
    parent.requires_grad_(False).eval()
    W.update(original=original, parent=parent, encode=encode, make=make,
             limits=Limits(**json.loads(GATE.read_text())['limits']))


def env_for(env, mode):
    limiter = PredictiveBraking(MODEL)
    env = install_predictive(install(env, 'jerk_limited', W['limits']), limiter,
                             predictive_braking_enabled=mode != 'B0')
    return env, limiter


def policy(model, obs):
    with torch.inference_mode():
        raw = W[model](W['encode'](obs))
        return raw.numpy().reshape(3), project(raw).numpy().reshape(3)


def run_frozen(case, output):
    mode, stage, seed = case
    env, _ = env_for(W['make'](False), mode)
    original_step = env.step
    model = 'parent' if mode == 'PT' else 'original'
    decisions, scans = [], []
    base = env.base_env

    def actor(obs):
        ref = env.controller.rg.snapshot()
        raw, action = policy(model, obs)
        local_ref = (yaw_rotation(yaw_from_quaternion(base.quat[0])).T @ np.asarray(ref.velocity))/SCALE
        ref_difference = float(np.max(np.abs(obs['state'][13:16] - local_ref)))
        if ref_difference > 1e-5:
            raise RuntimeError(f'State18 prior applied command differs from reference: {ref_difference}')
        decisions.append(dict(decision=env.upper_tick, physics_tick=base.physics_ticks,
                              pre_reference=ref.velocity, pre_reference_acceleration=ref.acceleration,
                              position=base.pos[0].tolist(), quaternion=base.quat[0].tolist(),
                              actual_velocity=base.vel[0].tolist(), state18=obs['state'].tolist(),
                              state18_reference_max_abs_error=ref_difference,
                              scan_time_s=env.lidar.cache.timestamp_s,
                              scan_valid_fraction=float(np.mean(obs['scanned_mask'])),
                              goal_distance=float(np.linalg.norm(base.TARGET_POS-base.pos[0]))))
        scans.append((obs['range_m'].astype(np.float32), np.packbits(obs['hit_mask']), np.packbits(obs['scanned_mask'])))
        return raw, action

    def step(action):
        result = original_step(action)
        obs, reward, term, trunc, info = result
        row = decisions[-1]
        row.update(reward=reward, rewards={k: float(v) for k, v in info.items() if k.startswith('reward/')},
                   end_goal_distance=float(info['goal_distance']), reason=info['done_reason'],
                   terminated=bool(term), truncated=bool(trunc), has_exploration_noise=False)
        return result

    env.step = step
    try:
        stats, rows = episode(env, f'stage{stage}_original', seed, policy=actor, stage=stage, level=4)
        logs = env.predictive_records
    finally:
        env.close()
    assert len(decisions) == rows[-1]['decision'] + 1
    if mode != 'B0':
        assert len(logs) == len(decisions)
        assert all(a['physics_tick'] == b['physics_tick'] for a, b in zip(decisions, logs, strict=True))
    stats.update(mode=mode, scan_shape=list(scans[0][0].shape))
    tag = f'{mode}_s{stage}_{seed:02d}'
    write_csv(output / (tag + '.csv'), rows)
    write_json(output / (tag + '_upper.json'), dict(stats=stats, decisions=decisions, projection=logs))
    np.savez_compressed(output / (tag + '_lidar.npz'), ranges=np.stack([x[0] for x in scans]),
                        hits=np.stack([x[1] for x in scans]), scanned=np.stack([x[2] for x in scans]))
    return stats


def cylinder(x, y, radius):
    return StaticObstacleSpec('cylinder', (x, y, 1.5), radius=radius, height=3.)


def scene_specs():
    return {
        'cruise': (1.5, (), (1., 0., 0.), (1., 0., 0.), 16),
        'front': (1.5, (cylinder(1.25, 0., .18),), (1., 0., 0.), (1., 0., 0.), 17),
        'side': (1.5, (cylinder(1., .40, .16),), (1., 0., 0.), (.7, .7, 0.), 16),
        'narrow': (1.5, (cylinder(1., .32, .14), cylinder(1., -.32, .14)), (1., 0., 0.), (1., 0., 0.), 16),
        'turns': (1.5, (), (1., 0., 0.), (0., -1., 0.), 18),
        'height': (2.48, (), (.6, 0., 1.), (.6, 0., 1.), 14),
    }


def array_hash(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def run_targeted(case, output, sample_count):
    case_name, variant = case
    altitude, obstacles, approach, command, anchor = scene_specs()[case_name]
    offset = (variant-2) * .015
    start = (0., offset, altitude)
    fixture = MapSpec(f'm0_{case_name}_{variant}', 'm0', 'forest', 'validation', start,
                      (5., 0., 1.5), 8., 8., obstacles)
    paired_rows, aliases, controls, nominal_rows, nominal_upper = [], [], {}, [], []
    nominal_p = None
    history, initial_hash = None, None
    for name in ('natural', 'repeat', 'velocity', 'acceleration', 'joint_projected', 'joint_fixed'):
        env, limiter = env_for(RangeImageEnv(map_spec=fixture), 'PT')
        base = env.base_env
        evaluate_constraint = limiter.constrain
        records, ref_history = [], []
        try:
            obs, info = env.reset(seed=variant)
            if name == 'joint_fixed' or name in ('repeat', 'velocity', 'acceleration'):
                def fixed(target, *state):
                    return np.asarray(nominal_p[env.upper_tick-anchor]), dict(reason='fixed_safe_target')
                def constrain(target, *state):
                    return fixed(target, *state) if anchor <= env.upper_tick < anchor+TAPE_TICKS else evaluate_constraint(target, *state)
                limiter.constrain = constrain
            sample_indices = set(np.linspace(2, anchor+TAPE_TICKS+21, sample_count, dtype=int))
            for i in range(anchor + TAPE_TICKS + (24 if name == 'natural' else 0)):
                rg = env.controller.rg
                ref = rg.snapshot()
                raw, actor_action = policy('parent', obs)
                action = actor_action
                if i <= anchor+TAPE_TICKS-1:
                    if i < anchor:
                        action = np.asarray((0., 1., 0.) if case_name == 'turns' and i >= 10 else approach)
                    else:
                        action = np.asarray(command)
                yaw = yaw_from_quaternion(base.quat[0])
                if name == 'natural' and i in sample_indices:
                    args = (base.pos[0].copy(), base.vel[0].copy(), ref.velocity, ref.acceleration, env.lidar.cache,
                            base.physics_ticks / 240, base.COLLISION_R, base.COLLISION_H/2)
                    aliases.append(alias_state(case_name, variant, i, yaw, actor_action, evaluate_constraint, args))
                if i == anchor:
                    fingerprint = array_hash((base._getDroneStateVector(0), env.controller.pi.integral,
                                              env.controller.adapter.integral, obs['state'], obs['range_m'],
                                              obs['hit_mask'], obs['scanned_mask'], action))
                    if name == 'natural':
                        history = tuple(ref_history)
                        initial_hash = fingerprint
                    assert fingerprint == initial_hash, (case_name, variant, name, 'initial state mismatch')
                    velocity, acceleration, source = choose_state(rg, ref, history, name)
                    if velocity is None:
                        controls[name] = dict(skipped=True)
                        break
                    if name not in ('natural', 'repeat'):
                        rg._velocity, rg._acceleration = tuple(velocity), tuple(acceleration)
                        rg._drive = tuple(velocity + rg.tau * acceleration)
                    controls[name] = dict(initial_hash=fingerprint, velocity=velocity.tolist(),
                                          acceleration=acceleration.tolist(), drive_source=source, anchor=anchor)
                obs, reward, terminated, truncated, info = env.step(action)
                if name == 'natural':
                    log = env.predictive_records[-1]
                    nominal_upper.append(dict(decision=i, source='actor' if i >= anchor+TAPE_TICKS else 'scripted',
                                              actor_raw=raw.tolist(), action=action.tolist(),
                                              goal_distance=float(info['goal_distance']), reward=reward,
                                              scan_time_s=log['physics_tick']/240-log['scan_age_s'] if log['scan_age_s'] is not None else None,
                                              **log))
                    for tick in env.last_ticks:
                        nominal_rows.append(dict(decision=i, physics_tick=tick['physics_tick'], lower_tick=tick['lower_tick'],
                                                 done_reason=tick['done_reason'],
                                                 **{prefix+'_'+axis: v for prefix, key in
                                                    (('ref','command_world'),('v','velocity'),('p','position'))
                                                    for axis, v in zip('xyz', tick[key])}))
                if anchor <= i < anchor+TAPE_TICKS:
                    log = env.predictive_records[-1]
                    records.append(log['corrected'])
                    for step_idx, tick in enumerate(env.last_ticks):
                        paired_rows.append(dict(scene=case_name, variant=variant, arm=name,
                                                relative_tick=(i-anchor)*8+step_idx+1,
                                                raw_x=log['raw'][0], raw_y=log['raw'][1], raw_z=log['raw'][2],
                                                safe_x=log['corrected'][0], safe_y=log['corrected'][1], safe_z=log['corrected'][2],
                                                projection_reason=log['reason'],
                                                **{prefix+'_'+axis: v for prefix, key in
                                                   (('ref','command_world'),('v','velocity'),('p','position'))
                                                   for axis, v in zip('xyz', tick[key])}))
                ref_history.append(ref)
                if terminated or truncated:
                    break
            if name == 'natural':
                nominal_p = records
                if len(nominal_p) != TAPE_TICKS:
                    raise RuntimeError(f'{case}: natural rollout terminated before response window')
        finally:
            env.close()
    tag = f'{case_name}_{variant}'
    write_csv(output / (tag + '_response.csv'), paired_rows)
    write_json(output / (tag + '_controls.json'), controls)
    write_json(output / (tag + '_aliases.json'), aliases)
    write_csv(output / (tag + '_nominal.csv'), nominal_rows)
    write_json(output / (tag + '_nominal.json'), nominal_upper)
    return dict(scene=case_name, variant=variant, alias_snapshots=len(aliases), arms=list(controls))


def choose_state(rg, ref, history, name):
    velocity = np.array(ref.velocity)
    acceleration = np.array(ref.acceleration)
    if name in ('natural', 'repeat'):
        return velocity, acceleration, 'identical'
    donor_states = []
    for previous in history[max(0, len(history)-12):max(0, len(history)-1)]:
        v = velocity if name == 'acceleration' else np.asarray(previous.velocity)
        a = acceleration if name == 'velocity' else np.asarray(previous.acceleration)
        alternatives = (a, 2*acceleration-a) if name == 'acceleration' else (a,)
        for candidate in alternatives:
            dv, da = np.linalg.norm(v-velocity), np.linalg.norm(candidate-acceleration)
            fraction = min(1., .15/max(dv, 1e-9), .6/max(da, 1e-9))
            new_v = velocity + fraction*(v-velocity)
            new_a = acceleration + fraction*(candidate-acceleration)
            if rg.limits.contains(new_v) and rg.limits.contains(new_v + rg.tau*new_a):
                change = np.linalg.norm(new_v-velocity)+rg.tau*np.linalg.norm(new_a-acceleration)
                drive_source = 'earlier_sample' if candidate is a else 'reversed_earlier_delta'
                donor_states.append((change, drive_source, new_v, new_a))
    if not donor_states:
        return None, None, None
    change, source, v, a = max(donor_states, key=lambda x:x[0])
    return (v, a, source) if change > 1e-5 else (None, None, None)


def alias_state(scene, variant, decision, yaw, action, constrain, args):
    a = np.asarray(action)
    candidates = [a, .75*a, .5*a, .25*a, a+[0,.2,0], a-[0,.2,0],
                  a+[0,0,.35], a-[0,0,.35], np.zeros(3)]
    raw = np.array([normalized_action_to_world(c, yaw) for c in candidates])
    results = [constrain(v, *args) for v in raw]
    if any(d['reason'] not in ('unchanged', 'directional_limit') for _, d in results):
        return dict(scene=scene, variant=variant, decision=decision, valid=False,
                    reasons=[d['reason'] for _, d in results])
    safe = np.array([v for v, _ in results])
    pairs = [(i, j, float(np.linalg.norm(raw[i]-raw[j])), float(np.linalg.norm(safe[i]-safe[j])))
             for i,j in combinations(range(len(raw)),2)]
    valid = [p for p in pairs if p[2] >= .1]
    return dict(scene=scene, variant=variant, decision=decision, valid=True, raw=raw.tolist(),
                safe=safe.tolist(), reasons=[d['reason'] for _,d in results], pairs=valid,
                aliases=sum(p[3] <= .01 for p in valid))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--phase', choices=('frozen', 'targeted', 'all'), default='all')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixed = [(mode, stage, seed) for mode in ('B0','P0','PT') for stage in (0,3) for seed in range(20)]
    targeted = [(scene,i) for scene in scene_specs() for i in range(5)]
    if args.smoke:
        fixed = [(mode, 3, 11) for mode in ('B0','P0','PT')]
        targeted = [('front',2), ('turns',2)]
    manifest = dict(archive=sha(ARCHIVE), pt=sha(PARENT), model=sha(MODEL), gate=sha(GATE), script=sha(Path(__file__)))
    assert manifest['archive'] == '19bd596be3b612ed23d0520b8bf9390ae142ab3f8be98a68babc1c5ddf6c6980'
    assert manifest['pt'] == '7f7ecd856842707eb66ef86a253f268441e61dea0e9984ac6112e113adb62b76'
    assert manifest['model'] == '47582e2bbd312e99fc4834a8be0dda37717915e6101790f8c04a59067a39d4c3'
    phases = []
    if args.phase in ('targeted','all'):
        phases.append(('targeted', targeted, run_targeted, 8))
    if args.phase in ('frozen','all'):
        phases.append(('frozen', fixed, run_frozen, None))
    for phase, cases, run, size in phases:
        out = args.output / phase
        out.mkdir(exist_ok=False)
        results = {}
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize) as pool:
            pending = {pool.submit(run, case, out, *(() if size is None else (size,))):case for case in cases}
            for future in as_completed(pending):
                key = pending[future]
                results[str(key)] = future.result()
                print(f'{phase} {len(results)}/{len(cases)} {key}', flush=True)
                write_json(out / 'progress.json', dict(results=results, provenance=manifest))
        write_json(out / 'manifest.json', dict(results=results, provenance=manifest, smoke=args.smoke))


if __name__ == '__main__':
    main()

