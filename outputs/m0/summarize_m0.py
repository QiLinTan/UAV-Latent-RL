"""Summarize M0 logs without simulation dependencies."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


HISTORY = Path(r'E:\Postgraduate\Codex_documents\2026-11-10\files-pasted-by-the-user-codex\outputs\m2_vcrgp_projection\paired_44\episodes.json')
HISTORY_PT = Path(r'C:\Users\admin\Documents\Codex\2026-11-15\rv1_p_long240k\run\evaluations\240000\results.json')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def vec(row, key):
    return tuple(float(row[key+'_'+axis]) for axis in 'xyz')


def distance(a, b):
    return math.dist(a, b)


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    x = (len(values)-1)*q
    i = int(x)
    return values[i] + (x-i)*(values[math.ceil(x)]-values[i])


def summary(values, threshold=None):
    ans = dict(n=len(values), mean=mean(values) if values else None, p50=quantile(values,.5), p95=quantile(values,.95))
    if threshold is not None:
        ans['over_threshold'] = sum(v > threshold for v in values)/len(values) if values else None
    return ans


def scenario(row, clearance):
    if clearance is not None and clearance < .30:
        return 'near_obstacle'
    if min(row['position'][2]-.08, 2.75-row['position'][2]) < .25:
        return 'near_height'
    return 'other'


def active_runs(values):
    result, run = [], 0
    for active in [*values, False]:
        if active:
            run += 1
        elif run:
            result.append(run/15)
            run = 0
    return result


def frozen(root):
    groups = defaultdict(lambda: defaultdict(list))
    outcomes = defaultdict(Counter)
    episodes = []
    consecutive = defaultdict(list)
    event_counts = defaultdict(Counter)
    stalls = defaultdict(list)
    history = {(r['stage'],r['seed']):r for r in read(HISTORY) if r['task'] in ('stage0_original','stage3_original')}
    history_pt = {(r['stage'],r['seed']):r for r in read(HISTORY_PT)['rows']}
    initial = {}
    max_ref_err, n_total = 0., 0
    for path in sorted(root.glob('*_upper.json')):
        data = read(path)
        s, decisions, projections = (data[k] for k in ('stats','decisions','projection'))
        mode, key = s['mode'], (s['stage'],s['seed'])
        initial_keys = ('position','quaternion','velocity','target','map_id','geometry','episode_limit_s')
        fingerprint = tuple(s[k] for k in initial_keys)
        assert initial.setdefault(key, fingerprint) == fingerprint, (key, mode)
        old = history_pt[key] if mode == 'PT' else history[key][mode[0]]
        if mode != 'PT':
            assert all(old[k] == s[k] for k in initial_keys), (key, mode, 'archive init mismatch')
        assert s['done_reason'] == (old['reason'] if mode == 'PT' else old['done_reason']), (key, mode, s['done_reason'])
        outcomes[mode][s['done_reason']] += 1
        n_total += len(decisions)
        max_ref_err = max(max_ref_err, max(d.get('state18_reference_max_abs_error',0.) for d in decisions))
        trace = path.with_name(path.name.replace('_upper.json','.csv'))
        prev_clearance, prev_cmd, last_idx = None, None, None
        live, cycle_ends = [], []
        digest = []
        with trace.open(newline='') as handle:
            for row in csv.DictReader(handle):
                i = int(row['decision'])
                d = decisions[i]
                raw = vec(row,'cmd')
                safe = projections[i]['corrected'] if projections else raw
                ref, actual = vec(row,'ref'),vec(row,'v')
                inbound, shaping, tracking = distance(raw,safe), distance(safe,ref), distance(ref,actual)
                if i != last_idx:
                    if last_idx is None:
                        prev_clearance = float(row['clearance']) if row['clearance'] else None
                    stratum = scenario(d, prev_clearance)
                    if projections:
                        p = projections[i]
                        assert int(row['physics_tick']) == p['physics_tick'] + 2
                        assert distance(raw,p['raw']) < 1e-9
                        assert distance(d['pre_reference'],p['previous_reference']) < 1e-9
                        assert distance(d['pre_reference_acceleration'],p['previous_acceleration']) < 1e-9
                        event_counts[mode][p['reason']] += 1
                    flip = False
                    if prev_cmd is not None:
                        flip = (math.hypot(*prev_cmd[:2]) >= .20 and math.hypot(*raw[:2]) >= .20
                                and math.fsum(x*y for x,y in zip(prev_cmd[:2],raw[:2])) < 0.)
                    cycle_ends.append(dict(raw=raw,safe=safe,ref=ref,actual=actual,flip=flip,
                                           projection=inbound,progress=d['goal_distance']-d['end_goal_distance']))
                    event_counts[mode]['horizontal_command_turn_over_90'] += int(flip)
                    prev_cmd = raw
                    live.append(inbound > .05)
                    digest.append(inbound)
                    for scope in ('all', stratum):
                        g = groups[(mode,scope)]
                        g['projection'].append(inbound)
                        progress = d['goal_distance']-d['end_goal_distance']
                        g['progress_intervention' if inbound > .05 else 'progress_no_intervention'].append(progress)
                for scope in ('all', stratum):
                    g = groups[(mode,scope)]
                    g['shaping'].append(shaping)
                    g['tracking'].append(tracking)
                    if row['j_x']:
                        g['jerk_sq'].append(math.fsum(x*x for x in vec(row,'j')))
                prev_clearance = float(row['clearance']) if row['clearance'] else None
                cycle_ends[-1].update(ref=ref,actual=actual)
                last_idx = i
        for d in cycle_ends:
            if d['flip']:
                event_counts[mode]['turn_with_projection_gt_0.05'] += int(d['projection'] > .05)
                for field in ('safe','ref','actual'):
                    raw, motion = d['raw'][:2], d[field][:2]
                    missed = math.hypot(*motion) < .10 or sum(x*y for x,y in zip(raw,motion)) <= 0
                    event_counts[mode][f'turn_{field}_no_forward_component_or_lt_0.10'] += int(missed)
        stalls[mode].extend(active_runs(
            [math.hypot(*d['raw'][:2]) >= .2 and math.hypot(*d['actual'][:2]) < .1
             and d['progress'] < .005 for d in cycle_ends]))
        assert len(digest) == len(decisions)
        consecutive[mode].extend(active_runs(live))
        episodes.append(dict(mode=mode,stage=key[0],seed=key[1],result=s['done_reason'],seconds=s['seconds'],
                             decisions=len(digest),minimum_clearance=s['min_clearance'],path_m=s['path_m'],
                             intervention_rate=sum(live)/len(live),projection_p95=quantile(digest,.95),
                             jerk_rms=s['actual_j_rms']))
    metrics = {}
    for (mode,scope), data in groups.items():
        data = dict(data)
        metrics[f'{mode}/{scope}'] = dict(
            **{k:summary(v,.05 if k == 'projection' else None) for k,v in data.items() if k != 'jerk_sq'},
            jerk_rms=math.sqrt(mean(data['jerk_sq'])))
    return dict(outcomes=outcomes,metrics=metrics,episodes=episodes, paired_maps=len(initial),
                continuous_intervention={k:summary(v) | dict(max=max(v,default=0.)) for k,v in consecutive.items()},
                low_motion_runs={k:summary(v) | dict(max=max(v,default=0.)) for k,v in stalls.items()},
                counts=event_counts, max_state18_reference_error=max_ref_err, decisions=n_total)


def targeted(root):
    responses, aliases, natural = defaultdict(list), defaultdict(list), defaultdict(list)
    comparisons, checks = [], dict(anchors=0, identical_replays=0, skipped=Counter(), window_incomplete=0)
    for path in sorted(root.glob('*_controls.json')):
        controls = read(path)
        tag = path.name.removesuffix('_controls.json')
        scene = tag.rsplit('_',1)[0]
        with (root / (tag + '_response.csv')).open(newline='') as handle:
            arms = defaultdict(dict)
            for row in csv.DictReader(handle):
                arms[row['arm']][int(row['relative_tick'])] = row
        checks['anchors'] += 1
        assert all(x['initial_hash'] == controls['natural']['initial_hash']
                   for x in controls.values() if 'initial_hash' in x)
        assert arms['natural'].keys() == arms['repeat'].keys()
        for tick, natural_row in arms['natural'].items():
            assert max(distance(vec(natural_row,k),vec(arms['repeat'][tick],k))
                       for k in ('safe','ref','v','p')) <= 1e-10
        checks['identical_replays'] += 1
        for name, config in controls.items():
            if name in ('natural','repeat'):
                continue
            if config.get('skipped'):
                checks['skipped'][name] += 1
                continue
            if not all(t in arms[name] for t in (8,24)):
                checks['window_incomplete'] += 1
                continue
            if name in ('velocity','acceleration','joint_fixed'):
                assert all(distance(vec(arms['repeat'][t],'safe'),vec(r,'safe')) < 1e-12
                           for t,r in arms[name].items())
            assert distance(vec(arms['natural'][1],'raw'),vec(arms[name][1],'raw')) < 1e-12
            baseline = controls['natural']
            row = dict(scene=scene, tag=tag, arm=name,
                       initial_velocity_delta=distance(config['velocity'],baseline['velocity']),
                       initial_acceleration_delta=distance(config['acceleration'],baseline['acceleration']),
                       initial_safe_delta=distance(vec(arms['natural'][1],'safe'),vec(arms[name][1],'safe')))
            for tick in (8,24):
                for k in ('ref','v','p'):
                    row[f'{k}_delta_{tick}'] = distance(vec(arms['natural'][tick],k),vec(arms[name][tick],k))
            comparisons.append(row)
            responses[(scene,name)].append(row)
            responses[('all',name)].append(row)
        for row in read(root / (tag+'_aliases.json')):
            aliases[scene].append(row)
            aliases['all'].append(row)
        for row in read(root / (tag+'_nominal.json')):
            natural[(scene,row['source'])].append(row)
    sample_metrics = {}
    for scene, rows in aliases.items():
        valid = [r for r in rows if r['valid']]
        sample_metrics[scene] = dict(n=len(rows), valid=len(valid), states_with_alias=sum(r['aliases']>0 for r in valid),
                                     pairs=sum(len(r['pairs']) for r in valid), aliases=sum(r['aliases'] for r in valid))
    metrics = {f'{s}/{arm}': dict(n=len(r), **{k:median(x[k] for x in r) for k in r[0]
               if k.startswith('initial_') or '_delta_' in k}) for (s,arm),r in responses.items()}
    natural_metrics = {f'{s}/{source}': summary([distance(r['raw'],r['corrected']) for r in rows], .05)
                       for (s,source), rows in natural.items()}
    return dict(metrics=metrics, alias=sample_metrics, natural=natural_metrics, checks=checks, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--targeted', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report = {}
    if args.targeted:
        report['targeted'] = targeted(args.targeted)
    if args.frozen:
        report['frozen'] = frozen(args.frozen)
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()

