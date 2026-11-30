"""Lock on development only, then report paired confirmation evidence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from duration import TARGETS,K,OPS,key,config,write
from vc_rg_async_td3.evaluate import sha

BASE='parent_parent_0'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load(which):
    idx=read(which/'index.json')
    if idx['errors'] or idx['expected']!=42 or len(idx['rows'])!=42:
        raise RuntimeError('incomplete experimental group')
    out=[read(which/(r['name']+'.json')) for r in idx['rows']]
    if len({x['anchor']['fingerprint'] for x in out})!=42:
        raise RuntimeError('duplicate anchors')
    return out


def safety(now,base):
    a,b=now['min_clearance'],base['min_clearance']
    severe=now['terminal'] in ('collision','xy_bound','height_bound','attitude_bound')
    acceptable=not severe and not now['invalid'] and (a is None or (a>=.10 and (b is None or a>=b-.025)))
    return acceptable,severe


def sample(d,identifier):
    b=d['runs'][BASE]['metrics']['360']
    a=d['runs'][identifier]['metrics']['360']
    ok,severe=safety(a,b)
    gain=a['progress']-b['progress']
    return dict(name=d['anchor']['name'],scene=d['anchor']['scene'],mirror=d['anchor']['mirror'],
                gain=gain,success=ok and gain>=.06,harm=gain<-.06,
                acceptable=ok,severe=severe,p_fallback=a['invalid'],net_clearance=a['min_clearance'],
                baseline_clearance=b['min_clearance'],interventions=a['intervention_events'],
                intervention_rate=a['interventions_per_flight_s'],
                jerk=a['jerk'],path=a['path_m'],low=a['longest_low_s'],end_remaining=a['remaining_m'])


def bootstrap(values,seed=481):
    a=np.asarray(values)
    rng=np.random.default_rng(seed)
    estimates=np.median(rng.choice(a,(2500,len(a)),replace=True),axis=1)
    return [float(x) for x in np.quantile(estimates,[.025,.975])]


def statistics(rows):
    n=len(rows)
    gains=[r['gain'] for r in rows]
    return dict(n=n,wins=sum(r['success'] for r in rows),harm=sum(r['harm'] for r in rows),
                safe=sum(r['acceptable'] for r in rows),severe=sum(r['severe'] for r in rows),
                p_fallback=sum(r['p_fallback'] for r in rows),median=median(gains),
                mean=float(np.mean(gains)),median_interval=bootstrap(gains),
                maximum=max(gains),minimum=min(gains))


def dev_rank(rows):
    cfg={name:d['cfg'] for name,d in rows[0]['runs'].items()}
    ranking=[]
    for label,c in cfg.items():
        if c[0] not in ('fixed','relative'):
            continue
        overall=[sample(d,label) for d in rows if d['anchor']['scene'] in TARGETS]
        group={g:statistics([x for x in overall if x['scene']==g]) for g in TARGETS}
        ranking.append(dict(c=c,label=label,overall=statistics(overall),scenes=group))
    ranking.sort(key=lambda r:(-r['overall']['wins'],30-r['overall']['safe']+r['overall']['harm'],
                               -r['overall']['median'],r['c'][2],r['label']))
    return ranking


def lock(root):
    directory=root/'development'
    rows=load(directory)
    ranking=dev_rank(rows)
    desc=dict(primary=ranking[0]['c'],one_shot=next(r['c'] for r in ranking if r['c'][2]==1),
             development_index_sha256=sha(directory/'index.json'),preregistration_sha256=sha(root/'preregistration.json'),
             duration_source_sha256=sha(Path(__file__).with_name('duration.py')),
             analysis_source_sha256=sha(Path(__file__)),
             all_dev_rank=ranking,effective_confirmation_status='unseen')
    destination=root/'locked.json'
    if destination.exists() or (root/'confirmation').exists():
        raise FileExistsError('selection cannot be redone after creating confirmation')
    write(destination,desc)
    print({k:desc[k] for k in ('primary','one_shot')},flush=True)


def full(rows,identifier):
    chosen=[r for r in rows if r['full']]
    out=[]
    for x in chosen:
        b,a=x['full'][BASE]['metrics'],x['full'][identifier]['metrics']
        ok,severe=safety(a,b)
        out.append(dict(name=x['anchor']['name'],scene=x['anchor']['scene'],
                        parent=b['terminal'],candidate=a['terminal'],safe=ok,severe=severe,p_fallback=a['invalid'],
                        parent_flight_s=b['ticks']/120,candidate_flight_s=a['ticks']/120,
                        parent_path=b['path_m'],candidate_path=a['path_m'],
                        parent_stall=b['longest_low_s'],candidate_stall=a['longest_low_s'],
                        parent_remaining=b['remaining_m'],candidate_remaining=a['remaining_m'],
                        parent_clearance=b['min_clearance'],candidate_clearance=a['min_clearance'],
                        parent_interventions=b['intervention_events'],candidate_interventions=a['intervention_events']))
    both=[a for a in out if a['parent']==a['candidate']=='success']
    paired=sum(a['candidate_flight_s'] for a in both)/sum(a['parent_flight_s'] for a in both)-1 if both else None
    lost=[a['name'] for a in out if a['parent']=='success' and a['candidate']!='success']
    invalid=[a['name'] for a in out if a['severe'] or a['p_fallback']]
    exposures=sum(a['candidate_flight_s'] for a in out)
    return dict(n=len(out),parent_success=sum(a['parent']=='success' for a in out),
                candidate_success=sum(a['candidate']=='success' for a in out),lost=lost,invalid=invalid,
                paired_time=paired,common_success=len(both),
                candidate_interventions_per_flight_s=sum(a['candidate_interventions'] for a in out)/exposures,
                parent_interventions_per_flight_s=sum(a['parent_interventions'] for a in out)/sum(a['parent_flight_s'] for a in out),
                gate=not lost and not invalid and paired is not None and paired<=.05,rows=out)


def development_curve(rows,op):
    out={}
    for mode in ('fixed','relative','sham'):
        for k in (0,*K):
            c=config(mode,op if mode!='sham' else 'parent',k)
            label=key(c)
            by={}
            for group in TARGETS:
                x=[d for d in rows if d['anchor']['scene']==group]
                by[group]=statistics([sample(d,label) for d in x])
            overall=[sample(d,label) for d in rows if d['anchor']['scene'] in TARGETS]
            out[f'{mode}/{k}']=dict(c=c,scenes=by,overall=statistics(overall))
    return out


def handoff_comparison(root,rows,identifier,k):
    # Compare next 2s progress at matched clocks, independent of prior gain.
    if not k:
        return None
    results=[]
    tick=k*8
    for row in rows:
        a=row['anchor']
        if a['scene'] not in TARGETS:
            continue
        goal=np.asarray(a['goal'])
        with np.load(root/'confirmation'/(a['name']+'.npz')) as z:
            branch=z[identifier][:,12:15]
            control=z[BASE][:,12:15]
        at=lambda xy,t:float(np.linalg.norm(goal-xy[min(t,len(xy))-1]))
        at_end=tick+240
        results.append(dict(name=a['name'],scene=a['scene'],
                            gain_at_handoff=at(control,tick)-at(branch,tick),
                            gain_two_s_after=at(control,at_end)-at(branch,at_end),
                            additional_paired_progress=(at(branch,tick)-at(branch,at_end))-
                                                       (at(control,tick)-at(control,at_end))))
    return dict(k=k,window_start_s=k/15.,window_end_s=k/15.+2,
                median_gain_at_handoff=median(r['gain_at_handoff'] for r in results),
                median_gain_two_s_after=median(r['gain_two_s_after'] for r in results),
                median_additional_paired_progress=median(r['additional_paired_progress'] for r in results),rows=results)


def confirm(root):
    dev=load(root/'development')
    locked=read(root/'locked.json')
    if locked['development_index_sha256']!=sha(root/'development/index.json'):
        raise RuntimeError('development evidence modified since lock')
    rows=load(root/'confirmation')
    sets=lambda arr:{x['anchor']['fingerprint'] for x in arr}
    assert not sets(dev)&sets(rows)
    primary=key(locked['primary'])
    one_shot=key(locked['one_shot'])
    kind,op,k=locked['primary']
    same1=key(config('relative',op,1))
    samehold=key(config('sham','parent',k))
    long15=key(config(kind,op,15))
    scene_names=sorted({d['anchor']['scene'] for d in rows})
    summaries={}
    all_rows={}
    for identifier in rows[0]['runs']:
        z=[sample(d,identifier) for d in rows]
        all_rows[identifier]=z
        target=[r for r in z if r['scene'] in TARGETS]
        outcome=statistics(target)
        by_scene={g:statistics([a for a in z if a['scene']==g]) for g in scene_names}
        passed=(outcome['safe']>=27 and outcome['wins']>=9 and outcome['harm']<=6 and outcome['median']>0 and
                max(by_scene[g]['wins'] for g in ('side_single','side_multi'))>=3 and
                not any(r['severe'] or r['p_fallback'] for r in z) and
                by_scene['cruise']['safe']==6 and by_scene['cruise']['harm']==0)
        summaries[identifier]=dict(targets=outcome,scenes=by_scene,gate=bool(passed))
    target=lambda name:[a for a in all_rows[name] if a['scene'] in TARGETS]
    changes=lambda x,y:[a['gain']-b['gain'] for a,b in zip(target(x),target(y),strict=True)]
    paired_delta=changes(primary,same1)
    saturation=changes(long15,primary)
    sham=changes(primary,samehold)
    full_primary=full(rows,primary)
    full_one=full(rows,one_shot)
    duration_support=(k>1 and summaries[primary]['gate'] and full_primary['gate'] and
                       median(paired_delta)>=.015 and summaries[primary]['targets']['harm']<=summaries[same1]['targets']['harm'])
    signed_by_side={}
    for identifier in {primary,one_shot}:
        s=target(identifier)
        signed_by_side[identifier]={str(sign):statistics([a for a in s if a['mirror']==sign]) for sign in (-1,1)}
    def compact(a):
        return dict(median=float(median(a)),interval=bootstrap(a))
    output=dict(checks=dict(n_development=len(dev),n_confirmation=len(rows),distinct_fixture_fingerprints=True),
                primary_name=primary,one_shot_name=one_shot,matched_single_name=same1,matched_sham_name=samehold,long15_name=long15,
                development=development_curve(dev,op),
                selected=dict(primary=next(r for r in locked['all_dev_rank'] if r['label']==primary),
                              one_shot=next(r for r in locked['all_dev_rank'] if r['label']==one_shot)),
                confirmation=summaries,confirmation_anchors=all_rows,signed_by_side=signed_by_side,
                paired=dict(primary_vs_same_operator_1=compact(paired_delta),primary_vs_same_time_parent_hold=compact(sham),
                            fifteen_minus_primary=compact(saturation)),
                post_handoff=dict(primary=handoff_comparison(root,rows,primary,k),
                                  one_shot=handoff_comparison(root,rows,one_shot,1)),
                whole_episode=dict(primary=full_primary,one_shot=full_one),
                decision=dict(duration_support=bool(duration_support),primary_pass=summaries[primary]['gate'] and full_primary['gate'],
                              one_shot_pass=summaries[one_shot]['gate'] and full_one['gate']))
    write(root/'reports/summary.json',output)
    print(output['decision'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('stage',choices=('lock','report'))
    a=p.parse_args()
    (lock if a.stage=='lock' else confirm)(a.root)

