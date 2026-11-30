"""Create the M3 same-state and same-budget summary without sim dependencies."""
import json
import math
from pathlib import Path
from statistics import mean,median
import sys


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_review(root):
    case_summary=read(root/'review_summary.json')
    cases={}
    for study,arm in (('M1','E1_1k'),('M2','E2_5k')):
        counters=[]
        episodes=[]
        for k,item in case_summary.items():
            s=item['rollout']
            if s['study']!=study or s['arm']!=arm or s['outcome']!='timeout':
                continue
            trace=read(root/'review'/f'{k}.json')
            rows=trace['steps']
            counters.extend(trace['same_state'])
            local=item['stall_goal_components']
            p=[r['position'] for r in rows]
            episodes.append(dict(stage=s['stage'],seed=s['seed'],stall_s=None if s['first_low_progress'] is None else s['first_low_progress']/15.,
                                 raw_goal_low=None if local is None else local['raw_goal_low'],
                                 projection_removes_goal_component=None if local is None else local['projection_removes_goal_component'],
                                 active_projection=None if local is None else local['active_projection'],
                                 means=None if local is None else local['means'],
                                 path_length=sum(math.dist(a,b) for a,b in zip(p,p[1:])),
                                 final_distance=s['final_distance']))
        cases[study]=dict(episodes=episodes,same_state_n=len(counters),
                          muted_delta_median=median(r['off_delta'] for r in counters),
                          muted_delta_max=max(r['off_delta'] for r in counters),
                          muted_delta_over_0_point1=sum(r['off_delta']>.1 for r in counters),
                          mixed_axis_mismatches=sum(r['direction_sample_mismatch'] is True for r in counters))
    return cases


def compare(left,right):
    baseline,arm=read(left),read(right)
    b={(r['stage'],r['seed']):r for r in baseline['rows']}
    a={(r['stage'],r['seed']):r for r in arm['rows']}
    assert b.keys()==a.keys()
    for i in b:
        assert all(b[i][f]==a[i][f] for f in ('geometry','position','map_id','quaternion','target'))
    pair=[i for i in b if b[i]['outcome']==a[i]['outcome']=='success']
    fields=('success','cases','outcomes','severe','solver_bad','mean_success_seconds','decisions','near','intervention_rate',
            'near_intervention_rate','near_correction_mean','correction_mean','correction_p95','jerk_mean','tracking_rmse_mean',
            'flips','actual_misses','quick_flip_returns','challenges')
    slim=lambda r:{f:r['summary'][f] for f in fields}
    return dict(E0=slim(baseline),M3=slim(arm),
                common_success=len(pair),
                paired_seconds_change=(sum(a[i]['seconds'] for i in pair)/sum(b[i]['seconds'] for i in pair)-1) if pair else None,
                recovered=[i for i in b if b[i]['outcome']!='success' and a[i]['outcome']=='success'],
                lost=[i for i in b if b[i]['outcome']=='success' and a[i]['outcome']!='success'])


def main(root,previous):
    report=dict(review=audit_review(root),calibration=read(root/'m3_calibration.json'),
                replay_costs={k:read(root/f'cost_{k}.json') for k in ('left','right')},arms={})
    for arm in ('weak','medium'):
        d=root/arm
        if not (d/'status.json').exists():
            continue
        r=dict(status=read(d/'status.json'),comparisons={})
        if (d/'fixed_1k_hold.json').exists():
            r['terminal_decision']=read(d/'fixed_1k_hold.json')
            r['phase_outcome']='stopped_by_fixed_validation_gate'
        for name in ('eval_01000','eval_full_01000','eval_05000'):
            exam=d/(name+'.json')
            if exam.exists():
                r['comparisons'][name]=compare(previous/'E0'/(name+'.json'),exam)
        if (d/'updates.jsonl').exists():
            rows=[json.loads(x) for x in (d/'updates.jsonl').read_text(encoding='utf-8').splitlines()]
            if rows:
                r['training_penalty']=dict(steps=len(rows),nonzero=sum(x['intervention_penalty']>0 for x in rows),
                                            mean=mean(x['intervention_penalty'] for x in rows),
                                            max=max(x['intervention_penalty'] for x in rows))
        report['arms'][arm]=r
    return report


if __name__=='__main__':
    root,previous=map(Path,sys.argv[1:3])
    report=main(root,previous)
    Path(sys.argv[3]).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')


