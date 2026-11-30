"""Summarize frozen-review windows and preserve paired interpretation."""
import json
import math
from pathlib import Path
from statistics import mean,median
import sys


def ahead(v,goal):
    return sum(a*b for a,b in zip(v,goal))/max(math.hypot(*goal),1e-9)


def describe(data,counts):
    summary=data['summary']
    first=summary['first_low_progress']
    w=data['steps'][first:first+15] if first is not None else []
    stages=[]
    for r in w:
        raw,safe,ref,actual=(ahead(r[k],r['goal']) for k in ('raw_world','safe_world','end_reference','end_actual'))
        stages.append((raw,safe,ref,actual))
    support=[r for r in stages]
    local=None if not support else dict(steps=len(w),
        raw_goal_low=sum(a<=.1 for a,b,c,d in stages),
        projection_removes_goal_component=sum(a>.1 and b<=.1 for a,b,c,d in stages),
        jerk_goal_component_not_yet_available=sum(b>.1 and c<=.1 for a,b,c,d in stages),
        tracking_goal_component_not_yet_available=sum(c>.1 and d<=.1 for a,b,c,d in stages),
        means=[mean(r[i] for r in stages) for i in range(4)],
        active_projection=sum(r['projection_mps']>.05 for r in w))
    arm=summary['arm']
    full=data['same_state']
    if not full:
        return dict(rollout=summary,stall_goal_components=local)
    control=counts
    off=arm+'_off'
    distances=lambda left,right,key: [math.dist(r['models'][left][key],r['models'][right][key]) for r in full]
    direct=distances(arm,off,'raw')
    corrections=[r['models'][arm]['correction']-r['models'][off]['correction'] for r in full]
    control_distance=distances(arm,control,'raw')
    off_control_distance=distances(off,control,'raw')
    counter=dict(samples=len(full),direct_action_delta_median=median(direct),
            direct_action_delta_over_point1=sum(x>.1 for x in direct),
            full_distance_to_e0=median(control_distance),muted_distance_to_e0=median(off_control_distance),
            muted_action_closer_to_e0=sum(b<a for a,b in zip(control_distance,off_control_distance)),
            lower_correction_with_muting=sum(x>.05 for x in corrections),
            higher_correction_with_muting=sum(x<-.05 for x in corrections),
            median_correction_change_after_muting=-median(corrections),
            low_velocity_mismatch_cases=sum(r['direction_sample_mismatch'] is True for r in full))
    return dict(rollout=summary,stall_goal_components=local,counterfactual=counter)


root=Path(sys.argv[1])
result={}
for index in json.loads((root/'index.json').read_text(encoding='utf-8')):
    arm,study=index['arm'],index['study']
    key=f"{study}_s{index['stage']}_{index['seed']:02d}_{arm}"
    result[key]=describe(json.loads((root/(key+'.json')).read_text(encoding='utf-8')),
                         'E0_1k' if study=='M1' else 'E0_5k')
Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

