"""Compact checkpoint comparisons for the continuation report."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]/'outputs/m1m2'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def group_at(path):
    data=read(path)
    summary=data['summary']
    return dict(success=summary['success'],cases=summary['cases'],outcomes=summary['outcomes'],
                severe=summary['severe'],p_intervention=summary['intervention_rate'],
                near_p_intervention=summary['near_intervention_rate'],near_obs=summary['near'],
                correction_mean=summary['correction_mean'],correction_p95=summary['correction_p95'],
                near_correction_mean=summary['near_correction_mean'],tracking_rmse=summary['tracking_rmse_mean'],
                jerk_mean=summary['jerk_mean'],flips=summary['flips'],actual_misses=summary['actual_misses'],
                quick_flip_returns=summary['quick_flip_returns'],mean_success_seconds=summary['mean_success_seconds'],
                challenge=summary['challenges'],feature_timing=summary['timing'].get('feature_us'),
                actor_timing=summary['timing'].get('actor_us'),
                failed_maps=[(v['stage'],v['seed'],v['outcome']) for v in data['rows'] if v['outcome']!='success'])


def pair(left,right):
    l={(r['stage'],r['seed']):r for r in read(left)['rows']}
    r={(r['stage'],r['seed']):r for r in read(right)['rows']}
    if l.keys()!=r.keys():
        raise ValueError('Unpaired fixed map sets')
    for k in l:
        if any(l[k][f]!=r[k][f] for f in ('geometry','position','map_id','quaternion','target')):
            raise ValueError(f'Unmatched start geometry {k}')
    common=[k for k in l if l[k]['outcome']==r[k]['outcome']=='success']
    l_time=sum(l[k]['seconds'] for k in common)
    r_time=sum(r[k]['seconds'] for k in common)
    return dict(common_success=len(common),paired_elapsed_change=(r_time/l_time-1. if l_time else None),
                paired_path_change=(sum(r[k]['path'] for k in common)/sum(l[k]['path'] for k in common)-1. if common else None),
                improved=[k for k in l if l[k]['outcome']!='success' and r[k]['outcome']=='success'],
                regressed=[k for k in l if l[k]['outcome']=='success' and r[k]['outcome']!='success'])


def gather(root):
    checks={}
    for group in ('E0','E1','E2','E3'):
        folder=root/group
        if folder.is_dir():
            record={'checkpoints':{file.stem:group_at(file) for file in sorted(folder.glob('eval_*.json'))}}
            for key in ('status','smoke_00100'):
                if (folder/(key+'.json')).is_file():
                    record[key]=read(folder/(key+'.json'))
            checks[group]=record
    comparisons={}
    for g in ('E1','E2','E3'):
        if g not in checks:
            continue
        comparisons[g]={name:pair(root/'E0'/(name+'.json'),root/g/(name+'.json'))
                        for name in set(checks['E0']['checkpoints']) & set(checks[g]['checkpoints'])}
    return dict(groups=checks,pair_against_E0=comparisons,m2_geometry=read(root/'m2_geometry.json'))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    result=gather(args.root)
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.output:
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


