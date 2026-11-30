"""Calibrate M3 penalty using only frozen M0 parent decisions."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median


def calibrate(root):
    rewards,active=[],[]
    outcome=Counter()
    for path in sorted(root.glob('PT*_upper.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        for d,p in zip(data['decisions'],data['projection'],strict=True):
            if d['terminated'] or d['truncated']:
                continue
            outcome[p['reason']]+=1
            if p['reason'] not in ('unchanged','directional_limit'):
                continue
            rewards.append(abs(d['reward']))
            distance=math.dist(p['raw'],p['corrected'])
            if distance>.05:
                error=math.sqrt(sum(((x-y)/s)**2 for x,y,s in zip(p['raw'],p['corrected'],(.8,.8,.3))))
                active.append(min(max(0.,error-.025)**2,1.))
    typical_reward,typical_cost=median(rewards),median(active)
    return dict(epsilon=.025,cap=1.,effective_threshold_mps=.05,
                nonterminal_decisions=len(rewards),effective_decisions=len(active),outcomes=outcome,
                median_abs_original_upper_reward=typical_reward,median_effective_cost=typical_cost,
                weights={'weak':.05*typical_reward/typical_cost,'medium':.10*typical_reward/typical_cost,
                         'strong':.20*typical_reward/typical_cost})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    vals=calibrate(a.root)
    a.output.write_text(json.dumps(vals,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(vals))

