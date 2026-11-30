"""M3 reward shaping and exact replay reward reconstruction."""
import json
from pathlib import Path

import numpy as np

from features import OK
from vc_rg_async_td3.evaluate import sha

SCALES = np.array([.8,.8,.3])
EPSILON=.025
CAP=1.


def correction_cost(projection):
    if projection['reason'] not in OK:
        return 0.
    error=np.linalg.norm((np.asarray(projection['raw'])-projection['corrected'])/SCALES)
    return min(float(max(0.,error-EPSILON)**2),CAP)


def shape_existing(replay,raw_replay,cost_path,weight,reward_scale):
    manifest=json.loads(cost_path.with_suffix('.json').read_text())
    if not manifest['same_original_arrays'] or sha(raw_replay)!=manifest['source_replay_sha256']:
        raise ValueError('cost replay is not paired with the original')
    with np.load(cost_path) as costs:
        for label,ring in [('main',replay.main),*((str(d),q) for d,q in replay.success.items())]:
            r,c=costs[label+'_raw'],costs[label+'_cost']
            if r.shape!=(ring.size,) or c.shape!=r.shape or not np.isfinite(c).all() or not ((c>=0)&(c<=CAP)).all():
                raise ValueError('invalid replay cost sidecar')
            if not np.array_equal((r*reward_scale).astype(np.float32),ring.rewards[:ring.size,0]):
                raise ValueError('original reward mismatch')
            ring.rewards[:ring.size,0]=((r-weight*c)*reward_scale).astype(np.float32)

