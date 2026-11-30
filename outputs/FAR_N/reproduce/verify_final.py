"""Check stage outcomes, checkpoint integrity and unchanged-parent replay."""
import json
from pathlib import Path
import sys

import torch

from common import PARENT
from vc_rg_async_td3.evaluate import sha

root,old=sys.argv[1:3]
p=Path(root)
old=Path(old)
final=json.loads((p/'reports/summary.json').read_text())
assert sha(PARENT)=='7f7ecd856842707eb66ef86a253f268441e61dea0e9984ac6112e113adb62b76'
for i in ('MR1','MR2','MR3'):
    d=p/'M0-R'/i
    for n in (0,100,250,500,1000):
        q=json.loads((d/f'node_{n:05d}.json').read_text())
        assert (q['actual_critic_updates'],q['actual_actor_updates'])==(n,n//2)
    assert (d/'status.json').is_file()
load=lambda path: torch.load(path,weights_only=False,map_location='cpu')
old_model=load(old/'m1m2/E0/model_01000.pt')['actor']
reproduced=load(p/'M0-R/MR1/model_01000.pt')['actor']
assert old_model.keys()==reproduced.keys()
maxerr=max(float((x-reproduced[k]).abs().max()) for k,x in old_model.items())
if maxerr>1e-5:
    raise RuntimeError('unexpected E0 reproducibility mismatch')
assert len(final['R1']['collections'])==2 and final['R1']['data_integrity']
assert final['R1']['takeover_3s']['anchors']==40
for stage in ('R2_risk_gate','R3_residual_policy'):
    status=json.loads((p/stage/'status.json').read_text())
    assert status['status']=='NOT_ADMITTED'
print('verification PASS, E0 max parameter error',maxerr)

