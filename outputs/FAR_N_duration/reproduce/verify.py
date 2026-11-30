"""Validate traces, pairing, retained feature schema and source provenance."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


root=Path(sys.argv[1])
old=Path(sys.argv[2])
lab=read(root/'locked.json')
assert lab['duration_source_sha256']==sha(root/'reproduce/duration.py')
assert lab['analysis_source_sha256']==sha(root/'reproduce/analysis.py')
assert lab['development_index_sha256']==sha(root/'development/index.json')
assert lab['preregistration_sha256']==sha(root/'preregistration.json')
en=read(root/'engineering.json')
assert en['status']=='PASS' and len(en['checks'])==6
assert all(d['parent_chain_difference']==0 and d['one_protocol_trace_exact'] for d in en['checks'])
assert sha(old/'reports/artifact_manifest.json')
base='parent_parent_0'
checked_runs=0
fulls=0
fingerprints=set()
for sub in ('development','confirmation'):
    idx=read(root/sub/'index.json')
    assert idx['expected']==len(idx['rows'])==42 and not idx['errors']
    for meta in idx['rows']:
        name=meta['name']
        ep=read(root/sub/(name+'.json'))
        fingerprint=ep['anchor']['fingerprint']
        assert fingerprint not in fingerprints
        fingerprints.add(fingerprint)
        assert len(ep['runs'])==idx['runs_per_map'] and base in ep['runs']
        with np.load(root/sub/(name+'.npz')) as z:
            assert all(np.isfinite(z[k]).all() and z[k].shape==(width,) for k,width in
                       [('F0',21),('F1',32),('F2',35),('F3',96)])
            for label,r in ep['runs'].items():
                a=z[label]
                assert a.shape[1]==16 and 0<len(a)<=360
                assert np.isfinite(a[:,:15]).all()
                assert np.linalg.norm(a[:,3:5],axis=1).max()<=.80001 and np.abs(a[:,5]).max()<=.30001
                assert len(a)==r['metrics']['360']['ticks']
                checked_runs+=1
            for label,r in ep['full'].items():
                a=z['full_'+label]
                assert np.array_equal(z[label],a[:len(z[label])])
                assert len(a)==r['metrics']['ticks']
            fulls+=int(bool(ep['full']))
assert fulls==16
s=read(root/'reports/summary.json')
assert s['checks']['n_development']==s['checks']['n_confirmation']==42
result=dict(verified_anchors=len(fingerprints),verified_runs=checked_runs,complete_episode_maps=fulls,
            old_far_n_manifest_sha256=sha(old/'reports/artifact_manifest.json'),parent_sha256=en['parent_sha256'],
            projected_speed_bounds_checked=True,locked_configuration_unchanged=True,whole_prefix_exact=True)
(root/'reports/verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(result,flush=True)

