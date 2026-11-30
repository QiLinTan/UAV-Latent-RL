"""Immutable source/evidence index for this FAR-N run."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
dest=root/'reports'/'artifact_manifest.json'
manifest={}
for directory in ('reproduce','M0-R','R1_motion_response','R1_conflict_supplement','R1_takeover_3s','R2_risk_gate',
                  'R3_residual_policy','reports'):
    base=root/directory
    for path in sorted(base.rglob('*')):
        if not path.is_file() or path==dest or '__pycache__' in path.parts:
            continue
        with path.open('rb') as f:
            h=hashlib.sha256()
            for b in iter(lambda:f.read(1024*1024),b''):
                h.update(b)
        manifest[path.relative_to(root).as_posix()]={'size':path.stat().st_size,'sha256':h.hexdigest()}
for path in sorted(root.glob('*preregistration.json')):
    manifest[path.name]={'size':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
dest.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print(len(manifest),'artifacts indexed')

