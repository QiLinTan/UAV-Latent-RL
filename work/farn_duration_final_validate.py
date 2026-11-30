from pathlib import Path
import hashlib,json,re
root=Path('outputs/FAR_N_duration')
report=next((root/'reports').glob('*.md'))
body=report.read_text(encoding='utf-8')
targets=re.findall(r'\]\(([^)]+)\)',body)
assert all((report.parent/t).is_file() for t in targets)
s=json.loads((root/'reports/summary.json').read_text())
assert s['decision']==dict(duration_support=False,primary_pass=False,one_shot_pass=False)
assert s['confirmation'][s['primary_name']]['targets']['wins']==10
assert s['confirmation'][s['primary_name']]['targets']['harm']==7
assert s['whole_episode']['primary']['candidate_success']==14
assert '首障碍在 +Y 时' in body and '首障碍在 −Y 时' in body
manifest={}
for f in sorted(root.rglob('*')):
    if f.is_file() and f.name!='artifact_manifest.json':
        with f.open('rb') as data:
            h=hashlib.sha256()
            for block in iter(lambda:data.read(1024**2),b''):
                h.update(block)
        manifest[f.relative_to(root).as_posix()]=dict(sha256=h.hexdigest(),bytes=f.stat().st_size)
(root/'reports/artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print('Verified report, decisions and',len(manifest),'artifacts')

