from pathlib import Path
p=Path('outputs/FAR_N/reproduce/report_data.py')
s=p.read_text()
s=s.replace("""    result=dict(M0_R=mr,R1=r1)
    (root/'reports'/'summary.json')""","""    takeaway=root/'R1_takeover_3s'/'index.json'
    if takeaway.exists():
        rolled=read(takeaway)
        gain=defaultdict(list)
        repeats=defaultdict(int)
        for row in rolled:
            lengths=[x['gain_3s'] for k,x in row['candidates'].items() if k!='parent']
            if lengths:
                gain[row['scene']].append(max(lengths))
                repeats[row['scene']]+=int(any(x.get('safe_gain_3s',False) for x in row['candidates'].values()))
        r1['takeover_3s']=dict(anchors=len(rolled),by_scene={k:dict(anchors=len(v),best_gain_m=max(v),
                               median_of_best_gain_m=median(v),safe_gain_anchors=repeats[k]) for k,v in gain.items()})
    result=dict(M0_R=mr,R1=r1)
    (root/'reports'/'summary.json')""")
p.write_text(s)
p=Path('outputs/FAR_N/reproduce/index_assets.py')
s=p.read_text(encoding='utf-8-sig').replace("'R1_conflict_supplement','R2_risk_gate'","'R1_conflict_supplement','R1_takeover_3s','R2_risk_gate'")
p.write_text(s)

