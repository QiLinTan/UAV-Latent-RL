from pathlib import Path
p=Path('outputs/FAR_N_duration/reproduce/analysis.py')
s=p.read_text(encoding='utf-8')
s=s.replace("\ndef confirm(root):", """
def handoff_comparison(root,rows,identifier,k):
    # Compare next 2s progress at matched clocks, independent of prior gain.
    if not k:
        return None
    results=[]
    tick=k*8
    for row in rows:
        a=row['anchor']
        if a['scene'] not in TARGETS:
            continue
        goal=np.asarray(a['goal'])
        with np.load(root/'confirmation'/(a['name']+'.npz')) as z:
            branch=z[identifier][:,12:15]
            control=z[BASE][:,12:15]
        at=lambda xy,t:float(np.linalg.norm(goal-xy[min(t,len(xy))-1]))
        at_end=tick+240
        results.append(dict(name=a['name'],scene=a['scene'],
                            gain_at_handoff=at(control,tick)-at(branch,tick),
                            gain_two_s_after=at(control,at_end)-at(branch,at_end),
                            additional_paired_progress=(at(branch,tick)-at(branch,at_end))-
                                                       (at(control,tick)-at(control,at_end))))
    return dict(k=k,window_start_s=k/15.,window_end_s=k/15.+2,
                median_gain_at_handoff=median(r['gain_at_handoff'] for r in results),
                median_gain_two_s_after=median(r['gain_two_s_after'] for r in results),
                median_additional_paired_progress=median(r['additional_paired_progress'] for r in results),rows=results)


def confirm(root):""")
s=s.replace("                whole_episode=dict(primary=full_primary,one_shot=full_one),",
"""                post_handoff=dict(primary=handoff_comparison(root,rows,primary,k),
                                  one_shot=handoff_comparison(root,rows,one_shot,1)),
                whole_episode=dict(primary=full_primary,one_shot=full_one),""")
p.write_text(s,encoding='utf-8',newline='\n')


