"""Consolidate FAR-N evidence and render figures from completed experiments."""
from collections import defaultdict,Counter
import json
from pathlib import Path
from statistics import median
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from r1 import HAZARD,HORIZONS,SCENES,acceptable


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_anchors(root,names):
    out=[]
    collection={}
    for label,name in names:
        path=root/name
        if not (path/'index.json').is_file():
            continue
        index=read(path/'index.json')
        collection[label]=dict(registered=index['registered_cases'],complete=len(index['rows']),failures=index['failures'])
        out.extend((label,path,read(path/(entry['id']+'.json'))) for entry in index['rows'])
    return out,collection


def summarize_r1(rows,collections):
    groups=defaultdict(lambda:dict(n=0,labels=0,preview_active=0,
                                  A_gain={str(h):[] for h in HORIZONS},B_gain={str(h):[] for h in HORIZONS},
                                  A_candidates_pass_1s=0,B_candidates_pass_1s_before_continuation=0,
                                  labels_by_candidate=Counter(),followed_3s=0,exposure_ticks=0,interventions=0))
    pooled=defaultdict(lambda: {str(h):[] for h in HORIZONS})
    best_examples=[]
    for collection,path,a in rows:
        g=groups[f"{collection}/{a['split']}/{a['scene']}"]
        g['n']+=1
        g['preview_active']+=int(a['preview_correction']>.05)
        g['labels']+=int(a['teacher'] is not None)
        if a['teacher']:
            g['labels_by_candidate'][a['teacher']]+=1
        for p in ('A','B'):
            for entry in a['protocols'][p].values():
                data=entry['long'] if 'long' in entry else entry['times']['120']
                g['exposure_ticks']+=data['ticks']
                g['interventions']+=data['intervention_events']
                g['followed_3s']+=int('long' in entry)

        for proto in ('A','B'):
            r=a['protocols'][proto]
            base=r['parent']['times']
            shortlist=[(q['gain_1s'],name) for name,q in r.items() if name not in ('parent','brake') and
                       acceptable(q['times']['120'],base['120'])]
            pass_short=sum(score>=.04 for score,name in shortlist)
            key='A_candidates_pass_1s' if proto=='A' else 'B_candidates_pass_1s_before_continuation'
            g[key]+=pass_short
            best,name=max([(0.,'parent'),*shortlist])
            for h in HORIZONS:
                value=r[name]['times'][str(h)]['progress']-base[str(h)]['progress']
                g[proto+'_gain'][str(h)].append(value)
                pooled[f"{a['split']}/{proto}/{a['scene']}"][str(h)].append(value)
            if proto=='B' and a['scene'] in HAZARD and a['split']=='dev':
                best_examples.append((best,path,a['id'],name))
    threshold=defaultdict(int)
    for group,g in groups.items():
        _,split,scene=group.split('/')
        if split=='dev' and scene!='cruise':
            threshold[scene]+=g['labels']
        g['flight_time_s']=g['exposure_ticks']/120
        g['interventions_per_flight_s']=g['interventions']/g['flight_time_s']
        for proto in ('A','B'):
            for h,v in g[proto+'_gain'].items():
                g[proto+'_gain'][h]=dict(median=median(v),p95=float(np.percentile(v,95)),max=max(v))
    qualifying=[s for s,v in threshold.items() if v>=3]
    integrity=bool(collections) and all(v['complete']/v['registered']>=.95 for v in collections.values())
    return dict(collections=collections,groups=groups,qualified_development_classes=qualifying,
                dev_positive_by_scene=threshold,data_integrity=integrity,
                pooled={k:{h:dict(n=len(v),median=median(v),p95=float(np.percentile(v,95)),max=max(v)) for h,v in d.items()}
                        for k,d in pooled.items()},
                gate_pass=bool(integrity and len(qualifying)>=2)),best_examples


def plot_r1(root,output,rows,summary,examples):
    output.mkdir(exist_ok=True)
    _,path,name,candidate=max(examples,key=lambda x:x[0])
    source=read(path/(name+'.json'))
    if candidate=='parent':
        candidate='rotate+15'
    with np.load(path/(name+'.npz')) as pack:
        base=pack['B_parent'][:120]
        alt=pack['B_'+candidate][:120]
    t=(np.arange(len(base))+1)/120.
    fig,axs=plt.subplots(2,1,figsize=(9.5,6.3),sharex=True,layout='constrained')
    for i,(lab,color) in enumerate(zip(('RL command','P target','Jerk reference','Actual velocity'),('#2563eb','#e38721','#46a06b','#312e81'))):
        axs[0].plot(t,base[:,i*3],label=lab,color=color)
        axs[1].plot(t,base[:,i*3+1],label=lab,color=color)
    for ax,xy in zip(axs,('World X velocity','World Y velocity')):
        ax.set_ylabel(xy+' (m/s)')
        ax.grid(alpha=.22)
    axs[0].legend(ncol=2,loc='best')
    axs[1].set_xlabel('Seconds after decision')
    fig.suptitle('Frozen parent at '+name)
    fig.savefig(output/'01_execution_chain.png',dpi=160);plt.close(fig)

    anchor=np.asarray(source['initial_position'])
    fig,ax=plt.subplots(figsize=(7.5,5),layout='constrained')
    for run,tag,color in ((base,'Parent','#253446'),(alt,f'Single substitution: {candidate}','#bc4a24')):
        local=run[:,12:15]-anchor
        ax.plot(local[:,0],local[:,1],label=tag,color=color,linewidth=2)
        ax.scatter(local[-1,0],local[-1,1],color=color)
    ax.scatter(0,0,color='#222',marker='x',label='Shared anchor')
    ax.set(xlabel='World X displacement (m)',ylabel='World Y displacement (m)',title='One-second physical trajectory · '+name)
    ax.grid(alpha=.25);ax.legend()
    fig.savefig(output/'02_candidate_trajectories.png',dpi=160);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True,layout='constrained')
    h=np.asarray(HORIZONS)/120.
    for i,proto in enumerate(('A','B')):
        ax=axs[i]
        for name in SCENES:
            values=summary['pooled'].get(f'dev/{proto}/{name}')
            if values:
                ax.plot(h,[values[str(hz)]['p95'] for hz in HORIZONS],
                        marker='o',label=name)
        ax.axhline(0,color='#555',linewidth=.8)
        ax.set(xlabel='Horizon (seconds)',title='Held command (A)' if proto=='A' else 'First decision replaced (B)')
        ax.grid(alpha=.22)
    axs[0].set_ylabel('Best-at-1s candidate progress gain, P95 (m)')
    axs[1].legend(ncol=2,fontsize=8)
    fig.suptitle('Development anchors · pooled within each scene')
    fig.savefig(output/'03_progress_by_horizon.png',dpi=160);plt.close(fig)


    c_axis=np.linspace(0.,.45,181)
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout='constrained')
    ax.plot(c_axis,np.clip((c_axis-.05)/.20,0,1),color='#34658d',linewidth=2.5)
    for x in (.05,.25):
        ax.axvline(x,color='#868686',linestyle=':')
    ax.set(xlabel='Parent pre-P vs post-P difference (m/s)',ylabel='Planned gate weight',
           title='R2 preregistered gate · design curve')
    ax.grid(alpha=.25)
    fig.savefig(output/'04_gate_design.png',dpi=160);plt.close(fig)

    parent=np.asarray(source['protocols']['B']['parent']['world'])
    replacement=np.asarray(source['protocols']['B'][candidate]['world'])
    delta=replacement-parent
    fig,ax=plt.subplots(figsize=(7.4,5.2),layout='constrained')
    for origin,v,label,color in ((np.zeros(3),parent,'Parent command','#314d6e'),
                                (parent,delta,'Candidate difference','#c47928'),
                                (np.zeros(3),replacement,'Legal candidate command','#459473')):
        ax.quiver(origin[0],origin[1],v[0],v[1],angles='xy',scale_units='xy',scale=1,color=color,label=label)
    ax.set(xlim=(-1,1),ylim=(-1,1),aspect='equal',xlabel='World X (m/s)',ylabel='World Y (m/s)',
           title='R1 command decomposition · no learned residual')
    ax.grid(alpha=.2);ax.legend(loc='upper right')
    fig.savefig(output/'05_candidate_command_vectors.png',dpi=160);plt.close(fig)

    sets=defaultdict(list)
    for _,_,data in rows:
        group='Cruise' if data['scene']=='cruise' else 'Problem fixtures'
        b=data['protocols']['B']
        origin=np.asarray(b['parent']['world'])
        for label,value in b.items():
            if label not in ('parent','brake'):
                sets[group].append(float(np.linalg.norm(np.asarray(value['world'])-origin)))
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    for label,vals in sets.items():
        ax.hist(vals,bins=np.linspace(0,.80,27),histtype='step',density=True,linewidth=2,label=label)
    ax.set(xlabel='Candidate minus parent (m/s)',ylabel='Density',
           title='R1 action differences · test candidates, no learned residual')
    ax.grid(alpha=.22);ax.legend()
    fig.savefig(output/'06_candidate_adjustment_distribution.png',dpi=160);plt.close(fig)


def summarize_mr(root,previous):
    base=read(previous/'m0/metrics.json')['frozen']
    result={'MR0':dict(success=40,intervention_rate=base['metrics']['PT/all']['projection']['over_threshold'],
                       longest_stall_s=base['low_motion_runs']['PT']['max'],paired_time_change=0.,
                       jerk_mean=float(np.mean([a['jerk_rms'] for a in base['episodes'] if a['mode']=='PT'])))}
    for name in ('MR1','MR2','MR3','MR4'):
        path=root/'M0-R'/name
        if not path.exists():
            continue
        nodes={p.stem:read(p) for p in path.glob('node_*.json')}
        validations={p.stem:read(p)['summary'] for p in path.glob('eval_*.json')}
        result[name]=dict(nodes=nodes,validations=validations,
                          status=read(path/'status.json') if (path/'status.json').exists() else None)
    return result


def plot_mr(output,result):
    groups={'MR0':result['MR0']}
    for label,v in result.items():
        if label=='MR0':
            continue
        for node,stat in sorted(v['validations'].items()):
            groups[f'{label} {int(node[-5:])//1000}k']=stat
    x=np.arange(len(groups))
    specs=(('success','Arrived (out of 40)',1.),('intervention_rate','P intervention (%)',100.),
           ('jerk_mean','Actual jerk RMS (m/s³)',1.),('paired_time_change','Paired arrival time change (%)',100.))
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,(key,title,scale) in zip(axs.flat,specs):
        ax.bar(x,[groups[n][key]*scale for n in groups],color=['#7b8791' if k=='MR0' else '#366f99' for k in groups])
        ax.set_xticks(x,list(groups),rotation=25)
        ax.set_title(title)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('FAR-N stability controls · fixed 40 maps')
    fig.savefig(output/'07_benchmark_groups.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
    for k,d in result.items():
        if k=='MR0' or not d['nodes']:
            continue
        n=sorted(d['nodes'].values(),key=lambda r:r['step'])
        ax.plot([r['step'] for r in n],[r['action_difference_mps_p95'] for r in n],marker='o',label=k)
    ax.set(xlabel='New interaction step',ylabel='Action drift from Parent, P95 (m/s)',title='Same-state action drift')
    ax.grid(alpha=.25);ax.legend()
    fig.savefig(output/'08_actor_stability.png',dpi=160);plt.close(fig)


def main(root,previous):
    anchors,collections=load_anchors(root,(('nominal','R1_motion_response'),('triggered','R1_conflict_supplement')))
    r1,examples=summarize_r1(anchors,collections)
    mr=summarize_mr(root,previous)
    figures=root/'reports'/'figures'
    plot_r1(root,figures,anchors,r1,examples)
    plot_mr(figures,mr)
    takeaway=root/'R1_takeover_3s'/'index.json'
    if takeaway.exists():
        rolled=read(takeaway)
        gain=defaultdict(list)
        totals=Counter(row['scene'] for row in rolled)
        repeats=defaultdict(int)
        for row in rolled:
            lengths=[x['gain_3s'] for k,x in row['candidates'].items() if k!='parent']
            if lengths:
                gain[row['scene']].append(max(lengths))
                repeats[row['scene']]+=int(any(x.get('safe_gain_3s',False) for x in row['candidates'].values()))
        axes=list(gain)
        r1['takeover_3s']=dict(anchors=len(rolled),by_scene={k:dict(anchors=totals[k],anchors_with_eligible_candidates=len(v),best_gain_m=max(v),
                               median_of_best_gain_m=median(v),safe_gain_anchors=repeats[k]) for k,v in gain.items()})
        fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
        bars=ax.bar(axes,[repeats[k] for k in axes],color='#3f7a83')
        ax.bar_label(bars,labels=[f"{repeats[k]}/{totals[k]}" for k in axes],padding=3)
        ax.set(ylim=(0,10),ylabel='Development anchors with safe gain',
               title='Three seconds after a single replacement · Parent takeover')
        ax.grid(axis='y',alpha=.2)
        fig.savefig(figures/'09_three_second_takeover.png',dpi=160);plt.close(fig)
    result=dict(M0_R=mr,R1=r1)
    (root/'reports'/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('development gate',r1['dev_positive_by_scene'],r1['gate_pass'],flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))

