"""Generate figures from frozen, separate development and confirmation groups."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def get(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


root=Path(sys.argv[1])
s=get(root/'reports/summary.json')
output=root/'reports/figures'
output.mkdir(exist_ok=True)

fig,ax=plt.subplots(figsize=(8.8,5),layout='constrained')
for kind,label,colour in [('fixed','Fixed candidate velocity','#275d86'),('relative','Repeated relative adjustment','#ac452a'),
                          ('sham','Hold parent command','#657869')]:
    k=[0,1,3,5,8,15]
    vals=[s['development'][f'{kind}/{i}']['overall'] for i in k]
    ax.plot(k,[100*v['median'] for v in vals],marker='o',label=label,color=colour)
    lo,hi=np.array([v['median_interval'] for v in vals]).T*100
    ax.fill_between(k,lo,hi,color=colour,alpha=.13)
ax.axhline(0,color='#555',linewidth=.8)
ax.axhline(6,color='#555',linewidth=.8,linestyle=':')
ax.set(xticks=k,xlabel='Adjusted upper-loop decisions (15 Hz)',ylabel='Paired 3-second progress gain (cm)',
       title='Development · same adjustment operator at each duration')
ax.grid(alpha=.2);ax.legend()
fig.savefig(output/'01_duration_curve.png',dpi=160);plt.close(fig)

primary=s['primary_name']
one=s['one_shot_name']
options=[(primary,'Locked primary'),(one,'Locked one-shot')]
if primary==one:
    options=options[:1]
scenes=['side_single','side_multi','narrow','front','cruise']
labels=['Side / one','Side / multiple','Narrow','Front','Cruise']
fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
x=np.arange(len(labels))
for i,(identifier,label) in enumerate(options):
    u= [s['confirmation'][identifier]['scenes'][g] for g in scenes]
    drift=(i-(len(options)-1)/2)*.33
    axs[0].bar(x+drift,[100*z['median'] for z in u],width=.30,label=label)
    axs[1].bar(x+drift,[100*z['wins']/z['n'] for z in u],width=.30,label=label)
for ax in axs:
    ax.set_xticks(x,labels,rotation=25)
    ax.grid(axis='y',alpha=.18)
axs[0].set(ylabel='Median 3-second gain (cm)',title='Paired progress')
axs[1].set(ylabel='Safe win rate (%)',title='At least 6 cm gain')
axs[1].legend()
fig.suptitle('Independent confirmation geometries')
fig.savefig(output/'02_confirmation.png',dpi=160);plt.close(fig)

r=s['confirmation_anchors'][primary]
target=[x for x in r if x['scene'] in ('side_single','side_multi','narrow')]
chosen=[max(target,key=lambda a:a['gain']),min(target,key=lambda a:a['gain'])]
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,meta in zip(axs,chosen):
    with np.load(root/'confirmation'/(meta['name']+'.npz')) as z:
        for k,name,color in [('parent_parent_0','Parent','#244b69'),(primary,'Locked adjustment','#c36335')]:
            t=z[k][:,12:15]
            ax.plot(t[:,0],t[:,1],color=color,label=name,linewidth=2)
            ax.scatter(t[-1,0],t[-1,1],color=color)
    anchor=get(root/'confirmation'/(meta['name']+'.json'))['anchor']
    for ox,oy,radius in anchor['obstacles']:
        ax.add_patch(plt.Circle((ox,oy),radius,color='#78877f',alpha=.35))
    ax.set(xlabel='World X (m)',ylabel='World Y (m)',title=f"{meta['name']} · {100*meta['gain']:+.1f} cm")
    ax.set_aspect('equal',adjustable='datalim')
    ax.grid(alpha=.18)
axs[0].legend()
fig.suptitle('Three-second physical traces · best and worst paired confirmation cases')
fig.savefig(output/'03_confirmation_traces.png',dpi=160);plt.close(fig)

fig,ax=plt.subplots(figsize=(8.7,4.7),layout='constrained')
plot_options=[(primary,'Locked primary','#245d84'),(s['matched_single_name'],'Same operator, 1 decision','#d6823b'),
              (s['long15_name'],'Same operator, 15 decisions','#50775a')]
seen=set()
for identifier,label,color in plot_options:
    if identifier in seen:
        continue
    seen.add(identifier)
    maps=[x for x in s['confirmation_anchors'][identifier] if x['scene'] in ('side_single','side_multi','narrow')]
    times=[24,60,120,240,360]
    gains=[]
    for t in times:
        data=[]
        for x in maps:
            run=get(root/'confirmation'/(x['name']+'.json'))['runs']
            data.append(run[identifier]['metrics'][str(t)]['progress']-run['parent_parent_0']['metrics'][str(t)]['progress'])
        gains.append(100*np.median(data))
    ax.plot(np.asarray(times)/120,gains,label=label,marker='o',color=color)
ax.axhline(0,color='#555',linewidth=.8)
ax.set(xlabel='Seconds since adjustment started',ylabel='Median paired progress gain (cm)',
       title='Confirmation · gain across common observation horizons')
ax.grid(alpha=.2);ax.legend()
fig.savefig(output/'04_evaluation_horizons.png',dpi=160);plt.close(fig)

