from pathlib import Path
path=Path('outputs/FAR_N/reproduce/report_data.py')
s=path.read_text()
s=s.replace("labels_by_candidate=Counter()))","labels_by_candidate=Counter(),followed_3s=0,exposure_ticks=0,interventions=0))\n    pooled=defaultdict(lambda: {str(h):[] for h in HORIZONS})")
s=s.replace("        if a['teacher']:\n            g['labels_by_candidate'][a['teacher']]+=1","""        if a['teacher']:
            g['labels_by_candidate'][a['teacher']]+=1
        for p in ('A','B'):
            for entry in a['protocols'][p].values():
                data=entry['long'] if 'long' in entry else entry['times']['120']
                g['exposure_ticks']+=data['ticks']
                g['interventions']+=data['intervention_events']
                g['followed_3s']+=int('long' in entry)
""")
s=s.replace("                g[proto+'_gain'][str(h)].append(r[name]['times'][str(h)]['progress']-base[str(h)]['progress'])",
"""                value=r[name]['times'][str(h)]['progress']-base[str(h)]['progress']
                g[proto+'_gain'][str(h)].append(value)
                pooled[f"{a['split']}/{proto}/{a['scene']}"][str(h)].append(value)""")
s=s.replace("        for proto in ('A','B'):\n            for h,v in g[proto+'_gain'].items():","""        g['flight_time_s']=g['exposure_ticks']/120
        g['interventions_per_flight_s']=g['interventions']/g['flight_time_s']
        for proto in ('A','B'):
            for h,v in g[proto+'_gain'].items():""")
s=s.replace("                gate_pass=bool(integrity and len(qualifying)>=2)),best_examples",
"""                pooled={k:{h:dict(n=len(v),median=median(v),p95=float(np.percentile(v,95)),max=max(v)) for h,v in d.items()}
                        for k,d in pooled.items()},
                gate_pass=bool(integrity and len(qualifying)>=2)),best_examples""")
s=s.replace("            values=[v for k,v in summary['groups'].items() if k.endswith('/dev/'+name)]\n            if values:\n                ax.plot(h,[max(r[proto+'_gain'][str(hz)]['p95'] for r in values) for hz in HORIZONS],",
"""            values=summary['pooled'].get(f'dev/{proto}/{name}')
            if values:
                ax.plot(h,[values[str(hz)]['p95'] for hz in HORIZONS],""")
s=s.replace("Development anchors · largest batch P95 shown for each scene","Development anchors · pooled within each scene")
s=s.replace("\ndef summarize_mr(root,previous):", """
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


def summarize_mr(root,previous):""")
path.write_text(s)

