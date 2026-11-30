from pathlib import Path
file=Path('outputs/FAR_N/reproduce/report_data.py')
s=file.read_text(encoding='utf-8')
s=s.replace("""        r1['takeover_3s']=dict(anchors=len(rolled),by_scene={k:dict(anchors=len(v),best_gain_m=max(v),
                               median_of_best_gain_m=median(v),safe_gain_anchors=repeats[k]) for k,v in gain.items()})""",
"""        axes=list(gain)
        r1['takeover_3s']=dict(anchors=len(rolled),by_scene={k:dict(anchors=len(v),best_gain_m=max(v),
                               median_of_best_gain_m=median(v),safe_gain_anchors=repeats[k]) for k,v in gain.items()})
        fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
        bars=ax.bar(axes,[repeats[k] for k in axes],color='#3f7a83')
        ax.bar_label(bars,labels=[f"{repeats[k]}/{len(gain[k])}" for k in axes],padding=3)
        ax.set(ylim=(0,10),ylabel='Development anchors with safe gain',
               title='Three seconds after a single replacement · Parent takeover')
        ax.grid(axis='y',alpha=.2)
        fig.savefig(figures/'09_three_second_takeover.png',dpi=160);plt.close(fig)""")
file.write_text(s,encoding='utf-8',newline='\n')

