"""Pair all recorded cases and render the before/after comparison."""

from collections import Counter
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import evaluate_cross_layer as cross
from run_patch import DIR, HERE, SUITES, TICKET, WORKERS, old_trace
from stage5_paths import write
from summarize_cross_layer import minimum_clearance, passed_opening, terminal
from uk_qp_layer import T


def rms(ss, n):
    return math.sqrt(ss/n) if n else None


def pre_archive(row, contact_rows):
    key=row["navigation"]["id"]
    if key in contact_rows:
        return contact_rows[key], "archived_verified_240Hz_contact_probe"
    cross.require(terminal(row)!="collision", f"Unverified archived contact: {key}")
    return row["execution"], "full_run_proxy_noncollision_archive"


def case_metrics(row, pre, mode):
    e=row["execution"]
    return dict(terminal=terminal(row), passed_opening=passed_opening(row), minimum_clearance_m=minimum_clearance(row),
                jerk_rms_mps3=rms(e["jerk_squared_sum"],e["jerk_samples"]),
                jerk_pre_contact_mps3=rms(pre["jerk_squared_sum"],pre["jerk_samples"]), pre_contact_source=mode,
                tracking_rmse_mps=rms(e["tracking_squared_sum"],e["tracking_samples"]),
                M_max=max(e["halfspaces"],default=0),solver_p99_ms=float(np.percentile(e["solver_wall_ms"],99)),
                solver_over_66_67_ms=int(np.count_nonzero(np.asarray(e["solver_wall_ms"]) > 1000*T)),fallbacks=e["fallback_count"])


def cohort(rows, pre):
    es=[r["execution"] for r in rows]
    timing=np.concatenate([e["solver_wall_ms"] for e in es])
    counts=Counter(map(terminal,rows))
    done=sum(counts[k] for k in ("success","collision","timeout"))
    clearance=[minimum_clearance(r) for r in rows if minimum_clearance(r) is not None]
    has_opening=any(passed_opening(r) is not None for r in rows)
    return dict(episodes=len(rows),arrival=counts["success"],collision=counts["collision"],timeout=counts["timeout"],
                out_of_bounds=sum(counts[k] for k in ("xy_bound","low_height_bound","high_height_bound")),other_terminal=len(rows)-done-
                sum(counts[k] for k in ("xy_bound","low_height_bound","high_height_bound")), terminal_counts=dict(counts),
                true_opening_passes=sum(passed_opening(r) is True for r in rows) if has_opening else None,
                minimum_clearance_p10_m=float(np.percentile(clearance,10)) if clearance else None,
                jerk_rms_mps3=rms(sum(x["jerk_squared_sum"] for x in es),sum(x["jerk_samples"] for x in es)),
                jerk_pre_contact_mps3=rms(sum(x["jerk_squared_sum"] for x in pre),sum(x["jerk_samples"] for x in pre)),
                tracking_rmse_mps=rms(sum(x["tracking_squared_sum"] for x in es),sum(x["tracking_samples"] for x in es)),
                M_max=max(max(x["halfspaces"],default=0) for x in es), solver_p99_ms=float(np.percentile(timing,99)),
                solver_over_66_67_ms=int(np.count_nonzero(timing>1000*T)), fallbacks=sum(e["fallback_count"] for e in es),
                decisions=sum(e["decisions"] for e in es))


def plot(document):
    scores=document["cohorts"]
    panels=(('arrival','Arrivals'),('collision','Collisions'),('timeout','Timeouts'),('true_opening_passes','True passes'),
            ('minimum_clearance_p10_m','Clearance P10 (m)'),('jerk_rms_mps3','Full jerk RMS (m/s³)'),
            ('jerk_pre_contact_mps3','Pre-contact jerk RMS (m/s³)'),('tracking_rmse_mps','Tracking RMSE (m/s)'),
            ('M_max','Max halfspaces'),('solver_p99_ms','QP wall P99 (ms)'))
    fig,axes=plt.subplots(2,5,figsize=(18,8.2),layout="constrained")
    x=np.arange(len(SUITES))
    for ax,(key,title) in zip(axes.ravel(),panels,strict=True):
        for i,(name,color) in enumerate((("unpatched","#526f8a"),("patched","#148071"))):
            values=np.asarray([scores[s][name][key] for s in SUITES],dtype=float)
            offset=(i-.5)*.38
            ax.bar(x+offset,values,width=.36,color=color,label=name.title())
            if key in ("arrival","collision","timeout","true_opening_passes"):
                for pos,val in zip(x+offset,values):
                    if np.isfinite(val):
                        ax.annotate(str(int(val)),(pos,val),xytext=(0,2),textcoords="offset points",ha="center",fontsize=7)
        if key=="jerk_rms_mps3": ax.set_yscale("log")
        ax.set(title=title,xticks=x,xticklabels=("D1","D2","D3","A Open","B"))
        ax.grid(axis="y",alpha=.18);ax.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("Vertical halfspace patch · 104 paired maps · T3 Diff UK-QP 240k",fontsize=18,weight="bold")
    folder=HERE / "plots";folder.mkdir(exist_ok=True)
    figure=folder / "fig_z_patch_comparison.png"
    temp=figure.with_suffix(".tmp")
    fig.savefig(temp,format="png",dpi=155,facecolor="#f8fafb")
    temp.replace(figure)
    plt.close(fig)


def report(tasks,bind):
    source= cross.read(DIR / "diag_summary.json")
    old_contact={}
    for row in source["collision_rows"]:
        trace=old_trace(row["suite"],row["scenario_id"])
        time=row["contact_physics_tick"]
        v=np.asarray([f["v_actual"] for f in trace["frames"] if f["physics_tick"]<time]).reshape(-1,3)
        old_contact[row["scenario_id"]]=cross.scalar_motion(v,trace["initial_velocity"])
    cohorts={s:{"unpatched":[],"patched":[]} for s in (*SUITES,"all")}
    metadata={s:{"unpatched":[],"patched":[]} for s in cohorts}
    records=[];original=[];new_collision=[];new_timeout=[];opening_losses=[]
    for suite,case,before,path,_ in tasks:
        key=case["id"]
        after=cross.load_episode(path,bind,key)
        pre,mode=pre_archive(before,old_contact)
        old,new=case_metrics(before,pre,mode),case_metrics(after,after["pre_contact"],"observed_240Hz_contact_probe")
        for name,row,motion in (("unpatched",before,pre),("patched",after,after["pre_contact"])):
            for s in (suite,"all"):
                cohorts[s][name].append(row);metadata[s][name].append(motion)
        line=dict(suite=suite,scenario_id=key,patched_z_active_frames=after["vertical"]["frames_with_rows"],
                  patched_z_rows=after["vertical"]["vertical_rows"],patched_rows_dropped=after["vertical"]["rows_dropped"],
                  **{f"{arm}_{k}":v for arm, metrics in (("unpatched",old),("patched",new)) for k,v in metrics.items()})
        records.append(line)
        state=dict(suite=suite,scenario_id=key,unpatched_terminal=old["terminal"],patched_terminal=new["terminal"],
                   unpatched_opening_passed=old["passed_opening"],patched_opening_passed=new["passed_opening"])
        if old["terminal"]=="collision":original.append(state)
        if old["terminal"]!="collision" and new["terminal"]=="collision":new_collision.append(state)
        if old["terminal"]!="timeout" and new["terminal"]=="timeout":new_timeout.append(state)
        if old["passed_opening"] is True and new["passed_opening"] is False:opening_losses.append(state)
    statistics={s:{k:cohort(val,metadata[s][k]) for k,val in group.items()} for s,group in cohorts.items()}
    document=dict(ticket=TICKET,status="complete",workers=WORKERS,cuda_visible_devices="",training_steps=0,
                  pair_count=len(records),solver_time_limit_ms=1000*T,retries=0,cohorts=statistics,
                  original_collision_cases=original,new_collisions=new_collision,new_timeouts=new_timeout,
                  opening_losses=opening_losses,baseline_pre_contact_proxy_cases=len(records)-len(old_contact),
                  methodology=dict(unpatched="Read only from Tier 1. The eleven original collisions use their archived high-rate contact replays. Other archived episodes use full Jerk as a pre-contact proxy because no intra-episode contact signal was recorded.",
                                   timing="Native QP assembly/solve/validation elapsed time, matching Tier 1. Different host sessions, so timing is descriptive."))
    dest=HERE / "paired_104_cases.csv"
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    tmp.replace(dest)
    plot(document)
    write(HERE / "z_patch_summary.json",document)
