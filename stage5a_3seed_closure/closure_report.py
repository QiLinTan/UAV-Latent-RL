"""Seed44 milestone and pooled Seed43/44/45 closure report."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import evaluate_cross_layer as cross
from closure_eval import ARMS, BLACKBOX, DIFF, HERE, LABELS, NODES, ROOT, T5, run_folder
from diagnostic_report import md_table
from eval_stage5a import fixed_id, reference_row
from report_t5 import summarize
from resume_tier2 import diagnostic_binding
from seed43_coverage import DESTINATION as SEED43_NATIVE_COVERAGE, T5_TRAJECTORIES, ensure_coverage, ensure_t5_coverage
from stage5_paths import run_folder as frozen_t3_folder, sha
from summarize_cross_layer import pair_rollouts, terminal
from t5_wiring import RUN as FROZEN_T5
from wiring_environment import read, write


REFS=("T5-ZeroShot-Lat","T3-ZeroShot-Lat","T5-Direct","T3-Direct")
SHORT={T5:"T5-Diff",DIFF:"T3-Diff",BLACKBOX:"T3-Blackbox"}
SEEDS=(43,44,45)
SUITES=("A_forest","A_aperture","B","C","D1","D2","D3","D4")


def frozen_root(arm):
    return FROZEN_T5 if arm==T5 else frozen_t3_folder(arm)


def episodes(folder):
    if not folder.is_dir():
        return []
    return [cross.load_episode(p) for p in sorted(folder.glob("*.json.gz"))]


def pick(rows,suite):
    return rows if suite=="ALL" else [row for row in rows if row["suite"]==suite]


def paths_for(arm,seed,node,mode,suite):
    if seed!=43:
        return run_folder(arm,seed)/"evaluation"/LABELS[arm]/f"{node:06d}"/mode/suite
    if arm!=T5 and node==240000 and suite!="fixed80":
        return HERE/"seed43_backfill"/LABELS[arm]/"240000"/mode/suite
    if arm!=T5 and mode=="native":
        return SEED43_NATIVE_COVERAGE/LABELS[arm]/f"{node:06d}"/mode/suite
    if arm==T5:
        return ROOT/"stage5a_t5_synergy/shards"/str(node)/suite if suite=="fixed80" else (
            T5_TRAJECTORIES/LABELS[arm]/f"{node:06d}"/mode/suite)
    raise ValueError(f"Unexpected learned evaluation combination {arm}/{seed}/{node}/{mode}/{suite}")


def direct_abc(model,seed,node,fixed):
    tag="t3" if model.startswith("T3") else "dynamic"
    source=cross.T4 if tag=="t3" else cross.T5
    folder="standard_results" if fixed else "heldout_results"
    path=source/f"{folder}/{tag}_{seed}_{node}.json"
    if not path.exists():
        return []
    doc=read(path)
    rows=[]
    for raw in doc["rows"]:
        suite="fixed80" if fixed else raw["suite"]
        nav={**raw,"id":fixed_id(raw["stage"],raw["case"])} if fixed else raw
        rows.append(reference_row(model,node,node,suite,dict(seed=seed,navigation=nav,execution=None,
                                                              modulation=None,pre_contact=None)))
    return rows


def refs_for(arm,seed,node,mode,fixed):
    if mode=="zpatch":
        return []
    if arm.endswith("ZeroShot-Lat"):
        if fixed or node!=240000:
            return []
        family=arm[:2]
        rows=[]
        for suite, cases in cross.CASES.items():
            binding=diagnostic_binding(family,seed,cross.LAT,suite)
            folder=cross.episode_path(family,seed,cross.LAT,suite,cases[0]).parent
            rows.extend(reference_row(arm,node,node,suite,cross.load_episode(folder/f"{c['id']}.json.gz",binding,c["id"]))
                        for c in cases)
        return rows
    out=direct_abc(arm,seed,node,fixed)
    if fixed or not out:
        return out
    droot=(cross.D/"results_verified" if arm.startswith("T3") else cross.T5/"suite_d_results")
    tag="t3" if arm.startswith("T3") else "dynamic"
    directory=droot/f"{tag}_{seed}_{node}"
    for suite in ("D1","D2","D3","D4"):
        for case in cross.CASES[suite]:
            path=directory/f"{case['id']}.json"
            if not path.exists():
                continue
            nav=read(path)
            with gzip.open(directory/nav["trace"],"rt") as stream:
                trace=json.load(stream)
            v=np.asarray(trace["velocity_mps"])
            execution=cross.scalar_motion(v[1:],v[0])
            out.append(reference_row(arm,node,node,suite,dict(seed=seed,navigation=nav,execution=execution,
                                                            modulation=None,pre_contact=None)))
    return out


def cohort(arm,seed,node,mode,fixed):
    if arm in REFS:
        return refs_for(arm,seed,node,mode,fixed)
    suites=("fixed80",) if fixed else SUITES
    return [row for suite in suites for row in episodes(paths_for(arm,seed,node,mode,suite))]


def stats(rows):
    result=summarize(rows)
    ex=[r["execution"] or {} for r in rows]
    measured_bias=[r["bias"] for r in rows if r.get("bias") is not None]
    result.update(
        full_decision_over_66_67_ms=sum(sum(v>66.67 for v in e["full_decision_ms"]) for e in ex)
        if all("full_decision_ms" in e for e in ex) else None,
        max_time_count=sum(e["solver_statuses"].get("MaxTime",0) for e in ex)
        if all("solver_statuses" in e for e in ex) else None,
        template_resets=sum(len(e["template_resets"]) for e in ex)
        if all("template_resets" in e for e in ex) else None)
    if measured_bias:
        buckets=Counter((r.get("xy") or {}).get("bucket") for r in measured_bias)
        routes=Counter(r.get("wall_route") for r in measured_bias)
        result.update(xy1_episodes=buckets["XY-1"],xy2_episodes=buckets["XY-2"],xy3_episodes=buckets["XY-3"],
                      xy_unclassified_episodes=buckets["unclassified"],pos_y_outer_episodes=routes["+Y_outer"],
                      neg_y_outer_episodes=routes["-Y_outer"],wall_route_coverage=sum(r.get("wall_route") is not None
                                                                                  for r in measured_bias))
    return {key:v for key,v in result.items() if not isinstance(v,dict)}


def training(arm, seed):
    root=frozen_root(arm) if seed==43 else run_folder(arm,seed)
    rows=[json.loads(line) for line in (root/"training_telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    cross.require([row["step"] for row in rows]==list(range(2000,240001,2000)),"Incomplete telemetry")
    return read(root/"completed.json"),rows


def course(rows):
    unlock={}
    for row in rows:
        for event in row["promotions"]:
            for i,name in enumerate(("Level","Stage")):
                if event["after"][i] != event["before"][i]:
                    unlock[name+str(event["after"][i])]=event["step"]
    return unlock


def f(value, precision=3):
    if value is None:
        return "—"
    return f"{value:.{precision}f}" if isinstance(value,(float,np.floating)) else str(value)


def moment(values,precision=3):
    selected=[v for v in values if v is not None]
    if len(selected)!=len(SEEDS):
        return f"—（{len(selected)}/3）"
    return f"{mean(selected):.{precision}f} ± {stdev(selected):.{precision}f}"


def milestone():
    lines=["# Batch 1A · Seed44", "", "| 模型 | Level 1–4 / Stage 1–3 | fixed80 80/120/160/200/240k | 240k 原生到/碰/超/XY | ±Z 到/碰/超/XY | XY-2 原生 | 回退 |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm in (T5,DIFF):
        done,rows=training(arm,44)
        unlock=course(rows)
        counts=[sum(terminal(r)=="success" for r in cohort(arm,44,node,"native",True)) for node in NODES]
        pair=[cohort(arm,44,240000,mode,False) for mode in ("native","zpatch")]
        totals=["/".join(str(sum(terminal(r)==key for r in data)) for key in ("success","collision","timeout","xy_bound"))
                for data in pair]
        xy=sum((r.get("bias",{}).get("xy") or {}).get("bucket")=="XY-2" for r in pair[0])
        falls=done["solver_fallback"]+sum(r["execution"]["fallback_count"] for data in pair for r in data)
        nodes=[unlock.get(f"{prefix}{i}","—") for prefix,n in (("Level",4),("Stage",3)) for i in range(1,n+1)]
        lines.append(f"| {SHORT[arm]} | {' / '.join(map(str,nodes))} | {' / '.join(map(str,counts))} | "
                     f"{totals[0]} | {totals[1]} | {xy} | {falls} |")
    (HERE/"batch1a_seed44_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)


def write_csv(rows):
    path=HERE/"stage5a_3seed_master.csv"
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.with_suffix(".tmp").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    with path.open(encoding="utf-8-sig",newline="") as stream:
        actual=list(csv.DictReader(stream))
    assert len(actual)==len(rows)==len({(r["model"],r["record"],str(r["seed"]),r["dataset"],r["mode"],
                                         str(r["step"]),r["suite"]) for r in rows})


def tables(all_stats, training_rows, bias, ablation):
    def get(arm,seed,node,mode,suite="ALL",dataset="sealed224"):
        return all_stats.get((arm,seed,dataset,node,mode,suite),{})
    def vals(arm,key,node=240000,mode="native",suite="ALL",dataset="sealed224"):
        return [get(arm,seed,node,mode,suite,dataset).get(key) for seed in SEEDS]
    def total(arm,key,mode="native",suite="ALL"):
        items=vals(arm,key,mode=mode,suite=suite)
        return sum(items) if all(v is not None for v in items) else "—"
    lines=["# Stage 5A · Seed43/44/45 封账","",
           "T5 纯制动项采用 Seed43 的 0.3885208556164234 m。固定的 0.0784 s 延迟项处理决策与推理延迟。"
           "新评估均为 9 worker 纯 CPU。历史 Direct、ZeroShot 按只读档案纳入，缺失指标留空并标注覆盖率。","",
           "## 表 1 · 样本效率与课程","",
           "解锁步数和节点到达率报告逐种子样本均值 ± 样本标准差。课程未解锁的种子用覆盖数标记。",""]
    unlock_names=("Level1","Level2","Level3","Level4","Stage1","Stage2","Stage3")
    lines+=md_table(["模型",*unlock_names,*[f"{n//1000}k 到达率 %" for n in NODES],"240k 净空 P10 m","240k Jerk RMS"],
        [[SHORT[arm],*[moment([course(training_rows[arm,s][1]).get(key) for s in SEEDS],0) for key in unlock_names],
          *[moment([100*r for r in vals(arm,"arrival_rate",node=node,dataset="fixed80")],1) for node in NODES],
          moment(vals(arm,"minimum_clearance_p10_m",dataset="fixed80")),moment(vals(arm,"jerk_full",dataset="fixed80"))]
         for arm in ARMS])
    early=[sum(vals(arm,"arrivals",node=80000,dataset="fixed80")) for arm in (T5,DIFF,BLACKBOX)]
    lines+=["",f"80k 固定森林的到达数依次为 T5-Diff {early[0]}/240、T3-Diff {early[1]}/240、T3-Blackbox {early[2]}/240。"
            "这是本批三颗种子的早期样本效率对照。误差使用样本标准差。"]
    lines+=["","## 表 2 · 240k 封存 224 原生主表","",
            "到达与失败计数按三颗种子合计。连续指标为种子均值 ± 样本标准差。历史 Jerk 资料缺失时显示已覆盖回合数。",""]
    def jerk(arm,field):
        coverage=total(arm,field+"_coverage")
        return f"{moment(vals(arm,field))}（{coverage}/672）"
    lines+=md_table(["模型","到达","碰撞","超时","XY","A 真穿","D2 真穿","D3 到达","D4 到达","E03",
                    "净空 P10","全段 Jerk","首触前 Jerk","求解 P99 ms"],
        [[SHORT.get(arm,arm),*[total(arm,key) for key in ("arrivals","collisions","timeouts","xy_exits")],
          total(arm,"true_openings",suite="A_aperture"),total(arm,"true_openings",suite="D2"),
          total(arm,"arrivals",suite="D3"),total(arm,"arrivals",suite="D4"),
          moment(vals(arm,"e03_stall_window_fraction")),moment(vals(arm,"minimum_clearance_p10_m")),
          jerk(arm,"jerk_full"),jerk(arm,"jerk_pre_contact"),moment(vals(arm,"solver_wall_ms_p99"))]
         for arm in (*ARMS,*REFS)])
    lines+=["","## 表 3 · 240k ±Z 扩展表","",
            "各格为 3 种子到达 / 碰撞计数，箭头左侧为原生，右侧为 ±Z。",""]
    lines+=md_table(["模型","ALL",*SUITES],[
        [SHORT[arm],*[f"{total(arm,'arrivals',suite=suite)}/{total(arm,'collisions',suite=suite)} → "
                      f"{total(arm,'arrivals','zpatch',suite)}/{total(arm,'collisions','zpatch',suite)}"
                      for suite in ("ALL",*SUITES)]]
        for arm in ARMS])
    lines+=["","A/B/C 的回归以同种子、同地图的逐局翻转核验。",""]
    lines+=md_table(["模型","套件","原到达→失败","原失败→到达","新增碰撞","消除碰撞","新增真穿","失去真穿"],[
        [SHORT[arm],suite,*[sum(ablation[arm,seed,suite][field] for seed in SEEDS)
                           for field in ("lost_arrival","gained_arrival","new_collision","resolved_collision",
                                         "gained_opening","lost_opening")]]
        for arm in ARMS for suite in ("A_forest","A_aperture","B","C")])
    lines+=["",f"T5-Diff 与 T3-Diff 原生均到达 {total(T5,'arrivals')}/672。加 ±Z 后，T5-Diff 的 D4 碰撞从 "
            f"{total(T5,'collisions',suite='D4')} 降至 {total(T5,'collisions','zpatch',suite='D4')}，到达从 "
            f"{total(T5,'arrivals',suite='D4')} 增至 {total(T5,'arrivals','zpatch',suite='D4')}/60，仍有 "
            f"{total(T5,'timeouts','zpatch',suite='D4')} 局超时。T3-Blackbox 的 D4 到达在两种口径下均为 "
            f"{total(BLACKBOX,'arrivals',suite='D4')}/60。"]
    lines+=["","## 表 4 · XY 过冲与墙外绕行","",
            "绕墙比例以左右外缘绕行合计为分母。高度差采用每局距离目标最近的采样点。",""]
    b_rows=[]
    for (arm,seed,suite),values in bias.items():
        counts=Counter((r.get("xy") or {}).get("bucket") for r in values)
        heights=[r["xy"]["closest_dz_m"] for r in values if (r.get("xy") or {}).get("bucket")=="XY-2"]
        routes=Counter(r.get("wall_route") for r in values)
        total_outer=routes["+Y_outer"]+routes["-Y_outer"]
        b_rows.append([SHORT[arm],seed,suite,*[counts["XY-"+str(i)] for i in range(1,4)],counts["unclassified"],
                      f(mean(heights) if heights else None),routes["+Y_outer"],routes["-Y_outer"],
                      f(routes["-Y_outer"]/total_outer if total_outer else None)])
    lines+=md_table(["模型","种子","套件","XY-1","XY-2","XY-3","未分类","过球高度差 m","+Y","−Y","−Y 绕行比例"],b_rows)
    signs=[]
    for seed in SEEDS:
        tally=Counter(r.get("wall_route") for suite in ("A_aperture","D2") for r in bias[T5,seed,suite])
        signs.append((tally["+Y_outer"],tally["-Y_outer"]))
    if all(neg>pos for pos,neg in signs):
        verdict="三颗 T5 种子均以 −Y 绕行为多，支持本批种子的方向共性。"
    elif any(neg>pos for pos,neg in signs) and any(pos>neg for pos,neg in signs):
        verdict="发生外缘绕行的种子呈相反方向。Seed43 的 −Y 偏置在本批种子中未复现为共性。"
    elif all(pos+neg>0 for pos,neg in signs):
        verdict="三颗 T5 种子未形成一致的 −Y 多数，Seed43 的方向结论在本批种子中没有复现为共性。"
    else:
        verdict="至少一颗种子没有发生左右外缘绕行，本批样本无法核验三颗种子同向。"
    xy_totals=[sum((r.get("xy") or {}).get("bucket")=="XY-2"
                   for suite in ("A_aperture","B","D1","D2") for r in bias[T5,seed,suite]) for seed in SEEDS]
    counts=" / ".join(map(str,xy_totals))
    directions="、".join(f"Seed{seed} {pos}/{neg}" for seed,(pos,neg) in zip(SEEDS,signs,strict=True))
    lines+=["",f"T5 的 XY-2 按 Seed43/44/45 计数为 {counts}。A 开口与 D2 的 +Y/−Y 绕行合计为 {directions}。",
            verdict,"图 3 的各种子残差均来自 120 Hz 物理轨迹。",
            "","## 表 5 · 数值可靠性与复现审计",""]
    reliability=[]
    for arm in ARMS:
        for seed in SEEDS:
            done,_=training_rows[arm,seed]
            row=[SHORT[arm],seed,done["transitions"],done.get("cpu_qp_fallbacks",done.get("solver_fallback")),
                 done.get("template_resets"),done.get("cpu_solver_retries"),"—",done.get("nan_count"),done.get("inf_count")]
            for mode in ("native","zpatch"):
                nodes=[get(arm,seed,240000,mode)]
                if mode=="native":
                    nodes.extend([get(arm,seed,200000,mode),
                                  *(get(arm,seed,node,mode,dataset="fixed80") for node in NODES)])
                metrics=("decisions","solver_fallback_count","max_time_count","full_decision_over_66_67_ms",
                         "numerical_anomalies","template_resets")
                row.append(" / ".join(f(sum(e[k] for e in nodes) if all(e.get(k) is not None for e in nodes) else None)
                                      for k in metrics))
            reliability.append([f(value) for value in row])
    lines+=md_table(["模型","种子","训练决策","训练回退","训练清理","训练 MaxTime 重试","训练超 66.67 ms","NaN","Inf",
                     "原生 848 局决策/回退/MaxTime/超 66.67 ms/异常/清理","±Z 224 局决策/回退/MaxTime/超 66.67 ms/异常/清理"],reliability)
    lines+=["","SHA256 清单包含每组五个里程碑文件及其解压后校验值。Seed43 采用冻结原文件。"
            "Seed43 历史口径中未录到的清理计数保持缺失。训练日志记录每窗口耗时与 MaxTime 重试，只有评估记录逐决策超时计数。",""]
    return lines


def plots(all_stats, training_rows, bias):
    colors={T5:"#14796b",DIFF:"#376ea6",BLACKBOX:"#906545"}
    def values(arm,key,suite="ALL",mode="native",dataset="sealed224",step=240000):
        return np.array([all_stats[arm,seed,dataset,step,mode,suite][key] for seed in SEEDS],dtype=float)
    fig,axes=plt.subplots(3,2,figsize=(13,10),layout="constrained")
    for arm,color in colors.items():
        name=SHORT[arm]
        data=[training_rows[arm,s][1] for s in SEEDS]
        x=np.array([r["step"] for r in data[0]])/1000
        for ax,key,label in zip(axes.flat[:3],("critic_loss","actor_saturation","behavior_conflict"),
                                ("Twin critic loss","Actor saturation","Intent–execution conflict")):
            a=np.array([[r.get(key,np.nan) for r in points] for points in data],dtype=float)
            avg=np.mean(a,axis=0); sd=np.std(a,axis=0,ddof=1)
            ax.plot(x,avg,color=color,label=name)
            ax.fill_between(x,avg-sd,avg+sd,alpha=.13,color=color)
            ax.set(title=label,xlabel="Transitions (k)")
        ax=axes.flat[3]
        average=[]
        spread=[]
        for step in NODES:
            vec=values(arm,"arrival_rate",dataset="fixed80",step=step)*100
            average.append(vec.mean()); spread.append(vec.std(ddof=1))
        z=np.array(NODES)/1000
        average=np.asarray(average)
        spread=np.asarray(spread)
        ax.plot(z,average,marker="o",lw=1.5,color=color,label=name)
        ax.fill_between(z,np.clip(average-spread,0,100),np.clip(average+spread,0,100),alpha=.13,color=color)
        ax.set(title="Fixed forest · mean ± SD",ylabel="Arrival (%)",xlabel="Transitions (k)")
        for ax,prefix,n in ((axes.flat[4],"Level",4),(axes.flat[5],"Stage",3)):
            for seed,(mark,offset) in zip(SEEDS,(("o",-.1),("s",0),("^",.1))):
                un=course(training_rows[arm,seed][1])
                xx=[k for k in range(1,n+1) if prefix+str(k) in un]
                yy=[un[prefix+str(k)]/1000 for k in xx]
                ax.scatter([k+offset for k in xx],yy,marker=mark,color=color,s=28)
            ax.set(title=f"{prefix} unlocks",xlabel=prefix,ylabel="Transitions (k)",xticks=list(range(1,n+1)))
    for i,ax in enumerate(axes.flat):
        ax.grid(axis="y",alpha=.22)
        if i<4:
            ax.legend(fontsize=8)
        else:
            ax.legend(handles=[Line2D([],[],color=color,lw=2,label=SHORT[arm]) for arm,color in colors.items()]
                      +[Line2D([],[],color="#425362",linestyle="none",marker=mark,label=f"Seed {seed}")
                        for seed,mark in zip(SEEDS,("o","s","^"),strict=True)],fontsize=7,ncol=2)
    fig.suptitle("Stage 5A · Training and fixed forest across three seeds",fontsize=16,weight="bold")
    fig.savefig(HERE/"fig1_3seed_training_and_fixed80.jpg",dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(15,9),layout="constrained")
    suites=("ALL",*SUITES)
    x=np.arange(len(suites))
    for ax,key in zip(axes,("arrival_rate","collision_rate")):
        for i,(arm,color) in enumerate(colors.items()):
            for j,mode in enumerate(("native","zpatch")):
                samples=[values(arm,key,suite,mode)*100 for suite in suites]
                average=np.asarray([v.mean() for v in samples])
                spread=np.asarray([v.std(ddof=1) for v in samples])
                bounds=[np.minimum(spread,average),np.minimum(spread,100-average)]
                ax.bar(x+(2*i+j-2.5)*.135,average,.128,
                       yerr=bounds,capsize=2,error_kw=dict(elinewidth=.8),facecolor=color if j==0 else "white",
                       hatch=None if j==0 else "///",edgecolor=color,
                       label=SHORT[arm]+(" native" if j==0 else " ±Z"))
        ax.set(xticks=x,xticklabels=("All","A forest","A aperture",*suites[3:]),ylim=(0,102),
               ylabel="Arrival (%)" if key=="arrival_rate" else "Collision (%)")
        ax.grid(axis="y",alpha=.22)
    axes[1].legend(loc="upper left",ncol=3,fontsize=8)
    fig.suptitle("Sealed 224 · Native and vertical-halfspace evaluation\nMean ± SD across three seeds (error bars clipped to 0–100%)",
                 fontsize=16,weight="bold")
    fig.savefig(HERE/"fig2_3seed_sealed224_native_vs_zpatch.jpg",dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout="constrained")
    objectives=[]
    for arm,color in colors.items():
        for mode,symbol in (("native","o"),("zpatch","^")):
            jerk=values(arm,"jerk_pre_contact",mode=mode)
            arrival=values(arm,"arrival_rate",mode=mode)
            collision=values(arm,"collision_rate",mode=mode)
            objectives.extend(zip(jerk,1-arrival,collision))
            for ax,key in zip(axes[:,0],("arrival_rate","collision_rate")):
                ax.scatter(jerk, values(arm,key,mode=mode)*100,c=color,marker=symbol,s=36,
                           label=f"{SHORT[arm]} {'±Z' if mode=='zpatch' else 'native'}")
                ax.set(xlabel="Pre-contact Jerk RMS (m/s³)",ylabel="Arrival (%)" if key=="arrival_rate" else "Collision (%)")
    tradeoffs=np.array(objectives)
    front=np.array([p for p in tradeoffs if np.isfinite(p).all() and not np.any(
        np.all(tradeoffs<=p,axis=1) & np.any(tradeoffs<p,axis=1))])
    if len(front):
        axes[0,0].scatter(front[:,0],100*(1-front[:,1]),s=95,facecolors="none",edgecolors="#263745",
                          linewidths=.9,label="3-objective nondominated")
        axes[1,0].scatter(front[:,0],100*front[:,2],s=95,facecolors="none",edgecolors="#263745",linewidths=.9)
    axes[0,0].legend(fontsize=7,ncol=2)
    for ax,suite in zip(axes[:,1],("D1","A_aperture")):
        for index,seed in enumerate(SEEDS):
            samples=[r for r in bias[T5,seed,suite] if r.get("closest_dy_m") is not None]
            overshoots=[r for r in samples if (r.get("xy") or {}).get("bucket")=="XY-2"]
            symbol=("o","s","^")[index]
            color=("#376ea6","#14796b","#906545")[index]
            ax.scatter([r["closest_dy_m"] for r in samples],[r["closest_dz_m"] for r in samples],
                       marker=symbol,c=color,s=23,alpha=.58,label=f"Seed {seed} ({len(samples)}, XY-2 {len(overshoots)})")
            ax.scatter([r["closest_dy_m"] for r in overshoots],[r["closest_dz_m"] for r in overshoots],
                       marker=symbol,facecolors="none",edgecolors="#172b3c",s=55,linewidths=.8)
        ax.axhline(0,color="#87949f",lw=.8); ax.axvline(0,color="#87949f",lw=.8)
        ax.set(title=f"{suite} · Closest approach (outlined: XY-2)",xlabel="Lateral residual (m)",ylabel="Vertical residual (m)")
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.20)
    fig.suptitle("Safety, smoothness, and XY-2 residuals",fontsize=16,weight="bold")
    fig.savefig(HERE/"fig3_3seed_xy2_and_pareto.jpg",dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed44-milestone",action="store_true")
    args=parser.parse_args()
    runtime={}
    cross.setup(runtime)
    if args.seed44_milestone:
        milestone()
        return
    ensure_coverage(runtime)
    ensure_t5_coverage(runtime)
    all_stats={}
    master=[]
    bias=defaultdict(list)
    ablation={}
    for arm in (*ARMS,*REFS):
        for seed in SEEDS:
            for mode,dataset,node in [*(("native","fixed80",n) for n in NODES),("native","sealed224",200000),
                                      ("native","sealed224",240000),("zpatch","sealed224",240000)]:
                is_fixed=dataset=="fixed80"
                rows=cohort(arm,seed,node,mode,is_fixed)
                if arm in ARMS:
                    cross.require(len(rows)==(80 if is_fixed else 224),f"Incomplete closure cohort {arm}/{seed}/{node}/{mode}")
                    cross.require(all((r.get("pre_contact") or {}).get("jerk_samples",0)>0 for r in rows),
                                  f"Incomplete strict Jerk cohort {arm}/{seed}/{node}/{mode}/{dataset}")
                    if not is_fixed:
                        cross.require(all(r.get("bias") is not None and r.get("trajectory") for r in rows),
                                      f"Incomplete 120 Hz navigation cohort {arm}/{seed}/{node}/{mode}")
                    if node==240000 and not is_fixed:
                        if mode=="native":
                            native_rows=rows
                        else:
                            for suite in SUITES:
                                pairs=pair_rollouts(pick(rows,suite),pick(native_rows,suite))
                                counts=Counter()
                                for item in pairs:
                                    counts.update(lost_arrival=item["arrival_delta"]<0,
                                                  gained_arrival=item["arrival_delta"]>0,
                                                  **{field:int(item[field] or 0) for field in
                                                     ("new_collision","resolved_collision","gained_opening","lost_opening")})
                                ablation[arm,seed,suite]=counts
                if not rows:
                    continue
                expected=80 if is_fixed else 224
                cross.require(len(rows)==expected and len({r["navigation"]["id"] for r in rows})==expected,
                              f"Incorrect suite roster {arm}/{seed}/{node}/{mode}")
                subsets=("ALL",) if is_fixed else ("ALL",*SUITES)
                for suite in subsets:
                    selected=pick(rows,suite)
                    if not selected:
                        continue
                    value=stats(selected)
                    all_stats[arm,seed,dataset,node,mode,suite]=value
                    master.append(dict(model=arm,record="seed",seed=seed,dataset=dataset,step=node,mode=mode,suite=suite,**value))
                if arm in (T5,DIFF) and node==240000 and mode=="native" and not is_fixed:
                    for row in rows:
                        if row["suite"] in ("A_aperture","B","D1","D2"):
                            bias[arm,seed,row["suite"]].append(row["bias"])
    groups=defaultdict(list)
    for row in master:
        groups[row["model"],row["dataset"],row["step"],row["mode"],row["suite"]].append(row)
    for (arm,dataset,node,mode,suite),rows in groups.items():
        for kind,statistic in (("mean",mean),("sd",stdev)):
            metrics={key:statistic([r[key] for r in rows]) if len(rows)==3 and
                     all(isinstance(r.get(key),(int,float)) for r in rows) else None
                     for key in all_stats[arm,rows[0]["seed"],dataset,node,mode,suite]}
            master.append(dict(model=arm,record=kind,seed="",dataset=dataset,step=node,mode=mode,suite=suite,
                               seed_coverage=len(rows),**metrics))
    write_csv(master)
    training_rows={(arm,seed):training(arm,seed) for arm in ARMS for seed in SEEDS}
    lines=tables(all_stats,training_rows,bias,ablation)
    manifest=[]
    for arm in ARMS:
        for seed in SEEDS:
            folder=frozen_root(arm) if seed==43 else run_folder(arm,seed)
            if seed==43:
                items={str(node):dict(file=f"checkpoint_{node:06d}.pt",checkpoint_sha256=sha(folder/f"checkpoint_{node:06d}.pt"))
                       for node in NODES}
            else:
                items=read(folder/"checkpoint_sha256.json")
            for node,item in items.items():
                manifest.append(dict(arm=arm,seed=seed,step=int(node),path=str(folder/item["file"]),**item))
    write(HERE/"checkpoint_sha256_manifest.json",manifest)
    for row in manifest:
        lines.append(f"- {SHORT[row['arm']]} Seed{row['seed']} {row['step']} · `{row['checkpoint_sha256']}`")
    (HERE/"stage5a_3seed_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    plots(all_stats,training_rows,bias)


if __name__=="__main__":
    main()
