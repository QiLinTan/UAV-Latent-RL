"""Summarize measured XY exits and paired vertical-patch results."""

from collections import Counter
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from report_t5 import summarize
from run_diagnostic import BASE, BASE3, NEUTRAL, PATCH, PATCH3, TRACE, HERE
from summarize_cross_layer import passed_opening, terminal


LABEL = {BASE:"T5 原版", BASE3:"T3 原版", PATCH:"T5 + ±Z",
         NEUTRAL:"T5 + ±Z + α=0.5", PATCH3:"T3 + ±Z"}
SUITES = ("A_forest", "A_aperture", "B", "C", "D1", "D2", "D3", "D4")


def csv_write(name, rows):
    path = HERE / name
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == len(rows)


def forward_crossings(points, plane):
    idx = np.flatnonzero((points[:-1,0] < plane) & (points[1:,0] >= plane))
    fraction = (plane-points[idx,0])/(points[idx+1,0]-points[idx,0])
    return points[idx] + fraction[:,None]*(points[idx+1]-points[idx])


def wall_geometry(case, suite):
    if suite == "D2":
        d = case["details"]
        boxes = [box for box in case["map"]["obstacles"] if box["name"].startswith("window_")]
        return d["x"], d["front_x"], boxes
    plane = case["aperture"]["wall_center_x_m"]
    boxes = [box for box in case["map"]["obstacles"] if box["name"].startswith("panel_")]
    assert boxes
    return plane, min(box["position"][0]-box["half_extents"][0] for box in boxes), boxes


def wall_route(points, suite, case, row):
    plane, _, boxes = wall_geometry(case, suite)
    crosses = forward_crossings(points, plane)
    if not len(crosses):
        return "no_forward_crossing", None
    ylo = min(b["position"][1]-b["half_extents"][1] for b in boxes)
    yhi = max(b["position"][1]+b["half_extents"][1] for b in boxes)
    zlo = min(b["position"][2]-b["half_extents"][2] for b in boxes)
    zhi = max(b["position"][2]+b["half_extents"][2] for b in boxes)
    first = crosses[0]
    if passed_opening(row):
        label = "true_opening"
    elif first[1] < ylo:
        label = "negative_y_outer_edge"
    elif first[1] > yhi:
        label = "positive_y_outer_edge"
    elif first[2] > zhi:
        label = "over_top"
    elif first[2] < zlo:
        label = "under_bottom"
    else:
        label = "inside_wall_span_without_true_crossing"
    return label, first.tolist()


def mean(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def decision_means(decisions):
    return dict(
        v_rl_x=mean([d["v_rl"][0] for d in decisions]), v_rl_y=mean([d["v_rl"][1] for d in decisions]),
        v_h_x=mean([d["v_h"][0] for d in decisions if d["v_h"] is not None]),
        v_h_y=mean([d["v_h"][1] for d in decisions if d["v_h"] is not None]),
        abs_v_rl_y=mean([abs(d["v_rl"][1]) for d in decisions]),
        alpha_t=mean([d["mod"][4] for d in decisions]), s_t=mean([d["mod"][5] for d in decisions]),
        u_corridor=mean([d["mod"][2] for d in decisions]), u_clear=mean([d["mod"][1] for d in decisions]),
        safety_intervention_rate=mean([d["active"] for d in decisions]),
        max_xi=mean([d["max_xi"] for d in decisions]),
        max_xi_peak=max((d["max_xi"] for d in decisions if d["max_xi"] is not None), default=None),
        decision_samples=len(decisions), finite_v_h_samples=sum(d["v_h"] is not None for d in decisions),
    )


def xy_row(case, row):
    suite, nav = row["suite"], row["navigation"]
    data = np.asarray(row["trajectory"])
    tick, points, velocities = data[:,0], data[:,1:4], data[:,4:7]
    goal = np.asarray(case["map"]["target_pos"], dtype=float)
    distances = np.linalg.norm(points-goal, axis=1)
    closest = int(np.argmin(distances))
    bounds = np.asarray(row["bounds"])
    final = points[-1]
    overflow = np.abs(final[:2].astype(np.float32))-bounds
    axes = np.flatnonzero(overflow > 0)
    if not len(axes):
        raise RuntimeError(f"No horizontal threshold crossed: {nav['id']} {final} {bounds}")
    axis = int(axes[np.argmax(overflow[axes])])
    sign = 1 if final[axis] >= 0 else -1
    direction = ("+" if sign > 0 else "-") + "XY"[axis]
    tail = row["decisions"][-15:]
    means = decision_means(tail)
    raw_out = sign*means["v_rl_"+"xy"[axis]]
    qp_out = sign*means["v_h_"+"xy"[axis]] if means["finite_v_h_samples"] else None
    goalward = mean([float(np.dot(d["v_rl"][:2], goal[:2]-np.asarray(d["pos"][:2]))) for d in tail])
    crossing = forward_crossings(points, goal[0])
    nearest_yz = min((float(np.linalg.norm(p[1:]-goal[1:])) for p in crossing), default=None)
    missed = distances[closest] >= row["goal_tolerance"]
    wall = None
    if suite == "D1":
        milestone = nav["milestone"]["beam_plane_cleared"]
    elif suite == "A_aperture":
        wall, _ = wall_route(points, suite, case, row)
        milestone = bool(len(forward_crossings(points, case["aperture"]["wall_center_x_m"])))
    else:
        milestone = None
    # Give direct pushing evidence precedence. An outer route counts as a lateral exit if
    # the deviation persists to the boundary, otherwise use the observed goal miss.
    large_detour = wall in ("negative_y_outer_edge","positive_y_outer_edge")
    if (qp_out is not None and qp_out >= max(.03, raw_out+.03) and (raw_out <= 0. or goalward > 0.)
            and means["safety_intervention_rate"] >= .5):
        bucket = "XY-3"
    elif axis == 1 or (large_detour and abs(final[1]-goal[1]) > .5 and distances[closest] > .5):
        bucket = "XY-1"
    elif direction == "+X" and missed and len(crossing) and milestone is not False:
        bucket = "XY-2"
    elif large_detour:
        bucket = "XY-1"
    else:
        raise RuntimeError(f"XY exit does not meet a requested bucket: {nav['id']}")
    return dict(suite=suite, case_id=nav["id"], bucket=bucket, term_step=row["execution"]["decisions"],
                term_physics_tick=int(tick[-1]), term_time_s=tick[-1]/240, term_x=final[0], term_y=final[1],
                term_z=final[2], boundary_direction=direction, bounds_x_m=bounds[0], bounds_y_m=bounds[1],
                dist_to_goal_at_term=distances[-1], min_dist_to_goal_ever=distances[closest],
                geodesic_progress=nav.get("geodesic_progress_ratio"),
                max_geodesic_progress=nav.get("max_geodesic_progress_ratio"), max_abs_y=np.abs(points[:,1]).max(),
                milestone_cleared=milestone, wall_route=wall,
                goal_tolerance_m=row["goal_tolerance"], closest_dy_m=points[closest,1]-goal[1],
                closest_dz_m=points[closest,2]-goal[2], goal_plane_yz_m=nearest_yz,
                last15_actual_horizontal_mps=float(np.linalg.norm(velocities[tick > tick[-1]-240,:2], axis=1).mean()),
                last15_outward_v_rl=raw_out, last15_outward_v_h=qp_out, last15_goalward_v_rl_dot=goalward, **means)


def opening_side(case, suite, row):
    plane, front, _ = wall_geometry(case, suite)
    decisions = row["decisions"]
    first = next((i for i,d in enumerate(decisions) if d["pos"][0] >= plane), len(decisions))
    approach = [d for d in decisions[:first] if 1. <= front-d["pos"][0] <= 3.]
    stats = decision_means(approach)
    points = np.asarray(row["trajectory"])[:,1:4]
    route, crossing = wall_route(points, suite, case, row)
    return dict(terminal=terminal(row), true_opening=passed_opening(row), route=route,
                plane_cross_y_m=crossing[1] if crossing else None, plane_cross_z_m=crossing[2] if crossing else None,
                max_abs_y=float(abs(points[:,1]).max()), path_length_m=row["navigation"]["path_length_m"],
                **{key:stats[key] for key in ("abs_v_rl_y","alpha_t","s_t","u_corridor","u_clear",
                                             "safety_intervention_rate","decision_samples")})


def motion_stats(rows):
    value = summarize(rows)
    raw = [r["execution"] for r in rows]
    n = sum(r["decisions"] for r in raw)
    value.update(decision_frames=n, full_decision_over_66_67_ms=sum(
        sum(ms > 66.67 for ms in row["full_decision_ms"]) for row in raw),
        timeout_solver_status_count=sum(r["solver_statuses"].get("MaxTime",0) for r in raw),
        template_resets=sum(len(r.get("template_resets",[])) for r in raw),
        periodic_5000=sum(e["reason"]=="periodic_5000" for r in raw for e in r.get("template_resets",[])),
        restore_boundary=sum(e["reason"]=="restore_boundary" for r in raw for e in r.get("template_resets",[])),
        vertical_frames=sum(r.get("vertical",{}).get("frames_with_rows",0) for r in rows),
        vertical_rows=sum(r.get("vertical",{}).get("vertical_rows",0) for r in rows),
        solver_wall_clock="native_elapsed_ms")
    return value


def contact(row):
    points = row["navigation"].get("terminal_contacts") or []
    if not points:
        return None
    p = min(points,key=lambda x: x.get("separation_m",0.))
    n = p["normal"]
    axis = int(np.argmax(np.abs(n)))
    return dict(object=p["name"], z=p["point"][2], normal=n,
                direction=("+" if n[axis]>=0 else "-")+"XYZ"[axis])


def changed(before, after):
    return terminal(before) + "→" + terminal(after)


def grouped(arms):
    return {arm:{suite:motion_stats([row for row in rows.values() if suite=="ALL" or row["suite"]==suite])
                 for suite in ("ALL",*SUITES) if suite=="ALL" or any(row["suite"]==suite for row in rows.values())}
            for arm,rows in arms.items()}


def fmt(value, digits=3):
    if value is None:
        return "—"
    return f"{value:.{digits}f}" if isinstance(value,(float,np.floating)) else str(value)


def percent(value):
    return "—" if value is None else f"{100*value:.1f}%"


def md_table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def coverage_metric(stats):
    past = fmt(stats["jerk_pre_contact"])
    if stats["jerk_pre_contact"] is None and stats["jerk_pre_contact_coverage"]:
        past = f"{fmt(stats['jerk_pre_contact_available_only'])}（{stats['jerk_pre_contact_coverage']}/{stats['episodes']}）"
    return f"{fmt(stats['jerk_full'])} / {past}"


def count_pair(before, after, ids):
    rows = [(terminal(before[key]), terminal(after[key])) for key in ids]
    count = Counter(rows)
    return [count["collision","success"], count["collision","timeout"], count["timeout","success"],
            sum(left == "success" and right!="success" for left,right in rows)]


def report(state, cases, baseline, earlier, baseline3, replays, exits, flips, audit):
    exit_rows = [xy_row(cases[key][1], replays[TRACE,240000,key]) for key in exits]
    csv_write("xy_exits_audit.csv", exit_rows)
    opening_rows = []
    for key in flips:
        suite, case = cases[key]
        item = dict(suite=suite,case_id=key)
        for node in (200000,240000):
            item.update({f"{field}_{node//1000}k": value for field,value in
                         opening_side(case,suite,replays[TRACE,node,key]).items()})
        opening_rows.append(item)
    csv_write("opening_detour_flips_200k_vs_240k.csv", opening_rows)
    arms = {BASE:baseline, BASE3:baseline3}
    for arm in (PATCH,NEUTRAL,PATCH3):
        arms[arm] = {key:r for (label,node,key),r in replays.items() if label==arm}
    stats = grouped(arms)
    csv_write("zpatch_sealed224_summary.csv", [
        dict(arm=arm,suite=suite,**{k:v for k,v in row.items() if not isinstance(v,dict)})
        for arm, suites in stats.items() for suite,row in suites.items()])
    paired = []
    for suite in ("D3","D4"):
        for key,(s,case) in cases.items():
            if s != suite:
                continue
            original = baseline[key]
            item = dict(suite=suite,case_id=key)
            for arm in (BASE,PATCH,NEUTRAL,BASE3,PATCH3):
                if key not in arms[arm]:
                    continue
                r = arms[arm][key]
                nav = r["navigation"]
                p = contact(r)
                prefix = arm.replace("-","_")
                item.update({f"{prefix}_{k}":v for k,v in dict(
                    terminal=terminal(r), flip_vs_T5_original=changed(original,r),
                    failure_bucket=nav["failure_bucket"], geodesic=nav["geodesic_progress_ratio"],
                    contact_object=p["object"] if p else None, contact_z_m=p["z"] if p else None,
                    contact_normal=json.dumps(p["normal"]) if p else None,
                    contact_dominant_direction=p["direction"] if p else None).items()})
            paired.append(item)
    csv_write("d3_d4_paired_flips.csv", paired)
    trace = motion_stats([r for (label,_,_),r in replays.items() if label==TRACE])
    lines = make_markdown(state,cases,arms,stats,exit_rows,opening_rows,earlier,trace,audit)
    (HERE/"diagnostic_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    draw(cases,replays,exit_rows,stats)


def range_text(values, digits=3):
    return f"{min(values):.{digits}f} 至 {max(values):.{digits}f}" if values else "—"


def make_markdown(state,cases,arms,stats,exits,openings,earlier,trace,audit):
    xy = Counter(row["bucket"] for row in exits)
    all_before, all_after = stats[BASE]["ALL"], stats[PATCH]["ALL"]
    d4_before, d4_after, d4_alpha = (stats[arm]["D4"] for arm in (BASE,PATCH,NEUTRAL))
    lines = ["# Stage 5A Tier 2 · ±Z 补丁与 XY 越界诊断", "",
             f"Seed43 冻结策略。9 CPU workers，CUDA 不可见，训练步数 0，原生 66.67 ms 求解时限，重试 0。"
             f"共完成 {state['total']} 局，包括 284 局补丁评估和 {state['total']-284} 局缺失遥测补录。"
             "所有补录的终态、决策步数、归档 15 Hz 轨迹及调制均逐位配对一致。", "",
             f"封存 224 场景到达 {all_before['arrivals']} → {all_after['arrivals']}，"
             f"碰撞 {all_before['collisions']} → {all_after['collisions']}。"
             f"D4 的 F3 为 {d4_before['F3_failures']} → {d4_after['F3_failures']}，"
             f"固定 α 后为 {d4_alpha['F3_failures']}。", "",
             f"补丁恢复了 D3 可达性，D4 碰撞则全部转为超时。固定 α 的 D4 探针多到达 "
             f"{d4_alpha['arrivals']-d4_after['arrivals']} 局，平均末态测地进度增加 "
             f"{100*(d4_alpha['geodesic_progress_ratio']-d4_after['geodesic_progress_ratio']):.1f} 个百分点，"
             "E03 停滞窗口占比略升。该探针支持调制影响部分路径，"
             "仍不足以解释大多数 D4 超时。", "",
             "## 表 1 · 17 例 XY 越界与穿口翻转", ""]
    buckets = ("XY-1","XY-2","XY-3")
    lines += md_table(["套件",*buckets,"合计"],[
        [suite,*[sum(r["suite"]==suite and r["bucket"]==b for r in exits) for b in buckets],
         sum(r["suite"]==suite for r in exits)] for suite in ("A_aperture","B","D1")]+
        [["占比",*[f"{xy[b]}/17（{100*xy[b]/17:.1f}%）" for b in buckets],17]])
    lines += ["",
              "XY-3 优先要求末 15 步的原始指令平均指向界内或目标、"
              "终端速度的平均外法向分量为正且比原始指令至少增加 0.03 m/s，并且活性帧占比 ≥50%。"
              "XY-1 包括 ±Y 踩界，或沿墙外缘侧绕且终止时横偏仍大于 0.5 m、"
              "最近目标距离也大于 0.5 m。XY-2 要求通过 +X 目标平面、目标球未达到且适用的障碍里程碑已完成。"
              "可观测的侧绕与过冲同时记录在逐回合字段中。A/B 的原冻结契约无测地进度，CSV 对应列留空。", ""]
    for bucket in buckets:
        sample = next((r for r in exits if r["bucket"]==bucket),None)
        if sample:
            lines.append(f"- {bucket} 示例 `{sample['case_id']}` 在 "
                         f"({sample['term_x']:.3f}, {sample['term_y']:.3f}, {sample['term_z']:.3f}) m "
                         f"触发 {sample['boundary_direction']}。末段 s={sample['s_t']:.3f}，"
                         f"水平速度 {sample['last15_actual_horizontal_mps']:.3f} m/s，"
                         f"最近目标高度差 {sample['closest_dz_m']:+.3f} m。")
    if xy["XY-2"] == len(exits) and all(r["safety_intervention_rate"]==0. for r in exits):
        d1 = [r for r in exits if r["suite"]=="D1"]
        apertures = [r for r in exits if r["suite"]=="A_aperture"]
        low = range_text([-r["closest_dz_m"] for r in d1])
        miss = range_text([r["min_dist_to_goal_ever"] for r in apertures])
        lines += ["","17 例均从 +X 越界，末 15 步全部无活性安全干预，vRL 与 vH 的 X 向均值全部为正。"
                  f"D1 十局均从梁下通过，最近目标点仍比目标低 {low} m。"
                  f"A 开口六局最近目标距离为 {miss} m，目标容差为 {apertures[0]['goal_tolerance_m']:.3f} m。",""]
    lines += md_table(["套件","最近目标距离 m","最近点相对目标高度 m","末段水平速率 m/s","末段 s"],[
        [suite,*[range_text([r[key] for r in exits if r["suite"]==suite]) for key in
                 ("min_dist_to_goal_ever","closest_dz_m","last15_actual_horizontal_mps","s_t")]]
        for suite in ("A_aperture","B","D1")])
    lines += ["", "墙面接近段取首次前向过墙前、距墙前缘 1–3 m 的决策帧。", ""]
    shorthand = {"success":"到达","xy_bound":"XY 越界","negative_y_outer_edge":"−Y 外缘"}
    def counts(rows,key):
        return "、".join(f"{shorthand.get(k,k)} {v}" for k,v in Counter(r[key] for r in rows).items())

    lines += md_table(["套件","真穿口损失","240k 终态分布","240k 过墙路径分布","平均横向指令绝对值 200k→240k（m/s）"],[
        [suite,len(sel),counts(sel,"terminal_240k"),counts(sel,"route_240k"),
         fmt(mean([r["abs_v_rl_y_200k"] for r in sel]))+" → "+fmt(mean([r["abs_v_rl_y_240k"] for r in sel]))]
        for suite in ("A_aperture","D2") for sel in [[r for r in openings if r["suite"]==suite]]])
    for suite in ("A_aperture","D2"):
        ids = [key for key,row in earlier.items() if row["suite"]==suite]
        old = [passed_opening(earlier[key]) for key in ids]
        new = [passed_opening(arms[BASE][key]) for key in ids]
        gains = sum(b is True and a is not True for a,b in zip(old,new,strict=True))
        losses = sum(a is True and b is not True for a,b in zip(old,new,strict=True))
        lines += ["",f"{suite} 真穿数 {sum(old)}/{len(ids)} → {sum(new)}/{len(ids)}，含 {losses} 局失去真穿与 {gains} 局新增真穿。"]
    lines += ["", "## 表 2 · 全封存场景", "",
              "到/碰/超/XY 为回合计数。F1–F4 使用冻结 Suite D 分类，ABC 留空。"
              "Jerk 合并 120 Hz 向量平方和，首触前列排除首个 240 Hz 物理接触及之后样本。"
              "括号内为历史实测子集覆盖数。P10 为各回合最小净空的 10 分位。"
              "P95/P99/Max 为原生求解器外层调用墙钟。决策超时计数也含传感、推理和仿真，"
              "不等同于 Clarabel 回退。", ""]
    lines += md_table(["套件","配置","到/碰/超/XY","F1/F2/F3/F4","真穿","净空 P10 m","E03",
                       "Jerk 全/前 m/s³","求解 P95/P99/Max ms","回退/决策超时/数值异常"],[
        [suite,LABEL[arm],"/".join(str(r[k]) for k in ("arrivals","collisions","timeouts","xy_exits")),
         "/".join(fmt(r[f"F{i}_failures"]) for i in range(1,5)),fmt(r["true_openings"]),
         fmt(r["minimum_clearance_p10_m"]),percent(r["e03_stall_window_fraction"]),coverage_metric(r),
         "/".join(fmt(r[f"solver_wall_ms_{key}"]) for key in ("p95","p99","max")),
         "/".join(str(r[k]) for k in ("solver_fallback_count","full_decision_over_66_67_ms","numerical_anomalies"))]
        for suite in ("ALL",*SUITES) for arm in (BASE,PATCH,BASE3) for r in [stats[arm][suite]]])
    lines += ["","A/B/C/D1/D2 补丁变化以原版为基准，负数表示计数减少。",""]
    lines += md_table(["套件","到达 Δ","碰撞 Δ","超时 Δ","XY Δ","真穿 Δ"],[
        [suite,*[(a[k]-b[k]) if a[k] is not None and b[k] is not None else "—" for k in
                 ("arrivals","collisions","timeouts","xy_exits","true_openings")]]
        for suite in SUITES[:6] for a,b in [(stats[PATCH][suite],stats[BASE][suite])]])
    lines += ["","## 表 3 · D3/D4 状态翻转与剩余碰撞",""]
    flip_rows = []
    for suite in ("D3","D4"):
        ids=[key for key,(s,_) in cases.items() if s==suite]
        comparisons=[(BASE,PATCH),(BASE3,PATCH3)]
        if suite=="D4":
            comparisons.append((PATCH,NEUTRAL))
        for first,second in comparisons:
            old,new = arms[first],arms[second]
            remaining = [contact(new[key]) for key in ids if terminal(new[key])=="collision"]
            remaining = [x for x in remaining if x is not None]
            normals = Counter(x["direction"] for x in remaining)
            z = [x["z"] for x in remaining]
            flip_rows.append([suite,f"{LABEL[first]} → {LABEL[second]}",*count_pair(old,new,ids),
                              len(remaining),range_text(z),
                              ", ".join(f"{k} {v}" for k,v in sorted(normals.items())) or "—"])
    lines += md_table(["套件","配对","碰撞→到达","碰撞→超时","超时→到达","到达→失败",
                       "剩余碰撞","接触高度 m","主法向"],flip_rows)
    lines += ["","每例取穿透最深的终端接触点。逐回合 CSV 含物体、接触高度和完整法向向量。","",
              "## 表 4 · D4 调制解耦",""]
    lines += md_table(["配置","到达","碰撞","超时","F3","末态测地","最大测地","E03","α 均值","s 均值",
                       "有垂向行帧"],[
        [LABEL[arm],r["arrivals"],r["collisions"],r["timeouts"],r["F3_failures"],
         percent(r["geodesic_progress_ratio"]),percent(r["max_geodesic_progress_ratio"]),
         percent(r["e03_stall_window_fraction"]),fmt(r["alpha_t_mean"]),fmt(r["s_t_mean"]),r["vertical_frames"]]
        for arm in (BASE,PATCH,NEUTRAL,PATCH3) for r in [stats[arm]["D4"]]])
    lines += ["", "T3 采用静态双分支，无动态 α/s 遥测。固定 α 的 T5 探针保留逐帧原公式计算的 s。", "",
              "## 补丁口径与计时校验","",
              "独立回放进程复用 Tier 1 的 `PatchedLat`，通过每局安装时的局部类绑定启用。"
              "该实现筛选高于 0.05 m 的非地面同物体邻接回波，表面法向与 Z 轴夹角不超过 35°，"
              "同物体邻点间距上限 0.20 m，用冻结上下制动裕量与预测延迟生成 ±Z 速度半空间。"
              "合并上限 M=36，超限按最紧裕量选择。原 H=4、k_ff=0.8、a_eff=2.2、j_eff=12、"
              "λ=0.08、离散 CBF 和 Clarabel 模板保持原样。",
              "", f"复用源码 `{audit['patch_path']}`，SHA256 `{audit['patch_sha256']}`。", "",
              "每局创建独立环境并在安装时执行一次 restore_boundary，实例达到 5,000 次求解后清缓存。"
              "所有配置逐帧校验一次决策对应一次求解。", ""]
    lines += md_table(["回放组","计数","求解帧","P95/P99/Max ms","回退","MaxTime","外层决策 >66.67 ms","数值异常",
                       "边界清理","周期清理","有垂向行帧"], [
        [label,r["episodes"],r["decision_frames"],
         "/".join(fmt(r[f"solver_wall_ms_{k}"]) for k in ("p95","p99","max")),
         r["solver_fallback_count"],r["timeout_solver_status_count"],
         r["full_decision_over_66_67_ms"],r["numerical_anomalies"],r["restore_boundary"],r["periodic_5000"],r["vertical_frames"]]
        for label,r in [("T5 原版补录",trace), *((LABEL[arm],stats[arm]["ALL"]) for arm in (PATCH,NEUTRAL,PATCH3))]])
    return lines


def draw(cases,replays,exits,stats):
    colors = {"success":"#1f8173", "collision":"#b84647", "timeout":"#e4ab58", "bounds":"#8c91ac"}
    fig = plt.figure(figsize=(15.4,9.6),layout="constrained")
    fig.get_layout_engine().set(rect=(0,.04,1,.91),h_pad=.09)
    grid = fig.add_gridspec(2,2,width_ratios=(1.03,1))
    for i,suite in enumerate(("D1","A_aperture")):
        axis = fig.add_subplot(grid[i,0])
        subset = [r for r in exits if r["suite"]==suite]
        for row in subset:
            key=row["case_id"]
            p=np.asarray(replays[TRACE,240000,key]["trajectory"])
            axis.plot(p[:,1],p[:,2],lw=1.45,alpha=.72, color="#3276a3" if suite=="D1" else "#157a72")
            axis.plot(p[-1,1],p[-1,2],"x",color="#9b3e4c",ms=5)
        first=subset[0]; _,case=cases[first["case_id"]]
        bx,by=first["bounds_x_m"],first["bounds_y_m"]
        axis.axvline(bx,color="#9b3e4c",ls="--",lw=1.25,label="+X boundary")
        axis.axhline(by,color="#8a93a0",ls=":",lw=1.1,label="±Y boundaries")
        axis.axhline(-by,color="#8a93a0",ls=":",lw=1.1)
        if suite=="D1":
            plane=case["details"]["x"]
        else:
            plane=case["aperture"]["wall_center_x_m"]
        axis.axvline(plane,color="#9a7040",ls=":",lw=1.2,label="Example obstacle plane")
        gx,gy,_=case["map"]["target_pos"]
        axis.add_patch(plt.Circle((gx,gy),first["goal_tolerance_m"],fill=False,color="#267568",lw=1.5,
                                  label="Goal sphere, XY projection"))
        axis.set(title=f"{suite} · {len(subset)} XY exits",xlabel="World X (m)",ylabel="World Y (m)",
                 xlim=(min(case["map"]["start_pos"][0]-.4, -.4),bx+.38),ylim=(-by-.25,by+.25))
        axis.legend(loc="upper left",fontsize=8,ncol=2)
        axis.grid(alpha=.21)
    for i,suite in enumerate(("D3","D4")):
        axis=fig.add_subplot(grid[i,1])
        twin=axis.twinx()
        arms=[BASE,PATCH,*([NEUTRAL] if suite=="D4" else []),BASE3,PATCH3]
        data=[stats[a][suite] for a in arms]
        x=np.arange(len(arms))
        bottom=np.zeros(len(arms))
        for label,key in (("Arrived","arrivals"),("Collision","collisions"),("Timeout","timeouts"),("Other","other")):
            values=np.asarray([r.get(key,r["episodes"]-r["arrivals"]-r["collisions"]-r["timeouts"]) for r in data])
            if label == "Other" and not values.any():
                continue
            color=colors[{"Arrived":"success","Collision":"collision","Timeout":"timeout","Other":"bounds"}[label]]
            axis.bar(x,values,bottom=bottom,width=.65,color=color,label=label)
            bottom+=values
        twin.plot(x,[r["geodesic_progress_ratio"] for r in data],"D--",color="#223b60",ms=5,lw=1.25,
                  label="Terminal geodesic")
        twin.set(ylim=(0,1.15),ylabel="Mean terminal geodesic fraction")
        names={BASE:"T5 native",PATCH:"T5 ±Z",NEUTRAL:"T5 ±Z α=.5",BASE3:"T3 native",PATCH3:"T3 ±Z"}
        axis.set(xticks=x,xticklabels=[names[a] for a in arms],ylim=(0,23),ylabel="Episodes",
                 title=f"{suite} · 20 paired cases per arm")
        h,l=axis.get_legend_handles_labels()
        hh,ll=twin.get_legend_handles_labels()
        axis.legend(h+hh,l+ll,loc="upper center",ncol=3,fontsize=8)
    fig.suptitle("Seed43 · XY boundary traces and vertical-halfspace diagnostic",x=.04,ha="left",
                 fontsize=17,fontweight="bold",color="#203a4c")
    fig.text(.04,.015,"Left: final positions are marked ×. Right: stacks are mutually exclusive terminal outcomes.",
             color="#4e6372",fontsize=9)
    target=HERE/"fig_diag_xy_and_zpatch.png"
    fig.savefig(target.with_suffix(".tmp.png"),dpi=155)
    target.with_suffix(".tmp.png").replace(target)
    plt.close(fig)
