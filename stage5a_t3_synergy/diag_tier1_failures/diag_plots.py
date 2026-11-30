"""Publication-sized figures for contact timing, collision evidence, and D4 stalls."""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from diag_analysis import a, data
from diag_inventory import HERE
from stage5_paths import BLACKBOX, DIFF, ZERO_LAT


DIFF_COLOR, ZERO_COLOR, BACK_COLOR = "#12776c", "#8071ab", "#be7036"
FAILURE_COLORS = dict(M1="#a53d36", M2="#d78b24", M3="#36658a", M4="#603f94", success=DIFF_COLOR)


def save(fig, name):
    folder = HERE / "plots"
    folder.mkdir(exist_ok=True)
    temp = folder / (name+".tmp")
    fig.savefig(temp, format="png", dpi=160, facecolor="#f7fafb")
    temp.replace(folder / name)
    plt.close(fig)


def draw_boxes(ax, case, dims, *, frame=None, exclude=("floor", "roof")):
    for obj in case["map"]["obstacles"]:
        if obj["name"] in exclude:
            continue
        center, extent = np.asarray(obj["position"])[list(dims)], np.asarray(obj["half_extents"])[list(dims)]
        if frame is not None:
            center = frame(center)
        ax.add_patch(Rectangle(center-extent, *(2*extent), color="#788797", alpha=.22, linewidth=0))


def d1_plot(report, rows, cases, path):
    rows = sorted(rows, key=lambda r:r["scenario_id"])
    fig = plt.figure(figsize=(16, 9), layout="constrained")
    grid = fig.add_gridspec(4, 3, width_ratios=[1.58, 1, 1])
    main = fig.add_subplot(grid[:, 0]); x = np.arange(len(rows))
    for offset, key, label, color in ((-.25,"jerk_full","Full","#b8524a"), (0,"jerk_pre_contact","Before first contact",DIFF_COLOR),
                                      (.25,"jerk_ref_cmd","Reference",ZERO_COLOR)):
        main.bar(x+offset, [r[key] for r in rows], width=.24, label=label, color=color)
    main.set(title=f"D1 · {report['d1']['full_pooled']:.2f} → {report['d1']['pre_contact_pooled']:.2f} m/s³ before contact",
             ylabel="Jerk RMS (m/s³)", xlabel="D1 case", xticks=x, xticklabels=[r['scenario_id'][-2:] for r in rows], yscale="log")
    main.legend(frameon=False, loc="upper center")
    for c, row in enumerate(sorted(rows, key=lambda r:r["max_single_tick_jerk"], reverse=True)[:2], 1):
        case = cases[row["scenario_id"]]; trace = data(path, DIFF, 240000, "D1", case["id"])
        t0 = row["first_contact_s"] if row["first_contact_s"] is not None else row["peak_s"]
        f = [frame for frame in trace["frames"] if t0-1.5 <= frame["physics_tick"]/240]
        time = a(f, "physics_tick")/240-t0; d = case["details"]
        vals = [a(f, "j_actual_norm"), a(f, "p")[:, 2], a(f, "d_gt_min"),
                [trace["decisions"][fr["decision"]]["xi_max"] or 0 for fr in f]]
        for i, (label, y) in enumerate(zip(("Actual jerk (m/s³)", "Height z (m)", "Clearance (m)", "Safety slack ξ"), vals)):
            ax = fig.add_subplot(grid[i,c]); ax.plot(time,y,color=DIFF_COLOR,lw=1.2)
            if i == 0:
                ax.set_title(f"D1-{case['id'][-2:]} · {row['terminal']}")
                ax.set_yscale("symlog", linthresh=5)
            if i == 1:
                ax.axhspan(d["z"]-d["thickness"]/2, d["z"]+d["thickness"]/2, color="#da914a", alpha=.25)
            if row["first_contact_s"] is not None:
                ax.axvline(0, color="#b52e35", lw=1.4)
            ax.set_ylabel(label)
            if i == 3:
                ax.set_xlabel("Seconds from first contact (or peak if no contact)")
            else:
                ax.set_xticklabels([])
    fig.suptitle("D1 Thin-beam jerk anatomy · 120 Hz motion and 240 Hz contact timing", x=.04, ha="left", fontsize=19, weight="bold")
    save(fig, "fig1_d1_jerk_anatomy.png")


def collision_plot(report, cases, path):
    rows = report["collision_rows"]
    labels = ("C1", "C2", "C3", "C4") + (("unresolved",) if any(x["bucket"]=="unresolved" for x in rows) else ())
    suites = sorted({r["suite"] for r in rows})
    fig = plt.figure(figsize=(16, 8), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[.8, 1.2]); top = fig.add_subplot(gs[0, :]); top.axis("off")
    count = Counter((x["suite"], x["bucket"]) for x in rows)
    matrix = [[count[s, b] for b in labels] for s in suites]
    table = top.table(cellText=matrix, rowLabels=suites, colLabels=labels, loc="center", cellLoc="center", bbox=[.12,.08,.8,.85])
    table.auto_set_font_size(False); table.set_fontsize(12)
    for (i,j), cell in table.get_celld().items():
        cell.set_edgecolor("#cad2d8")
        cell.set_facecolor("#e1f0ed" if i > 0 and j >= 0 and matrix[i-1][j] else "#f7fafb")
    group = []
    for s in suites:
        group.append(next(row for row in rows if row["suite"] == s))
    group += [row for row in rows if row not in group][:4-len(group)]
    for col, row in enumerate(group):
        case = cases[row["scenario_id"]]; tr = data(path, DIFF, 240000, row["suite"], case["id"])
        ax = fig.add_subplot(gs[1, col]); dims = (0,2) if row["suite"] in ("D1","D2") or row["obstacle"] in ("floor","roof") else (0,1)
        frames = [f for f in tr["frames"] if f["physics_tick"] >= row["contact_physics_tick"]-360]
        p = a(frames,"p")[:,dims]; center = p[-1]; radius = max(.65, float(np.abs(p-center).max())+.15)
        obstacles = [obj for obj in case["map"]["obstacles"] if obj["name"] == row["obstacle"]]
        projected = {"map":{"obstacles":obstacles}} if obstacles and dims == (0,2) else case
        draw_boxes(ax, projected, dims, exclude=() if projected is not case else ("floor","roof"))
        clouds = tr["tail_point_cloud"]
        for cloud in clouds[-4:]:
            hit = np.asarray([q for q,b in zip(cloud["xyz"], cloud["body"]) if b == row["obstacle"]])
            if hit.size:
                hit=hit[:,dims]; ax.scatter(*hit.T,s=3,alpha=.27,c="#665399")
        ax.plot(*p.T,c=DIFF_COLOR,lw=2.1); ax.scatter(*center,color="#c84548",zorder=5,s=30)
        samples = frames[::max(16,len(frames)//5)]
        for fr in samples:
            d=tr["decisions"][fr["decision"]]; world=np.asarray(fr["p"])[list(dims)]
            for vel,color in ((d["v_RL"],BACK_COLOR),(fr["v_ref"],DIFF_COLOR)):
                v=np.asarray(vel)[list(dims)]*.26
                ax.quiver(*world,*v,angles="xy",scale_units="xy",scale=1,color=color,width=.006)
            if fr is samples[-1] and d["active"] is not None:
                for n,b,active in zip(d["normals"],d["b"],d["active"]):
                    n=np.asarray(n)[list(dims)]; norm=n@n
                    if active and norm > .15:
                        point=world+n*(b/15)/norm
                        seg=point+np.outer([-.18,.18],[-n[1],n[0]])/np.sqrt(norm)
                        ax.plot(*seg.T,lw=.8,ls="--",color="#993c75")
        ax.set(title=f"{row['suite']}-{case['id'][-2:]} · {row['bucket']}", xlabel="x (m)", ylabel=f"{'z' if dims[1]==2 else 'y'} (m)",
               xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),aspect="equal")
    fig.legend([Line2D([0],[0],color=c) for c in (BACK_COLOR,DIFF_COLOR,"#665399","#993c75","#c84548")],
               ["Actor intent", "Reference / trajectory", "Same-obstacle LiDAR", "Active velocity plane × 1/15 s", "Contact"],
               loc="outside lower center",ncol=5,frameon=False)
    fig.suptitle("Eleven collisions · classification and final 1.5 s",x=.04,ha="left",fontsize=19,weight="bold")
    save(fig, "fig2_collisions_11_attribution.png")


def d4_plot(report, rows, cases, path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), width_ratios=[1.45,1,1], layout="constrained")
    grid=axes[0,0].get_gridspec(); axes[0,0].remove(); axes[1,0].remove(); ax=fig.add_subplot(grid[:,0])
    example=cases[sorted(r["scenario_id"] for r in rows)[0]]
    draw_boxes(ax,example,(0,1),frame=lambda xy:np.array([xy[0]*example["details"]["target_sign"],xy[1]-example["details"]["junction_y"]]))
    for model in (ZERO_LAT,DIFF):
        for row in rows:
            case=cases[row["scenario_id"]]; tr=data(path, model,240000,"D4",case["id"])
            p=a(tr["frames"],"p")[:,:2]; p[:,0]*=case["details"]["target_sign"]; p[:,1]-=case["details"]["junction_y"]
            color=ZERO_COLOR if model==ZERO_LAT else FAILURE_COLORS.get(row["bucket"],BACK_COLOR)
            ax.plot(*p.T,lw=.9,color=color,alpha=.5,ls="--" if model==ZERO_LAT else "-")
            if model==DIFF:
                ax.scatter(*p[-1],s=13,c=color,zorder=4)
    ax.legend([Line2D([0],[0],color=ZERO_COLOR,ls="--")]+[Line2D([0],[0],color=c) for c in FAILURE_COLORS.values()],
              ["ZeroShot-Lat"]+list(FAILURE_COLORS),loc="lower center",ncol=2,frameon=False,fontsize=8)
    ax.set(title="40 routes · target arms mirrored to +x\nRepresentative mine outline",xlabel="Aligned x (m)",ylabel="y relative to junction (m)",xlim=(-7,7),ylim=(-7.1,2.1),aspect="equal")
    stalls=sorted((r for r in rows if r["bucket"]=="M1"), key=lambda row:row["actor_low_fraction"])
    chosen=[stalls[0],stalls[-1]] if len(stalls)>1 else stalls
    for inset,row in zip(axes[:,1],chosen):
        case=cases[row["scenario_id"]]; tr=data(path,DIFF,240000,"D4",row["scenario_id"])
        frames=tr["frames"][-480:]; p=a(frames,"p")[:,:2]; origin=p[-1]; radius=max(.49,np.abs(p-origin).max()+.22)
        draw_boxes(inset,case,(0,1)); inset.plot(*p.T,c="#243952",lw=1.1)
        for fr in frames[::60]:
            point=np.asarray(fr["p"])[:2]; dec=tr["decisions"][fr["decision"]]
            for vel,color in ((dec["v_RL"],BACK_COLOR),(fr["v_ref"],DIFF_COLOR)):
                vx,vy=np.asarray(vel)[:2]*.5
                inset.quiver(*point,vx,vy,angles="xy",scale_units="xy",scale=1,color=color,width=.007)
        inset.set(title=f"D4-{row['scenario_id'][-2:]} · final 4 s",
                  xlim=(origin[0]-radius,origin[0]+radius),ylim=(origin[1]-radius,origin[1]+radius),aspect="equal",
                  xlabel=f"Mean speed intent {row['tail_actor_speed']:.3f} / ref {row['tail_ref_speed']:.3f} m/s")
        inset.legend([Line2D([0],[0],color=BACK_COLOR),Line2D([0],[0],color=DIFF_COLOR)],
                     ["Actor intent","Reference"],loc="upper left",frameon=False,fontsize=8)
    for idx, metric in enumerate(("arrivals","mean_geodesic_progress")):
        target=axes[idx,2]
        for model, nodes, color in ((DIFF,(120,160,200,240),DIFF_COLOR),(BLACKBOX,(200,240),BACK_COLOR),(ZERO_LAT,(240,),ZERO_COLOR)):
            vals=[report["d4"]["evolution"][f"{model}@{n}k"][metric] for n in nodes]
            if idx==0: vals=np.asarray(vals)/20
            target.plot(nodes,vals,'o-',c=color,lw=2, label="Diff" if model==DIFF else "Blackbox" if model==BLACKBOX else "ZeroShot-Lat")
        target.set(title="D4 arrival rate" if idx==0 else "D4 mean geodesic progress",ylim=(0,1.05),xticks=[120,160,200,240],xlabel="Checkpoint (k)")
        target.legend(frameon=False,fontsize=8)
    fig.suptitle("D4 T-mine · paired trajectories, stalled commands and checkpoint evolution",x=.04,ha="left",fontsize=19,weight="bold")
    save(fig,"fig3_d4_mine_trajectories.png")


def render(report,d1,d4,cases,path):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    d1_plot(report,d1,cases,path)
    collision_plot(report,cases,path)
    d4_plot(report,d4,cases,path)
