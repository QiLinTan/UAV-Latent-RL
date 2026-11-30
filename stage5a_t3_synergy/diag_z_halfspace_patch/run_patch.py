"""Archive audit, frozen CPU pairings and Stage 5A vertical-halfspace experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as bullet
import torch

import evaluate_cross_layer as cross
import eval_stage5a as stage
import decoupled_execution as native
from experiments.direct_velocity_full_v1.contracts import yaw_rotation
from experiments.rv1_range_cnn.lidar import LidarConfig
from patched_halfspace import PatchedLat, vertical_rows
from stage5_paths import DIFF, ROOT, checkpoint_path, read, run_folder, sha, write
from uk_qp_layer import T


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
DIR = PARENT / "diag_tier1_failures"
SUITES = ("D1", "D2", "D3", "A_aperture", "B")
WORKERS = 9
TICKET = "Stage5A-Diag-ZHalfspace-Patch"
D2 = {"suite_d_d2_08", "suite_d_d2_12", "suite_d_d2_17"}
ENTRY = None
POLICY = None


def old_trace(suite, identifier):
    return cross.load_episode(DIR / "telemetry/t3-diff-ukqp_240000" / suite / (identifier+".json.gz"))


def recover_scan(cloud, decision, sensor):
    """Re-index archived world hit coordinates onto the frozen yaw-only ray grid."""
    points = np.asarray(cloud["xyz"])
    origin = np.asarray(decision["p"])+[0,0,sensor.origin_height_m]
    local = (points-origin) @ yaw_rotation(decision["rpy"][2])
    d = sensor.directions()
    azimuth = np.arctan2(local[:, 1], local[:, 0])
    az0 = np.arctan2(d[0, 0, 1], d[0, 0, 0])
    col = np.rint((azimuth-az0)*sensor.width/(2*np.pi)).astype(int)%sensor.width
    elevation = np.arctan2(local[:,2], np.linalg.norm(local[:,:2],axis=1))
    el = np.arcsin(d[:,0,2])
    row = np.argmin(abs(elevation[:, None]-el), axis=1)
    cross.require(len(np.unique(row*sensor.width+col)) == len(points), "Archived hit coordinates do not uniquely recover the ray grid")
    xyz, body = np.full((*sensor.shape,3), np.nan), np.full(sensor.shape, -1)
    hit, ranges, types = np.zeros(sensor.shape,bool), np.full(sensor.shape,sensor.max_range_m), np.zeros(sensor.shape,np.uint8)
    names = np.asarray(cloud["body"])
    _, codes = np.unique(names, return_inverse=True)
    xyz[row,col], body[row,col], hit[row,col] = points, codes, True
    ranges[row,col] = np.linalg.norm(points-origin,axis=1)
    types[row,col] = np.where(names=="ground_plane",2,3)
    return SimpleNamespace(raw_hit_world=xyz, hit_body=body, hit_type=types, range_m=ranges, hit_mask=hit,
                           scanned_mask=np.ones(sensor.shape,bool), config=sensor)


def audit(case_by_id, checkpoints):
    previous = read(DIR / "diag_summary.json")
    sensor = LidarConfig(**stage.ENV_CONTRACT["sensor"])
    env = cross.D_RUNNER.make_env(case_by_id["suite_d_d2_08"], sensor)
    try:
        ctrl = PatchedLat(env, cross.BRAKING, native.Configuration(native.Parameters(**cross.FREEZE["parameters"]), cross.C1, "Lat", False))
        radius, half = env.base_env.COLLISION_R, env.base_env.COLLISION_H/2
        limiter = ctrl.legacy_halfspaces.__self__
        expected = cross.FREEZE["axes"]
        for axis in ("up","down"):
            c, m = limiter.models[axis]
            v = expected[axis]
            cross.require(np.array_equal(c, [v["c0"], v["c1"], v["c2"]]) and m == v["margin_m"], "Vertical braking calibration differs")
        cross.require(limiter.lookahead == T, "Braking lookahead differs from frozen delay")
    finally:
        env.close()
    results = []
    for old in previous["collision_rows"]:
        suite, key = old["suite"], old["scenario_id"]
        trace = old_trace(suite, key)
        cut = old["contact_physics_tick"]
        frames = [c for c in trace["tail_point_cloud"] if trace["decisions"][c["step"]]["physics_tick"] < cut]
        frames = frames[-5:] if key in D2 else [c for c in frames if trace["decisions"][c["step"]]["physics_tick"] >= cut-120]
        samples = []
        normal = -np.asarray(old["contact_normal"])
        for cloud in frames:
            d = trace["decisions"][cloud["step"]]
            p, t, v, r, a0 = (np.asarray(d[k]) for k in ("p","v_RL","v_actual","v0","a0"))
            hits = np.asarray([p0 for p0,b in zip(cloud["xyz"],cloud["body"]) if b == old["obstacle"]]).reshape(-1,3)
            relative = hits-p
            slab = half+T*max(abs(t[2]),abs(v[2]),abs(r[2]))
            direction = np.where(abs(normal[2])>.7, np.sign(normal[2]), 0.)
            matched = abs(relative[:, 2]) > 1e-9 if direction == 0 else (direction*relative[:,2] > 0)
            inside = abs(relative[:,2]) <= slab
            norms = np.asarray(d["normals"]).reshape(-1,3)
            scan = recover_scan(cloud, d, sensor)
            rows, evidence = vertical_rows(scan,p,t,v,r,a0,radius,half,limiter)
            old_aligned = bool((norms@normal > np.cos(np.deg2rad(35))).any())
            adds_aligned = any(np.asarray(row["direction"])@normal > np.cos(np.deg2rad(35)) for row in rows)
            samples.append(dict(decision=d["step"], physics_tick=d["physics_tick"], M=d["M"], original_slab_half_height=slab,
                                same_obstacle_hits=len(hits), same_obstacle_hit_vertical_sign=int(matched.sum()),
                                sign_hits_rejected_by_slab=int((matched & ~inside).sum()), sign_hits_projected_to_xy_count=int((matched & inside).sum()),
                                legacy_z_rows=norms[abs(norms[:,2])>=.99999].tolist(), legacy_aligned=old_aligned,
                                local_patch_rows=rows, added_aligned=adds_aligned, **evidence))
        results.append(dict(suite=suite,scenario_id=key,obstacle=old["obstacle"], inward_contact_normal=normal.tolist(),
                            frames=samples, patched_added_aligned_halfspace_fraction=float(np.mean([x["added_aligned"] for x in samples]))))
    gates = {row["scenario_id"]:row["patched_added_aligned_halfspace_fraction"] for row in results if row["scenario_id"] in D2}
    document = dict(ticket=TICKET, source=str(Path(native.__file__)), source_calibration=expected,
        construction_chain=dict(source=str(Path(limiter.constrain.__code__.co_filename)), altitude_bounds_lines=[49,50],
            rays_filtered_to_horizontal_slab_line=63, xy_sector_nearest_lines=[65,73], horizontal_zero_z_line=73,
            explanation="Raw hits outside the vertical slab are discarded. Surviving hits compete in XY sectors and are emitted with n_z=0. Only the absolute height bounds emit vertical rows. There is no Top-M truncation here."),
        geometry=dict(radius_m=radius,half_height_m=half,lookahead_s=T,cylinder_rule="one-delay swept body disk plus frozen horizontal margin; same-body local face support"),
        archive_summary_sha256=checkpoints["summary_sha"], selected_checkpoint_sha256=ENTRY["sha256"],
        replayed_clouds_are_archived=True, unit_test=dict(fractions=gates,pass_all=len(gates)==3 and min(gates.values())>0), cases=results)
    write(HERE / "halfspace_audit.json", document)
    cross.require(document["unit_test"]["pass_all"],f"D2 archived-frame coverage gate failed: {gates}")
    print(f"Audit and window coverage gate passed: {gates}",flush=True)


class Probe(cross.EpisodeTap):
    def __init__(self):
        super().__init__(cross.LAT)
        self.first_contact = None
        self.physics_ticks = []

    def install(self, env, t5):
        with cross.bind_attribute(native, "DecoupledExecution", PatchedLat):
            super().install(env, t5)
        base = env.base_env
        physics, plant_step = base._physics, base.step
        self.z = []
        update = env.controller.update

        def probe():
            if self.first_contact is None and base.physics_ticks > 0:
                contacts = bullet.getContactPoints(bodyA=int(base.DRONE_IDS[0]),physicsClientId=base.CLIENT)
                if any(c[2] != int(base.DRONE_IDS[0]) for c in contacts):
                    self.first_contact = base.physics_ticks

        def physics_wrapped(*args):
            probe()
            return physics(*args)

        def plant_wrapped(*args):
            out = plant_step(*args)
            probe()
            self.physics_ticks.append(base.physics_ticks)
            return out

        def update_wrapped(packet, state):
            out = update(packet, state)
            if packet is not None:
                self.z.append(env.controller.z_probe)
            return out
        base._physics, base.step, env.controller.update = physics_wrapped, plant_wrapped, update_wrapped
        cross.require(env.controller.layer.settings.time_limit == T and env.controller.layer.h == 4,"Frozen solver clock/horizon changed")
        return env


def rollout(task):
    suite, case, before, path, binding = task
    abc, runner = cross.ABC, cross.D_RUNNER
    actor,builder = POLICY
    tap = Probe()
    abc.base.agent, abc.base.contract, abc.base.step = actor,stage.ENV_CONTRACT,240000
    abc.base.builder = lambda obs:tap.build(builder,obs)
    with open(os.devnull,"w") as quiet, contextlib.redirect_stdout(quiet),torch.inference_mode():
        if suite.startswith("D"):
            make = runner.make_env
            with (cross.bind_attribute(runner,"make_env",lambda *args:tap.install(make(*args),False)),
                  cross.bind_attribute(runner,"replace_json",lambda *_:None)):
                nav = runner.evaluate_case(case,HERE / "_unwritten",ENTRY,cross.MANIFEST_D["fingerprint"])
            nav.pop("trace")
            cross.require(all(nav[k] == before["navigation"][k] for k in ("initial_digest","geometry_sha256","suite_fingerprint")),"D pairing drift")
        else:
            make = abc.RangeImageEnv
            with cross.bind_attribute(abc,"RangeImageEnv",lambda **kw:tap.install(make(**kw),False)):
                nav=abc.heldout_case(case)
            cross.require(nav["init"] == before["navigation"]["init"],"Opening/Forest pairing drift")
    metrics = tap.results()
    cross.require(max(metrics["halfspaces"],default=0)<=36 and len(tap.physics_ticks)==metrics["controller_ticks"], "Telemetry or M dimension mismatch")
    n = len(tap.velocity) if tap.first_contact is None else int(np.searchsorted(tap.physics_ticks,tap.first_contact,side="left"))
    pre = cross.scalar_motion(np.asarray(tap.velocity[:n]).reshape(-1,3),tap.initial_velocity)
    cross.save_episode(path,dict(binding=binding,model=DIFF,seed=43,chain="Patched-Lat",suite=suite,navigation=nav,
                                 execution=metrics,modulation=None, first_contact_tick=tap.first_contact,
                                 pre_contact=pre, vertical=dict(frames_with_rows=sum(z["kept_z"]>0 for z in tap.z),
                                                               rows_dropped=sum(z["dropped_rows"] for z in tap.z),
                                                               vertical_rows=sum(z["kept_z"] for z in tap.z))))
    return path


def main():
    global ENTRY,POLICY
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    cross.require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and torch.cuda.device_count()==0,"GPU visible")
    runtime={};cross.setup(runtime)
    stage.ENV_CONTRACT=stage.adaptation_contract()
    summary_path=PARENT / "stage5a_tier1_summary.json"
    initial_sha=sha(summary_path)
    summary=read(summary_path)
    ENTRY=next(e for e in summary["evaluations"]["new_checkpoints"] if e["id"]==f"{DIFF}_seed43_240000")
    ck=checkpoint_path(DIFF,240000)
    cross.require(sha(ck)==ENTRY["sha256"] and str(ck)==ENTRY["path"],"Frozen Stage 5A checkpoint drift")
    tasks=[]; case_by_id={c["id"]:c for s in SUITES for c in cross.CASES[s]}
    audit(case_by_id,dict(summary_sha=initial_sha))
    if args.audit_only:
        return
    binding=cross.digest(dict(ticket=TICKET, checkpoint=ENTRY["sha256"], benchmark=runtime["binding"],
                              patch=sha(HERE / "patched_halfspace.py"), probe=sha(Path(__file__))))
    for suite in SUITES:
        old=PARENT / "shards" / run_folder(DIFF).name / "240000" / suite
        target=HERE / "replays" / suite
        target.mkdir(parents=True,exist_ok=True)
        ids=[c["id"] for c in cross.CASES[suite]]
        original_binding=read(old / "complete.json")["binding"]
        cross.require(cross.validate_shard(old,original_binding,ids),f"Archived shard mismatch: {suite}")
        for case in cross.CASES[suite]:
            key=case["id"]
            before=cross.load_episode(old / (key+".json.gz"),original_binding,key)
            tasks.append((suite,case,before,target / (key+".json.gz"),binding))
    cross.require(len(tasks)==104,"Incorrect case roster")
    missing=[task for task in tasks if not task[3].exists()]
    state=dict(ticket=TICKET,status="evaluating",completed=len(tasks)-len(missing),total=len(tasks),
               workers=WORKERS,cuda_visible_devices="",training_steps=0)
    write(HERE / "run_status.json",state)
    if missing:
        POLICY=stage.load_candidate(DIFF,240000,ck)
        with ProcessPoolExecutor(WORKERS,mp_context=multiprocessing.get_context("fork")) as pool:
            for future in as_completed([pool.submit(rollout,task) for task in missing]):
                future.result()
                state["completed"]+=1
                write(HERE / "run_status.json",state)
                if state["completed"]%10==0 or state["completed"]==104:
                    print(f"Paired cases {state['completed']}/104",flush=True)
    from report_patch import report
    cross.require(sha(summary_path)==initial_sha and sha(ck)==ENTRY["sha256"],"Protected archive or checkpoint changed")
    report(tasks,bind=binding)
    state["status"]="complete"
    write(HERE / "run_status.json",state)


if __name__ == "__main__":
    main()
