"""Deterministic, evidence-based attribution and tabular diagnostic output."""

from collections import Counter
import csv
import json
from statistics import mean, median

import numpy as np

import evaluate_cross_layer as cross
from diag_inventory import HERE, TICKET, WORKERS
from diag_trace import geometry
from stage5_paths import BLACKBOX, DIFF, ZERO_LAT, write
from metrics import mine_labels


HZ = 120
PHYSICS = 240
JERKS = ("jerk_full", "jerk_pre_contact", "jerk_excl_last_0p25s", "jerk_ref_cmd", "max_single_tick_jerk")


def data(path, name, node, suite, case):
    return cross.load_episode(path((name, node, suite, case)))


def a(frames, key):
    return np.asarray([row[key] for row in frames], dtype=float)


def contact_tick(trace):
    return trace["contacts"][0]["physics_tick"] if trace["contacts"] else None


def rms(energy, count):
    return float(np.sqrt(energy/count)) if count else None


def pooled(rows, prefix):
    return rms(sum(row[prefix+"_squares"] for row in rows), sum(row[prefix+"_samples"] for row in rows))


def d1_metrics(trace):
    frames = trace["frames"]
    j = a(frames[1:], "j_actual_norm")
    contact = contact_tick(trace)
    ticks = a(frames[1:], "physics_tick")
    idx = int(j.argmax())
    ref = a(frames, "v_ref")
    jr = np.linalg.norm(np.diff(np.diff(ref, axis=0, prepend=[np.zeros(3)]), axis=0), axis=1)*HZ**2
    result = dict(model=trace["model"], scenario_id=trace["navigation"]["id"], terminal=trace["navigation"]["terminal"],
                  first_contact_physics_tick=contact, first_contact_s=contact/PHYSICS if contact is not None else None,
                  max_single_tick_jerk=float(j[idx]), peak_s=float(ticks[idx]/PHYSICS),
                  peak_has_contact=frames[idx+1]["has_contact"],
                  peak_contact_time_difference_s=float((ticks[idx]-contact)/PHYSICS) if contact is not None else None)
    pre = j if contact is None else j[ticks<contact]
    for key, samples in zip(JERKS[:4], (j, pre, j[ticks <= ticks[-1]-.25*PHYSICS], jr), strict=True):
        energy = float(samples@samples)
        result.update({key:rms(energy, len(samples)), key+"_squares":energy, key+"_samples":len(samples)})
    return result


def approach(trace):
    frames = trace["frames"]
    d = a(frames, "hazard_distance")
    contact = contact_tick(trace)
    stop = int(np.searchsorted(a(frames, "physics_tick"), contact)) if contact is not None else int(d.argmin())
    stop = max(1, stop)
    window = frames[max(0, stop-HZ):stop]
    v, attitude = a(window, "v_actual"), a(window, "rpy")
    dec = trace["decisions"]
    return dict(terminal=trace["navigation"]["terminal"], horizontal_mps=float(np.linalg.norm(v[:, :2], axis=1).mean()),
                abs_pitch_deg=float(np.rad2deg(np.abs(attitude[:, 1])).mean()),
                vertical_speed_share=float(np.mean(np.abs(v[:, 2])/np.maximum(np.linalg.norm(v, axis=1), 1e-12))),
                mean_M=float(np.mean([dec[frame["decision"]]["M"] for frame in window])),
                mean_abs_height_m=float(np.mean(a(window, "p")[:, 2])), closest_approach_p=frames[stop]["p"] if stop < len(frames) else frames[-1]["p"],
                window_anchor="first_physical_contact" if contact is not None else "closest_approach_to_same_obstacle")


def collision(trace, case):
    frames, dec = trace["frames"], trace["decisions"]
    t0 = contact_tick(trace)
    cross.require(t0 is not None, f"Collision has no observed contact tick: {case['id']}")
    earliest = [x for x in trace["contacts"] if x["physics_tick"] == t0]
    hit = max(earliest, key=lambda x: x["force_n"])
    cross.require(hit["obstacle"] == trace["hazard"], f"First contact differs from archived hazard: {case['id']}")
    before = a(frames, "physics_tick") < t0
    evidence = [fr for fr, yes in zip(frames, before) if yes and fr["physics_tick"] >= t0-.3*PHYSICS]
    close = [fr for fr in evidence if fr["hazard_distance"] <= .10]
    window = close or evidence
    coverage = np.asarray([f["hazard_coverage"] for f in window], dtype=bool)
    decision_ids = sorted({f["decision"] for f in window})
    recent = [d for d in dec if t0-.5*PHYSICS <= d["physics_tick"] < t0]
    rejected = [d["status"] for d in recent if d["fallback"] or d["status"] == "MaxTime"]
    aligned = [fr for fr in window if fr["hazard_coverage"][3]]
    matched_decisions = {fr["decision"] for fr in aligned}
    max_xi = max((dec[i]["xi_max"] or 0. for i in matched_decisions), default=0.)
    speed = np.einsum("ij,ij->i", a(window, "v_actual"), a(window, "hazard_direction"))
    ref_speed = np.einsum("ij,ij->i", a(window, "v_ref"), a(window, "hazard_direction"))
    deceleration = -np.einsum("ij,ij->i", a(window, "a_actual"), a(window, "hazard_direction"))
    distance = a(window, "hazard_distance")
    p0 = a(window, "p")[0]
    pref = np.vstack((p0, p0 + np.cumsum(a(window[1:], "v_ref"), axis=0)/HZ))
    landmark = next((b for b in case["map"]["obstacles"] if b["name"] == trace["hazard"]), None)
    if landmark:
        center, half = np.asarray(landmark["position"]), np.asarray(landmark["half_extents"])
        ref_clearance = geometry(pref, np.array([center-half]), np.array([center+half]))[0]
    else:
        ref_clearance = pref[:, 2]-.062
    stop_margin = np.maximum(speed, 0)**2/(2*cross.FREEZE["parameters"]["a_eff"]) - np.maximum(distance, 0)
    insufficient_braking = bool(np.any((stop_margin > .005) & (speed > .05) & (ref_speed > .02)) and ref_clearance.min() < 0)
    if rejected:
        bucket, subcause, confidence = "C4", "native_fallback_or_timeout", "direct"
    elif not close:
        bucket, subcause, confidence = "unresolved", "no_precontact_sample_inside_safety_band", "insufficient"
    elif not aligned:
        bucket, subcause, confidence = "C1", "halfspace_filter_or_direction" if coverage[:, 0].any() else "no_same_obstacle_lidar_echo", "direct"
    elif max_xi > .01 or insufficient_braking:
        bucket, subcause, confidence = "C2", "safety_slack" if max_xi > .01 else "insufficient_braking_margin", "direct" if max_xi > .01 else "inferred"
    elif ref_clearance.min() >= 0:
        bucket, subcause, confidence = "C3", "reference_clear_actual_contact", "inferred"
    else:
        bucket, subcause, confidence = "unresolved", "reference_encroachment_without_verified_slack_or_braking", "insufficient"
    return dict(scenario_id=case["id"], suite=case["topology"], bucket=bucket, mechanism=subcause, attribution_confidence=confidence,
                obstacle=hit["obstacle"], contact_physics_tick=t0, contact_point=hit["point"], contact_normal=hit["outward_normal"],
                close_control_ticks=len(close), same_obstacle_echo_fraction=float(coverage[:, 0].mean()),
                near_voxel_fraction=float(coverage[:, 1].mean()), aligned_halfspace_fraction=float(coverage[:, 3].mean()),
                covered_Xi_max=float(max_xi), speed_slack_zeta_max=max((dec[i]["zeta"] or 0. for i in decision_ids), default=0.),
                inward_speed_max_mps=float(speed.max()), inward_ref_speed_max_mps=float(ref_speed.max()),
                observed_inward_deceleration_max_mps2=float(np.maximum(deceleration, 0.).max()),
                conservative_stopping_margin_max_m=float(stop_margin.max()), projected_ref_min_clearance_m=float(ref_clearance.min()),
                recent_solver_failures=rejected)


def d4_metrics(trace, case):
    nav, frames, dec = trace["navigation"], trace["frames"], trace["decisions"]
    p = a(frames, "p")
    labels = mine_labels(case, p)
    labels_tail = labels[-4*HZ:]
    tail = frames[-4*HZ:]
    intent = np.asarray([dec[ir["decision"]]["v_RL"] for ir in tail]); ref = a(tail, "v_ref")
    intent_speed, ref_speed = np.linalg.norm(intent, axis=1), np.linalg.norm(ref, axis=1)
    low = intent_speed < .2
    suppressed = (intent[:, 1] >= .2) & (ref_speed < .1)
    walls = []
    for fr in tail:
        d = dec[fr["decision"]]
        normals = np.asarray(d["normals"]).reshape(-1, 3)
        active = np.asarray(d["active"], dtype=bool) if d["active"] is not None else np.zeros(len(normals), bool)
        walls.append(bool(np.any(normals[active, 0] > .6) and np.any(normals[active, 0] < -.6)))
    entered = nav["milestone"]["entered_junction"]
    wrong = "right" if case["details"]["target_arm"] == "left" else "left"
    if nav["terminal"] == "success":
        bucket = "success"
    elif nav["terminal"] != "timeout":
        bucket = "M4"
    elif not entered:
        bucket = "M1"
    elif float(np.mean(labels_tail == wrong)) > .5:
        bucket = "M3"
    elif float(np.mean(np.isin(labels_tail, ("junction", "stem")))) >= .5:
        bucket = "M2"
    else:
        bucket = "unresolved_target_arm_timeout"
    mechanism = ("actor_low_speed" if low.mean() >= .5 else "forward_intent_qp_suppression" if suppressed.mean() >= .5
                 else "mixed_or_nonforward_intent") if bucket == "M1" else None
    actual_mean = float(np.linalg.norm(a(tail, "v_actual"), axis=1).mean())
    subtype = None
    if bucket == "M1" and mechanism == "mixed_or_nonforward_intent":
        subtype = ("nonforward_intent_braked_to_standstill" if actual_mean < .01 else
                   "nonforward_intent_reduced_to_crawl" if actual_mean < .1 else "continued_stem_motion_without_entry")
    return dict(model=trace["model"], checkpoint=trace["checkpoint"], index=case["index"], scenario_id=case["id"],
                terminal=nav["terminal"], bucket=bucket, mechanism=mechanism, m1_subtype=subtype, entered_junction=entered,
                entered_target_arm=nav["milestone"]["entered_target_arm"], wrong_arm_entries=nav["milestone"]["wrong_arm_entries"],
                geodesic_progress=nav["geodesic_progress_ratio"], max_geodesic_progress=nav["max_geodesic_progress_ratio"],
                final_zone=str(labels[-1]), terminal_x=float(p[-1, 0]), terminal_y=float(p[-1, 1]),
                tail_actor_speed=float(intent_speed.mean()), tail_ref_speed=float(ref_speed.mean()),
                tail_actor_forward=float(intent[:, 1].mean()), tail_ref_forward=float(ref[:, 1].mean()),
                tail_actual_speed=actual_mean, tail_actor_abs_lateral=float(np.abs(intent[:, 0]).mean()),
                actor_low_fraction=float(low.mean()), forward_suppression_fraction=float(suppressed.mean()),
                active_opposed_sidewall_fraction=float(np.mean(walls)),
                joint_suppression_opposed_fraction=float(np.mean(suppressed & np.asarray(walls))))


def save_csv(name, rows):
    path = HERE / name
    temp = path.with_suffix(".tmp")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    temp.replace(path)


def analyze(inventory, tasks, path):
    cases = {c["id"]: c for cases in cross.CASES.values() for c in cases}
    d1, d4, collisions = [], [], []
    for model, node, suite, case in tasks:
        if suite in ("D1", "D4"):
            tr = data(path, model, node, suite, case)
            (d1 if suite == "D1" else d4).append(d1_metrics(tr) if suite == "D1" else d4_metrics(tr, cases[case]))
    for row in inventory["collisions"]:
        suite, case = row["suite"], row["scenario_id"]
        diff = data(path, DIFF, 240000, suite, case)
        record = collision(diff, cases[case])
        for label, trace in (("diff", diff), ("blackbox", data(path, BLACKBOX, 240000, suite, case)),
                             ("zeroshot_lat", data(path, ZERO_LAT, 240000, suite, case))):
            record.update({label+"_"+key:val for key, val in approach(trace).items()})
        collisions.append(record)
    d4diff = [row for row in d4 if row["model"] == DIFF and row["checkpoint"] == 240000]
    d1diff = [row for row in d1 if row["model"] == DIFF]
    full, pre = (pooled(d1diff, key) for key in JERKS[:2])
    cross.require(np.isclose(full, inventory["diff240_suite_jerk"]["D1"]["jerk_rms_mps3"], rtol=1e-8), "D1 pooled Jerk mismatch")
    cohorts = {}
    for name, rows in (("success", [r for r in d1diff if r["terminal"] == "success"]),
                       ("failure", [r for r in d1diff if r["terminal"] != "success"])):
        cohorts[name] = dict(count=len(rows), bands={k:dict(mean=mean(r[k] for r in rows if r[k] is not None),
                                                          median=median(r[k] for r in rows if r[k] is not None)) for k in JERKS})
    evolution = {}
    for group, node in {(r["model"],r["checkpoint"]) for r in d4}:
        rows = [r for r in d4 if (r["model"],r["checkpoint"]) == (group,node)]
        evolution[f"{group}@{node//1000}k"] = dict(arrivals=sum(r["terminal"] == "success" for r in rows), n=len(rows),
            entered_junction=sum(r["entered_junction"] for r in rows), mean_geodesic_progress=mean(r["geodesic_progress"] for r in rows),
            source="new_light_replay" if node in (120000, 160000) else "verified_replay")
    for label, rows in inventory["archived_d4"].items():
        if label not in evolution:
            evolution[label] = dict(arrivals=sum(r["terminal"] == "success" for r in rows), n=len(rows),
                entered_junction=sum(r["milestone"]["entered_junction"] for r in rows),
                mean_geodesic_progress=mean(r["geodesic_progress_ratio"] for r in rows), source="archived")
            name, node = label.split("@")
            d4.extend(dict(model=name, checkpoint=int(node[:-1])*1000, **row) for row in rows)
    report = dict(ticket=TICKET, status="complete", training_steps=0, workers=WORKERS, cuda_visible_devices="",
                  archived_replays=101, new_d4_checkpoint_probes=40, additional_approved_d4_reference=20, replay_total=len(tasks),
                  d1=dict(full_pooled=full, pre_contact_pooled=pre, excl_last_pooled=pooled(d1diff, JERKS[2]),
                          reference_pooled=pooled(d1diff, JERKS[3]), cohorts=cohorts,
                          at_or_after_first_contact_jerk_energy_fraction=1-sum(r[JERKS[1]+"_squares"] for r in d1diff)
                              /sum(r[JERKS[0]+"_squares"] for r in d1diff)),
                  collision_counts=dict(Counter(r["bucket"] for r in collisions)), collision_rows=collisions,
                  d4=dict(failure_buckets=dict(Counter(r["bucket"] for r in d4diff if r["bucket"]!="success")),
                          m1_mechanisms=dict(Counter(r["mechanism"] for r in d4diff if r["bucket"]=="M1")),
                          m1_subtypes=dict(Counter(r["m1_subtype"] for r in d4diff if r["m1_subtype"])), evolution=evolution),
                  definitions=dict(coverage_order=["same_body_lidar_cone30", "same_body_hit_contributes_to_T3_near_voxel_cone30",
                      "halfspace_cone30", "halfspace_cone35"], safety_clearance_m=.10,
                      d_gt_min="Exact signed center-to-box or ground-surface distance minus the frozen 0.062 m radius. Add the radius to recover the center-to-surface distance.",
                      impact_decomposition="120 Hz finite differences, physics contact sampled at 240 Hz. First-contact split attributes timing, not a counterfactual.",
                      collision_priority="C4 then C1 when no aligned coverage inside the safety band, then C2 if slack or stopping margin supports it, then C3 if the integrated reference stays clear. Insufficient evidence is unresolved.",
                      d4_tail="Final four seconds. M1 dominant mechanism requires at least half the ticks. Opposed sidewalls are tested separately.",
                      light_replays="D4 at 120k and 160k had no archived Stage 5A baseline."))
    save_csv("d1_jerk_decomposition.csv", d1)
    save_csv("collisions_11_table.csv", collisions)
    save_csv("d4_episode_trace_summary.csv", d4)
    from diag_plots import render
    render(report, d1diff, d4diff, cases, path)
    write(HERE / "diag_summary.json", report)
