"""Read historical Seed43 cohorts and emit the paired T5 evaluation report."""

import csv
import gzip
import json
from math import sqrt

import numpy as np

import evaluate_cross_layer as cross
from eval_stage5a import FIXED_ROSTER, fixed_id, reference_row
from report_stage5a import summarize as base_summary
from stage5_paths import BLACKBOX, DIFF, run_folder, sha
from summarize_cross_layer import (get_group, pair_rollouts, paired_metrics, passed_opening, terminal)
from t5_wiring import GROUP, HERE, NODES, PREFLIGHT, RUN, TICKET, modulation_summary
from wiring_environment import read, write


DIRECT = "T5-Direct"
ZERO = "T5-ZeroShot + UK-QP-V2.2-Lat"
LABELS = (GROUP, DIRECT, ZERO, DIFF, BLACKBOX)
FIXED_NODES = NODES[1:]
SEALED_NODES = NODES[-2:]
SUBSETS = ("ALL", "A_forest", "A_Stage0", "A_Stage1", "A_Stage2", "A_Stage3",
           "A_aperture", "B", "C", "D", "D1", "D2", "D3", "D4")
TIER1 = run_folder(DIFF).parents[1]


def load_tier1(label, node, suite, ids, archived):
    folder = TIER1 / "shards" / run_folder(label).name / str(node) / suite
    marker = read(folder / "complete.json")
    cross.require(cross.validate_shard(folder, marker["binding"], ids), f"Incomplete Tier 1 shard {folder}")
    cross.require(marker["binding"] == cross.digest(dict(
        ticket="Stage5A-Tier1-T3-Seed43-240k", benchmark=cross.RUN_BINDING,
        adapter=sha(TIER1 / "eval_stage5a.py"), checkpoint=archived["sha256"],
        group=label, node=node, suite=suite)), f"Unexpected source binding in {folder}")
    return [cross.load_episode(folder / f"{key}.json.gz", marker["binding"], key) for key in ids]


def attach_contact_archive(rows, label, node, suite):
    folder = TIER1 / "diag_tier1_failures/telemetry" / f"{label.lower()}_{node}" / suite
    for row in rows:
        path = folder / f"{row['navigation']['id']}.json.gz"
        if not path.exists():
            continue
        trace = cross.load_episode(path)
        cross.require(trace["verified_archive"] is True and terminal(row) == terminal(trace),
                      f"Tier 1 physical contact trace differs: {path}")
        contact = trace["contacts"][0]["physics_tick"] if trace["contacts"] else None
        frames = trace["frames"][1:]
        values = np.asarray([frame["j_actual_norm"] for frame in frames], dtype=float)
        old = row["execution"]
        cross.require(len(values) == old["jerk_samples"] and np.isclose(
            values @ values, old["jerk_squared_sum"], rtol=1e-8, atol=1e-7),
            f"Tier 1 contact trace Jerk mismatch: {path}")
        if contact is not None:
            values = values[[frame["physics_tick"] < contact for frame in frames]]
        row.update(first_contact_tick=contact, pre_contact=dict(
            jerk_squared_sum=float(values @ values), jerk_samples=len(values)))


def direct_t5(node, archived, abc_fingerprint):
    abc = read(cross.T5 / f"heldout_results/dynamic_43_{node}.json")
    cross.require(abc["entry"] == archived and abc["checkpoint_sha256"] == archived["sha256"]
                  and abc["suite_fingerprint"] == abc_fingerprint and len(abc["rows"]) == 144,
                  "T5 Direct ABC archive mismatch")
    by_id = {r["id"]: r for r in abc["rows"]}
    folder = cross.T5 / f"suite_d_results/dynamic_43_{node}"
    out = {}
    for suite, cases in cross.CASES.items():
        rows = []
        for case in cases:
            identifier = case["id"]
            execution = modulation = None
            if suite.startswith("D"):
                nav = read(folder / f"{identifier}.json")
                cross.require(nav["run"] == archived and nav["initial_digest"] == cross.digest(case["initial"])
                              and nav["geometry_sha256"] == case["geometry_sha256"]
                              and nav["suite_fingerprint"] == cross.MANIFEST_D["fingerprint"], f"D source {identifier}")
                with gzip.open(folder / nav["trace"], "rb") as stream:
                    trace = json.load(stream)
                velocity = np.asarray(trace["velocity_mps"], dtype=float)
                cross.require(trace["control_hz"] == 120 and np.isfinite(velocity).all()
                              and len(velocity)-1 == round(nav["duration_s"]*120), f"Direct D trace {identifier}")
                execution = cross.scalar_motion(velocity[1:], velocity[0])
            else:
                nav = by_id[identifier]
                samples = nav.get("modulation_trace")
                if samples:
                    modulation = [[r["alpha_t"], r["s_t"]] for r in samples]
            rows.append(reference_row(DIRECT, node, node, suite, dict(
                navigation=nav, execution=execution, modulation=modulation, pre_contact=None, seed=43)))
        out[suite] = rows
    return out


def load_archives():
    audit = read(cross.HERE / "cross_repo_audit.json")
    abc_fingerprint = audit["manifests"]["abc"]["fingerprint"]
    index = read(TIER1 / "stage5a_tier1_summary.json")
    cross.require(index["status"] == "complete" and index["seed"] == 43, "Tier 1 reference is incomplete")
    tier1 = {entry["id"]: entry for entry in index["evaluations"]["new_checkpoints"]}
    fixed, sealed, direct_entries = {}, {}, {}
    fixed_ids = [fixed_id(stage, case) for stage, case in FIXED_ROSTER]
    for node in FIXED_NODES:
        document = read(cross.T5 / f"standard_results/dynamic_43_{node}.json")
        entry = document["entry"]
        cross.require((entry["seed"], entry["model"], entry["checkpoint"]) == (43, "dynamic", node)
                      and document["checkpoint_sha256"] == entry["sha256"]
                      and [(r["stage"], r["case"]) for r in document["rows"]] == list(FIXED_ROSTER),
                      f"Direct fixed archive differs at {node}")
        direct_entries[node] = entry
        fixed[node] = {DIRECT: [reference_row(DIRECT, node, node, "fixed80", dict(
            seed=43, navigation={**nav, "id": fixed_id(nav["stage"], nav["case"])},
            execution=None, modulation=None, pre_contact=None)) for nav in document["rows"]]}
        for label in (DIFF, BLACKBOX):
            rows = load_tier1(label, node, "fixed80", fixed_ids, tier1[f"{label}_seed43_{node}"])
            pair_rollouts(rows, fixed[node][DIRECT])
            fixed[node][label] = rows
    frozen = cross.ENTRIES["T5", 43]["entry"]
    cross.require(all(direct_entries[240000][key] == frozen[key]
                      for key in ("id", "model", "seed", "checkpoint", "sha256")), "Direct 240k binding differs")
    zero = {}
    for suite, cases in cross.CASES.items():
        binding = cross.shard_binding("T5", 43, cross.LAT, suite)
        folder = cross.episode_path("T5", 43, cross.LAT, suite, cases[0]).parent
        ids = [case["id"] for case in cases]
        cross.require(cross.validate_shard(folder, binding, ids), f"Missing ZeroShot archive for {suite}")
        zero[suite] = [cross.load_episode(folder / f"{identifier}.json.gz", binding, identifier) for identifier in ids]
    for node in SEALED_NODES:
        sealed[node] = {DIRECT: direct_t5(node, direct_entries[node], abc_fingerprint),
                        ZERO: {suite: [reference_row(ZERO, node, 240000, suite, r) for r in rows]
                               for suite, rows in zero.items()}}
        for label in (DIFF, BLACKBOX):
            subsets = {}
            for suite, cases in cross.CASES.items():
                ids = [case["id"] for case in cases]
                rows = load_tier1(label, node, suite, ids, tier1[f"{label}_seed43_{node}"])
                attach_contact_archive(rows, label, node, suite)
                subsets[suite] = rows
            sealed[node][label] = subsets
        for suite in cross.CASES:
            for label in (ZERO, DIFF, BLACKBOX):
                pair_rollouts(sealed[node][label][suite], sealed[node][DIRECT][suite])
    metadata = dict(direct_source_checkpoints=direct_entries, zeroshot_source_checkpoint=240000,
                    frozen_tier1_summary_sha256=sha(TIER1 / "stage5a_tier1_summary.json"),
                    fixed_reference_rows=sum(len(rows) for arms in fixed.values() for rows in arms.values()),
                    sealed_reference_rows=sum(len(rows) for arms in sealed.values()
                                              for suites in arms.values() for rows in suites.values()))
    print("T5 Seed43 archived reference rosters and pairings verified", flush=True)
    return fixed, sealed, metadata


def rms(records):
    samples = sum(row["jerk_samples"] for row in records)
    return sqrt(sum(row["jerk_squared_sum"] for row in records)/samples) if samples else None


def summarize(rows):
    out = base_summary(rows)
    archived = [row["execution"] for row in rows if (row["execution"] or {}).get("jerk_samples") is not None]
    contact = [row["pre_contact"] for row in rows if row.get("pre_contact") is not None]
    n = len(rows)
    opening_flags = [passed_opening(row) for row in rows]
    opened = [row for row, passed in zip(rows, opening_flags, strict=True) if passed is True]
    has_opening = any(passed is not None for passed in opening_flags)
    trace = [frame[4:] for row in rows for frame in row.get("modulation_timeline", [])]
    out.update(jerk_full=out["actual_jerk_rms_mps3"], jerk_full_coverage=len(archived),
               jerk_full_available_only=rms(archived), jerk_pre_contact=rms(contact) if len(contact) == n else None,
               jerk_pre_contact_coverage=len(contact), jerk_pre_contact_available_only=rms(contact),
               jerk_pre_contact_samples=sum(r["jerk_samples"] for r in contact),
               true_openings=len(opened) if has_opening else None,
               arrivals_after_opening=sum(terminal(row) == "success" for row in opened) if has_opening else None,
               t5_modulation_episodes=(sum(r["modulation"] is not None for r in rows)
                                       if rows[0]["model"] in (GROUP, DIRECT, ZERO) else None),
               modulation=modulation_summary(trace) if trace else None)
    return out


def paired_contact(candidate, reference):
    stored = {row["navigation"]["id"]: row.get("pre_contact") for row in reference}
    pairs = [(row["pre_contact"], stored[row["navigation"]["id"]]) for row in candidate
             if row.get("pre_contact") is not None and stored[row["navigation"]["id"]] is not None]
    left = rms([row[0] for row in pairs])
    right = rms([row[1] for row in pairs])
    return dict(episodes=len(pairs), candidate_rms_mps3=left, reference_rms_mps3=right,
                candidate_minus_reference_mps3=left-right if left is not None and right is not None else None)


def training_table():
    out = {}
    for label, folder in ((GROUP, RUN), (DIFF, run_folder(DIFF)), (BLACKBOX, run_folder(BLACKBOX))):
        telemetry = [json.loads(line) for line in (folder / "training_telemetry.jsonl").read_text().splitlines()]
        cross.require([point["step"] for point in telemetry] == list(range(2000, 240001, 2000)),
                      f"Training telemetry coverage differs for {label}")
        out[label] = dict(result=read(folder / "completed.json"), contract=read(folder / "run_contract.json"),
                          promotions=[p for point in telemetry for p in point["promotions"]], telemetry=telemetry)
    return out


def csv_item(dataset, node, label, suite, stats, source):
    flat = {key: value for key, value in stats.items() if not isinstance(value, dict)}
    for tag, stats_by_tag in (stats["modulation"] or {}).items():
        if isinstance(stats_by_tag, dict):
            flat.update({f"{tag}_{field}": value for field, value in stats_by_tag.items()})
        else:
            flat[tag + "_mean"] = stats_by_tag
    return dict(dataset=dataset, transition=node, seed=43, model=label, suite=suite, source_checkpoint=source, **flat)


def generate_report(candidate, entries, fixed, sealed, audit):
    fixed_stats, sealed_stats, pairs, items = {}, {}, {}, []
    for node, arms in fixed.items():
        rows = candidate[node, "fixed80"]
        arms = {GROUP: rows, **arms}
        fixed_stats[node] = {}
        for label, arm in arms.items():
            if label != GROUP:
                pair_rollouts(rows, arm)
            stats = {"ALL": summarize(arm)}
            stats.update({f"Stage{stage}": summarize([r for r in arm if r["navigation"]["stage"] == stage])
                          for stage in range(4)})
            fixed_stats[node][label] = stats
            items.extend(csv_item("fixed80", node, label, key, value, node) for key, value in stats.items())
    for node, arms in sealed.items():
        current = {suite: candidate[node, suite] for suite in cross.SUITES}
        arms = {GROUP: current, **arms}
        pairs[node] = {}
        sealed_stats[node] = {}
        for label, arm in arms.items():
            if label != GROUP:
                paired = {suite: pair_rollouts(current[suite], arm[suite]) for suite in cross.SUITES}
                pairs[node][label] = {suite: paired_metrics(rows) for suite, rows in paired.items()}
                pairs[node][label]["ALL"] = paired_metrics([row for rows in paired.values() for row in rows])
                for suite in (*cross.SUITES, "ALL"):
                    pairs[node][label][suite]["jerk_pre_contact_on_paired_coverage"] = paired_contact(
                        get_group(current, suite), get_group(arm, suite))
            stats = {key: summarize(get_group(arm, key)) for key in SUBSETS}
            sealed_stats[node][label] = stats
            items.extend(csv_item("sealed224", node, label, key, value, 240000 if label == ZERO else node)
                         for key, value in stats.items())
    report = dict(ticket=TICKET, seed=43, status="complete", preflight=read(PREFLIGHT), training=training_table(),
                  evaluation=dict(fixed_cases=400, sealed_cases=448, workers=9, cuda_visible_devices="",
                                  solver_time_limit_ms=1000/15, solver_retries=0,
                                  checkpoint_entries=entries, archive_audit=audit),
                  fixed80=fixed_stats, sealed224=sealed_stats, sealed_paired_delta=pairs,
                  jerk_policy=dict(units="m/s^3", pool="Divide sum of squared vector jerks by 120 Hz sample count",
                                   first_contact="Exclude velocity/jerk samples at or beyond first 240 Hz physical contact",
                                   partial="Whole-group estimates are null when any episode lacks data. "
                                           "Coverage and available-only estimates are reported separately.",
                                   legacy_sources="Tier 1 physical contact telemetry is used only on verified cases. "
                                                  "No contact times were imputed and historical episodes were never rerun."),
                  modulation_timeline_columns=["physics_tick_240Hz", "x_m", "y_m", "z_m",
                                               "u_kin", "u_clear", "u_corridor", "u_goal", "alpha_t", "s_t"])
    from plot_t5 import build_plots

    build_plots(report, candidate, sealed)
    target = HERE / "master_t5_vs_t3_seed43.csv"
    fields = list(dict.fromkeys(key for row in items for key in row))
    with target.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)
    target.with_suffix(".tmp").replace(target)
    with target.open(newline="", encoding="utf-8") as stream:
        actual = list(csv.DictReader(stream))
    cross.require(len(actual) == 240 and len({(r["dataset"], r["transition"], r["model"], r["suite"])
                                             for r in actual}) == len(actual), "Master CSV roster differs")
    write(HERE / "stage5a_t5_seed43_summary.json", report)
