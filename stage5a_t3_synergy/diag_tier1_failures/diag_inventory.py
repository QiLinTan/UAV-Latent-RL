"""Read immutable Tier 1 episode records and prepare the exact diagnostic cohort."""

from collections import Counter
from pathlib import Path
import math

import evaluate_cross_layer as cross
import eval_stage5a as frozen
from stage5_paths import BLACKBOX, DIFF, DIRECT, ZERO_LAT, SEED, checkpoint_path, read, run_folder, sha, write
from summarize_cross_layer import minimum_clearance, terminal


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
TICKET = "Stage5A-Diag-Tier1-Failures"
WORKERS = 9


def jerk(row):
    value = row.get("execution") or {}
    return math.sqrt(value["jerk_squared_sum"] / value["jerk_samples"]) if value.get("jerk_samples") else None


def episode_table(seal, cases):
    index = {(name, node, suite, row["navigation"]["id"]): row
             for node, groups in seal.items() for name, suites in groups.items() for suite, rows in suites.items() for row in rows}
    for name in (DIFF, BLACKBOX):
        for node in (200000, 240000):
            for suite, manifests in cases.items():
                folder = STAGE / "shards" / run_folder(name).name / str(node) / suite
                ids = [case["id"] for case in manifests]
                binding = read(folder / "complete.json")["binding"]
                cross.require(cross.validate_shard(folder, binding, ids), f"Missing or invalid Tier 1 shard {folder}")
                index.update({(name, node, suite, case): cross.load_episode(folder / f"{case}.json.gz", binding, case) for case in ids})
    return index


def safe_row(row):
    nav = row["navigation"]
    execution = row.get("execution") or {}
    return dict(terminal=terminal(row), minimum_clearance_m=minimum_clearance(row), terminal_contacts=nav.get("terminal_contacts"),
                duration_s=nav["duration_s"], jerk_rms_mps3=jerk(row), milestone=nav.get("milestone"),
                geodesic_progress_ratio=nav.get("geodesic_progress_ratio"), max_geodesic_progress_ratio=nav.get("max_geodesic_progress_ratio"),
                failure_bucket=nav.get("failure_bucket"), decisions=execution.get("decisions"),
                control_ticks=execution.get("controller_ticks"), jerk_samples=execution.get("jerk_samples"))


def inventory():
    audit = {}
    cross.setup(audit)
    frozen.ENV_CONTRACT = frozen.adaptation_contract()
    frozen.ARCHIVE_ABC = read(cross.HERE / "cross_repo_audit.json")["manifests"]["abc"]["fingerprint"]
    _, seal = frozen.load_archives()
    index = episode_table(seal, cross.CASES)
    summary_path = STAGE / "stage5a_tier1_summary.json"
    summary = read(summary_path)
    cross.require(summary["status"] == "complete" and summary["seed"] == SEED, "Stage 5A archive is incomplete")
    collisions, suites, tasks = [], {}, {}

    def add(name, node, suite, case, enrolled):
        key = name, node, suite, case
        tasks.setdefault(key, []).append(enrolled)

    for suite, manifests in cross.CASES.items():
        rows = [index[DIFF, 240000, suite, case["id"]] for case in manifests]
        stat = summary["sealed224"]["240000"][DIFF][suite]
        motion = [row["execution"] for row in rows]
        pooled = math.sqrt(sum(row["jerk_squared_sum"] for row in motion) / sum(row["jerk_samples"] for row in motion))
        cross.require(math.isclose(pooled, stat["actual_jerk_rms_mps3"], rel_tol=1e-12), "Unpaired Tier 1 summary or Jerk")
        individual = [{"scenario_id": row["navigation"]["id"], **safe_row(row)} for row in rows]
        suites[suite] = dict(episodes=len(rows), jerk_rms_mps3=pooled,
                             individual=sorted(individual, key=lambda x: x["jerk_rms_mps3"], reverse=True))
        for row in rows:
            case = row["navigation"]["id"]
            if terminal(row) == "collision":
                comparisons = {f"{name}@{node//1000}k": safe_row(index[name, node, suite, case]) for name, node in
                               ((DIFF, 240000), (DIFF, 200000), (BLACKBOX, 240000), (ZERO_LAT, 240000), (DIRECT, 240000))}
                collisions.append(dict(suite=suite, scenario_id=case, comparisons=comparisons))
                for name in (DIFF, BLACKBOX, ZERO_LAT):
                    add(name, 240000, suite, case, "A")
            if suite == "D1":
                for name in (DIFF, ZERO_LAT):
                    add(name, 240000, suite, case, "B")
            elif suite == "D4":
                for node in (120000, 160000, 240000):
                    add(DIFF, node, suite, case, "C")
                add(ZERO_LAT, 240000, suite, case, "approved_figure3_reference")
    cross.require(len(collisions) == 11 and len(tasks) == 141, "Unexpected original collision or replay roster")
    entries = {(row["id"].split("_seed43_")[0], row["checkpoint"]): row for row in summary["evaluations"]["new_checkpoints"]}
    entries[ZERO_LAT, 240000] = cross.ENTRIES["T3", SEED]["entry"]
    for name, node in {(name, node) for name, node, *_ in tasks}:
        item = entries[name, node]
        path = Path(item["path"])
        cross.require(path.is_file() and sha(path) == item["sha256"], f"Checkpoint digest mismatch {path}")
        if name != ZERO_LAT:
            cross.require(path == checkpoint_path(name, node), "Checkpoint source differs from Stage 5A archive")
    result = dict(ticket=TICKET, training_transitions=0, workers=WORKERS, cuda_visible_devices="", source_summary_sha256=sha(summary_path),
                  frozen_runtime_binding=audit["binding"], collisions=collisions, diff240_suite_jerk=suites,
                  diff240_d1=suites["D1"]["individual"], diff240_d4=suites["D4"]["individual"],
                  archived_d4={f"{name}@{node//1000}k": [safe_row(index[name, node, "D4", case["id"]]) | {"scenario_id": case["id"]}
                               for case in cross.CASES["D4"]] for name, node in ((DIFF, 200000), (BLACKBOX, 200000),
                                                       (BLACKBOX, 240000), (ZERO_LAT, 240000))},
                  replay_roster=[dict(model=name, checkpoint=node, suite=suite, scenario_id=case, sets=sets,
                                      archive_verification=(name, node, suite, case) in index)
                                 for (name, node, suite, case), sets in tasks.items()],
                  unique_replays=len(tasks), preregistered_step_match=len(tasks)-40, new_d4_probes_without_archive=40,
                  d4_zeroshot_reference_replays=20,
                  contact_counts=dict(Counter(row["suite"] for row in collisions)))
    write(HERE / "inventory_index.json", result)
    return result, tasks, index, entries
