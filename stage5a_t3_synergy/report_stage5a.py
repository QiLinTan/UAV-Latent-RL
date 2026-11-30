"""Build a Seed43 comparison from checksummed new cases and immutable references."""

from collections import Counter
import csv
import json
from statistics import mean

from stage5_paths import (ARM_ORDER, BLACKBOX, DIFF, DIRECT, FIXED_NODES, HERE, LAST, RUNS, SEALED_NODES, SEED,
                          TICKET, ZERO_LAT, read, run_folder, write)
from summarize_cross_layer import (execution_metrics, get_group, navigation_metrics, pair_rollouts, paired_metrics,
                                   terminal, windows)


PAIN = ("A_aperture", "D2", "D3", "D4")


def summarize(rows):
    counts = dict(Counter(map(terminal, rows)))
    nav = navigation_metrics(rows)
    nav.update(terminal_counts=counts,
               mean_path_all_m=mean(row["navigation"]["path_length_m"] for row in rows),
               mean_time_all_s=mean(row["navigation"]["duration_s"] for row in rows))
    return {**nav, **execution_metrics(rows)}


def collect_training():
    records = {}
    for group in RUNS:
        folder = run_folder(group)
        telemetry = [json.loads(line) for line in (folder / "training_telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        if [point["step"] for point in telemetry] != list(range(2000, LAST+1, 2000)):
            raise RuntimeError(f"Training telemetry coverage mismatch: {group}")
        tail = [point for point in telemetry if point["step"] > 160000]
        ratios = [point["near_over_far"] for point in tail]
        gradient = dict(ratio_mean=mean(ratios), ratio_min=min(ratios), ratio_max=max(ratios),
                        windows_in_smoke_band=sum(.25 <= value <= 4 for value in ratios), windows=len(ratios),
                        by_obstacle_stage={str(stage): dict(windows=len(items), mean=mean(items) if items else None)
                                           for stage in range(4) for items in [[row["near_over_far"] for row in tail
                                                                              if row["obstacle_stage"] == stage]]})
        records[group] = dict(result=read(folder / "completed.json"), contract=read(folder / "run_contract.json"),
                              promotions=[p for point in telemetry for p in point["promotions"]],
                              gradient_160k_to_240k=gradient,
                              q_abs_max=max(row["q_abs_max"] for row in telemetry if row["q_abs_max"] is not None),
                              telemetry=telemetry)
    return records


def pain_evidence(candidate, reference, pairs):
    stats = paired_metrics(pairs)
    left = {row["navigation"]["id"]: windows(row)[0] for row in candidate}
    right = {row["navigation"]["id"]: windows(row)[0] for row in reference}
    if left.keys() != right.keys():
        raise RuntimeError("Unmatched E03 cases")
    cleared = [case for case in left if right[case] > 0 and left[case] == 0]
    introduced = [case for case in left if left[case] > 0 and right[case] == 0]
    opening = None if stats["gained_opening"] is None else stats["gained_opening"] - stats["lost_opening"]
    return dict(paired=stats, case_deltas=pairs, net_timeout_repairs=stats["resolved_timeout"]-stats["new_timeout"],
                net_opening_repairs=opening, net_e03_episode_repairs=len(cleared)-len(introduced),
                net_e03_windows_removed=sum(right.values())-sum(left.values()), e03_cleared_cases=cleared,
                e03_introduced_cases=introduced)


def release_decision(sealed, pairs):
    last = str(LAST)
    scores = sealed[last]
    relationships = pairs[last]
    refs = (BLACKBOX, ZERO_LAT)
    conditions = {
        "sealed_arrivals_improve_vs_both": all(relationships[ref]["ALL"]["paired"]["arrival_delta"] > 0 for ref in refs),
        "sealed_collisions_do_not_increase_vs_either": all(scores[DIFF]["ALL"]["collisions"] <= scores[ref]["ALL"]["collisions"]
                                                            for ref in refs),
        "painpoint_arrivals_improve_vs_both": all(sum(relationships[ref][suite]["paired"]["arrival_delta"]
                                                       for suite in PAIN) > 0 for ref in refs),
    }
    return dict(recommend_direct_release=all(conditions.values()), proposed_criteria=conditions,
                checked_step=LAST, reference_labels=list(refs),
                evidence={ref: dict(sealed_net_arrivals=relationships[ref]["ALL"]["paired"]["arrival_delta"],
                                    sealed_collision_delta=scores[DIFF]["ALL"]["collisions"]-scores[ref]["ALL"]["collisions"],
                                    painpoint_net_arrivals=sum(relationships[ref][s]["paired"]["arrival_delta"] for s in PAIN))
                          for ref in refs},
                interpretation="Seed43 comparison for deciding whether to spend Tier 2 compute. Tier 2 is a separate run.")


def csv_line(evaluation, step, group, subset, stats, source_step):
    field_status = "collected" if stats["decisions"] is not None else (
        "partial" if stats["actual_jerk_rms_mps3"] is not None else "not_collected")
    return dict(evaluation=evaluation, seed=SEED, checkpoint=step, source_checkpoint=source_step,
                model=group, subset=subset,
                source="new_lat" if group in RUNS else "t4_archive" if group == DIRECT else "stage3_5_archive",
                execution_field_status=field_status,
                **{k: v for k, v in stats.items() if not isinstance(v, dict)})


def save_csv(rows):
    path = HERE / "master_seed43_comparison.csv"
    temp = path.with_suffix(".tmp")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def recovery_evidence():
    old = HERE / "initial_pause_117099.json"
    blackbox_pause = HERE / "blackbox_pause_179422.json"
    replayed = HERE / "recovery_frame_117099.json"
    path = HERE / "solver_fallback_events.jsonl"
    retry_path = HERE / "solver_retry_events.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    retries = [json.loads(line) for line in retry_path.read_text(encoding="utf-8").splitlines()] if retry_path.exists() else []
    abandoned = [row for row in events if row["group"] == BLACKBOX and 179322 <= row["step"] <= 179422
                 and "retry_count" not in row]
    return dict(prior_pause=read(old) if old.exists() else None,
                prior_blackbox_pause=read(blackbox_pause) if blackbox_pause.exists() else None,
                checkpoint_restore_probe=read(HERE / "recovery_restore_probe.json"),
                blackbox_checkpoint_restore_probe=read(HERE / "blackbox_restore_probe.json"),
                wrapper_probe=read(HERE / "fallback_patch_preflight.json"),
                retry_probe=read(HERE / "retry_patch_preflight.json"),
                replayed_step_117099=read(replayed) if replayed.exists() else None,
                discarded_previous_attempt_fallback_events=abandoned,
                training_fallback_events=[row for row in events if row not in abandoned],
                training_retry_events=retries,
                retry_policy="One extra native solve on identical inputs after MaxTime in Blackbox offline training. No evaluation retry.")


def generate_report(candidate, entries, fixed, sealed, audit):
    table, fixed_stats, sealed_stats, pairs = [], {}, {}, {}
    for node in FIXED_NODES:
        fixed_stats[str(node)] = levels = {}
        for group in (*RUNS, DIRECT):
            rows = fixed[node] if group == DIRECT else candidate[group, node, "fixed80"]
            pair_rollouts(rows, fixed[node])
            levels[group] = {key: summarize(items) for key, items in (
                ("ALL", rows), *((f"Stage{s}", [row for row in rows if row["navigation"]["stage"] == s]) for s in range(4)))}
            table.extend(csv_line("fixed80", node, group, key, stats, node) for key, stats in levels[group].items())

    for node in SEALED_NODES:
        by_group = {group: {suite: candidate[group, node, suite] for suite in sealed[node][DIRECT]} for group in RUNS}
        by_group.update(sealed[node])
        sealed_stats[str(node)] = cohorts = {}
        pairs[str(node)] = comparisons = {}
        for group in ARM_ORDER:
            suites = by_group[group]
            checks = tuple(suites) + ("ALL", "D", "A_all", "A_Stage0", "A_Stage1", "A_Stage2", "A_Stage3")
            cohorts[group] = {key: summarize(get_group(suites, key)) for key in checks}
            source_node = node if group in (*RUNS, DIRECT) else LAST
            table.extend(csv_line("sealed224", node, group, key, stats, source_node) for key, stats in cohorts[group].items())
            if group != DIFF:
                comparisons[group] = {}
                for suite in (*suites, "ALL"):
                    lhs, rhs = get_group(by_group[DIFF], suite), get_group(suites, suite)
                    joined = pair_rollouts(lhs, rhs)
                    comparisons[group][suite] = pain_evidence(lhs, rhs, joined)

    training = collect_training()
    report = dict(ticket=TICKET, seed=SEED, status="complete", training=training, fixed80=fixed_stats,
                  sealed224=sealed_stats, sealed_paired_deltas=pairs, tier2=release_decision(sealed_stats, pairs),
                  recovery=recovery_evidence(),
                  evaluations=dict(fixed_cases=800, sealed_cases=896, cpu_workers=9, cuda_visible_devices="",
                                   archive_rollouts_repeated=0, historical_zeroshot_checkpoint=LAST,
                                   missing_field_status="not_collected", frozen_stage3_5=audit,
                                   new_checkpoints=list(entries.values())),
                  gate_definition=dict(nonfinite_or_crash="pause", q_and_loss="|Q|max >500 with strictly rising loss in three consecutive 2k windows",
                                       cpu_fallback="strictly >1.0% in any rolling 10k transitions",
                                       gradient_ratio="record only for Tier 1"))
    write(HERE / "stage5a_tier1_summary.json", report)
    save_csv(table)
    from plot_stage5a import generate

    generate(report)
    return report
