"""Import frozen Direct rows, then aggregate and plot the paired benchmark."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

TERMINALS = (
    "success", "collision", "timeout", "xy_bound",
    "low_height_bound", "high_height_bound", "attitude_bound",
)
MILESTONES = {"D1": "beam_plane_cleared", "D2": "through_window",
              "D3": "first_bend", "D4": "entered_junction"}
OTHER_GROUPS = ("ALL", "A_all", "D", "A_Stage0", "A_Stage1", "A_Stage2", "A_Stage3")
TIMING_PERCENTILES = (50, 95, 99, 100)


def terminal(episode):
    nav = episode["navigation"]
    return nav.get("terminal", nav.get("terminal_class"))


def passed_opening(episode):
    nav = episode["navigation"]
    if episode["suite"] == "A_aperture":
        return nav["passed"]
    if episode["suite"] == "D2":
        return nav["milestone"]["through_window"]
    return None


def windows(episode):
    nav = episode["navigation"]
    if episode["suite"].startswith("D"):
        return nav["stalled_windows"], nav["stall_windows"]
    return nav["stall_windows"], nav["windows_at_least_4s"]


def minimum_clearance(episode):
    nav = episode["navigation"]
    return nav.get("clearance_min_m", nav.get("min_clearance_m"))


def wall_contact(episode):
    if episode["suite"] not in ("D3", "D4"):
        return None
    return terminal(episode) == "collision" and any(
        contact["name"] not in ("floor", "roof", "ground_plane")
        for contact in episode["navigation"]["terminal_contacts"])


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(mean(values)) if values else None


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def percentiles(output, prefix, values, quantiles):
    estimates = np.percentile(values, quantiles).tolist() if len(values) else [None] * len(quantiles)
    for q, estimate in zip(quantiles, estimates, strict=True):
        output[f"{prefix}_{'max' if q == 100 else 'p' + str(q)}"] = estimate


def get_group(suites, key):
    if key in suites:
        return suites[key]
    if key == "ALL":
        return [row for rows in suites.values() for row in rows]
    if key == "A_all":
        return suites["A_forest"] + suites["A_aperture"]
    if key == "D":
        return [row for key, rows in suites.items() if key.startswith("D") for row in rows]
    return [row for row in suites["A_forest"] if row["navigation"]["stage"] == int(key[-1])]


def navigation_metrics(rows):
    n = len(rows)
    counts = Counter(map(terminal, rows))
    nav = [row["navigation"] for row in rows]
    wins = [row["navigation"] for row in rows if terminal(row) == "success"]
    clears = [v for row in rows if (v := minimum_clearance(row)) is not None]
    stalls, total_windows = map(sum, zip(*map(windows, rows), strict=True))
    passed = [row for row in rows if passed_opening(row) is True]
    opening_episodes = sum(passed_opening(row) is not None for row in rows)
    passing_wins = sum(terminal(row) == "success" for row in passed)
    d = [row for row in rows if row["suite"] in MILESTONES]
    buckets = Counter(row["navigation"]["failure_bucket"] for row in d)
    metrics = dict(
        episodes=n, arrivals=counts["success"], arrival_rate=counts["success"] / n,
        collisions=counts["collision"], collision_rate=counts["collision"] / n,
        timeouts=counts["timeout"], timeout_rate=counts["timeout"] / n,
        xy_exits=counts["xy_bound"], xy_exit_rate=counts["xy_bound"] / n,
        low_z_exits=counts["low_height_bound"], low_z_exit_rate=counts["low_height_bound"] / n,
        high_z_exits=counts["high_height_bound"], high_z_exit_rate=counts["high_height_bound"] / n,
        bound_exit_rate=sum(counts[t] for t in TERMINALS[3:6]) / n,
        other_terminal_rate=sum(count for key, count in counts.items() if key not in TERMINALS[:6]) / n,
        successful_path_mean_m=mean_or_none(r["path_length_m"] for r in wins),
        successful_time_mean_s=mean_or_none(r["duration_s"] for r in wins),
        minimum_clearance_mean_m=mean_or_none(clears),
        minimum_clearance_p10_m=float(np.percentile(clears, 10)) if clears else None,
        e03_stall_window_fraction=fraction(stalls, total_windows),
        stall_windows=stalls, e03_windows=total_windows,
        opening_pass_rate=fraction(len(passed), opening_episodes),
        pass_and_arrival_rate=fraction(passing_wins, opening_episodes),
        arrival_given_pass_rate=fraction(passing_wins, len(passed)),
        geodesic_progress_ratio=mean_or_none(r.get("geodesic_progress_ratio") for r in nav),
        max_geodesic_progress_ratio=mean_or_none(r.get("max_geodesic_progress_ratio") for r in nav),
        key_milestone_rate=mean_or_none(row["navigation"]["milestone"][MILESTONES[row["suite"]]] for row in d),
    )
    for key in ("F1", "F2", "F3", "F4", "F5", "unclassified"):
        metrics[f"{key}_failures"] = buckets[key] if d else None
        metrics[f"{key}_rate"] = fraction(buckets[key], len(d))
    corridor = [row for row in rows if row["navigation"].get("corridor") is not None]
    for index, phase in enumerate(("entry", "dense", "exit")):
        metrics[f"corridor_{phase}_failure_rate"] = fraction(sum(
            terminal(row) != "success" and row["navigation"]["corridor"]["terminal_phase"] == phase
            for row in corridor), len(corridor))
        metrics[f"corridor_{phase}_clearance_mean_m"] = mean_or_none(
            row["navigation"]["corridor"]["phase_min_clearance_m"][index] for row in corridor)
    metrics["corridor_dense_entry_rate"] = fraction(sum(
        row["navigation"]["corridor"]["entered_dense"] for row in corridor), len(corridor))
    metrics["corridor_dense_exit_rate"] = fraction(sum(
        row["navigation"]["corridor"]["exited_dense"] for row in corridor), len(corridor))
    return metrics


def execution_metrics(rows):
    output = {}
    raw = [row["execution"] or {} for row in rows]

    def gather(field):
        items = [r.get(field) for r in raw]
        return items if all(v is not None for v in items) else []

    def pooled(numerator, denominator):
        return fraction(sum(gather(numerator)), sum(gather(denominator)))

    jerk = pooled("jerk_squared_sum", "jerk_samples")
    track = pooled("tracking_squared_sum", "tracking_samples")
    decisions = sum(gather("decisions"))
    fallbacks = sum(gather("fallback_count")) if decisions else None
    output.update(
        actual_jerk_rms_mps3=float(np.sqrt(jerk)) if jerk is not None else None,
        tracking_rmse_mps=float(np.sqrt(track)) if track is not None else None,
        command_ref_mean_mps=pooled("command_distance_sum", "command_samples"),
        safety_intervention_rate=pooled("safety_interventions", "decisions"),
        max_xi=max(gather("max_xi"), default=None), max_zeta=max(gather("max_zeta"), default=None),
        decisions=decisions or None, solver_fallback_count=fallbacks,
        solver_fallback_rate=fraction(fallbacks, decisions),
        numerical_anomalies=sum(gather("numerical_anomalies")) if decisions else None,
        controller_ticks=sum(gather("controller_ticks")) if decisions else None,
        controller_over_8_333_ms=sum(gather("controller_over_8_333_ms")) if decisions else None,
    )
    for key, prefix, quantiles in (
        ("halfspaces", "halfspaces_M", (50, 95, 100)),
        ("solver_wall_ms", "solver_wall_ms", TIMING_PERCENTILES),
        ("middleware_wall_ms", "middleware_wall_ms", TIMING_PERCENTILES),
        ("full_decision_ms", "full_decision_ms", TIMING_PERCENTILES),
    ):
        chunks = gather(key)
        samples = np.concatenate(chunks) if chunks else []
        percentiles(output, prefix, samples, quantiles)
        if key == "full_decision_ms":
            output["full_decision_over_8_333_ms"] = int(np.count_nonzero(samples > 8.333)) if len(samples) else None
            output["full_decision_over_66_67_ms"] = int(np.count_nonzero(samples > 66.67)) if len(samples) else None

    modulation = [row["modulation"] for row in rows if row["modulation"] is not None]
    output["t5_modulation_episodes"] = len(modulation) if rows[0]["model"] == "T5" else None
    values = np.concatenate(modulation) if len(modulation) == len(rows) else np.empty((0, 2))
    for tag, samples in zip(("alpha_t", "s_t"), values.T, strict=True):
        output[f"{tag}_mean"] = float(samples.mean()) if len(samples) else None
        percentiles(output, tag, samples, (5, 95))
        output[f"{tag}_p05"] = output.pop(f"{tag}_p5")
    return output


def scalar_delta(left, right, field):
    return left["navigation"][field] - right["navigation"][field]


def pair_rollouts(candidate, reference):
    reference_by_id = {r["navigation"]["id"]: r for r in reference}
    pairs = []
    for left in candidate:
        lnav = left["navigation"]
        right = reference_by_id[lnav["id"]]
        rnav = right["navigation"]
        if left["suite"] in MILESTONES:
            fields = ("initial_digest", "geometry_sha256", "suite_fingerprint")
            if any(lnav[key] != rnav[key] for key in fields):
                raise RuntimeError(f"Suite D pairing drift on {lnav['id']}")
        elif lnav["init"] != rnav["init"]:
            raise RuntimeError(f"ABC pairing drift on {lnav['id']}")
        won_l, won_r = terminal(left) == "success", terminal(right) == "success"
        stalled_l, windows_l = windows(left)
        stalled_r, windows_r = windows(right)
        passed_l, passed_r = passed_opening(left), passed_opening(right)
        clear_l, clear_r = minimum_clearance(left), minimum_clearance(right)
        lgeo, rgeo = lnav.get("geodesic_progress_ratio"), rnav.get("geodesic_progress_ratio")
        wall_l, wall_r = wall_contact(left), wall_contact(right)
        pairs.append(dict(
            model=left["model"], seed=left["seed"], suite=left["suite"], case=lnav["id"],
            reference=right["chain"], candidate=left["chain"],
            terminal_candidate=terminal(left), terminal_reference=terminal(right),
            arrival_delta=int(won_l) - int(won_r), common_success=won_l and won_r,
            new_timeout=terminal(left) == "timeout" and terminal(right) != "timeout",
            resolved_timeout=terminal(right) == "timeout" and terminal(left) != "timeout",
            new_collision=terminal(left) == "collision" and terminal(right) != "collision",
            resolved_collision=terminal(right) == "collision" and terminal(left) != "collision",
            new_wall_collision=wall_l and not wall_r if wall_r is not None else None,
            resolved_wall_collision=wall_r and not wall_l if wall_r is not None else None,
            new_low_z=terminal(left) == "low_height_bound" and terminal(right) != "low_height_bound",
            resolved_low_z=terminal(right) == "low_height_bound" and terminal(left) != "low_height_bound",
            lost_opening=passed_r and not passed_l if passed_r is not None else None,
            gained_opening=passed_l and not passed_r if passed_r is not None else None,
            new_stall_window=stalled_l > 0 and not stalled_r,
            candidate_stall_fraction=fraction(stalled_l, windows_l),
            reference_stall_fraction=fraction(stalled_r, windows_r),
            clearance_delta_m=clear_l - clear_r if clear_l is not None and clear_r is not None else None,
            geodesic_progress_delta=lgeo - rgeo if lgeo is not None and rgeo is not None else None,
            candidate_path_on_common_success_m=lnav["path_length_m"] if won_l and won_r else None,
            reference_path_on_common_success_m=rnav["path_length_m"] if won_l and won_r else None,
            path_delta_on_common_success_m=scalar_delta(left, right, "path_length_m") if won_l and won_r else None,
            candidate_time_on_common_success_s=lnav["duration_s"] if won_l and won_r else None,
            reference_time_on_common_success_s=rnav["duration_s"] if won_l and won_r else None,
            time_delta_on_common_success_s=scalar_delta(left, right, "duration_s") if won_l and won_r else None,
            failure_bucket_candidate=lnav.get("failure_bucket"), failure_bucket_reference=rnav.get("failure_bucket"),
            corridor_phase_candidate=(lnav.get("corridor") or {}).get("terminal_phase"),
            corridor_phase_reference=(rnav.get("corridor") or {}).get("terminal_phase"),
            forest_stage=lnav["stage"] if left["suite"] == "A_forest" else None,
        ))
    return pairs


def paired_metrics(rows):
    result = dict(paired_episodes=len(rows))
    for field in ("arrival_delta", "common_success", "new_timeout", "resolved_timeout", "new_collision",
                  "resolved_collision", "new_wall_collision", "resolved_wall_collision",
                  "new_low_z", "resolved_low_z", "lost_opening", "gained_opening",
                  "new_stall_window"):
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = int(sum(values)) if values else None
    for field in ("clearance_delta_m", "geodesic_progress_delta", "candidate_path_on_common_success_m",
                  "reference_path_on_common_success_m", "path_delta_on_common_success_m",
                  "candidate_time_on_common_success_s", "reference_time_on_common_success_s",
                  "time_delta_on_common_success_s"):
        result[field] = mean_or_none(row[field] for row in rows)
    return result


def moments(rows):
    return {key: dict(mean=mean_or_none(values), sd=float(stdev(values)) if len(values) >= 2 else None,
                      n=len(values))
            for key in rows[0]
            for values in [[row[key] for row in rows if row[key] is not None]]}


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def import_direct(run):
    indexed = {}
    for (model, seed), entry in run.ENTRIES.items():
        abc = {r["id"]: r for r in run.read(Path(entry["direct_abc"]))["rows"]}
        for suite, cases in run.CASES.items():
            binding = run.shard_binding(model, seed, run.DIRECT, suite)
            folder = run.episode_path(model, seed, run.DIRECT, suite, cases[0]).parent
            folder.mkdir(parents=True, exist_ok=True)
            identifiers = [c["id"] for c in cases]
            if not run.validate_shard(folder, binding, identifiers):
                for case in cases:
                    path = run.episode_path(model, seed, run.DIRECT, suite, case)
                    if path.exists():
                        run.load_episode(path, binding, case["id"])
                        continue
                    if suite.startswith("D"):
                        root = Path(entry["direct_d"])
                        nav = run.read(root / f"{case['id']}.json")
                        run.require(nav["run"]["sha256"] == entry["sha256"]
                                    and nav["initial_digest"] == run.digest(case["initial"])
                                    and nav["geometry_sha256"] == case["geometry_sha256"]
                                    and nav["suite_fingerprint"] == run.MANIFEST_D["fingerprint"],
                                    f"Direct D archive pairing mismatch on {case['id']}")
                        with gzip.open(root / nav["trace"], "rb") as stream:
                            trace = json.load(stream)
                        velocity = np.asarray(trace["velocity_mps"], dtype=float)
                        run.require(trace["control_hz"] == 120 and np.isfinite(velocity).all()
                                    and len(velocity) - 1 == round(nav["duration_s"] * 120),
                                    f"Direct D velocity trace mismatch on {case['id']}")
                        execution = run.scalar_motion(velocity[1:], velocity[0])
                        modulation = None
                    else:
                        nav = abc[case["id"]]
                        execution = None
                        modulation = [[r["alpha_t"], r["s_t"]] for r in nav.get("modulation_trace", [])] or None
                    run.save_episode(path, dict(binding=binding, model=model, seed=seed, chain=run.DIRECT,
                                                suite=suite, navigation=nav, execution=execution,
                                                modulation=modulation,
                                                missing_field_status="not_collected"))
                run.finish_shard(folder, binding, identifiers)
            indexed[folder] = (binding, identifiers)
    return indexed


def extract_rollouts(run, shards, seeds):
    records = {}
    for model in run.MODELS:
        for seed in seeds:
            for chain in run.CHAINS:
                records[model, seed, chain] = suites = {}
                for suite, cases in run.CASES.items():
                    folder = run.episode_path(model, seed, chain, suite, cases[0]).parent
                    binding, identifiers = shards[folder]
                    run.require(run.validate_shard(folder, binding, identifiers), f"Incomplete shard {folder}")
                    suites[suite] = [run.load_episode(folder / f"{case['id']}.json.gz", binding, case["id"])
                                     for case in cases]
    return records


def summarize(run, all_rows, seeds):
    grouped = {}
    table = []
    pairs = []
    for model in run.MODELS:
        grouped[model] = {}
        for chain in run.CHAINS:
            grouped[model][chain] = chain_report = {}
            for group in (*OTHER_GROUPS, *run.SUITES):
                seed_metrics, seed_pairs = {}, {}
                for seed in seeds:
                    rows = get_group(all_rows[model, seed, chain], group)
                    seed_metrics[seed] = navigation_metrics(rows) | execution_metrics(rows)
                    if chain == run.DIRECT:
                        continue
                    comparisons = (run.DIRECT,) if chain == run.BASELINE else (run.DIRECT, run.BASELINE)
                    seed_pairs[seed] = {}
                    for comparator in comparisons:
                        match = pair_rollouts(rows, get_group(all_rows[model, seed, comparator], group))
                        seed_pairs[seed][comparator] = paired_metrics(match)
                        if group in run.SUITES and chain == run.LAT:
                            pairs.extend(match)
                        if comparator == run.DIRECT:
                            for field in ("common_success", "candidate_path_on_common_success_m",
                                          "reference_path_on_common_success_m", "path_delta_on_common_success_m",
                                          "candidate_time_on_common_success_s", "reference_time_on_common_success_s",
                                          "time_delta_on_common_success_s"):
                                seed_metrics[seed][field + "_vs_direct"] = seed_pairs[seed][comparator][field]
                if chain == run.DIRECT:
                    for values in seed_metrics.values():
                        for field in ("common_success", "candidate_path_on_common_success_m",
                                      "reference_path_on_common_success_m", "path_delta_on_common_success_m",
                                      "candidate_time_on_common_success_s", "reference_time_on_common_success_s",
                                      "time_delta_on_common_success_s"):
                            values[field + "_vs_direct"] = None
                across = moments(list(seed_metrics.values()))
                across_pairs = {ref: moments([per_seed[ref] for per_seed in seed_pairs.values()])
                                for ref in next(iter(seed_pairs.values()), {})}
                chain_report[group] = dict(seeds=seed_metrics, across_seeds=across,
                                           paired_per_seed=seed_pairs, paired_across_seeds=across_pairs)
                table_row = dict(model=model, execution_chain=chain, suite=group, **{
                    f"{name}_{stat}": item[stat]
                    for name, item in across.items() for stat in ("mean", "sd", "n")
                })
                for reference, suffix in ((run.DIRECT, "direct"), (run.BASELINE, "baseline")):
                    spec = across_pairs.get(reference, {})
                    for event in ("new_timeout", "resolved_timeout", "new_collision", "resolved_collision",
                                  "new_wall_collision", "resolved_wall_collision",
                                  "new_low_z", "resolved_low_z", "lost_opening", "gained_opening",
                                  "new_stall_window", "path_delta_on_common_success_m",
                                  "time_delta_on_common_success_s"):
                        sample = spec.get(event, {})
                        for stat in ("mean", "sd", "n"):
                            table_row[f"paired_{event}_vs_{suffix}_{stat}"] = sample.get(stat)
                table.append(table_row)
    return grouped, table, pairs


def decision_evidence(run, grouped, pairs, all_rows):
    def sum_paired(model, reference, suites, field):
        return sum(row[field] for row in pairs if row["model"] == model and row["reference"] == reference
                   and row["suite"] in suites and row[field] is not None)

    evidence = dict(transitions={}, closed_topology={}, corridor_stall_and_timeout={})
    for reference in run.CHAINS[:2]:
        evidence["transitions"][reference] = dict(
            t3_low_z={key: sum_paired("T3", reference, run.SUITES, key)
                      for key in ("resolved_low_z", "new_low_z")},
            t5_wall_collisions={suite: {key: sum_paired("T5", reference, (suite,), key)
                               for key in ("resolved_wall_collision", "new_wall_collision")}
                                for suite in ("D3", "D4")},
            hazards={model: {suite: {
                key: sum_paired(model, reference, (suite,), key)
                for key in ("new_timeout", "resolved_timeout", "new_stall_window",
                            *(("lost_opening", "gained_opening") if suite in ("A_aperture", "D2") else ()))}
                for suite in ("B", "A_aperture", "D2", "D3")} for model in run.MODELS},
        )
        evidence["corridor_stall_and_timeout"][reference] = {
            model: {phase: {key: sum(row[key] for row in pairs if row["suite"] == "C" and row["model"] == model
                                     and row["reference"] == reference and row["corridor_phase_candidate"] == phase)
                            for key in ("new_timeout", "new_stall_window")} for phase in ("entry", "dense", "exit")}
            for model in run.MODELS
        }
    for suite in ("D3", "D4"):
        entries = [row["execution"] for model in run.MODELS for seed in run.SEEDS
                   for row in all_rows[model, seed, run.LAT][suite]]
        evidence["closed_topology"][suite] = dict(
            episodes=len(entries), decisions=sum(entry["decisions"] for entry in entries),
            max_M=max(max(entry["halfspaces"], default=0) for entry in entries),
            solver_p99_ms=float(np.percentile(np.concatenate([entry["solver_wall_ms"] for entry in entries]), 99)),
            solver_max_ms=max(max(entry["solver_wall_ms"], default=0.) for entry in entries),
            fallback_count=sum(entry["fallback_count"] for entry in entries),
            numerical_anomalies=sum(entry["numerical_anomalies"] for entry in entries),
            full_path_over_66_67_ms=sum(sum(ms > 66.67 for ms in entry["full_decision_ms"]) for entry in entries),
            max_xi=max(entry["max_xi"] for entry in entries if entry["max_xi"] is not None),
        )
    evidence["t3_t5_lat"] = {
        model: {suite: {metric: grouped[model][run.LAT][suite]["across_seeds"][metric]
                        for metric in ("arrival_rate", "timeout_rate", "collision_rate",
                                       "key_milestone_rate", "minimum_clearance_p10_m")}
                for suite in ("ALL", *run.SUITES)} for model in ("T3", "T5")
    }
    return evidence


def generate(run, formal_shards, state):
    from plot_cross_layer import make_plots

    direct_shards = import_direct(run)
    all_rows = extract_rollouts(run, formal_shards | direct_shards, run.SEEDS)
    grouped, table, pairs = summarize(run, all_rows, run.SEEDS)
    run.require(len(pairs) == 4032 and len(table) == 135, "Incomplete master tables")
    diagnostics_path = run.HERE / "solver_diagnostics.json"
    solver_gate = run.read(diagnostics_path) if diagnostics_path.is_file() else None
    report = dict(
        ticket=state["ticket"], status="complete", completed_at=run.now(), training_steps=0,
        workers=state["workers"], CUDA_VISIBLE_DEVICES="", new_episodes=4032, archived_direct_episodes=2016,
        binding=run.RUN_BINDING, missing_field_status="not_collected",
        solver_gate=solver_gate,
        conventions=dict(
            seed_sd="Sample standard deviation of the per-seed estimates.",
            direct="Source rows reused. Missing control-rate telemetry and modulation are null. Suite D actual jerk is derived from the frozen 120 Hz velocity trace.",
            lat="Undamped archived V2.2-Lat, original per-halfspace horizon-shared CBF slack and a separate envelope slack.",
            safety_activity="Baseline changes the target by >1e-9. UK-QP activity is a safety inequality within 1e-7 of binding or safety slack >1e-7 on a validated solve.",
            execution="Jerk and tracking are pooled at 120 Hz within each seed. Command deviation is the mean norm.",
            solver="Baseline percentiles omit the feasible shortcut, matching Stage 2. UK-QP uses assembly, solve and validation.",
            timing="Complete decision begins at observation encoding and ends after the native environment step and scan. Lower controller deadline counts are reported separately.",
            stall="ABC uses the frozen goal-distance window; D uses its frozen geodesic-progress window. Figure 4 measures newly occurring frozen stall windows on matched cases.",
            missing="Per-group execution or modulation results are null when the metric does not cover every episode in the group.",
            paired="Positive deltas indicate more or longer under the candidate. Path and duration deltas use the common-success intersection.",
        ),
        results=grouped,
        paired_episode_differences=pairs,
        decision_evidence=decision_evidence(run, grouped, pairs, all_rows),
    )
    write_csv(run.HERE / "master_comparison.csv", table)
    make_plots(run, grouped, pairs, all_rows)
    run.save(run.HERE / "summary_report.json", report)


def prepare_direct():
    import evaluate_cross_layer as run

    run.setup({})
    archived = import_direct(run)
    print(f"Validated and imported {sum(len(ids) for _, ids in archived.values())} archived Direct episodes.")
    for group in ("RV1_seed43_Baseline-FF-0.8_A_forest", "RV1_seed43_UK-QP-V2.2-Lat_A_forest"):
        folder = run.SHARDS / group
        if not (folder / "complete.json").is_file():
            continue
        fresh = [run.load_episode(path) for path in sorted(folder.glob("*.json.gz"))]
        ref = [run.load_episode(run.episode_path(row["model"], row["seed"], run.DIRECT, row["suite"],
                                              row["navigation"])) for row in fresh]
        pair_rollouts(fresh, ref)
        metrics = navigation_metrics(fresh) | execution_metrics(fresh)
        print(f"{group}: {len(fresh)} validated matched episodes, solve P99 {metrics['solver_wall_ms_p99']:.3f} ms")


def enrich_preview(run):
    preview_path = run.HERE / "tier1_seed43_preview.json"
    preview = run.read(preview_path)
    shards = {}
    for model in run.MODELS:
        for chain in run.CHAINS:
            for suite, cases in run.CASES.items():
                folder = run.episode_path(model, 43, chain, suite, cases[0]).parent
                shards[folder] = (run.shard_binding(model, 43, chain, suite), [c["id"] for c in cases])
    all_rows = extract_rollouts(run, shards, (43,))
    preview["results"], _, pairs = summarize(run, all_rows, (43,))
    run.require(len(pairs) == 1344, "Seed43 paired preview has the wrong number of rows")
    preview["paired_episode_differences"] = pairs
    preview["archived_direct_episodes"] = 672
    preview["missing_field_status"] = "not_collected"
    preview["anomalous_episodes"] = [
        dict(model=model, chain=chain, suite=suite, case=row["navigation"]["id"],
             terminal=terminal(row), solver_statuses=row["execution"]["solver_statuses"],
             fallback_count=row["execution"]["fallback_count"],
             numerical_anomalies=row["execution"]["numerical_anomalies"])
        for (model, _, chain), suites in all_rows.items() if chain != run.DIRECT
        for suite, rows in suites.items() for row in rows if row["execution"]["numerical_anomalies"]
    ]
    run.save(preview_path, preview)
    print("Seed43 preview expanded with navigation, execution and paired metrics.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed43-preview", action="store_true")
    args = parser.parse_args()
    if args.seed43_preview:
        import evaluate_cross_layer as runner

        runner.setup({})
        enrich_preview(runner)
    else:
        prepare_direct()
