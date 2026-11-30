"""Check delivered run coverage and align the frozen Baseline to the archive."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath


HERE = Path(__file__).resolve().parent
VARIANTS = ("Baseline", "UK-QP-V0", "UK-QP-V1", "UK-QP-V2", "UK-QP-V3")
ARCHIVED_NAMES = {"RV1": "P0", "P-T": "PT"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_source_path(path):
    if os.name == "nt":
        return Path(path)
    windows = PureWindowsPath(path)
    return Path("/mnt", windows.drive[0].lower(), *windows.parts[1:])


def audit_integrity():
    sources = read(HERE / "audit_report.json")["source_sha256"]
    for path, digest in sources.items():
        if hashlib.sha256(checked_source_path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Audited asset hash changed: {path}")
    return len(sources)


def verify_frozen(report):
    results = HERE / "results" / "level3"
    expected = {(v, a, s, n) for v in VARIANTS for a in ARCHIVED_NAMES for s in (0, 3) for n in range(20)}
    verified = {}
    limit = 1000 / 120
    outcomes = {"success", "collision", "timeout", "xy_bound", "height_bound", "attitude_bound"}
    for path in sorted(results.glob("*.json")):
        row = read(path)
        key = row["variant"], row["actor"], row["stage"], row["seed"]
        if key not in expected or key in verified or row["reason"] not in outcomes:
            raise RuntimeError(f"Unexpected or repeated frozen episode: {path.name}")
        verified[key] = row
    if verified.keys() != expected:
        raise RuntimeError(f"Missing frozen episodes: {sorted(expected - verified.keys())}")

    archive_dir = HERE.parent / "outputs" / "m0" / "data" / "frozen"
    for actor, historical in ARCHIVED_NAMES.items():
        for variant in VARIANTS:
            group = report["level3"][actor][variant]
            episodes = []
            deadline_misses = 0
            for stage in (0, 3):
                for seed in range(20):
                    row = verified[variant, actor, stage, seed]
                    recorded = read(archive_dir / f"{historical}_s{stage}_{seed:02d}_upper.json")["stats"]
                    if any(recorded[key] != value for key, value in row["initial"].items()):
                        raise RuntimeError(f"Archived physical initial state mismatch: {actor} s{stage} {seed}")
                    if variant == "Baseline":
                        if (row["reason"] != recorded["done_reason"] or row["ticks"] != recorded["ticks"] or
                                abs(row["path_m"] - recorded["path_m"]) > 1e-9):
                            raise RuntimeError(f"Archived Baseline trajectory metrics mismatch: {actor} s{stage} {seed}")
                    diag = row["diagnostic"]
                    deadline_misses += sum(ms >= limit for ms in diag["decision_wall_ms"])
                    episodes.append(dict(
                        stage=stage, seed=seed, outcome=row["reason"], map_id=row["initial"]["map_id"],
                        seconds=row["seconds"], path_m=row["path_m"], min_clearance_m=row["min_clearance_m"],
                        tracking_rmse=row["tracking_rmse"], command_ref_mean=row["command_ref_mean"],
                        actual_jerk_rms=row["actual_jerk_rms"],
                        fallback_count=diag["fallback_count"], max_xi=diag["max_xi"], max_raw_M=diag["max_raw_M"],
                    ))
            group["decision_timings_ge_8_333ms"] = deadline_misses
            group["episode_results"] = episodes
    return len(verified)


def brake_settling(report):
    for variant in VARIANTS:
        stats = report["level1"][variant]["brake"]
        path = HERE / "results" / "level1" / f"{variant}_brake.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        after = [row for row in rows if float(row["time_s"]) > 2.]
        speed = [math.hypot(*(float(row[f"v_{axis}"]) for axis in "xyz")) for row in after]
        last_above = max((i for i, v in enumerate(speed) if v > .08), default=-1)
        first_cross = round(stats["brake_time_s"] * 120) - 1
        stats["brake_persistent_008mps_s"] = (
            float(after[last_above + 1]["time_s"]) - 2. if last_above + 1 < len(after) else None
        )
        stats["brake_peak_speed_after_first_cross_mps"] = max(speed[first_cross:])
        stats["brake_reverse_peak_mps"] = max(0., -min(float(row["v_x"]) for row in after))


def main():
    path = HERE / "summary_report.json"
    report = read(path)
    if report["status"] != "complete":
        raise RuntimeError("Complete the Level 3 rollouts before final verification")
    protected = audit_integrity()
    episodes = verify_frozen(report)
    brake_settling(report)
    for name in VARIANTS:
        for case in ("brake", "turn90", "reverse180"):
            row = report["level1"][name][case]
            if row["ref_acceleration_pass_fraction"] != 1. or row["ref_jerk_pass_fraction"] != 1.:
                raise RuntimeError(f"Reference hard limit failed: {name}/{case}")
    report["verification"] = dict(
        unchanged_audited_source_and_checkpoint_hashes=protected,
        frozen_episodes_checked_against_archived_initials=episodes,
        baseline_outcomes_ticks_paths_matched_archive=80,
        level1_hard_limit_probes_passed=15,
        reference_tolerance=1e-7,
        timing_note="Concurrent CPU wall times include operating-system scheduling. "
                    "For synchronous first-tick execution, 8.333 ms is a separate budget from the 66.667 ms planning period."
    )
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    print(f"Verified {episodes} matched frozen episodes, 80 historical baselines and {protected} audited asset hashes.")


if __name__ == "__main__":
    main()
