"""Verify every row against its map and its 120 Hz trace; reject partial batches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from build import corners, industrial, forests, mine_cases


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(maps, batches, output):
    expected = [*corners(), *industrial(), *forests()]
    if any(maps.glob("G1*.json")):
        expected.extend(mine_cases())
    catalog = {c["id"]: c for c in expected}
    check(len(catalog) == len(expected), "Duplicate case ID")
    check(len({json.dumps(c["map"]["obstacles"], sort_keys=True) for c in expected})
          == len(expected), "Duplicate geometry")
    check(set(catalog) == {p.stem for p in maps.glob("*.json")}, "Incorrect map set")
    records = {}
    for batch in batches:
        with (batch/"summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["case"]
                check(key in catalog and key not in records, f"Unknown/duplicate: {key}")
                data = (maps/(key+".json")).read_bytes()
                check(hashlib.sha256(data).hexdigest() == row["sha256"], f"{key}: map changed")
                check(json.loads(data) == json.loads(json.dumps(catalog[key])), f"{key}: stale spec")
                check(row["result"] == "success", f"{key}: {row['result']}")
                check(float(row["qa_clearance_m"]) >= .1, f"{key}: reference clearance")
                spec = catalog[key]["map"]
                with np.load(batch/(key+".npz")) as f:
                    track = f["t_xyz_vxyz"]
                    gaps = f["clearance"]
                n = int(row["control_ticks"])
                check(track.shape == (n+1, 7) and gaps.shape == (n+1,), f"{key}: shape")
                check(np.isfinite(track).all() and np.isfinite(gaps).all(), f"{key}: invalid value")
                check(np.allclose(track[:, 0], np.arange(n+1)/120), f"{key}: time")
                check(int(row["scans"]) == 1+(n+7)//8, f"{key}: LiDAR count")
                check(abs(track[-1, 0]-float(row["time_s"])) < .00006, f"{key}: duration")
                check(np.allclose(track[0, 1:4], spec["start_pos"]), f"{key}: start")
                err = np.linalg.norm(track[-1, 1:4]-spec["target_pos"])
                check(err < .20 and abs(err-float(row["final_error_m"])) < .00006, f"{key}: goal")
                check(gaps.min() > 0 and abs(gaps.min()-float(row["min_clearance_m"])) < .00006,
                      f"{key}: clearance")
                records[key] = row
    check(set(records) == set(catalog), f"Missing runs: {sorted(set(catalog)-set(records))}")
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(records.values()))), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records[k] for k in sorted(records))
    print(f"Verified {len(records)} runs, {sum(int(r['scans']) for r in records.values())} scans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("batches", nargs="+", type=Path)
    args = parser.parse_args()
    verify(args.maps, args.batches, args.output)
