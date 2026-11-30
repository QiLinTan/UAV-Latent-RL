"""Stage 5A archive layout and text serialization."""

import hashlib
import json
from pathlib import Path

from wiring_environment import read, write


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATUS = HERE / "run_status.json"
TICKET = "Stage5A-Tier1-T3-Seed43-240k"
SEED = 43
LAST = 240000
NODES = (40000, 80000, 120000, 160000, 200000, LAST)
RUNS = {"T3-Diff-UKQP": "t3_diff_ukqp_seed43_240k",
        "T3-Blackbox-UKQP": "t3_blackbox_ukqp_seed43_240k"}
DIFF, BLACKBOX = RUNS
DIRECT = "T3-Direct"
ZERO_BASE = "T3-ZeroShot + Baseline-FF-0.8"
ZERO_LAT = "T3-ZeroShot + UK-QP-V2.2-Lat"
ARM_ORDER = (*RUNS, DIRECT, ZERO_BASE, ZERO_LAT)
FIXED_NODES = NODES[1:]
SEALED_NODES = NODES[-2:]


def run_folder(group):
    return HERE / "runs" / RUNS[group]


def checkpoint_path(group, step):
    return run_folder(group) / f"checkpoint_{step:06d}.pt"


def sha(path):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_lines(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)
