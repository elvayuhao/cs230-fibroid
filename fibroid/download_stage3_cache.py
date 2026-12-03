"""Print read-only Modal volume download commands for Stage-3A train cache.

Supervisor owns actual downloads. This module does not fetch pixels.
Archives for the first 24 sorted train IDs are expected already present under
``campaigns/elva_20261116/run_outputs/stage3_qc_v1/cache/`` — do not duplicate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_meta, split_patients
from .experiment import file_sha256, split_hash
from .qc_selection import EXPECTED_FOLDS_SHA256, EXPECTED_SPLIT_HASH, MAX_INSPECT, assert_split_gate

DEFAULT_CACHE = Path("campaigns/elva_20261116/run_outputs/stage3_qc_v1/cache")
VOLUME = "umd-fibroid"
REMOTE_CACHE = "/data/cache256"


def first24_train_ids(cache_dir: Path) -> list[str]:
    meta = load_meta(cache_dir)
    train_ids, _, _, _ = assert_split_gate(meta)
    return sorted(train_ids)[:MAX_INSPECT]


def print_download_plan(cache_dir: Path = DEFAULT_CACHE) -> None:
    cache_dir = Path(cache_dir)
    folds = cache_dir / "folds.json"
    print("# Stage-3A read-only cache download plan (DO NOT re-download if present)")
    print(f"# Local cache: {cache_dir}")
    print()
    print("# 1) folds.json metadata (supervisor verified)")
    print(
        f".conda-env/bin/modal volume get {VOLUME} {REMOTE_CACHE}/folds.json {cache_dir}/folds.json"
    )
    if folds.is_file():
        sha = file_sha256(folds)
        print(f"# present folds SHA256={sha} (expected {EXPECTED_FOLDS_SHA256})")
        meta = load_meta(cache_dir)
        train_ids, val_ids, test_ids = split_patients(meta, 0)
        sh = split_hash(train_ids, val_ids, test_ids)
        print(f"# split {len(train_ids)}/{len(val_ids)}/{len(test_ids)} hash={sh} (expected {EXPECTED_SPLIT_HASH})")
        ids = sorted(train_ids)[:MAX_INSPECT]
    else:
        print("# folds.json missing locally; download it before listing train IDs")
        ids = []
    print()
    print(f"# 2) first {MAX_INSPECT} sorted TRAIN archives only (no val/test)")
    for pid in ids:
        dest = cache_dir / f"{pid}.npz"
        flag = "PRESENT" if dest.is_file() else "MISSING"
        print(
            f".conda-env/bin/modal volume get {VOLUME} {REMOTE_CACHE}/{pid}.npz {dest}  # {flag}"
        )
    print()
    print("# 3) local audit (AFTER independent code review; writes audit/ child only)")
    print(
        ".conda-env/bin/python -m fibroid.qc_audit "
        f"--cache-dir {cache_dir} "
        "--audit-dir campaigns/elva_20261116/run_outputs/stage3_qc_v1/audit "
        "--warm-start campaigns/elva_20261116/run_outputs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"
    )
    print("# No W&B publish / Modal GPU / val-test pixel load until supervisor approval.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    print_download_plan(args.cache_dir)


if __name__ == "__main__":
    main()
