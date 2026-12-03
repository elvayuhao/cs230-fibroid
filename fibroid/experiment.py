"""Experiment identity, config hashing, and atomic checkpoint helpers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


PREPROCESSING_VERSION = "umd-cache256-v1"
SOURCE_COMMIT_DEFAULT = "5fa7f8f888c9cc51bee53bf05db074dfe2749a4e"


def git_commit(repo: Path | None = None) -> str:
    root = repo or Path(__file__).resolve().parents[1]
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def dirty_diff_hash(repo: Path | None = None) -> str:
    """Hash of tracked diff bytes plus full contents of untracked files.

    Untracked paths are hashed by file bytes (not names alone), so edits to
    newly added modules change the digest. Gitignored paths are excluded via
    ``git ls-files --others --exclude-standard``.
    """
    root = repo or Path(__file__).resolve().parents[1]
    try:
        h = hashlib.sha256()
        tracked = subprocess.check_output(["git", "diff", "HEAD"], cwd=root)
        h.update(tracked)
        h.update(b"\n--untracked--\n")
        listing = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=root
        )
        paths = [p.decode() for p in listing.split(b"\0") if p]
        for rel in sorted(paths):
            path = root / rel
            h.update(rel.encode())
            h.update(b"\0")
            if path.is_file():
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
            h.update(b"\n")
        return h.hexdigest()[:16]
    except Exception:
        return "unknown"


def file_sha256(path: Path | str | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def folds_manifest_hash(cache_dir: Path | str) -> str | None:
    folds = Path(cache_dir) / "folds.json"
    return file_sha256(folds)


def dataset_cache_fingerprint(cache_dir: Path | str, patient_ids: list[str] | None = None) -> str:
    """Cheap cache fingerprint: folds.json SHA-256 plus npz name/size/mtime.

    This is NOT a full content-integrity hash of every voxel. It detects
    missing/replaced files and timestamp changes cheaply. For true content
    integrity, hash individual ``.npz`` bytes (expensive) or store per-file
    digests in the cache manifest.
    """
    cache = Path(cache_dir)
    parts = [f"folds_sha256:{folds_manifest_hash(cache) or 'missing_folds'}"]
    paths = sorted(cache.glob("*.npz"))
    if patient_ids is not None:
        wanted = set(patient_ids)
        paths = [p for p in paths if p.stem in wanted]
    for p in paths:
        st = p.stat()
        parts.append(f"{p.name}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


# Back-compat alias; name makes the limitation explicit at call sites that upgrade.
dataset_cache_hash = dataset_cache_fingerprint


def stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def split_hash(train_ids, val_ids, test_ids) -> str:
    return stable_hash({"train": list(train_ids), "val": list(val_ids), "test": list(test_ids)})


def experiment_config(
    *,
    method: str,
    slices: int,
    fold: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    suppress: str,
    suppress_ratio: float,
    suppress_schedule: dict | None,
    warm_start: str | None,
    warm_start_sha256: str | None,
    additional_epochs: int | None,
    exclude_irregular: bool,
    dropblock_keep_prob: float,
    dropblock_size: int,
    skip_drop_prob: float,
    dropout_p: float,
    run_type: str,
    split_ids_hash: str,
    folds_hash: str | None,
    dataset_hash: str | None,
    amp: bool,
    no_augment: bool,
    source_commit: str | None = None,
    training_commit: str | None = None,
    dirty_hash: str | None = None,
) -> dict:
    return {
        "method": method,
        "slices": slices,
        "fold": fold,
        "seed": seed,
        "epochs": epochs,
        "additional_epochs": additional_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "suppress": suppress,
        "suppress_ratio": suppress_ratio,
        "suppress_schedule": suppress_schedule or {"type": "constant"},
        "warm_start": warm_start,
        "warm_start_sha256": warm_start_sha256,
        "exclude_irregular": exclude_irregular,
        "dropblock_keep_prob": dropblock_keep_prob,
        "dropblock_size": dropblock_size,
        "skip_drop_prob": skip_drop_prob,
        "dropout_p": dropout_p,
        "amp": bool(amp),
        "no_augment": bool(no_augment),
        "run_type": run_type,
        "split_hash": split_ids_hash,
        "folds_hash": folds_hash,
        "dataset_hash": dataset_hash,
        "dataset_hash_kind": "folds_sha256_plus_npz_size_mtime_fingerprint",
        "preprocessing_version": PREPROCESSING_VERSION,
        "source_commit": source_commit or os.environ.get("SOURCE_COMMIT", SOURCE_COMMIT_DEFAULT),
        "training_commit": training_commit or git_commit(),
        "dirty_diff_hash": dirty_hash if dirty_hash is not None else dirty_diff_hash(),
    }


def experiment_id(config: dict) -> str:
    return f"{config['method']}_s{config['slices']}_f{config['fold']}_{stable_hash(config)}"


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_torch_save(obj: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
