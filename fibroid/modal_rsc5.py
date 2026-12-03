"""Scoped Modal launcher: Stage-2 RSC5 frozen-BN pilot (sequential control/random5/rsc5).

Single A10G container, retries=0, hard timeout 5400s + startup 300s. Reserves
full 5700s at conservative $2/h = $3.166667 on the SAME persistent campaign
ledger. Outputs only under ``/runs/elva_campaign_20261116/rsc5_frozenbn_v1``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import modal

APP_NAME = "umd-fibroid-elva-rsc5"
DATA_VOLUME = "umd-fibroid"
OUT_VOLUME = "umd-fibroid-elva-runs"
DATA_MOUNT = Path("/data")
OUT_MOUNT = Path("/runs")
CACHE = DATA_MOUNT / "cache256"
CAMPAIGN = OUT_MOUNT / "elva_campaign_20261116"
OUT_ROOT = CAMPAIGN / "rsc5_frozenbn_v1"
W0_IMMUTABLE = CAMPAIGN / "immutable_w0" / "standard_s1_fold0_best.pt"
JOB_NAME = "rsc5_frozenbn_v1"
LEDGER_NAME = "BUDGET_LEDGER_runtime.json"

WANDB_PROJECT = "umd-fibroid"
WANDB_ENTITY = "elvayu-stanford-university"
WANDB_BASE_URL = "https://api.forge.coreweave.com"
WANDB_GROUP = "elva_20261116_rsc5_frozenbn_v1"

OPERATING_CAP_USD = 40.0
TIMEOUT_S = 5400
STARTUP_S = 300
RESERVE_S = TIMEOUT_S + STARTUP_S  # 5700s -> $3.166667 at $2/h
CPU = 4
MEM_MIB = 16384

SOURCE_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
DIRTY_HASH_RE = re.compile(r"^[0-9a-f]{16}$")
ARMS = ("control", "random5", "rsc5")  # CLI/identity arms; suppressor maps control→none

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOLUME)
out_vol = modal.Volume.from_name(OUT_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy==2.1.3",
        "scipy==1.14.1",
        "wandb==0.19.8",
        "tqdm==4.67.1",
        "pillow==11.0.0",
    )
    .add_local_python_source("fibroid")
)


def _estimate_cost(seconds: float, gpu: str = "A10G") -> float:
    hours = max(seconds, 0) / 3600.0
    gpu_rate = {"A10G": 1.10, "T4": 0.59, "L4": 0.80}.get(gpu, 1.10)
    return hours * max(2.0, gpu_rate + 0.0473 * CPU + 0.008 * (MEM_MIB / 1024))


def _ledger_path() -> Path:
    return CAMPAIGN / LEDGER_NAME


def _load_ledger() -> dict:
    path = _ledger_path()
    if not path.is_file():
        raise RuntimeError(
            f"missing existing runtime budget ledger at {path}; "
            "refusing to initialize a fresh $40 ledger for this continuation"
        )
    return json.loads(path.read_text())


def _save_ledger(data: dict) -> None:
    if not _ledger_path().is_file():
        raise RuntimeError(
            f"refusing to create a new ledger at {_ledger_path()}; continuation requires an existing file"
        )
    spent = float(sum(e.get("estimated_usd", 0.0) for e in data.get("entries", [])))
    reserved = float(
        sum(r.get("reserved_usd", 0.0) for r in data.get("reservations", []) if r.get("open"))
    )
    data["estimated_spent_usd"] = spent
    data["reserved_usd"] = reserved
    data["remaining_operating_usd"] = OPERATING_CAP_USD - spent - reserved
    _ledger_path().write_text(json.dumps(data, indent=2) + "\n")
    out_vol.commit()


def require_identity(source_commit: str, dirty_hash: str) -> None:
    if not isinstance(source_commit, str) or not SOURCE_COMMIT_RE.fullmatch(source_commit):
        raise ValueError(f"40-hex source commit required (got {source_commit!r})")
    if not isinstance(dirty_hash, str) or not DIRTY_HASH_RE.fullmatch(dirty_hash):
        raise ValueError(f"16-hex dirty digest required (got {dirty_hash!r})")


def require_continuation_preflight(out_root: Path | None = None) -> dict:
    data = _load_ledger()
    open_jobs = [r.get("job") for r in data.get("reservations", []) if r.get("open")]
    if open_jobs:
        raise RuntimeError(f"open reservation(s) present; refuse launch: {open_jobs}")
    if any(r.get("job") == JOB_NAME for r in data.get("reservations", [])):
        raise RuntimeError(f"{JOB_NAME} already reserved previously; refuse duplicate launch")
    if any(e.get("job") == JOB_NAME for e in data.get("entries", [])):
        raise RuntimeError(f"{JOB_NAME} already completed/settled previously; refuse duplicate launch")
    root = out_root if out_root is not None else OUT_ROOT
    if root.exists():
        raise RuntimeError(f"output root already exists before reserve: {root}")
    return data


def _reserve(job: str, timeout_s: int) -> dict:
    data = _load_ledger()
    reserved_usd = _estimate_cost(timeout_s)
    available = OPERATING_CAP_USD - float(data["estimated_spent_usd"]) - float(data.get("reserved_usd", 0.0))
    if reserved_usd > available:
        raise RuntimeError(
            f"budget gate: need ${reserved_usd:.2f} worst-case for {job}, only ${available:.2f} left"
        )
    reservation = {
        "job": job,
        "timeout_s": timeout_s,
        "reserved_usd": reserved_usd,
        "open": True,
        "created_unix": time.time(),
    }
    data.setdefault("reservations", []).append(reservation)
    _save_ledger(data)
    return reservation


def _settle(job: str, elapsed_s: float, status: str) -> dict:
    data = _load_ledger()
    actual = _estimate_cost(elapsed_s)
    reserved = 0.0
    for r in data.get("reservations", []):
        if r.get("job") == job and r.get("open"):
            reserved = float(r["reserved_usd"])
            r["open"] = False
            r["closed_unix"] = time.time()
            r["status"] = status
            break
    charged = max(actual, reserved)
    entry = {
        "job": job,
        "elapsed_s": elapsed_s,
        "actual_usd": actual,
        "reserved_usd": reserved,
        "estimated_usd": charged,
        "status": status,
        "gpu": "A10G",
    }
    data.setdefault("entries", []).append(entry)
    _save_ledger(data)
    return entry


@app.function(
    image=image,
    gpu="A10G",
    timeout=TIMEOUT_S,
    startup_timeout=STARTUP_S,
    cpu=(CPU, CPU),
    memory=(MEM_MIB, MEM_MIB),
    max_containers=1,
    scaledown_window=2,
    retries=0,
    secrets=[modal.Secret.from_name("wandb")],
    volumes={str(DATA_MOUNT): data_vol, str(OUT_MOUNT): out_vol},
)
def rsc5_pilot(source_commit: str, dirty_hash: str):
    """Sequential control → random5 → rsc5 under frozen W0 BN running buffers."""
    require_identity(source_commit, dirty_hash)
    require_continuation_preflight(OUT_ROOT)
    _reserve(JOB_NAME, RESERVE_S)
    started = time.time()
    status = "failed"
    try:
        result = _run_rsc5(source_commit, dirty_hash)
        status = "ok"
        return result
    finally:
        _settle(JOB_NAME, time.time() - started, status)


def _run_rsc5(source_commit: str, dirty_hash: str) -> dict:
    import os
    import subprocess

    os.environ["WANDB_BASE_URL"] = WANDB_BASE_URL
    os.environ["WANDB_PROJECT"] = WANDB_PROJECT
    os.environ["WANDB_ENTITY"] = WANDB_ENTITY

    if OUT_ROOT.exists():
        raise RuntimeError(f"refusing to overwrite existing output root: {OUT_ROOT}")
    OUT_ROOT.mkdir(parents=True, exist_ok=False)
    if not W0_IMMUTABLE.is_file():
        raise RuntimeError(f"missing immutable W0 at {W0_IMMUTABLE}")

    results = []
    for arm in ARMS:
        arm_out = OUT_ROOT / arm
        arm_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            "python",
            "-m",
            "fibroid.train_rsc5",
            "--arm",
            arm,
            "--slices",
            "1",
            "--fold",
            "0",
            "--cache",
            str(CACHE),
            "--out",
            str(arm_out),
            "--hashed-out",
            "--epochs",
            "12",
            "--batch-size",
            "16",
            "--lr",
            "1e-4",
            "--weight-decay",
            "1e-4",
            "--seed",
            "0",
            "--warm-start",
            str(W0_IMMUTABLE),
            "--expected-w0-val-dice",
            "0.5170988943",
            "--run-type",
            "train",
            "--source-commit",
            source_commit,
            "--dirty-hash",
            dirty_hash,
            "--wandb",
            "--wandb-project",
            WANDB_PROJECT,
            "--wandb-entity",
            WANDB_ENTITY,
            "--wandb-group",
            WANDB_GROUP,
            "--wandb-base-url",
            WANDB_BASE_URL,
        ]
        print("+", " ".join(cmd), flush=True)
        arm_t0 = time.time()
        try:
            subprocess.check_call(cmd)
            arm_status = "ok"
        except Exception:
            arm_status = "failed"
            out_vol.commit()
            raise
        finally:
            results.append({"arm": arm, "elapsed_s": time.time() - arm_t0, "status": arm_status})
            out_vol.commit()

    manifest = {
        "pilot": JOB_NAME,
        "arms": results,
        "source_commit": source_commit,
        "dirty_hash": dirty_hash,
        "adaptation_label": "channel_RSC_inspired_binary_segmentation_adaptation",
        "frozen_bn_running_stats": True,
        "note": "W0 eligible for best; validation-only; not clinical evidence.",
    }
    (OUT_ROOT / "rsc5_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    out_vol.commit()
    return {
        "out_root": str(OUT_ROOT),
        "manifest": manifest,
        "job": JOB_NAME,
        "reserve_s": RESERVE_S,
        "worst_case_usd": _estimate_cost(RESERVE_S),
    }
