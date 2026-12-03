"""Isolated Elva Modal campaign: read-only shared cache, worst-case budget reserve.

Single container, retries=0. Sequential: smoke (cache audit + tiny train) then
matched A/B/C warm-start pilot. Never call upload_cache.

Pass verified local ``--source-commit`` and ``--dirty-hash`` because Modal
images have no ``.git``.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "umd-fibroid-elva-campaign"
DATA_VOLUME = "umd-fibroid"
OUT_VOLUME = "umd-fibroid-elva-runs"
DATA_MOUNT = Path("/data")
OUT_MOUNT = Path("/runs")
CACHE = DATA_MOUNT / "cache256"
CAMPAIGN = OUT_MOUNT / "elva_campaign_20261116"
W0_SRC = DATA_MOUNT / "runs" / "standard_s1" / "fold0" / "best.pt"
W0_IMMUTABLE = CAMPAIGN / "immutable_w0" / "standard_s1_fold0_best.pt"
W0_EXPECTED_VAL_DICE = 0.5170988943

WANDB_PROJECT = "umd-fibroid"
WANDB_ENTITY = "elvayu-stanford-university"
WANDB_BASE_URL = "https://api.forge.coreweave.com"

OPERATING_CAP_USD = 40.0
SMOKE_TIMEOUT_S = 60 * 25
PILOT_TIMEOUT_S = 60 * 60 * 3
CAMPAIGN_TIMEOUT_S = SMOKE_TIMEOUT_S + PILOT_TIMEOUT_S + 300
CPU = 4
MEM_GIB = 16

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


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def _estimate_cost(seconds: float, gpu: str = "A10G") -> float:
    hours = max(seconds, 0) / 3600.0
    gpu_rate = {"A10G": 1.10, "T4": 0.59, "L4": 0.80}.get(gpu, 1.10)
    # Conservative $2/h floor covers the pinned resource maxima plus overhead.
    return hours * max(2.0, gpu_rate + 0.0473 * CPU + 0.008 * MEM_GIB)


def _ledger_path() -> Path:
    return CAMPAIGN / "BUDGET_LEDGER_runtime.json"


def _load_ledger() -> dict:
    path = _ledger_path()
    if path.exists():
        return json.loads(path.read_text())
    return {
        "entries": [],
        "reservations": [],
        "estimated_spent_usd": 0.0,
        "reserved_usd": 0.0,
        "remaining_operating_usd": OPERATING_CAP_USD,
    }


def _save_ledger(data: dict) -> None:
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    spent = float(sum(e.get("estimated_usd", 0.0) for e in data.get("entries", [])))
    reserved = float(sum(r.get("reserved_usd", 0.0) for r in data.get("reservations", []) if r.get("open")))
    data["estimated_spent_usd"] = spent
    data["reserved_usd"] = reserved
    data["remaining_operating_usd"] = OPERATING_CAP_USD - spent - reserved
    _ledger_path().write_text(json.dumps(data, indent=2) + "\n")
    out_vol.commit()


def _reserve(job: str, timeout_s: int) -> dict:
    """Reserve worst-case timeout cost BEFORE launch; retained on crash/timeout."""
    data = _load_ledger()
    reserved_usd = _estimate_cost(timeout_s)
    available = OPERATING_CAP_USD - data["estimated_spent_usd"] - data.get("reserved_usd", 0.0)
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
    """Close reservation: charge max(actual, reserved) so crashes keep the reserve."""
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


def _audit_cache_and_splits() -> dict:
    """Verify 300 NPZ files, folds, disjoint splits, and loader batch shapes."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from fibroid.data import SliceDataset, load_cases, load_meta, split_patients

    assert CACHE.exists(), f"missing cache {CACHE}"
    folds = CACHE / "folds.json"
    assert folds.exists(), "missing folds.json"
    meta = load_meta(CACHE)
    npz = sorted(CACHE.glob("*.npz"))
    npz_ids = {p.stem for p in npz}
    patient_ids = set(meta["patients"])
    report = {
        "n_npz_listed": len(npz),
        "n_meta_patients": len(patient_ids),
        "n_folds": meta.get("n_folds"),
        "ids_equal": npz_ids == patient_ids,
        "missing_npz": sorted(patient_ids - npz_ids)[:20],
        "extra_npz": sorted(npz_ids - patient_ids)[:20],
        "folds": {},
        "loader_shapes": {},
        "local_raw_audit": "NOT_CLAIMED_icloud_partial_local_raw_not_fully_decoded",
    }
    if len(npz) != 300 or len(patient_ids) != 300 or npz_ids != patient_ids:
        raise RuntimeError(f"cache integrity failed: {report}")

    # Decode every NPZ key presence (not full voxel scan of local raw).
    bad = []
    for p in npz:
        try:
            with np.load(p) as data:
                for key in ("image", "mask", "voxel_ml"):
                    if key not in data:
                        raise KeyError(key)
                img = data["image"]
                mask = data["mask"]
                if img.ndim != 3 or img.shape[-2:] != (256, 256) or img.shape != mask.shape:
                    raise ValueError(f"shape {img.shape} / {mask.shape}")
                if not np.isfinite(img.astype(np.float32)).all():
                    raise ValueError("non-finite image")
                if not np.isin(mask, [0, 1, 2, 3, 4]).all():
                    raise ValueError("invalid mask labels")
                if not np.isfinite(float(data["voxel_ml"])) or float(data["voxel_ml"]) <= 0:
                    raise ValueError("invalid voxel volume")
        except Exception as exc:  # noqa: BLE001 - collect all failures
            bad.append({"id": p.stem, "error": str(exc)})
    report["npz_decode_failures"] = bad
    if bad:
        raise RuntimeError(f"{len(bad)} npz decode failures, e.g. {bad[0]}")

    for fold in range(meta["n_folds"]):
        train, val, test = split_patients(meta, fold)
        sets = (set(train), set(val), set(test))
        disjoint = (
            not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
        )
        report["folds"][str(fold)] = {
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "disjoint": disjoint,
            "union": len(sets[0] | sets[1] | sets[2]),
        }
        if not disjoint or len(sets[0] | sets[1] | sets[2]) != 300:
            raise RuntimeError(f"split failure fold {fold}: {report['folds'][str(fold)]}")

    # Loader shapes for 1/3/5 on a few train patients (fold 0).
    train_ids, _, _ = split_patients(meta, 0)
    cases = load_cases(CACHE, train_ids[:3])
    for n_slices in (1, 3, 5):
        loader = DataLoader(SliceDataset(cases, n_slices), batch_size=2, shuffle=False)
        images, targets = next(iter(loader))
        assert images.ndim == 4 and images.shape[1] == n_slices
        assert images.shape[-2:] == (256, 256)
        assert targets.shape == (images.shape[0], 1, 256, 256)
        # Same-patient neighbors: dataset index maps (case, z); batch items may differ,
        # but channels within one item come from one case by construction.
        report["loader_shapes"][str(n_slices)] = {
            "images": list(images.shape),
            "targets": list(targets.shape),
            "note": "C=adjacent slices from same patient; target=center slice mask",
        }
    return report


def _ensure_immutable_w0() -> None:
    import shutil
    from fibroid.experiment import file_sha256

    assert W0_SRC.exists(), f"missing W0 at {W0_SRC}"
    W0_IMMUTABLE.parent.mkdir(parents=True, exist_ok=True)
    if not W0_IMMUTABLE.exists():
        shutil.copy2(W0_SRC, W0_IMMUTABLE)
    if file_sha256(W0_SRC) != file_sha256(W0_IMMUTABLE):
        raise RuntimeError("W0 digest mismatch; refusing to overwrite the immutable copy")


@app.function(
    image=image,
    gpu="A10G",
    timeout=CAMPAIGN_TIMEOUT_S,
    startup_timeout=300,
    cpu=(CPU, CPU),
    memory=(MEM_GIB * 1024, MEM_GIB * 1024),
    max_containers=1,
    scaledown_window=2,
    retries=0,
    secrets=[modal.Secret.from_name("wandb")],
    volumes={str(DATA_MOUNT): data_vol, str(OUT_MOUNT): out_vol},
)
def campaign(
    source_commit: str,
    dirty_hash: str,
    additional_epochs: int = 12,
    suppress_ratio: float = 0.25,
):
    """One bounded call; reserve its entire worst-case cost before any training."""
    if not source_commit or source_commit == "unknown" or not dirty_hash or dirty_hash == "unknown":
        raise ValueError("Verified launch-machine provenance is required")
    if not 1 <= additional_epochs <= 12 or not 0 <= suppress_ratio < 1:
        raise ValueError("This authorized pilot is bounded to 1..12 epochs and ratio in [0,1)")
    _reserve("campaign", CAMPAIGN_TIMEOUT_S + 300)
    started = time.time()
    status = "failed"
    try:
        result = _run_campaign(source_commit, dirty_hash, additional_epochs, suppress_ratio)
        status = "ok"
        return result
    finally:
        # A killed container leaves its open reservation in persistent storage.
        # A successful/error exit retains the full reservation conservatively.
        _settle("campaign", time.time() - started, status)


def _run_campaign(source_commit, dirty_hash, additional_epochs, suppress_ratio):
    """Single-container sequential: smoke audit+train, then A/B/C pilot."""
    import os

    os.environ["WANDB_BASE_URL"] = WANDB_BASE_URL
    os.environ["WANDB_PROJECT"] = WANDB_PROJECT
    os.environ["WANDB_ENTITY"] = WANDB_ENTITY
    CAMPAIGN.mkdir(parents=True, exist_ok=True)

    # ---- SMOKE ----
    smoke_t0 = time.time()
    smoke_status = "failed"
    smoke_out = {"source_commit": source_commit, "dirty_hash": dirty_hash}
    try:
        audit = _audit_cache_and_splits()
        (CAMPAIGN / "cache_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        _ensure_immutable_w0()
        out = CAMPAIGN / "smoke"
        out.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "python",
                "-m",
                "fibroid.train",
                "--slices",
                "1",
                "--model",
                "standard",
                "--folds",
                "0",
                "--cache",
                str(CACHE),
                "--out",
                str(out),
                "--hashed-out",
                "--epochs",
                "1",
                "--limit-patients",
                "4",
                "--batch-size",
                "4",
                "--patience",
                "1",
                "--validation-only",
                "--run-type",
                "smoke_test",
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
                "elva_campaign_20261116_smoke",
                "--wandb-base-url",
                WANDB_BASE_URL,
            ]
        )
        smoke_status = "ok"
        smoke_out["audit"] = audit
    finally:
        smoke_out["stage"] = {"elapsed_s": time.time() - smoke_t0, "status": smoke_status}
        (CAMPAIGN / "smoke_manifest.json").write_text(json.dumps(smoke_out, indent=2) + "\n")
        out_vol.commit()
    if smoke_status != "ok":
        return {"smoke": smoke_out, "pilot": None}

    # ---- PILOT A/B/C (same container, sequential) ----
    pilot_t0 = time.time()
    pilot_status = "failed"
    results = []
    try:
        _ensure_immutable_w0()
        patience = additional_epochs  # equal budget: no early stop before end
        arms = [("A_standard", "none"), ("B_random", "random"), ("C_importance", "importance")]
        for arm_name, suppress in arms:
            out = CAMPAIGN / "pilot_abc" / arm_name
            out.mkdir(parents=True, exist_ok=True)
            arm_t0 = time.time()
            _run(
                [
                    "python",
                    "-m",
                    "fibroid.train",
                    "--slices",
                    "1",
                    "--model",
                    "standard",
                    "--folds",
                    "0",
                    "--cache",
                    str(CACHE),
                    "--out",
                    str(out),
                    "--hashed-out",
                    "--warm-start",
                    str(W0_IMMUTABLE),
                    "--additional-epochs",
                    str(additional_epochs),
                    "--patience",
                    str(patience),
                    "--suppress",
                    suppress,
                    "--suppress-ratio",
                    str(suppress_ratio),
                    "--expected-w0-val-dice",
                    str(W0_EXPECTED_VAL_DICE),
                    "--validation-only",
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
                    "elva_campaign_20261116_pilot_abc",
                    "--wandb-base-url",
                    WANDB_BASE_URL,
                ]
            )
            results.append(
                {
                    "arm": arm_name,
                    "suppress": suppress,
                    "elapsed_s": time.time() - arm_t0,
                    "patience": patience,
                    "additional_epochs": additional_epochs,
                }
            )
        pilot_status = "ok"
    finally:
        pilot_ledger = {"elapsed_s": time.time() - pilot_t0, "status": pilot_status}
        summary = {
            "results": results,
            "ledger": pilot_ledger,
            "w0_expected_val_dice": W0_EXPECTED_VAL_DICE,
            "source_commit": source_commit,
            "dirty_hash": dirty_hash,
            "forge": f"https://forge.coreweave.com/wandb/{WANDB_ENTITY}/{WANDB_PROJECT}",
            "note": "Selection uses validation only; outer test not used for method choice.",
        }
        (CAMPAIGN / "pilot_abc_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        out_vol.commit()

    return {"smoke": smoke_out, "pilot": summary}
