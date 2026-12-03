"""Bounded new paired-repair identity only; never relaunch legacy pilots."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time

import modal
from .continuation_budget import preflight

PILOT = "paired_repair_v2"
JOB = "20261127_" + PILOT
TIMEOUT = 5400
RESERVE = (TIMEOUT + 300) / 3600 * 2 + .50
ROOT = Path("/runs/elva_campaign_20261127")
LEDGER = Path("/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json")
W0 = "/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"
app = modal.App("umd-fibroid-elva-paired-repair-v2")
data_vol = modal.Volume.from_name("umd-fibroid")
out_vol = modal.Volume.from_name("umd-fibroid-elva-runs")
image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy==2.1.3", "scipy==1.14.1", "wandb==0.19.8", "tqdm==4.67.1", "pillow==11.0.0")
    .env({"ATEN_CPU_CAPABILITY": "default", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    .add_local_python_source("fibroid"))


def source_digest():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def write_ledger(ledger):
    ledger["estimated_spent_usd"] = sum(e["estimated_usd"] for e in ledger["entries"])
    ledger["reserved_usd"] = sum(r["reserved_usd"] for r in ledger["reservations"] if r.get("open"))
    ledger["remaining_operating_usd"] = 40 - ledger["estimated_spent_usd"] - ledger["reserved_usd"]
    temp = LEDGER.with_suffix(".tmp")
    temp.write_text(json.dumps(ledger, indent=2)); temp.replace(LEDGER); out_vol.commit()


@app.function(image=image, gpu="A10G", timeout=TIMEOUT, startup_timeout=300,
    cpu=(4, 4), memory=(16384, 16384), max_containers=1, scaledown_window=2, retries=0,
    secrets=[modal.Secret.from_name("wandb")], volumes={"/data": data_vol, "/runs": out_vol})
def pilot(source_commit: str, source_sha256: str, expected_manifest_json: str, review_json: str):
    if (not re.fullmatch("[0-9a-f]{40}", source_commit) or source_digest() != source_sha256
            or not LEDGER.is_file()):
        raise RuntimeError("Source/commit/existing-ledger gate failed")
    review = json.loads(review_json)
    if (review.get("status") != "approved_for_new_pilot_only" or review.get("pilot") != PILOT
            or review.get("source_sha256") != source_sha256
            or review.get("expected_manifest_sha256") != hashlib.sha256(expected_manifest_json.encode()).hexdigest()):
        raise RuntimeError("Scoped repair review mismatch")
    manifest = json.loads(expected_manifest_json)
    if manifest.get("n_training_patients") != 204 or len(manifest.get("files", [])) != 204:
        raise RuntimeError("Reviewed training inventory required")
    for path in (ROOT / "sampling_v1/AUDIT_PASSED.json", ROOT / "anatomy_context_v1/AUDIT_BLOCKED.json", Path(W0)):
        if not path.is_file():
            raise RuntimeError("Prior audit/blocked evidence/immutable W0 missing")
    dest = ROOT / PILOT
    ledger = json.loads(LEDGER.read_text())
    preflight(ledger, JOB, RESERVE, dest.exists())
    ledger["reservations"].append({"job": JOB, "open": True, "reserved_usd": RESERVE,
        "timeout_s": TIMEOUT + 300, "created_unix": time.time(), "purpose": "new reviewed paired repair; no legacy retry"})
    write_ledger(ledger)
    start = time.monotonic(); status = "failed"; process = None
    try:
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "review.json").write_text(review_json)
        (dest / "expected_train_manifest.json").write_text(expected_manifest_json)
        (dest / "launch.json").write_text(json.dumps({"pilot": PILOT, "source_commit": source_commit,
            "source_sha256": source_sha256, "reserve_usd": RESERVE, "review": review}, indent=2))
        with tarfile.open(dest / "source.tar.gz", "w:gz") as archive:
            for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
                archive.add(path, arcname=f"fibroid/{path.name}")
        out_vol.commit()
        env = dict(os.environ, ATEN_CPU_CAPABILITY="default", WANDB_BASE_URL="https://api.forge.coreweave.com",
                   WANDB_ENTITY="elvayu-stanford-university", WANDB_PROJECT="umd-fibroid")
        command = ["python", "-m", "fibroid.paired_continuation", "--cache", "/data/cache256", "--w0", W0,
            "--out", str(dest / "results"), "--source-commit", source_commit, "--source-sha256", source_sha256,
            "--expected-train-manifest", str(dest / "expected_train_manifest.json")]
        process = subprocess.Popen(command, env=env)
        last_commit = time.monotonic()
        while process.poll() is None:
            if time.monotonic() - start > TIMEOUT - 90:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=15)
                raise TimeoutError("Internal deadline; checkpoints preserved, no retry")
            time.sleep(5)
            if time.monotonic() - last_commit > 45:
                out_vol.commit(); last_commit = time.monotonic()
        if process.returncode:
            raise RuntimeError(f"Paired runner exited {process.returncode}; no automatic retry")
        if not (dest / "results/PILOT_COMPLETE.json").is_file():
            raise RuntimeError("Runner did not leave complete output")
        status = "complete"
        (dest / "PILOT_COMPLETE.json").write_text(json.dumps({"status": status, "results": "results", "pilot": PILOT}))
        return {"status": status, "output": str(dest)}
    except BaseException as exc:
        if dest.is_dir():
            (dest / "FAILED.json").write_text(json.dumps({"error": type(exc).__name__ + ": " + str(exc)}))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=15)
        out_vol.commit()
        ledger = json.loads(LEDGER.read_text())
        reservation = next(r for r in ledger["reservations"] if r["job"] == JOB and r["open"])
        reservation.update(open=False, status=status, closed_unix=time.time())
        elapsed = time.monotonic() - start
        ledger["entries"].append({"job": JOB, "estimated_usd": max(RESERVE, elapsed / 3600 * 2 + .5),
            "elapsed_s": elapsed, "status": status, "gpu": "A10G", "reserved_usd": RESERVE})
        write_ledger(ledger)


@app.local_entrypoint()
def launch(source_commit: str, source_sha256: str, manifest_path: str, review_path: str):
    """Called only by the guarded local wrapper after fresh ledger/app checks."""
    result = pilot.remote(source_commit, source_sha256, Path(manifest_path).read_text(),
                          Path(review_path).read_text())
    print(json.dumps(result), flush=True)
