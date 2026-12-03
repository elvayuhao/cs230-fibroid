"""One reviewed NEW pilot; does not clear/bypass the legacy comparison hold."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fibroid.modal_paired import PILOT, JOB, RESERVE, source_digest
from fibroid.continuation_budget import preflight
from fibroid.experiment import file_sha256
from campaigns.elva_20261127.launch import check_apps_idle

OUT = ROOT / "campaigns/elva_20261127/run_outputs"


def check_review(review, hold, manifest_sha, current_source, review_sha, junit_sha):
    if (review.get("status") != "approved_for_new_pilot_only" or review.get("pilot") != PILOT
            or review.get("source_sha256") != current_source
            or review.get("expected_manifest_sha256") != manifest_sha
            or review.get("test_report_sha256") != junit_sha
            or review.get("tests_passed", 0) < 150 or review.get("tests_failed") != 0
            or review.get("prior_v1_comparison_status") != "BLOCKED"
            or review.get("reservation_max_usd") != RESERVE):
        raise RuntimeError("Reviewed repair/source/tests/manifest binding failed")
    # Leave legacy hold unresolved: only exact new identity+review is exempted.
    permitted = hold.get("approved_repairs", {}).get(PILOT)
    if permitted != {"source_sha256": current_source, "review_sha256": review_sha}:
        raise RuntimeError("No exact scoped repair authorization in campaign hold")


def main():
    record = OUT / f"{PILOT}_launch.json"
    if record.exists():
        raise RuntimeError("Launch identity already exists; do not duplicate")
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=ROOT, text=True).strip()
    if (branch != "elva/cs230-uterine-fibroid" or remote != "https://github.com/Lorain777/cs230-fibroid-elva.git"
            or ROOT != Path("/Users/elvayu/cs230-fibroid-elva")):
        raise RuntimeError("Not Elva's isolated checkout")
    review_path = OUT / "paired_repair_v2_review.json"
    manifest_path = OUT / "paired_preflight/cache_manifest.json"
    junit_path = OUT / "paired_v2_tests.xml"
    review = json.loads(review_path.read_text())
    hold = json.loads((OUT / "CAMPAIGN_HOLD.json").read_text())
    source = source_digest()
    check_review(review, hold, file_sha256(manifest_path), source, file_sha256(review_path), file_sha256(junit_path))
    modal = str(ROOT / ".conda-env/bin/modal")
    apps = json.loads(subprocess.check_output([modal, "app", "list", "--json"], cwd=ROOT, text=True))
    check_apps_idle(apps)
    import modal as modal_sdk
    volume = modal_sdk.Volume.from_name("umd-fibroid-elva-runs")
    ledger_bytes = b"".join(volume.read_file("/elva_campaign_20261116/BUDGET_LEDGER_runtime.json"))
    ledger = json.loads(ledger_bytes)
    entries = volume.listdir("/elva_campaign_20261127")
    exists = any(PurePosixPath(str(e.path)).name == PILOT for e in entries)
    preflight(ledger, JOB, RESERVE, exists)
    with (OUT / f"{PILOT}_apps_before_launch.json").open("x") as handle:
        json.dump(apps, handle, indent=2)
    with (OUT / f"{PILOT}_ledger_before_launch.json").open("xb") as handle:
        handle.write(ledger_bytes)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    archive_path = OUT / f"{PILOT}_source.tar.gz"
    with tarfile.open(archive_path, "x:gz") as archive:
        for folder in ("fibroid", "tests"):
            for path in sorted((ROOT / folder).glob("*.py")):
                archive.add(path, arcname=str(path.relative_to(ROOT)))
        for path in (Path(__file__), review_path, junit_path, manifest_path):
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    payload = {"pilot": PILOT, "source_commit": commit, "source_sha256": source, "branch": branch,
        "remote": remote, "reservation_max_usd": RESERVE, "status": "launch_requested", "app_id": None,
        "review_sha256": file_sha256(review_path), "source_archive_sha256": file_sha256(archive_path)}
    with record.open("x") as handle:
        json.dump(payload, handle, indent=2)
    cmd = [modal, "run", "--detach", "-m", "fibroid.modal_paired::launch", "--source-commit", commit,
        "--source-sha256", source, "--manifest-path", str(manifest_path), "--review-path", str(review_path)]
    with (OUT / f"{PILOT}_launch.log").open("x") as log:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True); log.write(line); log.flush()
            match = re.search(r"https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)", line)
            if match:
                payload.update(app_id=match[1], app_url=match[0], status="app_created")
                record.write_text(json.dumps(payload, indent=2))
        payload["local_exit_code"] = process.wait()
    record.write_text(json.dumps(payload, indent=2))
    if payload["local_exit_code"]:
        raise SystemExit(payload["local_exit_code"])


if __name__ == "__main__":
    main()
