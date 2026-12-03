"""Acquire only the official public FUAS archive; never execute bundled code."""
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parent / "run_outputs" / "fuas"
API = "https://api.figshare.com/v2/articles/32508117"

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(API, timeout=60) as response:
        metadata = json.load(response)
    (ROOT / "figshare_metadata.json").write_text(json.dumps(metadata, indent=2))
    candidates = [x for x in metadata["files"] if x["id"] == 65087493]
    if len(candidates) != 1:
        raise RuntimeError("Expected official FUAS file absent; manual provenance review required")
    item = candidates[0]
    dest = ROOT / "fuas.rar"
    if not dest.exists():
        partial = dest.with_suffix(".part")
        if partial.exists():
            raise RuntimeError("Partial download exists; inspect before retry")
        with urllib.request.urlopen(item["download_url"], timeout=120) as response, partial.open("xb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        partial.rename(dest)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with dest.open("rb") as f:
        while block := f.read(1024 * 1024):
            md5.update(block); sha.update(block)
    if dest.stat().st_size != item["size"] or md5.hexdigest() != item["computed_md5"]:
        raise RuntimeError("Archive size/hash mismatch; do not extract")
    audit = {"article": metadata["url"], "license": metadata["license"], "filename": item["name"],
             "bytes": dest.stat().st_size, "md5": md5.hexdigest(), "sha256": sha.hexdigest(),
             "source_url": item["download_url"], "bundled_code_executed": False,
             "status": "download verified; extraction and image audit pending"}
    (ROOT / "download_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
