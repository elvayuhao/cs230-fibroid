"""Local launch guard and durable provenance. Invoke once per approved pilot."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from fibroid.modal_continuation import source_digest, PILOTS, RESERVE
from fibroid.continuation_budget import preflight

def check_apps_idle(apps):
    # Modal lists recently stopped apps for a while. Only explicitly terminal,
    # zero-task records are safe; unknown/transitional states remain blockers.
    for app in apps:
        if app.get('state')!='stopped' or str(app.get('tasks'))!='0':
            raise RuntimeError('Active or uncertain Modal app: audit before launching')

def check_scientific_hold(output_dir):
    hold=output_dir/'CAMPAIGN_HOLD.json'
    if hold.exists() and json.loads(hold.read_text()).get('resolved') is not True:
        raise RuntimeError('Unresolved scientific campaign hold: investigate before launching')

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--pilot",choices=PILOTS,required=True)
    args=parser.parse_args()
    record=ROOT/f"campaigns/elva_20261127/run_outputs/{args.pilot}_launch.json"
    if record.exists():raise RuntimeError("Launch record exists: inspect, do not duplicate")
    check_scientific_hold(record.parent)
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output(["git","remote","get-url","origin"],cwd=ROOT,text=True).strip()
    if branch!="elva/cs230-uterine-fibroid" or remote!="https://github.com/Lorain777/cs230-fibroid-elva.git":
        raise RuntimeError("Not Elva's isolated checkout")
    modal=str(ROOT/".conda-env/bin/modal")
    apps=json.loads(subprocess.check_output([modal,"app","list","--json"],cwd=ROOT,text=True))
    check_apps_idle(apps)
    import modal as modal_sdk
    volume=modal_sdk.Volume.from_name("umd-fibroid-elva-runs")
    ledger_bytes=b"".join(volume.read_file("/elva_campaign_20261116/BUDGET_LEDGER_runtime.json"))
    ledger=json.loads(ledger_bytes)
    entries=volume.listdir('/elva_campaign_20261127')
    output_exists=any(PurePosixPath(str(e.path)).name==args.pilot for e in entries)
    preflight(ledger,f"20261127_{args.pilot}",RESERVE,output_exists=output_exists)
    with (record.parent/f"{args.pilot}_apps_before_launch.json").open('x') as evidence:
        json.dump(apps,evidence,indent=2)
    with (record.parent/f"{args.pilot}_ledger_before_launch.json").open("xb") as evidence:
        evidence.write(ledger_bytes)
    source=source_digest();commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    snapshot=record.parent/f"{args.pilot}_source.tar.gz"
    with tarfile.open(snapshot,"x:gz") as archive:
        for folder in ["fibroid","tests"]:
            for p in sorted((ROOT/folder).glob("*.py")):archive.add(p,arcname=str(p.relative_to(ROOT)))
    payload={"pilot":args.pilot,"source_commit":commit,"source_sha256":source,"branch":branch,
        "remote":remote,"reservation_max_usd":RESERVE,"status":"launch_requested",
        "source_archive_sha256":hashlib.sha256(snapshot.read_bytes()).hexdigest(),"app_id":None}
    record.write_text(json.dumps(payload,indent=2))
    cmd=[modal,"run","--detach","-m","fibroid.modal_continuation::pilot","--pilot-name",args.pilot,
        "--source-commit",commit,"--source-sha256",source]
    with (record.parent/f"{args.pilot}_launch.log").open("x") as log:
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in process.stdout:
            print(line,end="",flush=True);log.write(line);log.flush()
            found=re.search(r"https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)",line)
            if found:
                payload.update(app_id=found[1],app_url=found[0],status="app_created")
                record.write_text(json.dumps(payload,indent=2))
        code=process.wait()
    payload["local_exit_code"]=code;record.write_text(json.dumps(payload,indent=2))
    if code:raise SystemExit(code)

if __name__=="__main__":main()
