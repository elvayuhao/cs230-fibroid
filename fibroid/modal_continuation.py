"""One sequential, bounded pilot per invocation. Shared input is never written."""
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
import modal
from .continuation_budget import preflight

app=modal.App("umd-fibroid-elva-continuation")
data_vol=modal.Volume.from_name("umd-fibroid")
out_vol=modal.Volume.from_name("umd-fibroid-elva-runs")
image=(modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1","numpy==2.1.3","scipy==1.14.1","wandb==0.19.8","tqdm==4.67.1","pillow==11.0.0")
    .add_local_python_source("fibroid"))
LEDGER=Path("/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json")
ROOT=Path("/runs/elva_campaign_20261127")
W0="/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"
TIMEOUT=5400
RESERVE=(TIMEOUT+300)/3600*2 + .50  # compute ceiling + build/egress allowance
PILOTS={"sampling_v1":("slice_uniform","patient_uniform","lesion_balanced"),
        "anatomy_context_v1":("anatomy","context3"),
        "adaptive_v1":("rsc_continuous","rsc_schedule")}

def source_digest():
    folder=Path(__file__).resolve().parent
    h=hashlib.sha256()
    for p in sorted(folder.glob("*.py")):
        h.update(p.name.encode()+b"\0");h.update(p.read_bytes());h.update(b"\0")
    return h.hexdigest()

def save_ledger(obj):
    obj["estimated_spent_usd"]=sum(e["estimated_usd"] for e in obj["entries"])
    obj["reserved_usd"]=sum(r["reserved_usd"] for r in obj["reservations"] if r.get("open"))
    obj["remaining_operating_usd"]=40-obj["estimated_spent_usd"]-obj["reserved_usd"]
    temp=LEDGER.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2));temp.replace(LEDGER);out_vol.commit()

@app.function(image=image,gpu="A10G",timeout=TIMEOUT,startup_timeout=300,
    cpu=(4,4),memory=(16384,16384),max_containers=1,scaledown_window=2,retries=0,
    secrets=[modal.Secret.from_name("wandb")],volumes={"/data":data_vol,"/runs":out_vol})
def pilot(pilot_name: str, source_commit: str, source_sha256: str):
    if pilot_name not in PILOTS or not re.fullmatch("[0-9a-f]{40}",source_commit):
        raise ValueError("Unrecognized pilot/source commit")
    if source_digest()!=source_sha256:
        raise RuntimeError("Uploaded source does not match recorded local SHA")
    if not LEDGER.is_file(): raise RuntimeError("Existing ledger required")
    ledger=json.loads(LEDGER.read_text());job=f"20261127_{pilot_name}";dest=ROOT/pilot_name
    preflight(ledger,job,RESERVE,dest.exists())
    if not Path(W0).is_file(): raise RuntimeError("Missing immutable W0")
    if pilot_name!="sampling_v1":
        for arm in PILOTS["sampling_v1"]:
            if not (ROOT/"sampling_v1"/arm/"COMPLETE.json").is_file():
                raise RuntimeError("Sampling pilot must finish and be audited first")
        if not (ROOT/"sampling_v1"/"AUDIT_PASSED.json").is_file():
            raise RuntimeError("Independent sampling audit required")
    ledger["reservations"].append({"job":job,"open":True,"reserved_usd":RESERVE,
        "timeout_s":TIMEOUT+300,"created_unix":time.time(),"purpose":"bounded continuation + .50 overhead"})
    save_ledger(ledger)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"launch.json").write_text(json.dumps({"pilot":pilot_name,"source_commit":source_commit,
        "source_sha256":source_sha256,"reserve_usd":RESERVE,"arms":PILOTS[pilot_name]},indent=2))
    # Durable full source bundle on output volume, not input data or credentials.
    import tarfile
    with tarfile.open(dest/"source.tar.gz","w:gz") as archive:
        for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
            archive.add(p,arcname=f"fibroid/{p.name}")
    out_vol.commit()
    start=time.time();status="failed"
    os.environ.update(WANDB_BASE_URL="https://api.forge.coreweave.com",
        WANDB_ENTITY="elvayu-stanford-university",WANDB_PROJECT="umd-fibroid")
    try:
        for arm in PILOTS[pilot_name]:
            cmd=["python","-m","fibroid.continuation","--arm",arm,"--cache","/data/cache256",
                "--w0",W0,"--out",str(dest/arm),"--group",f"elva_20261127_{pilot_name}",
                "--source-commit",source_commit,"--source-sha256",source_sha256]
            print("RUN",arm,flush=True)
            process=subprocess.Popen(cmd)
            last_commit=time.monotonic()
            while process.poll() is None:
                time.sleep(5)
                if time.monotonic()-last_commit>=45:
                    out_vol.commit();last_commit=time.monotonic()
            out_vol.commit()
            if process.returncode: raise RuntimeError(f"{arm} exited {process.returncode}; no automatic retry")
        status="complete"
        (dest/"PILOT_COMPLETE.json").write_text(json.dumps({"arms":PILOTS[pilot_name],"status":status}))
        return {"output":str(dest),"status":status}
    finally:
        out_vol.commit()
        ledger=json.loads(LEDGER.read_text())
        item=next(r for r in ledger["reservations"] if r["job"]==job and r["open"])
        item.update(open=False,status=status,closed_unix=time.time())
        elapsed=time.time()-start
        ledger["entries"].append({"job":job,"estimated_usd":max(RESERVE,elapsed/3600*2+.50),
            "elapsed_s":elapsed,"status":status,"gpu":"A10G","reserved_usd":RESERVE})
        save_ledger(ledger)
