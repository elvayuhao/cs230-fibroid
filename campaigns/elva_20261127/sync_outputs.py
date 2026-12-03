"""Read own Modal outputs into ignored artifacts. No remote writes or training."""
from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import shutil
import modal

HERE=Path(__file__).resolve().parent
ROOT=HERE/"run_outputs"
PREFIX="elva_campaign_20261127"

def main():
    p=argparse.ArgumentParser();p.add_argument("--pilot",default="sampling_v1",choices=["sampling_v1","anatomy_context_v1","adaptive_v1","paired_repair_v2","rsc_recovery_v1","rsc_recovery_v2","lr_diagnostic_v1","lr_diagnostic_v2","efficiency_random_v1"])
    p.add_argument("--full",action="store_true",help="Include completed arrays/checkpoints/images; do not use while writing checkpoint")
    args=p.parse_args()
    volume=modal.Volume.from_name("umd-fibroid-elva-runs")
    ledger=b"".join(volume.read_file("/elva_campaign_20261116/BUDGET_LEDGER_runtime.json"))
    data=json.loads(ledger);(ROOT/"ledger_latest.json").write_bytes(ledger)
    prefix=f"{PREFIX}/{args.pilot}"
    entries=volume.listdir('/'+prefix,recursive=True)
    completed={PurePosixPath(str(e.path)).parent.name for e in entries if str(e.path).endswith('/COMPLETE.json')}
    requests=[];requested_bytes=0
    efficiency_done=any(str(e.path).endswith('/efficiency_random_v1/EFFICIENCY_COMPLETE.json') for e in entries)
    for entry in entries:
        path=str(entry.path).lstrip('/')
        if not path.startswith(prefix+'/'):continue
        rel=PurePosixPath(path[len(prefix)+1:])
        if '..' in rel.parts or rel.is_absolute():raise RuntimeError("Unsafe remote path")
        if 'wandb' in rel.parts or path.endswith('.tmp'):continue
        suffix=rel.suffix
        if suffix not in ({'.json','.py','.jpg','.npz','.pt','.gz'} if args.full else {'.json','.py'}):continue
        arm_part=rel.parts[1] if args.pilot in ('paired_repair_v2','rsc_recovery_v1','rsc_recovery_v2','lr_diagnostic_v1','lr_diagnostic_v2','efficiency_random_v1') and len(rel.parts)>1 and rel.parts[0]=='results' else rel.parts[0]
        initialization=bool(args.pilot=='efficiency_random_v1' and efficiency_done and str(rel)=='results/random_initialization.pt')
        if suffix not in {'.json','.gz','.py'} and arm_part not in completed and not initialization:continue
        dest=ROOT/"remote"/args.pilot/Path(rel)
        if suffix!='.json' and dest.exists() and dest.stat().st_size==entry.size:continue
        requests.append((path,dest))
        requested_bytes+=entry.size
    if shutil.disk_usage(ROOT).free-requested_bytes<5*1024**3:
        raise RuntimeError('Retrieval would leave less than 5GiB free; retain cloud artifacts, do not delete user files')
    def fetch(item):
        src,dest=item
        dest.parent.mkdir(parents=True,exist_ok=True)
        content=b''.join(volume.read_file('/'+src))
        if dest.suffix=='.json':json.loads(content)
        partial=dest.with_suffix(dest.suffix+'.partial')
        partial.write_bytes(content);partial.replace(dest)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,requests))
    print(json.dumps({"pilot":args.pilot,"downloaded_files":len(requests),"full":args.full,
        "remaining_operating_usd":data['remaining_operating_usd'],"open_reservations":[x['job'] for x in data['reservations'] if x.get('open')]}))

if __name__=='__main__':main()
