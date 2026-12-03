"""Native production monitoring: own-volume JSON only; no paid call or arrays."""
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import modal

ROOT = Path(__file__).resolve().parent/'run_outputs'
PREFIX = '/elva_campaign_20261127/native_detail_v1/'
LIMIT = 20*1024**2
ROOT_FILES = {'review.json','FAILED.json','PRODUCTION_PREFLIGHT.json','SMOKE_CHECKPOINT_REVIEW.json','NATIVE_AUDIT.json'}
RESULT_FILES = {'configs.json','training_metadata_proof.json','TWO_ARMS_COMPLETE.json','RAW_RECHECK.json','FAILED.json'}
ARM_FILES = {'config.json','wandb.json','history.json','epoch_zero.json','best_metrics.json','final_metrics.json',
             'model_input_views.json','qualitative_best.json','qualitative_final.json',
             'COMPLETE.json','TRAINING_COMPLETE.json','FAILED.json'}


def allowed(relative):
    parts = PurePosixPath(relative).parts
    if relative in ROOT_FILES: return True
    if len(parts) == 2 and parts[0] == 'results' and parts[1] in RESULT_FILES: return True
    return (len(parts) == 3 and parts[0] == 'results' and parts[1] in ('reduced_detail','native_detail') and
            (parts[2] in ARM_FILES or re.fullmatch(r'epoch_(0[1-9]|1[0-2])\.json',parts[2]) is not None))


def main():
    volume = modal.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    selected = []
    for entry in volume.listdir(PREFIX,recursive=True):
        path = '/'+str(entry.path).lstrip('/')
        if not path.startswith(PREFIX): raise RuntimeError('Native metadata path escaped own output')
        rel = path[len(PREFIX):]
        if allowed(rel): selected.append((rel,entry))
    needed = sum(e.size for _,e in selected)
    if needed > LIMIT or shutil.disk_usage(ROOT).free-needed < 5*1024**3:
        raise RuntimeError('Metadata exceeds20MiB/local5GiBfree guard; no bulk download')
    dest = ROOT/'remote/native_detail_v1'; dest.mkdir(exist_ok=True,parents=True)
    total=0
    for rel,entry in selected:
        data=b''.join(volume.read_file(PREFIX+rel));json.loads(data);total+=len(data)
        if total>LIMIT or shutil.disk_usage(ROOT).free-len(data)<5*1024**3:
            raise RuntimeError('Actual metadata exceeds protected buffer')
        mutable=PurePosixPath(rel).name=='history.json'
        if len(data)!=entry.size and not mutable:raise RuntimeError('Immutable metadata changed during sync')
        path=dest/rel;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and not mutable and path.read_bytes()!=data:
            raise RuntimeError('Immutable completed/native identity changed; preserve old evidence')
        tmp=path.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(path)
    ledger=b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    parsed=json.loads(ledger);tmp=ROOT/'native_detail_ledger_latest.partial';tmp.write_bytes(ledger)
    tmp.replace(ROOT/'native_detail_ledger_latest.json')
    summary={'files':len(selected),'bytes':total,'settled':parsed['estimated_spent_usd'],
        'reserved':parsed['reserved_usd'],'operating_available':parsed['remaining_operating_usd']}
    for arm in ('reduced_detail','native_detail'):
        f=dest/'results'/arm/'history.json'
        if f.exists():summary[arm+'_epochs']=len(json.loads(f.read_text()))
    summary['preflight_passed']=(dest/'PRODUCTION_PREFLIGHT.json').exists()
    summary['audit_present']=(dest/'NATIVE_AUDIT.json').exists()
    summary['failure_present']=any(dest.rglob('FAILED.json'))
    print(json.dumps(summary))


if __name__=='__main__':main()
