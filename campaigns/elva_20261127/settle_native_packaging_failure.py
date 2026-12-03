"""One-time conservative cost allocation for v1 build failure; no paid job."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time
import modal
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_launch_contract as c
from campaigns.elva_20261127 import budget_v2 as b

REPO=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'run_outputs'
REMOTE='/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'


def main():
    dest=OUT/'native_smoke_v1_budget_settlement.json'
    if dest.exists():raise RuntimeError('Settlement already recorded; inspect, never charge twice')
    failure=q.read(OUT/'native_smoke_v1_failure.json');launch=q.read(OUT/'native_smoke_v1_launch.json')
    if failure['status']!='packaging_failed_before_function_submission' or launch.get('function_call_id') or launch.get('local_exit_code')!=1:
        raise RuntimeError('Exact pre-submission failure evidence required')
    apps=json.loads(subprocess.check_output([str(REPO/'.conda-env/bin/modal'),'app','list','--env','main','--json'],text=True))
    c.check_apps_idle(apps)
    if not any(a['app_id']==failure['app_id'] and a['state']=='stopped' for a in apps):raise RuntimeError('Failed app not stopped')
    vol=modal.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    before=b''.join(vol.read_file(REMOTE));ledger=json.loads(before)
    exists=any(str(e.path).rstrip('/').split('/')[-1]==c.smoke.NAME for e in vol.listdir('/elva_campaign_20261127'))
    b.preflight(ledger,c.JOB,c.RESERVE,exists)
    ledger['entries'].append({'job':c.JOB,'estimated_usd':c.RESERVE,'status':'packaging_failed_before_submission',
        'gpu_function_submitted':False,'allocation_kind':'conservative full startup ceiling, not invoice',
        'app_id':failure['app_id'],'recorded_unix':time.time(),
        'failure_sha256':q.patches.file_hash(OUT/'native_smoke_v1_failure.json')})
    b.refresh(ledger);after=json.dumps(ledger,indent=2).encode()
    q.p.atomic_write_json(OUT/'native_smoke_v1_ledger_pre_settlement.json',json.loads(before))
    if b''.join(vol.read_file(REMOTE))!=before:raise RuntimeError('Ledger changed concurrently; do not overwrite')
    with vol.batch_upload(force=True) as batch:batch.put_file(io.BytesIO(after),REMOTE)
    if b''.join(vol.read_file(REMOTE))!=after:raise RuntimeError('Ledger settlement readback mismatch; inspect before retry')
    record={'status':'settled_verified','before_sha256':hashlib.sha256(before).hexdigest(),
        'after_sha256':hashlib.sha256(after).hexdigest(),'job':c.JOB,'conservative_charge_usd':c.RESERVE,
        'settled_usd':ledger['estimated_spent_usd'],'reserved_usd':ledger['reserved_usd'],
        'operating_available_usd':ledger['remaining_operating_usd'],'authorization_total_usd':100,
        'note':'Build failure, no GPU function. Conservative budget allocation; not a provider invoice.'}
    q.p.atomic_write_json(dest,record);print(json.dumps(record))


if __name__=='__main__':main()
