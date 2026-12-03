"""Apply explicit user-authorized +$50 once, preserving all historical evidence."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from campaigns.elva_20261127.budget_v2 import amendment, AUTH_ID
from campaigns.elva_20261127.launch import check_apps_idle


def main():
    if REPO!=Path('/Users/elvayu/cs230-fibroid-elva'):
        raise RuntimeError('Wrong checkout')
    cli=str(REPO/'.conda-env/bin/modal')
    if subprocess.check_output([cli,'profile','current'],text=True).strip()!='elvayu20':
        raise RuntimeError('Wrong profile')
    apps=json.loads(subprocess.check_output([cli,'app','list','--env','main','--json'],text=True))
    check_apps_idle(apps)
    import modal
    volume=modal.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    path='/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
    raw=b''.join(volume.read_file(path));sha=hashlib.sha256(raw).hexdigest()
    new=amendment(json.loads(raw),sha)
    payload=(json.dumps(new,indent=2)+'\n').encode()
    local=REPO/'campaigns/elva_20261127/run_outputs'
    before=local/(AUTH_ID+'_ledger_before.json');after=local/(AUTH_ID+'_ledger_after.json')
    with before.open('xb') as f:f.write(raw)
    with after.open('xb') as f:f.write(payload)
    if b''.join(volume.read_file(path))!=raw:raise RuntimeError('Ledger changed; do not overwrite')
    with volume.batch_upload(force=False) as batch:
        batch.put_file(io.BytesIO(raw),'/elva_campaign_20261127/'+AUTH_ID+'_ledger_before.json')
        batch.put_file(io.BytesIO(payload),'/elva_campaign_20261127/'+AUTH_ID+'_ledger_after.json')
    if b''.join(volume.read_file(path))!=raw:raise RuntimeError('Ledger changed; do not overwrite')
    with volume.batch_upload(force=True) as batch:batch.put_file(io.BytesIO(payload),path)
    if b''.join(volume.read_file(path))!=payload:raise RuntimeError('Readback failed; inspect before any launch')
    print(json.dumps({'status':'amended_readback_verified','total':100,'operating_cap':90,'buffer':10,
        'settled':new['estimated_spent_usd'],'remaining_operating':new['remaining_operating_usd'],
        'prior_sha256':sha,'new_sha256':hashlib.sha256(payload).hexdigest()}))


if __name__=='__main__':main()
