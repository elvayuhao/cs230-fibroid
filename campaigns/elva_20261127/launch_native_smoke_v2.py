"""New-identity packaging repair launcher. Never retries the failed v1 app."""
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET

REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_smoke_v2 as c
from campaigns.elva_20261127.budget_v2 import preflight

OUT=REPO/'campaigns/elva_20261127/run_outputs'


def main():
    name=c.NAME;record=OUT/(name+'_launch.json')
    if record.exists():raise RuntimeError('Smoke launch identity already exists; inspect, never duplicate')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()
    origin=subprocess.check_output(['git','remote','get-url','origin'],cwd=REPO,text=True).strip()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if (REPO!=Path('/Users/elvayu/cs230-fibroid-elva') or branch!='elva/cs230-uterine-fibroid'
            or origin!='https://github.com/Lorain777/cs230-fibroid-elva.git'):
        raise RuntimeError('Own checkout/branch/origin required')
    if shutil.disk_usage(REPO).free<5*1024**3+100*1024**2:
        raise RuntimeError('Keep5GiB disk buffer plus bounded source archive allowance')
    review_path=OUT/(name+'_review.json');review=q.read(review_path)
    failure=OUT/'native_smoke_v1_failure.json'
    prior=q.read(OUT/'native_smoke_v1_launch.json')
    if (q.patches.file_hash(failure)!=review.get('prior_failure_sha256')
            or q.read(failure).get('status')!='packaging_failed_before_function_submission'
            or prior.get('local_exit_code')!=1 or prior.get('function_call_id')):
        raise RuntimeError('Explicit preserved v1 pre-submission failure required')
    junit=OUT/(name+'_tests.xml');suites=ET.parse(junit).getroot().findall('.//testsuite')
    if not suites or sum(int(s.get(k,0)) for s in suites for k in ('failures','errors','skipped')):
        raise RuntimeError('Full native smoke tests must pass without skips')
    tests=sum(int(s.get('tests',0)) for s in suites)
    files={f:q.patches.file_hash(REPO/f) for f in c.FILES}
    c.check_review(review,files,tests=tests,junit_sha=q.patches.file_hash(junit))
    if review.get('source_commit')!=commit or q.p.source_digest()!=q.TRAINING_SHA:
        raise RuntimeError('Frozen training source or commit changed')
    hold=q.read(OUT/'CAMPAIGN_HOLD.json')
    if hold.get('approved_repairs',{}).get(name)!={'source_sha256':q.TRAINING_SHA,'review_sha256':q.patches.file_hash(review_path)}:
        raise RuntimeError('Explicit smoke-only review missing; old holds remain unchanged')
    c.old_contract.check_prior(OUT/'remote',review)
    # Ensure the previous accepted study was actually published/read back, not just a local curve.
    verified=q.read(OUT/'efficiency_random_v1_publication_verified.json')
    c.old_contract.check_previous_publication(verified,review['required_evidence'][c.old_contract.REQUIRED[1]])
    modal=str(REPO/'.conda-env/bin/modal')
    if subprocess.check_output([modal,'profile','current'],cwd=REPO,text=True).strip()!='elvayu20':
        raise RuntimeError('Wrong Modal profile')
    apps=json.loads(subprocess.check_output([modal,'app','list','--env','main','--json'],cwd=REPO,text=True))
    c.old_contract.check_apps_idle(apps)
    import modal as sdk
    volume=sdk.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    ledger_bytes=b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    exists=any(PurePosixPath(str(r.path)).name==name for r in volume.listdir('/elva_campaign_20261127'))
    preflight(json.loads(ledger_bytes),c.JOB,c.RESERVE,exists)
    for relative,sha in review['required_evidence'].items():
        if hashlib.sha256(b''.join(volume.read_file('/elva_campaign_20261127/'+relative))).hexdigest()!=sha:
            raise RuntimeError('Remote preceding evidence changed')
    with (OUT/(name+'_ledger_before_launch.json')).open('xb') as f:f.write(ledger_bytes)
    with (OUT/(name+'_apps_before_launch.json')).open('x') as f:json.dump(apps,f)
    archive=OUT/(name+'_source.tar.gz')
    with tarfile.open(archive,'x:gz') as tar:
        for folder in ('fibroid','tests'):
            for file in sorted((REPO/folder).glob('*.py')):tar.add(file,arcname=str(file.relative_to(REPO)))
        for file in [*(REPO/r for r in c.FILES),review_path,junit]:tar.add(file,arcname=str(file.relative_to(REPO)))
    payload={'execution':name,'status':'launch_requested','source_commit':commit,'source_sha256':q.TRAINING_SHA,
             'source_archive_sha256':q.patches.file_hash(archive),'review_sha256':q.patches.file_hash(review_path),
             'reservation_max_usd':c.RESERVE,'branch':branch,'remote':origin,'app_id':None}
    with record.open('x') as f:json.dump(payload,f,indent=2)
    command=[modal,'run','--detach','--env','main','-m','campaigns.elva_20261127.native_smoke_v2::launch',
             '--review-path',str(review_path)]
    with (OUT/(name+'_launch.log')).open('x') as log:
        process=subprocess.Popen(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in process.stdout:
            print(line,end='',flush=True);log.write(line);log.flush()
            if line.strip().startswith('{'):
                try:
                    message=json.loads(line)
                    if message.get('submitted') is True and message.get('execution')==name:
                        call=message.get('function_call_id','')
                        if not re.fullmatch(r'fc-[A-Za-z0-9]+',call):raise RuntimeError('Invalid durable call ID')
                        payload.update(function_call_id=call,status='durably_submitted')
                        q.p.atomic_write_json(record,payload)
                except json.JSONDecodeError:pass
            found=re.search(r'https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)',line)
            if found:
                payload.update(app_id=found[1],app_url=found[0]);q.p.atomic_write_json(record,payload)
        payload['local_exit_code']=process.wait()
    q.p.atomic_write_json(record,payload)
    if payload['local_exit_code']:raise SystemExit(payload['local_exit_code'])
    if not payload.get('function_call_id'):raise RuntimeError('Submission uncertain: inspect, do not retry')


if __name__=='__main__':main()

