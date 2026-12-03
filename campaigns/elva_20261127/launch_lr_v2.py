"""Explicit continuation launch, fail-closed provenance and budget guards."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from fibroid.experiment import file_sha256
from fibroid.paired_continuation import source_digest
from campaigns.elva_20261127.budget_v2 import preflight
from campaigns.elva_20261127.launch import check_apps_idle
from campaigns.elva_20261127.lr_runner_v2 import EXECUTION,SOURCE,RATES,verify_files

OUT=REPO/'campaigns/elva_20261127/run_outputs'
RESERVE=(5400+300)/3600*2+.5
JOB='20261129_'+EXECUTION
EXECUTION_FILES=('campaigns/elva_20261127/lr_runner_v2.py',
                 'campaigns/elva_20261127/modal_lr_v2.py','campaigns/elva_20261127/launch_lr_v2.py',
                 'campaigns/elva_20261127/budget_v2.py')


def check_review(review,files,junit_sha,tests):
    if (review.get('status')!='approved_lr_only_pilot' or review.get('execution')!=EXECUTION
            or review.get('rates')!=RATES or review.get('user_authorized_continuation') is not True
            or review.get('training_source_sha256')!=SOURCE
            or review.get('execution_files')!=files or set(files)!=set(EXECUTION_FILES)
            or review.get('runner_sha256')!=files[EXECUTION_FILES[0]]
            or review.get('test_report_sha256')!=junit_sha or review.get('tests_passed')!=tests
            or tests<240 or review.get('tests_failed')!=0
            or review.get('reservation_max_usd')!=RESERVE
            or review.get('primary_endpoint')!='final_epoch_12' or review.get('invocation')!='spawn'
            or review.get('legacy_comparison_status')!='BLOCKED; unchanged'):
        raise RuntimeError('LR-only review/source/tests/authority mismatch')


def main():
    record=OUT/f'{EXECUTION}_launch.json'
    if record.exists():raise RuntimeError('Launch identity exists; never duplicate')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()
    origin=subprocess.check_output(['git','remote','get-url','origin'],cwd=REPO,text=True).strip()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if (REPO!=Path('/Users/elvayu/cs230-fibroid-elva') or branch!='elva/cs230-uterine-fibroid'
            or origin!='https://github.com/Lorain777/cs230-fibroid-elva.git'):
        raise RuntimeError('Wrong checkout/branch/remote')
    review_path=OUT/f'{EXECUTION}_review.json';review=json.loads(review_path.read_text())
    files={name:file_sha256(REPO/name) for name in EXECUTION_FILES}
    junit=OUT/f'{EXECUTION}_tests.xml';suites=ET.parse(junit).getroot().findall('.//testsuite')
    if not suites or sum(int(s.get(k,0)) for s in suites for k in ('failures','errors','skipped')):
        raise RuntimeError('Full test suite must pass without skipped tests')
    tests=sum(int(s.get('tests',0)) for s in suites)
    check_review(review,files,file_sha256(junit),tests)
    if source_digest()!=SOURCE or review['source_commit']!=commit:
        raise RuntimeError('Training source/commit changed')
    hold=json.loads((OUT/'CAMPAIGN_HOLD.json').read_text())
    if hold.get('approved_repairs',{}).get(EXECUTION)!={'source_sha256':SOURCE,'review_sha256':file_sha256(review_path)}:
        raise RuntimeError('Exact scoped LR review missing; legacy hold remains')
    parent=OUT/'remote/paired_repair_v2';verify_files(parent,review['parent_files'])
    modal=str(REPO/'.conda-env/bin/modal')
    if subprocess.check_output([modal,'profile','current'],cwd=REPO,text=True).strip()!='elvayu20':
        raise RuntimeError('Wrong Modal profile')
    apps=json.loads(subprocess.check_output([modal,'app','list','--env','main','--json'],cwd=REPO,text=True))
    check_apps_idle(apps)
    import modal as sdk
    volume=sdk.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    ledger_raw=b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    exists=any(PurePosixPath(str(e.path)).name==EXECUTION for e in volume.listdir('/elva_campaign_20261127'))
    preflight(json.loads(ledger_raw),JOB,RESERVE,exists)
    for relative,sha in review['parent_files'].items():
        raw=b''.join(volume.read_file('/elva_campaign_20261127/paired_repair_v2/'+relative))
        if hashlib.sha256(raw).hexdigest()!=sha:raise RuntimeError('Remote reference changed')
    with (OUT/f'{EXECUTION}_ledger_before_launch.json').open('xb') as f:f.write(ledger_raw)
    with (OUT/f'{EXECUTION}_apps_before_launch.json').open('x') as f:json.dump(apps,f)
    archive=OUT/f'{EXECUTION}_source.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for folder in ('fibroid','tests'):
            for path in sorted((REPO/folder).glob('*.py')):tar.add(path,arcname=str(path.relative_to(REPO)))
        for path in [*(REPO/f for f in files),review_path,junit]:tar.add(path,arcname=str(path.relative_to(REPO)))
    payload={'execution':EXECUTION,'status':'launch_requested','source_commit':commit,
        'source_sha256':SOURCE,'source_archive_sha256':file_sha256(archive),'review_sha256':file_sha256(review_path),
        'reservation_max_usd':RESERVE,'branch':branch,'remote':origin,'app_id':None,'rates':RATES}
    with record.open('x') as f:json.dump(payload,f,indent=2)
    command=[modal,'run','--detach','--env','main','campaigns/elva_20261127/modal_lr_v2.py::launch',
             '--review-path',str(review_path)]
    with (OUT/f'{EXECUTION}_launch.log').open('x') as log:
        proc=subprocess.Popen(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:
            print(line,end='',flush=True);log.write(line);log.flush()
            if line.strip().startswith('{'):
                try:
                    message=json.loads(line)
                    if message.get('submitted') is True and message.get('execution')==EXECUTION:
                        call_id=message.get('function_call_id','')
                        if not re.fullmatch(r'fc-[A-Za-z0-9]+',call_id):raise RuntimeError('Invalid durable call ID')
                        payload.update(function_call_id=call_id,status='durably_submitted')
                        record.write_text(json.dumps(payload,indent=2))
                except json.JSONDecodeError:pass
            found=re.search(r'https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)',line)
            if found:
                payload.update(app_id=found[1],app_url=found[0])
                if not payload.get('function_call_id'):payload['status']='app_created'
                record.write_text(json.dumps(payload,indent=2))
        payload['local_exit_code']=proc.wait()
    record.write_text(json.dumps(payload,indent=2))
    if payload['local_exit_code']:raise SystemExit(payload['local_exit_code'])
    if not payload.get('function_call_id'):raise RuntimeError('Submission uncertain; inspect cloud, NEVER automatically retry')


if __name__=='__main__':main()
