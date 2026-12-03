"""Fail-closed launcher. Requires an independently approved review file first."""
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from fibroid.experiment import file_sha256
from fibroid.paired_continuation import source_digest
from campaigns.elva_20261127.budget_v2 import preflight
from campaigns.elva_20261127.launch import check_apps_idle
from campaigns.elva_20261127.publish_lr_v2 import accepted
from campaigns.elva_20261127.efficiency_runner import EXECUTION

OUT=REPO/'campaigns/elva_20261127/run_outputs';JOB='20261130_'+EXECUTION
RESERVE=(7200+300)/3600*2+.5
FILES=tuple('campaigns/elva_20261127/'+n for n in
            ('efficiency_runner.py','native_patches.py','budget_v2.py','modal_efficiency.py','launch_efficiency.py','audit_efficiency.py'))
REQUIRED=('paired_repair_v2/results/split_ids.json','paired_repair_v2/results/cache_inventory.json',
          'lr_diagnostic_v2/LR_AUDIT.json','lr_diagnostic_v2/LR_COMPLETE.json')


def check_review(review,files,junit_sha,tests):
    runner={Path(k).name:v for k,v in files.items() if Path(k).name in ('efficiency_runner.py','native_patches.py','budget_v2.py')}
    if (review.get('status')!='approved_random_initialization_label_budget_pilot'
            or review.get('execution')!=EXECUTION or review.get('user_authorized_continuation') is not True
            or review.get('pretrained') is not False or review.get('test_pixels_loaded')!=0
            or review.get('label_counts')!=[21,51,102,204] or review.get('primary_endpoint')!='final_epoch_12'
            or review.get('execution_files')!=files or set(files)!=set(FILES)
            or review.get('runner_files')!=runner or review.get('reservation_max_usd')!=RESERVE
            or review.get('test_report_sha256')!=junit_sha or review.get('tests_passed')!=tests
            or tests<322 or review.get('tests_failed')!=0 or review.get('invocation')!='spawn'
            or set(review.get('required_evidence',{}))!=set(REQUIRED)):
        raise RuntimeError('Explicit reviewed label-budget design/tests/source required')


def main():
    record=OUT/f'{EXECUTION}_launch.json'
    if record.exists():raise RuntimeError('Launch identity exists; do not duplicate')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()
    origin=subprocess.check_output(['git','remote','get-url','origin'],cwd=REPO,text=True).strip()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if REPO!=Path('/Users/elvayu/cs230-fibroid-elva') or branch!='elva/cs230-uterine-fibroid' or origin!='https://github.com/Lorain777/cs230-fibroid-elva.git':
        raise RuntimeError('Own checkout/branch/origin required')
    # Preceding completed/audited LR work, not simply a live training curve.
    accepted(OUT)
    path=OUT/f'{EXECUTION}_review.json';review=json.loads(path.read_text())
    files={f:file_sha256(REPO/f) for f in FILES};junit=OUT/f'{EXECUTION}_tests.xml'
    suites=ET.parse(junit).getroot().findall('.//testsuite')
    if not suites or sum(int(s.get(k,0)) for s in suites for k in ('failures','errors','skipped')):
        raise RuntimeError('Full tests must pass without skips')
    tests=sum(int(s.get('tests',0)) for s in suites);check_review(review,files,file_sha256(junit),tests)
    if review['training_source_sha256']!=source_digest() or review['source_commit']!=commit:
        raise RuntimeError('Training source changed')
    hold=json.loads((OUT/'CAMPAIGN_HOLD.json').read_text())
    if hold.get('approved_repairs',{}).get(EXECUTION)!={'source_sha256':source_digest(),'review_sha256':file_sha256(path)}:
        raise RuntimeError('Scoped independent review missing; old hold unchanged')
    modal=str(REPO/'.conda-env/bin/modal')
    if subprocess.check_output([modal,'profile','current'],cwd=REPO,text=True).strip()!='elvayu20':raise RuntimeError('Wrong account')
    apps=json.loads(subprocess.check_output([modal,'app','list','--env','main','--json'],cwd=REPO,text=True));check_apps_idle(apps)
    import modal as sdk
    volume=sdk.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    ledger_raw=b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    exists=any(PurePosixPath(str(r.path)).name==EXECUTION for r in volume.listdir('/elva_campaign_20261127'))
    preflight(json.loads(ledger_raw),JOB,RESERVE,exists)
    for relative,sha in review['required_evidence'].items():
        local=OUT/'remote'/relative
        remote=b''.join(volume.read_file('/elva_campaign_20261127/'+relative))
        if file_sha256(local)!=sha or hashlib.sha256(remote).hexdigest()!=sha:raise RuntimeError('Prior evidence changed')
    with (OUT/f'{EXECUTION}_ledger_before_launch.json').open('xb') as f:f.write(ledger_raw)
    with (OUT/f'{EXECUTION}_apps_before_launch.json').open('x') as f:json.dump(apps,f)
    archive=OUT/f'{EXECUTION}_source.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for folder in ('fibroid','tests'):
            for src in sorted((REPO/folder).glob('*.py')):tar.add(src,arcname=str(src.relative_to(REPO)))
        for src in [*(REPO/f for f in FILES),path,junit]:tar.add(src,arcname=str(src.relative_to(REPO)))
    payload={'execution':EXECUTION,'status':'launch_requested','source_commit':commit,'source_sha256':source_digest(),
        'source_archive_sha256':file_sha256(archive),'review_sha256':file_sha256(path),
        'reservation_max_usd':RESERVE,'branch':branch,'remote':origin,'app_id':None}
    with record.open('x') as f:json.dump(payload,f,indent=2)
    command=[modal,'run','--detach','--env','main','campaigns/elva_20261127/modal_efficiency.py::launch','--review-path',str(path)]
    with (OUT/f'{EXECUTION}_launch.log').open('x') as log:
        proc=subprocess.Popen(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:
            print(line,end='',flush=True);log.write(line);log.flush()
            if line.strip().startswith('{'):
                try:
                    message=json.loads(line)
                    if message.get('submitted') is True and message.get('execution')==EXECUTION:
                        call=message.get('function_call_id','')
                        if not re.fullmatch(r'fc-[A-Za-z0-9]+',call):raise RuntimeError('Invalid durable call ID')
                        payload.update(function_call_id=call,status='durably_submitted');record.write_text(json.dumps(payload,indent=2))
                except json.JSONDecodeError:pass
            found=re.search(r'https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)',line)
            if found:
                payload.update(app_id=found[1],app_url=found[0]);record.write_text(json.dumps(payload,indent=2))
        payload['local_exit_code']=proc.wait()
    record.write_text(json.dumps(payload,indent=2))
    if payload['local_exit_code']:raise SystemExit(payload['local_exit_code'])
    if not payload.get('function_call_id'):raise RuntimeError('Submission uncertain: inspect, never retry blindly')


if __name__=='__main__':main()
