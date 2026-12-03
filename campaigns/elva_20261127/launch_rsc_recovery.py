"""One explicit restart after user confirmation; exact review, no duplicates."""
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
from fibroid.continuation_budget import preflight
from campaigns.elva_20261127.launch import check_apps_idle
from campaigns.elva_20261127.recovery_runner import RECOVERY,ORIGINAL_SOURCE,verify_parent_files

OUT=REPO/'campaigns/elva_20261127/run_outputs'
RESERVE=(5400+300)/3600*2+.5
JOB='20261129_'+RECOVERY


def check_review(review,source,files,junit_sha,tests):
    if (review.get('status')!='approved_explicit_two_arm_recovery'
            or review.get('execution')!=RECOVERY or review.get('arms')!=['rsc_continuous','rsc_schedule']
            or review.get('user_authorized_restart') is not True
            or source!=ORIGINAL_SOURCE or review.get('training_source_sha256')!=source
            or review.get('execution_files')!=files or review.get('test_report_sha256')!=junit_sha
            or review.get('tests_passed')!=tests or tests<190 or review.get('tests_failed')!=0
            or review.get('reservation_max_usd')!=RESERVE
            or review.get('prior_v1_comparison_status')!='BLOCKED'):
        raise RuntimeError('Explicit recovery review/source/tests/authority mismatch')


def main():
    record=OUT/f'{RECOVERY}_launch.json'
    if record.exists():raise RuntimeError('Recovery launch identity exists; never duplicate')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()
    origin=subprocess.check_output(['git','remote','get-url','origin'],cwd=REPO,text=True).strip()
    if (REPO!=Path('/Users/elvayu/cs230-fibroid-elva') or branch!='elva/cs230-uterine-fibroid'
            or origin!='https://github.com/Lorain777/cs230-fibroid-elva.git'):
        raise RuntimeError('Wrong checkout/branch/remote')
    review_path=OUT/f'{RECOVERY}_review.json'
    review=json.loads(review_path.read_text())
    files={p:file_sha256(REPO/p) for p in review['execution_files']}
    junit=OUT/f'{RECOVERY}_tests.xml'
    suites=ET.parse(junit).getroot().findall('.//testsuite')
    if not suites or sum(int(s.get(k,0)) for s in suites for k in ('failures','errors','skipped')):
        raise RuntimeError('Full regression suite must pass without skipped tests')
    tests=sum(int(s.get('tests',0)) for s in suites)
    check_review(review,source_digest(),files,file_sha256(junit),tests)
    hold=json.loads((OUT/'CAMPAIGN_HOLD.json').read_text())
    if hold.get('approved_repairs',{}).get(RECOVERY)!={'source_sha256':ORIGINAL_SOURCE,'review_sha256':file_sha256(review_path)}:
        raise RuntimeError('Missing exact scoped recovery review; legacy hold remains')
    parent=OUT/'remote/paired_repair_v2'
    verify_parent_files(parent,review['parent_files'])
    modal=str(REPO/'.conda-env/bin/modal')
    apps=json.loads(subprocess.check_output([modal,'app','list','--json'],cwd=REPO,text=True))
    check_apps_idle(apps)
    import modal as sdk
    volume=sdk.Volume.from_name('umd-fibroid-elva-runs')
    ledger_raw=b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    ledger=json.loads(ledger_raw)
    exists=any(PurePosixPath(str(e.path)).name==RECOVERY for e in volume.listdir('/elva_campaign_20261127'))
    preflight(ledger,JOB,RESERVE,exists)
    # Re-read immutable parent evidence from the real output volume, not only local cache.
    import hashlib
    for relative,sha in review['parent_files'].items():
        raw=b''.join(volume.read_file('/elva_campaign_20261127/paired_repair_v2/'+relative))
        if hashlib.sha256(raw).hexdigest()!=sha:raise RuntimeError('Remote parent evidence changed')
    with (OUT/f'{RECOVERY}_ledger_before_launch.json').open('xb') as f:f.write(ledger_raw)
    with (OUT/f'{RECOVERY}_apps_before_launch.json').open('x') as f:json.dump(apps,f)
    archive=OUT/f'{RECOVERY}_source.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for folder in ('fibroid','tests'):
            for p in sorted((REPO/folder).glob('*.py')):tar.add(p,arcname=str(p.relative_to(REPO)))
        for p in [*(REPO/f for f in files),review_path,junit]:tar.add(p,arcname=str(p.relative_to(REPO)))
    payload={'execution':RECOVERY,'protocol':'paired_repair_v2','status':'launch_requested',
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        'source_sha256':source_digest(),'source_archive_sha256':file_sha256(archive),
        'review_sha256':file_sha256(review_path),'reservation_max_usd':RESERVE,
        'branch':branch,'remote':origin,'app_id':None,'arms':review['arms']}
    with record.open('x') as f:json.dump(payload,f,indent=2)
    command=[modal,'run','--detach','campaigns/elva_20261127/modal_recovery.py::launch',
             '--review-path',str(review_path)]
    with (OUT/f'{RECOVERY}_launch.log').open('x') as log:
        proc=subprocess.Popen(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:
            print(line,end='',flush=True);log.write(line);log.flush()
            found=re.search(r'https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)',line)
            if found:
                payload.update(app_id=found[1],app_url=found[0],status='app_created')
                record.write_text(json.dumps(payload,indent=2))
        payload['local_exit_code']=proc.wait()
    record.write_text(json.dumps(payload,indent=2))
    if payload['local_exit_code']:raise SystemExit(payload['local_exit_code'])


if __name__=='__main__':main()
