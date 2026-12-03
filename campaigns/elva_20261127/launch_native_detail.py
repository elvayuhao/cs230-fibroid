"""One reviewed detached native job. Re-execution refuses the same identity."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from campaigns.elva_20261127 import native_production_contract as c
from campaigns.elva_20261127 import budget_v2 as budget
from campaigns.elva_20261127 import audit_native_smoke_metadata as smeta

OUT = REPO/'campaigns/elva_20261127/run_outputs'


def main():
    record = OUT/(c.NAME+'_launch.json')
    if record.exists(): raise RuntimeError('Native identity submitted/uncertain; inspect, never retry')
    def git(*args): return subprocess.check_output(['git', *args], cwd=REPO, text=True).strip()
    branch, origin, commit = git('branch','--show-current'), git('remote','get-url','origin'), git('rev-parse','HEAD')
    if (REPO != Path('/Users/elvayu/cs230-fibroid-elva') or branch != 'elva/cs230-uterine-fibroid'
            or origin != 'https://github.com/Lorain777/cs230-fibroid-elva.git'):
        raise RuntimeError('Own checkout/branch/origin required')
    if shutil.disk_usage(REPO).free < 5*1024**3+100*1024**2:
        raise RuntimeError('Retain5GiB disk buffer and archive allowance')
    q = c.q; review_path = OUT/(c.NAME+'_review.json'); review = q.read(review_path)
    junit = OUT/(c.NAME+'_tests.xml'); suites = ET.parse(junit).getroot().findall('.//testsuite')
    if not suites or sum(int(s.get(k,0)) for s in suites for k in ('failures','errors','skipped')):
        raise RuntimeError('Fresh full tests must pass without skips')
    tests = sum(int(s.get('tests',0)) for s in suites)
    files = {f: q.patches.file_hash(REPO/f) for f in c.FILES}
    c.check_review(review, files, tests=tests, junit_sha=q.patches.file_hash(junit))
    if q.p.source_digest() != q.TRAINING_SHA or review['source_commit'] != commit:
        raise RuntimeError('Frozen training source or commit changed')
    hold = q.read(OUT/'CAMPAIGN_HOLD.json')
    if hold.get('approved_repairs',{}).get(c.NAME) != {
            'source_sha256': q.TRAINING_SHA, 'review_sha256': q.patches.file_hash(review_path)}:
        raise RuntimeError('Exact native production review not approved')
    resource_path = OUT/'native_smoke_v3_resource_metadata_review.json'
    resource = q.read(resource_path)
    if (q.patches.file_hash(resource_path) != review['resource_review_sha256'] or
            resource['status'] != 'resource_metadata_verified_not_production_approval' or
            resource['estimate']['candidate_timeout_seconds'] != c.TIMEOUT):
        raise RuntimeError('Accepted measured resource evidence required')
    c.prior_check(OUT/'remote', review)
    # Old smoke hashes cannot silently change during production preparation.
    old = q.read(OUT/'native_smoke_v3_review.json'); q.verify_source_files(REPO, old['source_files'])
    private = c.private_wandb()
    modal_bin = str(REPO/'.conda-env/bin/modal')
    if subprocess.check_output([modal_bin,'profile','current'],cwd=REPO,text=True).strip() != 'elvayu20':
        raise RuntimeError('Wrong Modal profile')
    apps = json.loads(subprocess.check_output([modal_bin,'app','list','--env','main','--json'],cwd=REPO,text=True))
    c.check_idle(apps)
    import modal
    volume = modal.Volume.from_name('umd-fibroid-elva-runs', environment_name='main')
    ledger_bytes = b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    ledger = json.loads(ledger_bytes)
    smeta.settlement_review(ledger, apps, q.read(OUT/'native_smoke_v3_launch.json'))
    exists = any(PurePosixPath(str(r.path)).name == c.NAME for r in volume.listdir('/elva_campaign_20261127'))
    remaining = budget.preflight(ledger, c.JOB, c.RESERVE, exists)
    for relative, sha in review['required_evidence'].items():
        if hashlib.sha256(b''.join(volume.read_file('/elva_campaign_20261127/'+relative))).hexdigest() != sha:
            raise RuntimeError('Remote production prerequisite changed')
    with (OUT/(c.NAME+'_ledger_before_launch.json')).open('xb') as f: f.write(ledger_bytes)
    with (OUT/(c.NAME+'_apps_before_launch.json')).open('x') as f: json.dump(apps,f)
    archive = OUT/(c.NAME+'_source.tar.gz')
    with tarfile.open(archive,'x:gz') as tar:
        for folder in ('fibroid','tests'):
            for file in sorted((REPO/folder).glob('*.py')): tar.add(file,arcname=str(file.relative_to(REPO)))
        for file in [*(REPO/r for r in c.FILES),review_path,junit,resource_path]:
            tar.add(file,arcname=str(file.relative_to(REPO)))
    payload = {'execution':c.NAME,'status':'launch_requested','source_commit':commit,'source_sha256':q.TRAINING_SHA,
        'source_archive_sha256':q.patches.file_hash(archive),'review_sha256':q.patches.file_hash(review_path),
        'reservation_max_usd':c.RESERVE,'operating_capacity_after_reservation_usd':remaining,
        'branch':branch,'remote':origin,'app_id':None,'wandb_preflight':private}
    with record.open('x') as f: json.dump(payload,f,indent=2)
    command=[modal_bin,'run','--detach','--env','main','-m',
             'campaigns.elva_20261127.modal_native_detail::launch','--review-path',str(review_path)]
    with (OUT/(c.NAME+'_launch.log')).open('x') as log:
        process=subprocess.Popen(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in process.stdout:
            print(line,end='',flush=True);log.write(line);log.flush()
            if line.strip().startswith('{'):
                try:
                    msg=json.loads(line)
                    if msg.get('submitted') is True and msg.get('execution') == c.NAME:
                        call=msg.get('function_call_id','')
                        if not re.fullmatch(r'fc-[A-Za-z0-9]+',call): raise RuntimeError('Invalid call ID')
                        payload.update(function_call_id=call,status='durably_submitted');q.p.atomic_write_json(record,payload)
                except json.JSONDecodeError: pass
            match=re.search(r'https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)',line)
            if match:
                payload.update(app_id=match[1],app_url=match[0]);q.p.atomic_write_json(record,payload)
        payload['local_exit_code']=process.wait()
    q.p.atomic_write_json(record,payload)
    if payload['local_exit_code']: raise SystemExit(payload['local_exit_code'])
    if not payload.get('function_call_id'): raise RuntimeError('Submission uncertain: inspect, never retry')


if __name__=='__main__': main()
