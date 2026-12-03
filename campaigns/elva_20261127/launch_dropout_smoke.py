"""Submit the separately reviewed bounded Dropout smoke ONCE, never on import.

No review/approval artifacts are created here. A failed/uncertain launch record
blocks another invocation; inspect it instead of a blind retry.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from campaigns.elva_20261127 import dropout_smoke_contract as c

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'campaigns/elva_20261127/run_outputs'
PRIOR_APP = 'ap-ExJA1l77wQzdR2TdUYX1fA'
PRIOR_FUNCTION = 'fu-kXJOpT4sOJLWEAH0IGITJv'


def read(path):
    return json.loads(Path(path).read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, text=True).strip()


def passed_tests(path):
    suites = ET.parse(path).getroot().findall('.//testsuite')
    c.require(bool(suites), 'Full JUnit report required')
    c.require(not sum(int(s.get(k, 0)) for s in suites for k in ('failures', 'errors', 'skipped')),
              'All full tests must pass without skips')
    return sum(int(s.get('tests', 0)) for s in suites)


def check_source_review(note, review):
    c.require(note.get('status') == 'independently_inspected_bounded_dropout_smoke_source'
              and note.get('execution') == c.NAME
              and note.get('source_files') == review['source_files']
              and note.get('test_report_sha256') == review['test_report_sha256']
              and note.get('staged_no_modal_import_test_passed') is True
              and note.get('actual_tiny_optimizer_reinference_tests_passed') is True
              and note.get('no_real_cloud_timing_claimed') is True,
              'Separate source inspection and staged real-loop tests required')


def check_prior_app_state(state):
    """AppList only retains recent stopped apps; never infer stop from absence."""
    c.require(state.get('app_id') == PRIOR_APP and state.get('environment') == 'main'
              and state.get('created_by') == 'elvayu20'
              and state.get('state') == 'APP_STATE_STOPPED'
              and state.get('functions') == {'experiment': PRIOR_FUNCTION}
              and state.get('stopped_at', 0) > 0
              and all(type(state.get(k)) is int and state[k] == 0
                      for k in ('backlog', 'num_running_inputs', 'num_total_tasks')),
              'Explicit prior app lifecycle and zero live work required')


def read_prior_app_state():
    """Read-only installed-SDK RPCs, no function invocation or container spawn."""
    import asyncio
    from modal.client import _Client
    from modal_proto import api_pb2
    async def read_state():
        client = await _Client.from_env()
        response = await client._stub.AppGetInfo(api_pb2.AppGetInfoRequest(app_id=PRIOR_APP))
        info = response.info
        stats = await client._stub.FunctionGetCurrentStats(
            api_pb2.FunctionGetCurrentStatsRequest(function_id=PRIOR_FUNCTION))
        state = dict(app_id=info.app_id, environment=info.environment_name,
            created_by=info.lifecycle.created_by,
            state=api_pb2.AppState.Name(info.lifecycle.app_state),
            functions=dict(info.functions), stopped_at=info.lifecycle.stopped_at,
            backlog=stats.backlog, num_running_inputs=stats.num_running_inputs,
            num_total_tasks=stats.num_total_tasks)
        check_prior_app_state(state)
        return state
    return asyncio.run(read_state())


def main():
    record = OUT / (c.NAME + '_launch.json')
    c.require(not record.exists() and not record.is_symlink(), 'Existing/uncertain identity; no retry')
    branch, origin, commit = git('branch', '--show-current'), git('remote', 'get-url', 'origin'), git('rev-parse', 'HEAD')
    c.require(REPO == Path('/Users/elvayu/cs230-fibroid-elva')
              and branch == 'elva/cs230-uterine-fibroid'
              and origin == 'https://github.com/Lorain777/cs230-fibroid-elva.git',
              'Own checkout/branch/origin required')
    c.require(shutil.disk_usage(REPO).free >= 5 * 1024**3 + 100 * 1024**2,
              'Retain5GiB plus bounded archive space')
    review_path = OUT / (c.NAME + '_review.json')
    review = read(review_path)
    report = OUT / (c.NAME + '_tests.xml')
    source_review_path = OUT / (c.NAME + '_source_review.json')
    files = c.verify_source_files(REPO, review)
    c.check_review(review, files, tests=passed_tests(report), junit_sha=c.p.file_sha256(report))
    c.require(review.get('source_commit') == commit, 'Review commit changed')
    c.require(c.p.file_sha256(source_review_path) == review['independent_source_review_sha256'],
              'Source inspection report changed')
    check_source_review(read(source_review_path), review)
    review_sha = c.p.file_sha256(review_path)
    c.require(read(OUT / 'CAMPAIGN_HOLD.json').get('approved_repairs', {}).get(c.NAME) == {
        'source_sha256': c.parent.SOURCE, 'review_sha256': review_sha}, 'Exact smoke approval absent')
    c.check_prior(OUT / 'remote')
    modal_bin = str(REPO / '.conda-env/bin/modal')
    c.require(subprocess.check_output([modal_bin, 'profile', 'current'], cwd=REPO, text=True).strip()
              == 'elvayu20', 'Wrong Modal profile')
    apps = json.loads(subprocess.check_output([modal_bin, 'app', 'list', '--env', 'main', '--json'],
                                            cwd=REPO, text=True))
    c.check_idle(apps)
    prior_state = read_prior_app_state()
    import modal
    volume = modal.Volume.from_name('umd-fibroid-elva-runs', environment_name='main')
    raw = b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    ledger = json.loads(raw)
    exists = any(PurePosixPath(str(row.path)).name == c.NAME
                 for row in volume.listdir('/' + c.CAMPAIGN))
    remaining = c.budget_v2.preflight(ledger, c.JOB, c.RESERVE, exists)
    for relative, sha in c.PRIOR.items():
        actual = b''.join(volume.read_file('/' + c.CAMPAIGN + '/' + relative))
        c.require(hashlib.sha256(actual).hexdigest() == sha, 'Remote prior evidence changed')
    with (OUT / (c.NAME + '_ledger_before_launch.json')).open('xb') as handle:
        handle.write(raw)
    with (OUT / (c.NAME + '_apps_before_launch.json')).open('x') as handle:
        json.dump(apps, handle)
    with (OUT / (c.NAME + '_prior_app_before_launch.json')).open('x') as handle:
        json.dump(prior_state, handle)
    archive = OUT / (c.NAME + '_source.tar.gz')
    with tarfile.open(archive, 'x:gz') as tar:
        for folder in ('fibroid', 'tests'):
            for file in sorted((REPO / folder).glob('*.py')):
                tar.add(file, arcname=str(file.relative_to(REPO)))
        for file in [*(REPO / name for name in c.FILES), review_path, report, source_review_path]:
            tar.add(file, arcname=str(file.relative_to(REPO)))
    payload = {'execution': c.NAME, 'status': 'launch_requested', 'branch': branch, 'remote': origin,
        'source_commit': commit, 'source_sha256': c.parent.SOURCE,
        'source_archive_sha256': c.p.file_sha256(archive), 'review_sha256': review_sha,
        'reservation_max_usd': c.RESERVE, 'operating_capacity_after_reservation_usd': remaining,
        'app_id': None, 'function_call_id': None, 'network_uploads': False, 'efficacy_claim': False}
    with record.open('x') as handle:
        json.dump(payload, handle, indent=2)
    command = [modal_bin, 'run', '--detach', '--env', 'main', '-m',
        'campaigns.elva_20261127.modal_dropout_smoke::launch', '--review-path', str(review_path),
        '--expected-review-sha256', review_sha]
    with (OUT / (c.NAME + '_launch.log')).open('x') as log:
        process = subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
            if line.strip().startswith('{'):
                try:
                    message = json.loads(line)
                    if message.get('submitted') is True and message.get('execution') == c.NAME:
                        call = message.get('function_call_id', '')
                        c.require(bool(re.fullmatch(r'fc-[A-Za-z0-9]+', call)), 'Invalid FunctionCall ID')
                        payload.update(status='durably_submitted', function_call_id=call)
                        c.p.atomic_write_json(record, payload)
                except json.JSONDecodeError:
                    pass
            match = re.search(r'https://modal.com/apps/[^\s]*/(ap-[A-Za-z0-9]+)', line)
            if match:
                payload.update(app_id=match[1], app_url=match[0])
                c.p.atomic_write_json(record, payload)
        payload['local_exit_code'] = process.wait()
    c.p.atomic_write_json(record, payload)
    if payload['local_exit_code']:
        raise SystemExit(payload['local_exit_code'])
    c.require(bool(payload.get('function_call_id')), 'Uncertain submission: inspect, do not retry')


if __name__ == '__main__':
    main()
