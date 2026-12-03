"""Distinct bounded metadata diagnostic lifecycle, NOT a host launcher.

No SDK import/build/submission occurs on import. build_app requires an explicit
SDK object; tests pass inert doubles only. A separately reviewed host must bind
all actual evidence, check fresh remote state and persist IDs before dispatch.
"""
from __future__ import annotations

import copy
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from campaigns.elva_20261127 import budget_v4 as budget
from campaigns.elva_20261127 import dropout_runtime_probe_worker as worker

APP_NAME = 'umd-fibroid-elva-dropout-runtime-probe-v1'
INPUT_NAME = 'umd-fibroid'
OUTPUT_NAME = 'umd-fibroid-elva-runs'
INPUT = Path('/__modal/volumes/vo-1IlimGZlMdtEohNPW4b0Af')
RUNS = Path('/__modal/volumes/vo-8YwJhQf3TIVnwSXuB37IAH')
CAMPAIGN = RUNS / 'elva_campaign_20261127'
OWN = CAMPAIGN / worker.NAME
CONTROL = CAMPAIGN / (worker.NAME + '_control')
LEDGER = RUNS / 'elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
CONTROL_SOURCE = Path('/opt/probe_control/campaigns/elva_20261127/dropout_runtime_probe_wrapper.py')
WRAPPER_REL = 'campaigns/elva_20261127/dropout_runtime_probe_wrapper.py'
WORKER_SHA = 'b51d68007e2957f1b9e809ef6cc5a3c3c16b736780769a594df23c0deb73fac1'
PACKAGES = ('torch==2.5.1', 'numpy==2.1.3', 'scipy==1.14.1',
            'wandb==0.19.8', 'tqdm==4.67.1', 'pillow==11.0.0')
ENVIRONMENT = {'ATEN_CPU_CAPABILITY': 'default', 'OMP_NUM_THREADS': '4',
               'MKL_NUM_THREADS': '4', 'PYTHONPATH': '/opt/elva:/opt/probe_control',
               'PYTHONDONTWRITEBYTECODE': '1'}
WORK_SECONDS = 480
COMMIT_SECONDS = 20
POLL_SECONDS = 1
LOG_LIMIT = 1024 ** 2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def raw_json(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def write_bytes_new(path, raw):
    worker.canonical(path.parent)
    require(len(raw) <= worker.MAX_BYTES, 'Artifact too large')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    primary = None
    try:
        opened = os.fstat(fd)
        identity = (opened.st_dev, opened.st_ino)
        remaining = memoryview(raw)
        while remaining:
            written = os.write(fd, remaining)
            require(written > 0, 'Artifact write made no progress')
            remaining = remaining[written:]
        os.fsync(fd)
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_preserving(fd, primary)
    sync_dir(path.parent)
    current = path.lstat()
    require((current.st_dev, current.st_ino) == identity, 'Artifact receipt identity changed')
    require(worker.read(path) == raw, 'Artifact byte readback mismatch')
    current = path.lstat()
    require((current.st_dev, current.st_ino) == identity, 'Artifact receipt identity changed')
    return identity


def close_preserving(fd, primary):
    try:
        os.close(fd)
    except BaseException as exc:
        if primary is None: raise
        primary.add_note('Secondary descriptor close error: ' + type(exc).__name__ + ': ' + str(exc)[:1000])


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    primary = None
    try:
        os.fsync(fd)
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_preserving(fd, primary)


def replace_ledger(expected, new_raw, attempt_id):
    """Exact-byte compare before atomic replacement; no reset/rollback/retry."""
    require(worker.read(LEDGER) == expected, 'Ledger changed before replacement')
    pending = LEDGER.parent / ('runtime_probe_' + attempt_id + '_' + worker.sha(new_raw) + '.tmp')
    write_bytes_new(pending, new_raw)
    require(worker.read(LEDGER) == expected, 'Ledger changed during replacement preparation')
    os.replace(pending, LEDGER)
    sync_dir(LEDGER.parent)
    require(worker.read(LEDGER) == new_raw, 'Ledger replacement readback mismatch')


def verify_control_review(raw, expected_sha, worker_review_raw, source_archive):
    require(worker.valid_sha(expected_sha) and worker.sha(raw) == expected_sha,
            'Exact external control review SHA required')
    control = json.loads(raw)
    require(set(control) == {'schema', 'execution', 'job', 'worker_review_sha256',
                            'source_archive_sha256', 'wrapper_sha256',
                            'full_test_report_sha256', 'source_review_sha256'},
            'Exact control review fields required')
    require(control['schema'] == 'dropout_metadata_probe_control_review_v1'
            and control['execution'] == worker.NAME and control['job'] == worker.JOB,
            'Distinct diagnostic control identity required')
    for key in ('worker_review_sha256','source_archive_sha256','wrapper_sha256',
                'full_test_report_sha256','source_review_sha256'):
        require(worker.valid_sha(control[key]), 'Missing control evidence: ' + key)
    require(worker.sha(worker_review_raw) == control['worker_review_sha256']
            and worker.sha(source_archive) == control['source_archive_sha256'],
            'Control evidence bytes differ')
    review = worker.verify_review(worker_review_raw, control['worker_review_sha256'])
    require(review['source_files'].get(worker.WORKER_REL) == WORKER_SHA,
            'Recorded worker changed')
    require(review['source_archive_sha256'] == control['source_archive_sha256']
            and review['full_test_report_sha256'] == control['full_test_report_sha256']
            and review['source_review_sha256'] == control['source_review_sha256'],
            'Worker/control evidence disagreement')
    require(Path(__file__).absolute() == CONTROL_SOURCE,
            'Wrapper must originate in reviewed isolated control stage')
    require(worker.sha(worker.read(CONTROL_SOURCE)) == control['wrapper_sha256'],
            'Control source changed')
    values = worker.verify_sources(review)
    worker.verify_archive(source_archive, review, values)
    return control, review, values


def verify_mounts():
    for logical, canonical in ((Path('/runs'), RUNS), (Path('/data'), INPUT)):
        worker.canonical(canonical)
        require(canonical.is_dir() and logical.resolve(strict=True) == canonical,
                'Fixed known volume mapping required')
    worker.canonical(CAMPAIGN)
    worker.canonical(LEDGER)
    require(worker.OWN == OWN and worker.LEDGER == LEDGER,
            'Worker/wrapper fixed mount disagreement')


def preflight_ledger(raw):
    require(worker.sha(raw) == worker.BASELINE_LEDGER_SHA,
            'Exact stopped/settled baseline required; review a new state if changed')
    ledger = json.loads(raw)
    budget.validate_authority(ledger)
    spent, reserved = budget.totals(ledger)
    require(reserved == 0 and not any(r['open'] for r in ledger['reservations']),
            'No other open reservation allowed')
    require(not any(r.get('job') == worker.JOB for r in
                    ledger['entries'] + ledger['reservations']), 'Diagnostic job already used')
    require(spent + worker.RESERVE <= budget.CAP, 'Insufficient operating budget; buffer protected')
    return ledger


def reserve(ledger, attempt_id, review_sha, now):
    result = copy.deepcopy(ledger)
    result['reservations'].append(dict(job=worker.JOB, open=True,
        reserved_usd=worker.RESERVE, timeout_s=900, created_unix=now,
        purpose='metadata_only_no_pixels_no_training', attempt_id=attempt_id,
        review_sha256=review_sha))
    budget.refresh(result)
    raw = raw_json(result)
    worker.verify_reservation(raw, worker.sha(raw), attempt_id, review_sha, budget)
    return raw


def settlement(acquired, attempt_id, review_sha, status, elapsed):
    ledger = worker.verify_reservation(acquired, worker.sha(acquired), attempt_id, review_sha, budget)
    ledger['reservations'][-1]['open'] = False
    ledger['entries'].append(dict(job=worker.JOB, estimated_usd=worker.RESERVE,
        reserved_usd=worker.RESERVE, elapsed_seconds=elapsed, gpu='A10G',
        status=status, note='Conservative full metadata reservation; NOT provider invoice'))
    budget.refresh(ledger)
    return raw_json(ledger)


def attach(original, errors):
    for error in errors:
        original.add_note('Secondary metadata wrapper error: ' + error[:2000])


def stop_child(process):
    if process is None or process.poll() is not None:
        return True
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return False
    return process.poll() is not None


def worker_command(review_sha, ledger_sha, attempt_id):
    # -I ignores host user-site/PYTHONPATH. Only the immutable 49-file stage is
    # added, not the wrapper control directory; provider SDK never preloaded.
    boot = ('import sys;sys.dont_write_bytecode=True;sys.path.insert(0,"/opt/elva");'
            'from campaigns.elva_20261127.dropout_runtime_probe_worker import main;main()')
    return [sys.executable, '-I', '-B', '-c', boot, '--review-sha256', review_sha,
            '--acquired-ledger-sha256', ledger_sha, '--attempt-id', attempt_id]


def experiment_body(control_review_raw, expected_control_sha, worker_review_raw,
                    source_archive, *, volume, popen=subprocess.Popen,
                    monotonic=time.monotonic, wall_time=time.time, sleep=time.sleep):
    """Actual bounded lifecycle. Tests inject fake volume/process/clock only."""
    started = monotonic()
    require(all(type(v) is bytes for v in (control_review_raw, worker_review_raw, source_archive)),
            'Exact bounded byte payloads required')
    require(len(control_review_raw) <= 65536 and len(worker_review_raw) <= 65536
            and len(source_archive) <= worker.MAX_BYTES, 'Payload bound exceeded')
    control, review, values = verify_control_review(control_review_raw, expected_control_sha,
                                                    worker_review_raw, source_archive)
    volume.reload()
    verify_mounts()
    before = worker.read(LEDGER)
    ledger = preflight_ledger(before)
    require(not OWN.exists() and not OWN.is_symlink()
            and not CONTROL.exists() and not CONTROL.is_symlink(), 'Diagnostic output identity already exists')
    attempt_id = uuid.uuid4().hex
    CONTROL.mkdir()  # Exclusive first claim; no retry/remove if any later action fails.
    write_bytes_new(CONTROL / 'CONTROL_CLAIM.json', raw_json(dict(execution=worker.NAME,
        job=worker.JOB, attempt_id=attempt_id, control_review_sha256=expected_control_sha)))
    write_bytes_new(CONTROL / 'control_review.json', control_review_raw)
    write_bytes_new(CONTROL / 'LEDGER_BEFORE.json', before)
    OWN.mkdir()
    write_bytes_new(OWN / 'review.json', worker_review_raw)
    write_bytes_new(OWN / 'source.tar.gz', source_archive)
    acquired = reserve(ledger, attempt_id, control['worker_review_sha256'], wall_time())
    claim_raw = raw_json(dict(schema='metadata_probe_owned_claim_v1',
        execution=worker.NAME, job=worker.JOB, attempt_id=attempt_id,
        review_sha256=control['worker_review_sha256'], acquired_ledger_sha256=worker.sha(acquired)))
    write_bytes_new(OWN / 'CLAIM.json', claim_raw)
    # An exception during replacement/commit is uncertain. Do not rollback or
    # make any later commit/settlement, and never start the worker.
    replace_ledger(before, acquired, attempt_id)
    volume.commit()
    require(worker.read(LEDGER) == acquired, 'Acquired ledger changed after reservation commit')
    process = None
    committed = True
    primary = None
    errors = []
    result = None
    status = 'metadata_failed'
    log = None
    try:
        require(monotonic()-started < WORK_SECONDS, 'Wrapper preparation exceeded worker deadline')
        log = (CONTROL / 'worker.log').open('xb')
        process = popen(worker_command(control['worker_review_sha256'], worker.sha(acquired), attempt_id),
                        stdout=log, stderr=subprocess.STDOUT, cwd=str(worker.SOURCE_ROOT))
        last_commit = monotonic()
        while process.poll() is None:
            require(monotonic()-started < WORK_SECONDS, 'Metadata worker deadline exceeded')
            require((CONTROL / 'worker.log').stat().st_size <= LOG_LIMIT, 'Metadata log exceeded bound')
            if monotonic()-last_commit >= COMMIT_SECONDS:
                committed = False
                volume.commit()
                committed = True
                last_commit = monotonic()
            sleep(POLL_SECONDS)
        require(process.returncode == 0, 'Metadata worker exited ' + str(process.returncode))
        require((CONTROL / 'worker.log').stat().st_size <= LOG_LIMIT, 'Metadata log exceeded bound')
        result_raw = worker.read(OWN / 'PROBE_RESULT_PENDING_REVIEW.json', 65536)
        result = json.loads(result_raw)
        require(result.get('execution') == worker.NAME and result.get('job') == worker.JOB
                and result.get('status') == 'new_runtime_metadata_pending_supervisor'
                and result.get('supervisor_acceptance') is False
                and result.get('launch_approval') is False
                and result.get('failed_v1_values_reconstructed') is False
                and result.get('original_guard_passed') is True
                and result.get('training') is False
                and type(result.get('optimizer_updates')) is int and result['optimizer_updates'] == 0
                and type(result.get('pixels_read')) is int and result['pixels_read'] == 0,
                'Worker pending-only receipt invalid')
        observation = worker.read(OWN / 'observation/RUNTIME_OBSERVATION.json', 65536)
        require(worker.sha(observation) == result.get('observation_sha256'), 'Observation binding mismatch')
        require(worker.read(LEDGER) == acquired, 'Sole reservation changed during worker')
        for path, raw in ((OWN/'review.json',worker_review_raw),
                          (OWN/'source.tar.gz',source_archive), (OWN/'CLAIM.json',claim_raw),
                          (CONTROL/'control_review.json',control_review_raw)):
            require(worker.read(path) == raw, 'Launch evidence changed during worker: ' + path.name)
        require(worker.verify_sources(review) == values, 'Worker source closure changed')
        require(worker.sha(worker.read(CONTROL_SOURCE)) == control['wrapper_sha256'],
                'Wrapper source changed during worker')
        status = 'metadata_pending_supervisor'
    except BaseException as exc:
        primary = exc
    finally:
        stopped = False
        try:
            stopped = stop_child(process)
        except BaseException as exc:
            errors.append('child-stop:' + type(exc).__name__ + ':' + str(exc))
        if log is not None:
            try:
                log.close()
            except BaseException as exc:
                errors.append('log-close:' + type(exc).__name__ + ':' + str(exc))
        if not stopped:
            errors.append('child still live/unknown; leave reservation open')
        if primary is not None:
            try:
                worker.write_new(CONTROL / 'WRAPPER_FAILED.json', dict(execution=worker.NAME,
                    job=worker.JOB, type=type(primary).__name__, error=str(primary)[:2000],
                    child_stopped=stopped, ledger_commit_known=committed,
                    training=False, supervisor_acceptance=False, launch_approval=False))
            except BaseException as exc:
                errors.append('failure-record:' + type(exc).__name__ + ':' + str(exc))
        if stopped and committed:
            # First preserve observations/errors; only then settle the exact
            # owned reservation. No retry if either commit is uncertain.
            try:
                committed = False
                volume.commit()
                committed = True
                require(worker.read(LEDGER) == acquired, 'Ledger changed before owned settlement')
                settled = settlement(acquired, attempt_id, control['worker_review_sha256'],
                                     status, max(0.0, monotonic()-started))
                replace_ledger(acquired, settled, attempt_id)
                committed = False
                volume.commit()
                committed = True
                require(worker.read(LEDGER) == settled, 'Settlement readback mismatch')
            except BaseException as exc:
                if primary is None:
                    primary = exc
                else:
                    errors.append('artifact/settlement:' + type(exc).__name__ + ':' + str(exc))
        elif primary is None:
            primary = RuntimeError('Child/commit state uncertain; reservation not settled')
    if primary is not None:
        attach(primary, errors)
        raise primary
    require(not errors, 'Wrapper cleanup errors: ' + repr(errors))
    return dict(execution=worker.NAME, job=worker.JOB,
        status='metadata_only_pending_independent_supervisor',
        observation_sha256=result['observation_sha256'], reservation_settled_usd=worker.RESERVE,
        provider_invoice=False, training=False, launch_approval=False, supervisor_acceptance=False)


def experiment(control_review_raw: bytes, expected_control_sha: str,
               worker_review_raw: bytes, source_archive: bytes):
    """Global provider entry, invoked only by a separately authorized dispatch.

    The SDK import is local to this cloud callback, never worker/module import.
    An undecorated module-global callable is supported by the installed SDK's
    import_single_function_service; no cloudpickle/serialized closure is used.
    """
    from modal import Volume
    volume = Volume.from_name(OUTPUT_NAME)
    return experiment_body(control_review_raw, expected_control_sha, worker_review_raw,
                           source_archive, volume=volume)


def build_app(sdk, source_stage, wrapper_file, review, control_review):
    """Explicit SDK composition, no default SDK loader and no submitting CLI.

    Caller must be a separately reviewed host. The worker closure is exactly49;
    this wrapper is an additional separately hash-bound control-stage file.
    """
    source_stage = worker.canonical(Path(source_stage))
    wrapper_file = worker.canonical(Path(wrapper_file))
    require(worker.sha(worker.read(wrapper_file)) == control_review['wrapper_sha256'],
            'Actual wrapper image bytes changed')
    package_raw = worker.read(source_stage / worker.PACKAGE_REL)
    require(worker.sha(package_raw) == worker.FIXED_EXTRA[worker.PACKAGE_REL],
            'Frozen scientific map changed before image construction')
    maps = [n for n in ast.parse(package_raw).body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'FILES' for t in n.targets)]
    require(len(maps) == 1, 'Fixed scientific map assignment required')
    exact = {**ast.literal_eval(maps[0].value), **worker.FIXED_EXTRA,
             worker.WORKER_REL: WORKER_SHA}
    require(review['source_files'] == exact and len(exact) == 49,
            'Fixed worker image closure required')
    directories = {str(p) for n in exact for p in Path(n).parents if str(p) != '.'}
    seen = set()
    for path in source_stage.rglob('*'):
        require(not path.is_symlink(), 'Image stage symlink refused')
        rel = path.relative_to(source_stage).as_posix()
        if path.is_file():
            seen.add(rel)
        else:
            require(path.is_dir() and rel in directories, 'Image stage extra directory/type')
    require(seen == set(exact), 'Image stage extra/missing file')
    for name, digest in review['source_files'].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts,
                'Unsafe image member')
        require(worker.sha(worker.read(source_stage / name)) == digest, 'Image source bytes changed')
    app = sdk.App(APP_NAME, include_source=False)
    data_volume = sdk.Volume.from_name(INPUT_NAME)
    output_volume = sdk.Volume.from_name(OUTPUT_NAME)
    image = sdk.Image.debian_slim(python_version='3.11').pip_install(*PACKAGES).env(ENVIRONMENT)
    for name in sorted(review['source_files']):
        image = image.add_local_file(source_stage / name, str(worker.SOURCE_ROOT / name))
    image = image.add_local_file(wrapper_file, str(CONTROL_SOURCE))

    remote = app.function(image=image, gpu='A10G', timeout=600, startup_timeout=300,
                  cpu=(4,4), memory=(16384,16384), retries=0, max_containers=1,
                  scaledown_window=2, include_source=False,
                  volumes={'/data':data_volume.with_mount_options(read_only=True),
                           '/runs':output_volume})(experiment)
    return app, remote
