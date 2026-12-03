"""Bounded ordinary_dropout_v1 production wrapper. No job submitted on import.

Declares the reviewed Modal surface and pure lifecycle helpers. Local tests inject
a fake Modal SDK before import and drive ``experiment_body`` without network,
ledger mutation of the live campaign, MRI, or paid spawn. Missing launcher remains
a separate fail-closed gate.

Fresh remote imports must not require local run_outputs: image construction stages
checkout evidence only when present; runtime binds only image-staged evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

import modal

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_pipeline as pipe
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_production_worker as worker
from campaigns.elva_20261127 import dropout_wandb as wandb_cfg
from campaigns.elva_20261127.mean_teacher_mount_contract import (
    verify_reviewed_mount_roots)
from fibroid import paired_continuation as p

REPO = Path(__file__).resolve().parents[2]
ROOT = Path('/runs') / c.CAMPAIGN
OWN = ROOT / c.NAME
LEDGER = Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
SOURCE = c.SOURCE
RESOURCE_EVIDENCE_DIR = SOURCE / 'resource-evidence'
LOCAL_RUN_OUTPUTS = REPO / 'campaigns' / 'elva_20261127' / 'run_outputs'
LOCAL_SMOKE_SUPERVISOR = LOCAL_RUN_OUTPUTS / 'dropout_smoke_v1_supervisor_review.json'
LOCAL_SMOKE_COMPLETE = (
    LOCAL_RUN_OUTPUTS / 'remote' / 'dropout_smoke_v1' / 'SMOKE_COMPLETE.json')
WORKER_MODULE = 'campaigns.elva_20261127.dropout_production_worker'
COMPLETE_NAME = 'PRODUCTION_COMPLETE_PENDING_SUPERVISOR.json'
FORBIDDEN_MARKERS = (
    'AUDIT_PASSED.json', 'PILOT_COMPLETE.json', 'DROPOUT_AUDIT.json', 'FAILED.json')
POLL_SECONDS = 5
COMMIT_EVERY_SECONDS = 60
TERMINATE_GRACE_SECONDS = 20
KILL_WAIT_SECONDS = 15
DEADLINE_MARGIN_SECONDS = 120

app = modal.App('umd-fibroid-elva-ordinary-dropout-v1', include_source=False)
data_volume = modal.Volume.from_name('umd-fibroid')
output_volume = modal.Volume.from_name('umd-fibroid-elva-runs')
image = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install(
        'torch==2.5.1', 'numpy==2.1.3', 'scipy==1.14.1',
        'wandb==0.19.8', 'tqdm==4.67.1', 'pillow==11.0.0')
    .env({
        'ATEN_CPU_CAPABILITY': 'default',
        'OMP_NUM_THREADS': '4',
        'MKL_NUM_THREADS': '4',
        'PYTHONPATH': '/opt/elva',
    })
)
for file in sorted((REPO / 'fibroid').glob('*.py')):
    image = image.add_local_file(file, str(SOURCE / 'fibroid' / file.name))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bind_exact_packaging_sources_into_image(img):
    """Add exactly the reviewed 21 packaging candidates — never a broad checkout.

    Declares exact destinations for the additive packaging set. Present local
    candidates are hash-path bound and diagnostic launcher sentinels are refused.
    Missing launcher still fails closed at runtime staged-tree verification; this
    declaration does not create a launcher or scan the dirty checkout.
    """
    for relative in pkg.packaging_candidate_rels():
        local = REPO / relative
        if building_local_modal_image() and local.is_file():
            require(not local.is_symlink(),
                    f'Packaging candidate symlink refused for image: {relative}')
            if relative == pkg.LAUNCHER_REL:
                pkg.refuse_diagnostic_launcher(local)
        img = img.add_local_file(local, str(SOURCE / relative))
    return img


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_local_resource_evidence_bytes():
    """Hash-bind accepted smoke JSON from local run_outputs before image staging."""
    require(LOCAL_SMOKE_SUPERVISOR.is_file() and not LOCAL_SMOKE_SUPERVISOR.is_symlink(),
            'Local supervisor resource evidence missing')
    require(LOCAL_SMOKE_COMPLETE.is_file() and not LOCAL_SMOKE_COMPLETE.is_symlink(),
            'Local raw smoke complete evidence missing')
    require(file_sha(LOCAL_SMOKE_SUPERVISOR) == c.SMOKE_SUPERVISOR_SHA,
            'Supervisor resource evidence hash mismatch')
    require(file_sha(LOCAL_SMOKE_COMPLETE) == c.SMOKE_COMPLETE_SHA,
            'Smoke complete resource evidence hash mismatch')
    return {
        'supervisor': c.SMOKE_SUPERVISOR_SHA,
        'complete': c.SMOKE_COMPLETE_SHA,
    }


def building_local_modal_image():
    """Explicit local/remote distinction via modal.is_local(); never infer from absent files."""
    is_local = getattr(modal, 'is_local', None)
    if callable(is_local):
        return bool(is_local())
    # Client-side image declaration without is_local: treat as local construction.
    return True


def stage_local_resource_evidence_into_image(img):
    """Stage checkout smoke evidence into the image on local construction only.

    Local builds must fail if required evidence is missing. Remote imports set
    ``modal.is_local() is False`` and rely solely on already-baked image evidence.
    """
    if not building_local_modal_image():
        return img
    verify_local_resource_evidence_bytes()
    img = img.add_local_file(
        LOCAL_SMOKE_SUPERVISOR,
        str(RESOURCE_EVIDENCE_DIR / 'dropout_smoke_v1_supervisor_review.json'))
    img = img.add_local_file(
        LOCAL_SMOKE_COMPLETE,
        str(RESOURCE_EVIDENCE_DIR / 'SMOKE_COMPLETE.json'))
    return img


image = bind_exact_packaging_sources_into_image(image)
image = stage_local_resource_evidence_into_image(image)


def attach_secondary(exc, notes):
    """Preserve original exception identity; attach every secondary note."""
    cleaned = [n for n in notes if n]
    if not cleaned:
        return exc
    existing = list(getattr(exc, 'wrapper_secondary_failures', []) or [])
    merged = existing + cleaned
    try:
        exc.wrapper_secondary_failures = merged
    except Exception:
        pass
    for note in cleaned:
        try:
            exc.add_note(note)
        except Exception:
            pass
    return exc


def save_ledger(ledger, *, volume=output_volume):
    """Atomic ledger write; roll back local bytes if volume commit fails.

    Rollback I/O failures must not mask the original commit exception. When
    rollback itself fails, mark ``ledger_uncertain`` so callers never commit the
    ambiguous local bytes later in the same invocation.
    """
    budget_v3.refresh(ledger)
    previous = LEDGER.read_bytes() if LEDGER.exists() else None
    temporary = LEDGER.with_suffix('.tmp')
    temporary.write_text(json.dumps(ledger, indent=2, allow_nan=False))
    temporary.replace(LEDGER)
    try:
        volume.commit()
    except BaseException as commit_exc:
        rollback_notes = []
        try:
            if previous is not None:
                LEDGER.write_bytes(previous)
            elif LEDGER.exists():
                LEDGER.unlink()
        except Exception as rollback_exc:
            rollback_notes.append(
                f'rollback:{type(rollback_exc).__name__}: {rollback_exc}')
            try:
                commit_exc.ledger_uncertain = True
            except Exception:
                pass
        attach_secondary(commit_exc, rollback_notes)
        raise commit_exc


def verify_image_resource_evidence():
    """Runtime check of image-staged evidence under /opt/elva/resource-evidence."""
    mapping = (
        (RESOURCE_EVIDENCE_DIR / 'dropout_smoke_v1_supervisor_review.json',
         c.SMOKE_SUPERVISOR_SHA),
        (RESOURCE_EVIDENCE_DIR / 'SMOKE_COMPLETE.json', c.SMOKE_COMPLETE_SHA),
    )
    for path, expected in mapping:
        refuse_symlink_ancestors(path, 'Image resource evidence')
        require(path.is_file() and not path.is_symlink(),
                f'Image resource evidence missing: {path}')
        require(file_sha(path) == expected,
                f'Image resource evidence hash mismatch: {path}')
    return {'supervisor': c.SMOKE_SUPERVISOR_SHA, 'complete': c.SMOKE_COMPLETE_SHA}


def refuse_symlink_ancestors(path, label, *, stop_at=None):
    """Refuse symlink components on the path and parents, optionally stopping early."""
    stop = Path(stop_at).resolve() if stop_at is not None else None
    cursor = Path(path)
    seen = set()
    while True:
        key = str(cursor)
        if key in seen:
            break
        seen.add(key)
        if stop is not None:
            try:
                if cursor.resolve() == stop:
                    break
            except FileNotFoundError:
                pass
        require(not cursor.is_symlink(), f'{label} symlink refused: {cursor}')
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent


def resolve_staging_campaign_root(campaign_root):
    """Bind legitimate provider /runs alias via independent canonical, else refuse aliases.

    Arbitrary campaign/child symlinks remain refused. Approval is never derived
    solely from resolving the untrusted requested path.
    """
    root = Path(campaign_root)
    require(root.is_absolute(), 'Campaign root must be absolute')

    logical_runs = Path(data.LOGICAL_RUNS)
    canonical_runs = Path(data.CANONICAL_RUNS)
    logical_campaign = logical_runs / c.CAMPAIGN
    if root == logical_campaign:
        verify_reviewed_mount_roots(
            requested_root=logical_runs,
            reviewed_logical_root=logical_runs,
            approved_canonical_root=canonical_runs)
        concrete = canonical_runs / c.CAMPAIGN
        require(concrete.is_dir() and not concrete.is_symlink(),
                'Canonical campaign must be a real directory')
        require(root.resolve(strict=True) == concrete.resolve(strict=True),
                'Logical campaign must resolve to independently approved canonical')
        return concrete

    # Not the reviewed mount campaign path: refuse root/ancestor symlinks.
    require(not root.is_symlink(), 'Campaign root symlink refused')
    require(root.is_dir(), 'Campaign root must be a directory')
    refuse_symlink_ancestors(root, 'Campaign root')
    return root


def canonical_owned_source_root(campaign_root):
    """Concrete OWN/source for packaging rebind; never arbitrary alias.resolve().

    Reuses the independently approved provider campaign mapping, then walks the
    OWN/source child components under that concrete root and refuses symlinks.
    """
    concrete_campaign = resolve_staging_campaign_root(campaign_root)
    cursor = concrete_campaign
    for part in (c.NAME, 'source'):
        cursor = cursor / part
        require(not cursor.is_symlink(),
                f'OWN/source path component symlink refused: {part}')
        require(cursor.exists() and cursor.is_dir(),
                f'OWN/source path component missing: {part}')
    refuse_symlink_ancestors(cursor, 'OWN/source', stop_at=concrete_campaign)
    require(cursor.is_dir() and not cursor.is_symlink(),
            'OWN/source must be a real directory under canonical campaign')
    return cursor


def install_staged_resource_evidence(campaign_root):
    """Install exact image evidence bytes under contract staged layout.

    Legitimate /runs provider aliases are accepted only after independent
    canonical volume binding. Child/campaign aliases and source-parent symlinks
    remain refused.
    """
    root = resolve_staging_campaign_root(campaign_root)
    mapping = (
        (RESOURCE_EVIDENCE_DIR / 'dropout_smoke_v1_supervisor_review.json',
         c.SMOKE_SUPERVISOR_REL, c.SMOKE_SUPERVISOR_SHA),
        (RESOURCE_EVIDENCE_DIR / 'SMOKE_COMPLETE.json',
         c.SMOKE_COMPLETE_REL, c.SMOKE_COMPLETE_SHA),
    )
    installed = {}
    for src, relative, expected in mapping:
        refuse_symlink_ancestors(src, 'Staged image evidence source')
        require(src.is_file() and not src.is_symlink(),
                f'Staged image evidence missing: {src}')
        digest = file_sha(src)
        require(digest == expected, f'Staged image evidence hash mismatch: {relative}')
        dest = root.joinpath(*Path(relative).parts)
        cursor = root
        for part in Path(relative).parts[:-1]:
            cursor = cursor / part
            require(not cursor.is_symlink(),
                    f'Staged evidence parent symlink refused: {relative}')
            if not cursor.exists():
                cursor.mkdir(parents=False, exist_ok=False)
            require(cursor.is_dir() and not cursor.is_symlink(),
                    f'Staged evidence parent must be a real directory: {relative}')
        # Under the concrete campaign root, refuse further symlink parents/children.
        refuse_symlink_ancestors(dest.parent, 'Staged evidence dest parent',
                                 stop_at=root)
        if dest.exists() or dest.is_symlink():
            require(not dest.is_symlink() and dest.is_file(),
                    f'Existing staged evidence must be a regular file: {relative}')
            require(file_sha(dest) == expected,
                    f'Existing staged evidence mismatch; refuse overwrite: {relative}')
        else:
            dest.write_bytes(src.read_bytes())
            require(file_sha(dest) == expected,
                    f'Written staged evidence hash mismatch: {relative}')
        installed[relative] = expected
    return installed


def assert_wandb_identity():
    require(wandb_cfg.ENTITY == 'elvayu-stanford-university'
            and wandb_cfg.PROJECT == 'umd-fibroid'
            and wandb_cfg.BASE == 'https://api.forge.coreweave.com',
            'Private logger entity/project/base mismatch')


def reject_existing_own(dest):
    require(not dest.exists() and not dest.is_symlink(),
            'Existing/uncertain output identity; no duplicate')


def rename_authoritative_pending(dest):
    pending = Path(dest) / COMPLETE_NAME
    if pending.exists() or pending.is_symlink():
        rejected = Path(dest) / (
            f'PRODUCTION_COMPLETE_PENDING_SUPERVISOR_rejected_{uuid.uuid4().hex}.json')
        pending.rename(rejected)
        return rejected
    return None


def write_wrapper_failure(dest, payload, *, owned, secondary=None):
    if not owned:
        return
    dest = Path(dest)
    if not dest.is_dir():
        return
    rename_authoritative_pending(dest)
    record = {
        **payload,
        'execution': c.NAME,
        'job': c.JOB,
        'launch_approval': False,
        'supervisor_acceptance': False,
    }
    if secondary:
        record['secondary_failures'] = list(secondary)
    attempt = dest / f'WRAPPER_FAILED_attempt_{uuid.uuid4().hex}.json'
    p.atomic_write_json(attempt, record)
    if not (dest / 'WRAPPER_FAILED.json').exists():
        p.atomic_write_json(dest / 'WRAPPER_FAILED.json', record)
    if not (dest / 'FAILED.json').exists() and not (dest / 'FAILED.json').is_symlink():
        p.atomic_write_json(dest / 'FAILED.json', record)


def settle_reservation(ledger, *, status, started, volume=output_volume):
    """Conservative one-time settlement. Raises if commit cannot be completed."""
    c.check_open_reservation(ledger)
    reservation = next(r for r in ledger['reservations'] if r.get('open'))
    require(reservation.get('job') == c.JOB, 'Open reservation job mismatch')
    elapsed = time.monotonic() - started
    reservation.update(open=False, status=status, closed_unix=time.time())
    ledger['entries'].append({
        'job': c.JOB,
        'estimated_usd': max(c.RESERVE, elapsed / 3600 * 2 + .5),
        'elapsed_s': elapsed,
        'status': status,
        'gpu': 'A10G',
        'reserved_usd': c.RESERVE,
        'note': 'Conservative allocation, not provider invoice',
    })
    save_ledger(ledger, volume=volume)


def assert_owned_pipeline_complete(complete, study):
    """Worker pipeline schema bound to this OWN/study (not the module STUDY constant)."""
    study = Path(study)
    require(complete.get('status')
            == 'ordinary_dropout_pipeline_executed_and_audited_local_preparation',
            'Exact pipeline complete status required')
    require(complete.get('fixture_mode') == 'production'
            and complete.get('execution') == c.NAME
            and complete.get('launch_approval') is False
            and complete.get('acceptance_marker') is False,
            'Production pipeline envelope mismatch')
    require(worker._same_path(complete.get('study_root'), study),
            'Pipeline study_root must be OWN/study')
    require(worker._same_path(complete.get('results_root'), study / pipe.RESULTS_NAME),
            'Pipeline results_root must be OWN/study/results')
    network = complete.get('network')
    require(type(network) is dict
            and network.get('injected_sink_may_network') is True,
            'Default production PrivateSink may network; envelope must say so')
    audit = complete.get('audit')
    require(type(audit) is dict
            and audit.get('status')
            == 'dropout_artifacts_checked_local_preparation'
            and audit.get('execution') == c.NAME
            and set(audit.get('arms', ())) == set(c.runner.ARMS)
            and audit.get('optimizer_updates_performed_by_auditor') == 0
            and audit.get('test_pixels_loaded') == 0
            and audit.get('acceptance_marker_written') is False
            and audit.get('launch_approval') is False
            and audit.get('fixture_mode') == 'production',
            'Full production audit status/execution/arms/optimizer required')
    arm_results = audit.get('arm_results')
    require(type(arm_results) is dict
            and set(arm_results) == set(c.runner.ARMS),
            'Both arm_results required')
    for arm in c.runner.ARMS:
        row = arm_results[arm]
        streams = row.get('streams')
        require(type(streams) is dict
                and streams.get('checked_batches') == worker.EXPECTED_BATCHES
                and streams.get('checked_mask_batches') == worker.EXPECTED_BATCHES,
                f'{arm}: expected {worker.EXPECTED_BATCHES} checked batches')
        phases = row.get('phases')
        require(type(phases) is dict and set(phases) >= {'best', 'final'},
                f'{arm}: best/final phases required')
        for phase in ('best', 'final'):
            worker.assert_audit_phase_schema(
                phases[phase], arm=arm, phase=phase, production_counts=True)
    for banned in (
            study / 'AUDIT_PASSED.json',
            study / 'PILOT_COMPLETE.json',
            study / pipe.FAILED_NAME,
            study / pipe.RESULTS_NAME / 'AUDIT_PASSED.json',
            study / pipe.RESULTS_NAME / 'DROPOUT_AUDIT.json'):
        require(not banned.exists() and not banned.is_symlink(),
                f'Unexpected failure/acceptance marker: {banned.name}')


def assert_pending_supervisor(dest, review, expected_review_sha256, reservation_before):
    """Bind frozen worker pending schema to live artifacts; status alone is insufficient."""
    dest = Path(dest)
    report = dest / COMPLETE_NAME
    require(report.is_file() and not report.is_symlink(),
            'Production worker did not complete pending supervisor record')
    for name in FORBIDDEN_MARKERS:
        require(not (dest / name).exists() and not (dest / name).is_symlink(),
                f'Forbidden acceptance/failure marker present: {name}')
    result = json.loads(report.read_text())
    study = dest / 'study'
    results = study / pipe.RESULTS_NAME
    require(result.get('status')
            == 'ordinary_dropout_v1_production_complete_pending_supervisor'
            and result.get('execution') == c.NAME
            and result.get('job') == c.JOB
            and result.get('review_sha256') == expected_review_sha256
            and result.get('launch_approval') is False
            and result.get('supervisor_acceptance') is False
            and result.get('acceptance_marker_written') is False
            and result.get('smoke_weights_reused') is False
            and result.get('ledger_writes') is False,
            'Pending-supervisor completion identity mismatch')
    require(result.get('study_relative') == f'{c.CAMPAIGN}/{c.NAME}/study',
            'Worker study path identity mismatch')
    require(result.get('study_root') == str(study), 'study_root mismatch')
    require(result.get('results_root') == str(results), 'results_root mismatch')
    require(study.is_dir() and not study.is_symlink()
            and results.is_dir() and not results.is_symlink(),
            'study/results directories required')

    require(result.get('source_files_sha256')
            == p.json_sha(review['source_files']),
            'Pending source_files_sha256 mismatch')
    require(result.get('training_source_sha256') == c.parent.SOURCE,
            'Pending training_source_sha256 mismatch')

    complete_path = study / pipe.COMPLETE_NAME
    require(complete_path.is_file() and not complete_path.is_symlink(),
            'PIPELINE_COMPLETE.json required under OWN/study')
    require(result.get('pipeline_complete_sha256') == file_sha(complete_path),
            'pipeline_complete_sha256 mismatch')
    complete = json.loads(complete_path.read_text())
    require(result.get('pipeline') == complete, 'Pending pipeline payload mismatch')
    assert_owned_pipeline_complete(complete, study)

    inventory = result.get('artifact_inventory')
    require(type(inventory) is dict and inventory,
            'artifact_inventory required')
    require(COMPLETE_NAME not in inventory,
            'Pending record must not inventory itself before write')
    digest_map = {key: row['sha256'] for key, row in inventory.items()}
    require(result.get('artifact_inventory_sha256') == p.json_sha(digest_map),
            'artifact_inventory_sha256 mismatch')

    live = worker.inventory_tree(dest)
    require(COMPLETE_NAME in live, 'Pending record must exist on disk')
    without_pending = {key: row for key, row in live.items() if key != COMPLETE_NAME}
    require(set(without_pending) == set(inventory),
            'Live artifact set must match inventoried set (no missing/extra files)')
    for key, row in inventory.items():
        require(key in without_pending
                and without_pending[key]['sha256'] == row['sha256']
                and file_sha(dest / key) == row['sha256'],
                f'Inventoried artifact hash mismatch or missing: {key}')

    require(result.get('open_reservation') == reservation_before,
            'Pending open_reservation snapshot mismatch')
    ledger = json.loads(LEDGER.read_text())
    current = worker.sole_open_reservation(ledger)
    require(current == reservation_before,
            'Sole open reservation changed after worker')
    return result


def experiment_body(
        review_json: str,
        expected_review_sha256: str,
        *,
        volume=output_volume,
        popen=subprocess.Popen,
        monotonic=time.monotonic,
        sleep=time.sleep,
        source_root=SOURCE,
        campaign_root=None):
    """Pure wrapper lifecycle for fake-SDK tests and the Modal function body."""
    started = monotonic()
    secondary = []
    process = None
    status = 'failed'
    owned = False
    dest = None
    settled = False
    pending_validated = False
    reservation_created = False
    acquired_reservation = None
    ledger_uncertain = False
    active_error = None

    def record_ledger_uncertainty(exc):
        nonlocal ledger_uncertain
        cursor = exc
        seen = set()
        while cursor is not None and id(cursor) not in seen:
            seen.add(id(cursor))
            if getattr(cursor, 'ledger_uncertain', False):
                ledger_uncertain = True
                return
            cursor = getattr(cursor, '__cause__', None) or getattr(
                cursor, '__context__', None)

    try:
        require(c.valid_hash(expected_review_sha256), 'Expected review SHA required')
        require(hashlib.sha256(review_json.encode()).hexdigest() == expected_review_sha256,
                'Immutable requested review hash mismatch')
        review = json.loads(review_json)
        c.check_review(
            review, review['source_files'],
            tests=review['tests_passed'],
            junit_sha=review['test_report_sha256'],
            archive_sha=review['immutable_archive_sha256'],
            source_review_sha=review['independent_source_review_sha256'])
        packaging_helper_sha256 = review.get('packaging_helper_sha256')
        packaging_source_files = review.get('packaging_source_files')
        require(c.valid_hash(packaging_helper_sha256),
                'External packaging_helper_sha256 required')
        require(type(packaging_source_files) is dict,
                'review.packaging_source_files exact21 map required')
        pkg.check_packaging_source_files(
            review['source_files'], packaging_source_files,
            packaging_helper_sha256=packaging_helper_sha256)
        assert_wandb_identity()
        verify_image_resource_evidence()

        root = Path(campaign_root) if campaign_root is not None else ROOT
        dest = root / c.NAME
        reject_existing_own(dest)

        c.verify_source_files(source_root, review)
        require(p.source_digest() == c.parent.SOURCE, 'Frozen fibroid source changed')
        packaging_before = pkg.verify_packaging_before_worker(
            source_root, review['source_files'], packaging_source_files,
            packaging_helper_sha256=packaging_helper_sha256)
        expected_packaging_source_files = copy.deepcopy(
            packaging_before['packaging_source_files'])
        data.verified_roots()
        install_staged_resource_evidence(root)
        c.check_prior(root.resolve(strict=True))

        if monotonic() - started > c.TIMEOUT - DEADLINE_MARGIN_SECONDS:
            raise TimeoutError(
                'Bounded production deadline reached during guards; no automatic retry')

        ledger = json.loads(LEDGER.read_text())
        require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
                and budget_v3.BUFFER == 10.0,
                'Approved budget_v3 150/140/10 authority required')
        require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
                and budget_v2.BUFFER == 10.0,
                'Frozen budget_v2 must remain unchanged')
        budget_v3.preflight(
            ledger, c.JOB, c.RESERVE,
            output_exists=dest.exists() or dest.is_symlink())

        reservation = {
            'job': c.JOB,
            'open': True,
            'reserved_usd': c.RESERVE,
            'timeout_s': c.TIMEOUT + c.STARTUP,
            'created_unix': time.time(),
            'purpose': (
                'Ordinary Dropout 12x291 both arms + full audit; PrivateSink may '
                'network; pending supervisor only'),
        }
        ledger['reservations'].append(reservation)
        try:
            save_ledger(ledger, volume=volume)
        except BaseException as reserve_exc:
            record_ledger_uncertainty(reserve_exc)
            raise
        reservation_created = True
        acquired_reservation = copy.deepcopy(
            worker.sole_open_reservation(json.loads(LEDGER.read_text())))
        reservation_before = acquired_reservation

        dest.mkdir(parents=True, exist_ok=False)
        owned = True
        (dest / 'review.json').write_text(review_json)
        owned_source = dest / 'source'
        for relative in pkg.packaging_candidate_rels():
            target = owned_source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = (Path(source_root) / relative).read_bytes()
            target.write_bytes(payload)
            require(file_sha(target) == expected_packaging_source_files[relative],
                    f'OWN/source packaging copy hash mismatch: {relative}')
        for path in sorted((Path(source_root) / 'fibroid').glob('*.py')):
            require(not path.is_symlink() and path.is_file(),
                    f'Staged fibroid source required for OWN copy: {path.name}')
            target = owned_source / 'fibroid' / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
        require(pkg.staged_fibroid_digest(owned_source) == c.parent.SOURCE,
                'OWN/source fibroid snapshot mismatch')
        volume.commit()

        env = dict(
            os.environ,
            PYTHONPATH='/opt/elva',
            ATEN_CPU_CAPABILITY='default',
            WANDB_BASE_URL=wandb_cfg.BASE,
            WANDB_ENTITY=wandb_cfg.ENTITY,
            WANDB_PROJECT=wandb_cfg.PROJECT,
        )
        process = popen(
            ['python', '-m', WORKER_MODULE,
             '--review', str(dest / 'review.json'),
             '--expected-review-sha256', expected_review_sha256],
            env=env)
        last = monotonic()
        while True:
            try:
                code = process.poll()
            except Exception as poll_exc:
                secondary.append(f'poll:{type(poll_exc).__name__}: {poll_exc}')
                raise
            if code is not None:
                break
            if monotonic() - started > c.TIMEOUT - DEADLINE_MARGIN_SECONDS:
                raise TimeoutError(
                    'Bounded production deadline reached; no automatic retry')
            sleep(POLL_SECONDS)
            if monotonic() - last > COMMIT_EVERY_SECONDS:
                volume.commit()
                last = monotonic()

        require(process.returncode == 0,
                'Production worker did not complete pending supervisor record')
        assert_pending_supervisor(
            dest, review, expected_review_sha256, reservation_before)
        try:
            # Bind both live staged execution root and saved OWN/source snapshot
            # to the same frozen exact21+fibroid map. Worker inventory of a
            # mutated OWN/source must not become authoritative success.
            packaging_after_staged = pkg.verify_packaging_after_worker(
                source_root, review['source_files'], packaging_source_files,
                packaging_helper_sha256=packaging_helper_sha256,
                expected_packaging_source_files=expected_packaging_source_files)
            owned_source_root = canonical_owned_source_root(root)
            packaging_after_owned = pkg.verify_packaging_after_worker(
                owned_source_root, review['source_files'], packaging_source_files,
                packaging_helper_sha256=packaging_helper_sha256,
                expected_packaging_source_files=expected_packaging_source_files)
            require(
                packaging_after_staged['packaging_source_files']
                == packaging_after_owned['packaging_source_files']
                == expected_packaging_source_files,
                'Staged vs OWN/source packaging binding disagreement')
            packaging_after = {
                'phase': 'after_worker',
                'packaging_source_files': expected_packaging_source_files,
                'staged': packaging_after_staged,
                'owned_source': packaging_after_owned,
                'launch_approval': False,
                'image_activation': False,
                'files_mutated': False,
            }
        except Exception as packaging_exc:
            secondary.append(
                f'packaging_after:{type(packaging_exc).__name__}: {packaging_exc}')
            rename_authoritative_pending(dest)
            raise
        pending_validated = True

        try:
            volume.commit()
        except Exception as commit_exc:
            secondary.append(
                f'final_commit:{type(commit_exc).__name__}: {commit_exc}')
            rename_authoritative_pending(dest)
            raise RuntimeError(
                'Final output commit failed; pending success not authoritative') from commit_exc

        try:
            if ledger_uncertain:
                raise RuntimeError(
                    'Ledger uncertain after prior commit/rollback; refuse settlement')
            ledger = json.loads(LEDGER.read_text())
            current = worker.sole_open_reservation(ledger)
            require(current == acquired_reservation,
                    'Acquired reservation snapshot changed; refuse settlement')
            settle_reservation(
                ledger, status='complete_pending_supervisor', started=started,
                volume=volume)
            settled = True
        except Exception as settle_exc:
            record_ledger_uncertainty(settle_exc)
            secondary.append(
                f'settlement:{type(settle_exc).__name__}: {settle_exc}')
            rename_authoritative_pending(dest)
            raise RuntimeError(
                'Settlement commit failed; reservation left open and pending '
                'success rejected') from settle_exc

        status = 'complete_pending_supervisor'
        return {
            'status': status,
            'output': str(dest),
            'execution': c.NAME,
            'job': c.JOB,
            'launch_approval': False,
            'supervisor_acceptance': False,
            'packaging_before': packaging_before,
            'packaging_after': packaging_after,
        }
    except BaseException as exc:
        active_error = exc
        record_ledger_uncertainty(exc)
        try:
            write_wrapper_failure(
                dest,
                {'type': type(exc).__name__, 'error': str(exc)},
                owned=owned, secondary=list(secondary))
        except Exception as write_exc:
            secondary.append(
                f'failure_record:{type(write_exc).__name__}: {write_exc}')
        raise
    finally:
        still_running = False
        if process is not None:
            try:
                still_running = process.poll() is None
            except Exception as poll_exc:
                secondary.append(f'poll:{type(poll_exc).__name__}: {poll_exc}')
                still_running = True
            if still_running:
                try:
                    process.terminate()
                    try:
                        process.wait(timeout=TERMINATE_GRACE_SECONDS)
                    except Exception:
                        try:
                            process.kill()
                            process.wait(timeout=KILL_WAIT_SECONDS)
                        except Exception as kill_exc:
                            secondary.append(
                                f'kill:{type(kill_exc).__name__}: {kill_exc}')
                except Exception as term_exc:
                    secondary.append(
                        f'teardown:{type(term_exc).__name__}: {term_exc}')
                    try:
                        process.kill()
                        process.wait(timeout=KILL_WAIT_SECONDS)
                    except Exception as kill_exc:
                        secondary.append(
                            f'kill:{type(kill_exc).__name__}: {kill_exc}')
                try:
                    still_running = process.poll() is None
                except Exception as poll_exc:
                    secondary.append(
                        f'poll:{type(poll_exc).__name__}: {poll_exc}')
                    still_running = True

        # No volume commit/settle until THIS invocation acquired a reservation.
        # Never commit after uncertain local rollback; never settle a changed row.
        if (reservation_created and not settled and not ledger_uncertain):
            commit_ok = True
            try:
                volume.commit()
            except Exception as commit_exc:
                commit_ok = False
                secondary.append(
                    f'commit:{type(commit_exc).__name__}: {commit_exc}')

            if (not still_running and commit_ok and not pending_validated
                    and acquired_reservation is not None):
                try:
                    ledger = json.loads(LEDGER.read_text())
                    opened = [row for row in ledger.get('reservations', [])
                              if row.get('open') and row.get('job') == c.JOB]
                    if len(opened) == 1 and opened[0] == acquired_reservation:
                        settle_reservation(
                            ledger, status=status, started=started, volume=volume)
                        settled = True
                    else:
                        secondary.append(
                            'settlement:acquired reservation snapshot mismatch; '
                            'leave open')
                except Exception as settle_exc:
                    record_ledger_uncertainty(settle_exc)
                    secondary.append(
                        f'settlement:{type(settle_exc).__name__}: {settle_exc}')

        if active_error is not None:
            attach_secondary(active_error, secondary)


@app.function(
    image=image,
    gpu='A10G',
    timeout=c.TIMEOUT,
    startup_timeout=c.STARTUP,
    cpu=(4, 4),
    memory=(16384, 16384),
    retries=0,
    max_containers=1,
    scaledown_window=2,
    include_source=False,
    secrets=[modal.Secret.from_name('wandb')],
    volumes={
        '/data': data_volume.with_mount_options(read_only=True),
        '/runs': output_volume,
    },
)
def experiment(review_json: str, expected_review_sha256: str):
    return experiment_body(review_json, expected_review_sha256)


@app.local_entrypoint()
def launch(review_path: str, expected_review_sha256: str):
    """Intended one-spawn entry. Future launcher gates must pass before use."""
    call = experiment.spawn(
        Path(review_path).read_text(), expected_review_sha256)
    print(json.dumps({
        'submitted': True,
        'execution': c.NAME,
        'job': c.JOB,
        'function_call_id': call.object_id,
        'launch_approval': False,
    }), flush=True)
