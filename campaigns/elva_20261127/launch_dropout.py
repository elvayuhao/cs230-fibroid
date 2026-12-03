"""Offline ordinary_dropout_v1 launch PREPARATION only.

Creates an isolated candidate stage, deterministic immutable source archive, and
an honest PREPARATION_ONLY manifest. Provides pure prelaunch_validation against
supplied idle/ledger/output facts under reviewed budget_v3 150/140/10 rules
(unamended 100-ledgers fail closed).

Importing this module does not launch, open Modal/network sockets, mutate the
live remote ledger, or grant paid-launch authority. Preparation is not launch
readiness; remote ledger amendment and live wiring remain separate gates.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_production_contract as c
from fibroid import paired_continuation as p

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'campaigns' / 'elva_20261127' / 'run_outputs'
EXPECTED_REPO = Path('/Users/elvayu/cs230-fibroid-elva')
EXPECTED_BRANCH = 'elva/cs230-uterine-fibroid'
EXPECTED_ORIGIN = 'https://github.com/Lorain777/cs230-fibroid-elva.git'

# Fixed local paths the frozen wrapper reads during LOCAL image construction.
LOCAL_SMOKE_SUPERVISOR_REL = (
    'campaigns/elva_20261127/run_outputs/dropout_smoke_v1_supervisor_review.json')
LOCAL_SMOKE_COMPLETE_REL = (
    'campaigns/elva_20261127/run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json')
LOCAL_SMOKE_SUPERVISOR = REPO / LOCAL_SMOKE_SUPERVISOR_REL
LOCAL_SMOKE_COMPLETE = REPO / LOCAL_SMOKE_COMPLETE_REL

# Fixed CLI production destinations (API/tests may inject synthetics; CLI cannot).
DEFAULT_STAGE_ROOT = OUT / f'{c.NAME}_offline_preparation_stage'
DEFAULT_ARCHIVE_PATH = OUT / f'{c.NAME}_preparation_source.tar.gz'
DEFAULT_MANIFEST_PATH = OUT / f'{c.NAME}_PREPARATION_ONLY.json'

FLOOR_BYTES = 5 * 1024 ** 3
ARCHIVE_HEADROOM_BYTES = 100 * 1024 ** 2
MAX_STAGE_BYTES = 32 * 1024 ** 2
MAX_FRESHNESS_AGE_SECONDS = 30 * 60
MIN_FULL_SUITE_TESTS = 414
# Accepted resource-smoke app identity for supplied idle snapshots (not a live check).
ACCEPTED_SMOKE_APP_ID = 'ap-xvgTqwpplDj4TeRMCUy5tH'
SOURCE_REVIEW_PASSED_STATUS = 'independent_source_review_passed'

MISSING_PRODUCTION_GATES = (
    'live_fresh_idle_app_check',
    'live_fresh_ledger_check',
    'live_fresh_output_identity_check',
    'numeric_budget_amendment_if_explicitly_approved',
    'full_repository_tests_and_independent_source_review',
    'final_immutable_archive_external_review_binding',
    'paid_submission_integration',
    'full_reserve_and_durable_app_functioncall_identity',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args, repo=REPO):
    return subprocess.check_output(
        ['git', *args], cwd=str(repo), text=True).strip()


def refuse_symlink(path, label):
    path = Path(path)
    require(not path.is_symlink(), f'{label} symlink refused: {path}')
    return path


def refuse_symlink_ancestors(path, label):
    """Refuse symlink on path and every existing lexical ancestor.

    Never approves an alias by resolving through it. Dangling symlink targets
    are also refused via ``is_symlink()``.
    """
    path = Path(path)
    require(path.is_absolute(), f'{label} must be absolute: {path}')
    cursor = path
    seen = set()
    while True:
        key = str(cursor)
        require(key not in seen, f'{label} path cycle refused: {path}')
        seen.add(key)
        if cursor.exists() or cursor.is_symlink():
            require(not cursor.is_symlink(),
                    f'{label} ancestor symlink refused: {cursor}')
        parent_dir = cursor.parent
        if parent_dir == cursor:
            break
        cursor = parent_dir
    return path


def require_nonsymlink_directory(path, label):
    path = refuse_symlink_ancestors(path, label)
    refuse_symlink(path, label)
    require(path.is_dir(), f'{label} must be a real directory: {path}')
    return path


def require_nonsymlink_file(path, label):
    path = refuse_symlink_ancestors(path, label)
    refuse_symlink(path, label)
    require(path.is_file(), f'{label} must be a regular file: {path}')
    return path


def require_absent_destination(path, label):
    """Destination must not exist (incl. dangling symlink); ancestors nonsymlink."""
    path = Path(path)
    require(path.is_absolute(), f'{label} must be absolute: {path}')
    require(not path.exists() and not path.is_symlink(),
            f'{label} already exists or is a dangling symlink; no overwrite: {path}')
    # Validate all existing ancestors before any mkdir/write.
    cursor = path.parent
    while True:
        if cursor.exists() or cursor.is_symlink():
            require(not cursor.is_symlink(),
                    f'{label} ancestor symlink refused: {cursor}')
            require(cursor.is_dir(),
                    f'{label} ancestor must be a directory: {cursor}')
        parent_dir = cursor.parent
        if parent_dir == cursor:
            break
        cursor = parent_dir
    return path


def assert_own_checkout_identity(*, repo=EXPECTED_REPO, check_git=True):
    """Fixed own checkout/branch/execution identity for production CLI paths."""
    repo = Path(repo)
    require(repo == EXPECTED_REPO, 'Own checkout path required')
    require_nonsymlink_directory(repo, 'Own checkout')
    require(c.NAME == 'ordinary_dropout_v1' and c.JOB == '20261201_ordinary_dropout_v1',
            'Fixed ordinary_dropout_v1 execution identity required')
    require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
            and budget_v3.BUFFER == 10.0,
            'Approved 150/140/10 budget_v3 authority required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0,
            'Frozen budget_v2 100/90/10 must remain unchanged')
    branch = origin = None
    if check_git:
        branch = git('branch', '--show-current', repo=repo)
        origin = git('remote', 'get-url', 'origin', repo=repo)
        require(branch == EXPECTED_BRANCH, 'Own branch required')
        require(origin == EXPECTED_ORIGIN, 'Own origin required')
    return {
        'repo': str(EXPECTED_REPO),
        'branch': branch,
        'origin': origin,
        'execution': c.NAME,
        'job': c.JOB,
    }


def assert_free_space(root, *, floor=FLOOR_BYTES, headroom=ARCHIVE_HEADROOM_BYTES):
    free = shutil.disk_usage(str(root)).free
    require(type(free) is int and free >= 0,
            'Disk free space must be a non-negative integer')
    require(free >= floor + headroom,
            f'Retain >=5GiB free plus bounded archive headroom; free={free}')
    return free


def collect_candidate_hashes(source_root):
    """Read-only exact21 + base19 maps from a nonsymlink tree.

    Requires a real launch_dropout.py implementation (never a diagnostic sentinel).
    Keeps frozen base18 and additive packaging20 maps distinct.
    """
    root = require_nonsymlink_directory(source_root, 'Candidate source root')
    packaging = {}
    for relative in pkg.packaging_candidate_rels():
        path = parent.child_file(root, relative)
        require_nonsymlink_file(path, relative)
        digest = p.file_sha256(path)
        require(c.valid_hash(digest), f'Invalid candidate hash: {relative}')
        packaging[relative] = digest
        if relative == pkg.LAUNCHER_REL:
            pkg.refuse_diagnostic_launcher(path)
            require(path.stat().st_size > 0, 'Empty launch_dropout.py refused')
    require(packaging[pkg.AUDIT_PILOT_REL] == pkg.AUDIT_PILOT_SHA256,
            'audit_pilot.py digest mismatch vs fixed accepted hash')
    helper_sha = packaging[pkg.PACKAGING_HELPER_REL]
    base = {rel: packaging[rel] for rel in c.FILES}
    require(set(base) == set(c.FILES) and len(base) == 19,
            'Base source_files must remain exactly base 19')
    expected = pkg.build_packaging_source_files(
        base, packaging_helper_sha256=helper_sha)
    require(packaging == expected, 'Collected packaging map drifted from contract')
    pkg.check_packaging_source_files(
        base, packaging, packaging_helper_sha256=helper_sha)
    fibroid_digest = pkg.staged_fibroid_digest(root)
    return {
        'source_files': base,
        'packaging_source_files': packaging,
        'packaging_helper_sha256': helper_sha,
        'training_source_sha256': fibroid_digest,
        'audit_pilot_sha256': packaging[pkg.AUDIT_PILOT_REL],
        'launcher_rel': pkg.LAUNCHER_REL,
        'launch_approval': False,
    }


def plan_stage_byte_total(checkout, supervisor_src, complete_src):
    """Exact planned copy size BEFORE mkdir/copy. Positive finite bound only."""
    total = 0
    for relative in pkg.packaging_candidate_rels():
        path = require_nonsymlink_file(checkout / relative, relative)
        size = path.stat().st_size
        require(type(size) is int and size >= 0, f'Invalid size: {relative}')
        total += size
    fibroid = require_nonsymlink_directory(checkout / 'fibroid', 'fibroid')
    for path in sorted(fibroid.glob('*.py')):
        require_nonsymlink_file(path, f'fibroid/{path.name}')
        size = path.stat().st_size
        require(type(size) is int and size >= 0, f'Invalid fibroid size: {path.name}')
        total += size
    for path, label in (
            (supervisor_src, 'smoke supervisor'),
            (complete_src, 'smoke complete')):
        path = require_nonsymlink_file(path, label)
        size = path.stat().st_size
        require(type(size) is int and size >= 0, f'Invalid evidence size: {label}')
        total += size
    require(type(total) is int and total > 0 and math.isfinite(total),
            'Planned stage byte total must be a positive finite integer')
    return total


def _copy_regular_file(src, dest, *, expected_sha):
    src = require_nonsymlink_file(src, 'copy source')
    require_absent_destination(dest, 'copy destination')
    dest.parent.mkdir(parents=True, exist_ok=True)
    refuse_symlink(dest.parent, 'copy destination parent')
    refuse_symlink_ancestors(dest.parent, 'copy destination parent')
    shutil.copyfile(src, dest)
    digest = file_sha(dest)
    require(digest == expected_sha, f'Copied bytes hash mismatch: {dest}')
    return digest, dest.stat().st_size


def inventory_regular_files(root):
    """Complete relative inventory of regular files; refuse any symlink entry."""
    root = require_nonsymlink_directory(root, 'Inventory root')
    found = {}
    stack = [root]
    while stack:
        current = stack.pop()
        for child in sorted(current.iterdir(), key=lambda p: p.name):
            relative = child.relative_to(root).as_posix()
            require(not child.is_symlink(),
                    f'Stage symlink refused in inventory: {relative}')
            if child.is_dir():
                if child.name == '__pycache__':
                    continue
                stack.append(child)
                continue
            require(child.is_file(), f'Stage non-file refused: {relative}')
            found[relative] = file_sha(child)
    return found


def capture_stage_snapshot(stage, *, packaging_source_files, training_source_sha256):
    """Immutable allowlist snapshot after staging; refuses extras/symlinks."""
    stage = require_nonsymlink_directory(stage, 'Stage root')
    inventory = inventory_regular_files(stage)
    allowed = set(pkg.packaging_candidate_rels())
    fibroid_rels = set()
    for path in sorted((stage / 'fibroid').glob('*.py')):
        require_nonsymlink_file(path, f'fibroid/{path.name}')
        fibroid_rels.add(f'fibroid/{path.name}')
    allowed |= fibroid_rels
    allowed |= {LOCAL_SMOKE_SUPERVISOR_REL, LOCAL_SMOKE_COMPLETE_REL}
    require(set(inventory) == allowed,
            'Stage inventory must equal exact21+fibroid+two local smoke JSON paths; '
            f'extras_or_missing={sorted(set(inventory) ^ allowed)}')
    for relative, digest in packaging_source_files.items():
        require(inventory[relative] == digest,
                f'Stage snapshot packaging drift: {relative}')
    require(pkg.staged_fibroid_digest(stage) == training_source_sha256
            == c.parent.SOURCE,
            'Stage snapshot fibroid digest mismatch')
    require(inventory[LOCAL_SMOKE_SUPERVISOR_REL] == c.SMOKE_SUPERVISOR_SHA,
            'Stage snapshot supervisor evidence mismatch')
    require(inventory[LOCAL_SMOKE_COMPLETE_REL] == c.SMOKE_COMPLETE_SHA,
            'Stage snapshot complete evidence mismatch')
    payloads = {}
    for relative in sorted(allowed):
        payloads[relative] = (stage / relative).read_bytes()
        require(hashlib.sha256(payloads[relative]).hexdigest() == inventory[relative],
                f'Snapshot payload hash mismatch: {relative}')
    return {
        'inventory_sha256': inventory,
        'payloads': payloads,
        'packaging_source_files': dict(packaging_source_files),
        'training_source_sha256': training_source_sha256,
        'smoke_supervisor_sha256': c.SMOKE_SUPERVISOR_SHA,
        'smoke_complete_sha256': c.SMOKE_COMPLETE_SHA,
    }


def rebind_stage_to_snapshot(stage, snapshot):
    """Fail-closed rebind of live stage bytes to an earlier captured snapshot."""
    stage = require_nonsymlink_directory(stage, 'Stage root')
    live = inventory_regular_files(stage)
    require(live == snapshot['inventory_sha256'],
            'Live stage inventory drifted from captured snapshot')
    require(pkg.staged_fibroid_digest(stage)
            == snapshot['training_source_sha256'] == c.parent.SOURCE,
            'Live stage fibroid digest drifted from snapshot')
    for relative, expected in snapshot['inventory_sha256'].items():
        path = require_nonsymlink_file(stage / relative, relative)
        payload = path.read_bytes()
        require(hashlib.sha256(payload).hexdigest() == expected,
                f'Live stage bytes drifted from snapshot: {relative}')
        require(payload == snapshot['payloads'][relative],
                f'Live stage payload disagreement: {relative}')
    for relative, digest in snapshot['packaging_source_files'].items():
        require(live[relative] == digest,
                f'Live packaging entry drifted: {relative}')
    require(live[LOCAL_SMOKE_SUPERVISOR_REL] == snapshot['smoke_supervisor_sha256'],
            'Live supervisor evidence drifted')
    require(live[LOCAL_SMOKE_COMPLETE_REL] == snapshot['smoke_complete_sha256'],
            'Live complete evidence drifted')
    return live


def create_isolated_stage(
        *,
        checkout_root,
        stage_root,
        smoke_supervisor_path=None,
        smoke_complete_path=None,
        max_bytes=MAX_STAGE_BYTES,
        require_free_space=True):
    """NEW isolated stage: exact21 + flat fibroid + wrapper LOCAL smoke paths."""
    require(type(max_bytes) is int and max_bytes > 0 and math.isfinite(max_bytes),
            'max_bytes must be a positive finite integer')
    checkout = require_nonsymlink_directory(checkout_root, 'Checkout root')
    stage = require_absent_destination(stage_root, 'Stage root')
    supervisor_src = Path(
        smoke_supervisor_path) if smoke_supervisor_path else LOCAL_SMOKE_SUPERVISOR
    complete_src = Path(
        smoke_complete_path) if smoke_complete_path else LOCAL_SMOKE_COMPLETE
    supervisor_src = require_nonsymlink_file(supervisor_src, 'smoke supervisor evidence')
    complete_src = require_nonsymlink_file(complete_src, 'smoke complete evidence')
    require(file_sha(supervisor_src) == c.SMOKE_SUPERVISOR_SHA,
            'Local smoke supervisor hash mismatch')
    require(file_sha(complete_src) == c.SMOKE_COMPLETE_SHA,
            'Local smoke complete hash mismatch')

    if require_free_space:
        space_root = stage.parent if stage.parent.exists() else checkout
        assert_free_space(space_root)

    candidates = collect_candidate_hashes(checkout)
    planned = plan_stage_byte_total(checkout, supervisor_src, complete_src)
    require(planned <= max_bytes,
            f'Planned stage size {planned} exceeds bound {max_bytes}; '
            'refusing before any mkdir/copy')

    stage.mkdir(parents=False, exist_ok=False)
    refuse_symlink(stage, 'Stage root')
    copied = {}
    total = 0

    for relative in pkg.packaging_candidate_rels():
        digest, size = _copy_regular_file(
            checkout / relative, stage / relative,
            expected_sha=candidates['packaging_source_files'][relative])
        copied[relative] = digest
        total += size

    for path in sorted((checkout / 'fibroid').glob('*.py')):
        digest, size = _copy_regular_file(
            path, stage / 'fibroid' / path.name,
            expected_sha=file_sha(path))
        copied[f'fibroid/{path.name}'] = digest
        total += size

    digest, size = _copy_regular_file(
        supervisor_src, stage / LOCAL_SMOKE_SUPERVISOR_REL,
        expected_sha=c.SMOKE_SUPERVISOR_SHA)
    copied[LOCAL_SMOKE_SUPERVISOR_REL] = digest
    total += size
    digest, size = _copy_regular_file(
        complete_src, stage / LOCAL_SMOKE_COMPLETE_REL,
        expected_sha=c.SMOKE_COMPLETE_SHA)
    copied[LOCAL_SMOKE_COMPLETE_REL] = digest
    total += size
    require(total == planned, f'Copied byte total {total} != planned {planned}')

    if require_free_space:
        assert_free_space(stage)

    verified = pkg.verify_packaging_source_files(
        stage,
        candidates['source_files'],
        candidates['packaging_source_files'],
        packaging_helper_sha256=candidates['packaging_helper_sha256'])
    require(verified == candidates['packaging_source_files'],
            'Staged packaging rehash disagree with collected candidates')
    require(pkg.staged_fibroid_digest(stage)
            == candidates['training_source_sha256'] == c.parent.SOURCE,
            'Staged fibroid digest mismatch')
    snapshot = capture_stage_snapshot(
        stage,
        packaging_source_files=candidates['packaging_source_files'],
        training_source_sha256=candidates['training_source_sha256'])

    return {
        'stage_root': str(stage),
        'bytes_copied': total,
        'copied_sha256': copied,
        'snapshot': snapshot,
        'source_files': candidates['source_files'],
        'packaging_source_files': candidates['packaging_source_files'],
        'packaging_helper_sha256': candidates['packaging_helper_sha256'],
        'training_source_sha256': candidates['training_source_sha256'],
        'smoke_supervisor_sha256': c.SMOKE_SUPERVISOR_SHA,
        'smoke_complete_sha256': c.SMOKE_COMPLETE_SHA,
        'launch_approval': False,
        'paid_submission': False,
    }


def _normalized_tarinfo(name, size, *, kind='file'):
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ''
    info.gname = ''
    info.mode = 0o644 if kind == 'file' else 0o755
    if kind == 'dir':
        info.type = tarfile.DIRTYPE
        info.size = 0
    return info


def build_immutable_archive(stage_root, archive_path, *, snapshot):
    """Deterministic allowlist archive bound to an earlier stage snapshot.

    Rebinds live stage to snapshot before reading. Member bytes must equal the
    captured snapshot payloads. No review JSON inside the archive.
    """
    require(type(snapshot) is dict and 'inventory_sha256' in snapshot
            and 'payloads' in snapshot,
            'Archive requires captured stage snapshot')
    stage = require_nonsymlink_directory(stage_root, 'Stage root')
    archive = require_absent_destination(archive_path, 'Archive path')
    if not archive.parent.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        refuse_symlink(archive.parent, 'Archive parent')
    refuse_symlink_ancestors(archive.parent, 'Archive parent')

    rebind_stage_to_snapshot(stage, snapshot)
    members = []
    for relative in sorted(snapshot['payloads']):
        require('..' not in Path(relative).parts and not Path(relative).is_absolute(),
                f'Unsafe archive member name: {relative}')
        payload = snapshot['payloads'][relative]
        live = (stage / relative).read_bytes()
        require(live == payload,
                f'Archive member bytes disagree with snapshot: {relative}')
        require(hashlib.sha256(payload).hexdigest()
                == snapshot['inventory_sha256'][relative],
                f'Archive member digest disagree with snapshot: {relative}')
        members.append((relative, payload))

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w') as tar:
        dirs = sorted({str(Path(name).parent)
                       for name, _ in members if Path(name).parent != Path('.')})
        seen_dirs = set()
        for directory in dirs:
            parts = Path(directory).parts
            cursor = []
            for part in parts:
                cursor.append(part)
                dirname = '/'.join(cursor)
                if dirname in seen_dirs:
                    continue
                seen_dirs.add(dirname)
                tar.addfile(_normalized_tarinfo(dirname, 0, kind='dir'))
        for name, payload in members:
            tar.addfile(
                _normalized_tarinfo(name, len(payload), kind='file'),
                io.BytesIO(payload))
    raw.seek(0)
    with open(archive, 'xb') as fh:
        with gzip.GzipFile(
                filename='', mode='wb', fileobj=fh, mtime=0,
                compresslevel=9) as gz:
            shutil.copyfileobj(raw, gz)

    # Bind actual archive layout + member bytes back to snapshot.
    with tarfile.open(archive, 'r:gz') as tar:
        file_members, _dirs = inspect_archive_member_layout(
            tar, set(snapshot['payloads']))
        for info in file_members:
            extracted = tar.extractfile(info).read()
            require(extracted == snapshot['payloads'][info.name],
                    f'Archived bytes mismatch snapshot: {info.name}')

    digest = file_sha(archive)
    require(c.valid_hash(digest), 'Archive digest invalid')
    return {
        'archive_path': str(archive),
        'immutable_archive_sha256': digest,
        'member_count': len(members),
        'snapshot_inventory_sha256': dict(snapshot['inventory_sha256']),
        'launch_approval': False,
    }


def write_preparation_manifest(manifest_path, *, stage_info, archive_info,
                               identity):
    """Honest PREPARATION_ONLY record. Never COMPLETE / launch_approved."""
    path = require_absent_destination(manifest_path, 'Manifest path')
    if not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        refuse_symlink(path.parent, 'Manifest parent')
    refuse_symlink_ancestors(path.parent, 'Manifest parent')
    payload = {
        'status': 'ordinary_dropout_v1_PREPARATION_ONLY',
        'execution': c.NAME,
        'job': c.JOB,
        'preparation_only': True,
        'launch_approval': False,
        'supervisor_acceptance': False,
        'paid_submission': False,
        'complete_marker': False,
        'audit_passed_marker': False,
        'budget_authority': {
            'total_usd': budget_v3.TOTAL,
            'cap_usd': budget_v3.CAP,
            'buffer_usd': budget_v3.BUFFER,
            'adapter': 'budget_v3',
            'user_authorized_150': True,
            'remote_ledger_amended': False,
            'reserve_usd': c.RESERVE,
            'note': (
                'Preparing a candidate uses reviewed budget_v3 150/140/10. '
                'Remote ledger amendment and paid submission remain separate '
                'gates; preparation is not permission to submit.'),
        },
        'identity': identity,
        'source_files': stage_info['source_files'],
        'packaging_source_files': stage_info['packaging_source_files'],
        'packaging_helper_sha256': stage_info['packaging_helper_sha256'],
        'training_source_sha256': stage_info['training_source_sha256'],
        'stage_root': stage_info['stage_root'],
        'stage_bytes': stage_info['bytes_copied'],
        'smoke_supervisor_sha256': stage_info['smoke_supervisor_sha256'],
        'smoke_complete_sha256': stage_info['smoke_complete_sha256'],
        'local_smoke_supervisor_rel': LOCAL_SMOKE_SUPERVISOR_REL,
        'local_smoke_complete_rel': LOCAL_SMOKE_COMPLETE_REL,
        'archive_path': archive_info['archive_path'],
        'immutable_archive_sha256': archive_info['immutable_archive_sha256'],
        'missing_production_gates': list(MISSING_PRODUCTION_GATES),
    }
    forbidden = (
        'AUDIT_PASSED', 'launch_approved', 'supervisor_accepted',
        'durably_submitted', 'PILOT_COMPLETE')
    raw = json.dumps(payload, sort_keys=True, indent=2) + '\n'
    for token in forbidden:
        require(token not in raw, f'Forbidden marker token in manifest: {token}')
    require(payload['complete_marker'] is False
            and payload['audit_passed_marker'] is False
            and payload['launch_approval'] is False,
            'Preparation markers must remain false')
    path.write_text(raw)
    return {
        'manifest_path': str(path),
        'manifest_sha256': file_sha(path),
        'payload': payload,
        'launch_approval': False,
    }


def prepare_offline(
        *,
        checkout_root=None,
        stage_root=None,
        archive_path=None,
        manifest_path=None,
        smoke_supervisor_path=None,
        smoke_complete_path=None,
        check_git=True,
        require_free_space=True,
        max_bytes=MAX_STAGE_BYTES):
    """End-to-end local preparation. No Modal, no ledger write, no submission.

    Synthetic roots are an API/test boundary only. Production CLI must call with
    defaults (fixed own checkout/outputs) and check_git=True.
    """
    checkout = Path(checkout_root) if checkout_root is not None else REPO
    # Lexical nonsymlink validation — never resolve away an input alias.
    checkout = require_nonsymlink_directory(checkout, 'Checkout root')
    production_checkout = checkout == EXPECTED_REPO
    if production_checkout:
        identity = assert_own_checkout_identity(
            repo=checkout, check_git=check_git)
    else:
        require(c.NAME == 'ordinary_dropout_v1', 'Fixed execution identity required')
        require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
                and budget_v3.BUFFER == 10.0,
                'Approved budget_v3 150/140/10 required')
        require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
                and budget_v2.BUFFER == 10.0,
                'Frozen budget_v2 must remain unchanged')
        identity = {
            'repo': str(EXPECTED_REPO),
            'branch': None,
            'origin': None,
            'execution': c.NAME,
            'job': c.JOB,
            'synthetic_checkout_root': str(checkout),
            'note': 'Synthetic test checkout; production CLI uses fixed REPO',
        }

    stage = Path(stage_root) if stage_root is not None else DEFAULT_STAGE_ROOT
    archive = Path(archive_path) if archive_path is not None else DEFAULT_ARCHIVE_PATH
    manifest = (
        Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH)
    # Validate destinations and ancestors before any stage writes.
    require_absent_destination(stage, 'Stage root')
    require_absent_destination(archive, 'Archive path')
    require_absent_destination(manifest, 'Manifest path')

    stage_info = create_isolated_stage(
        checkout_root=checkout,
        stage_root=stage,
        smoke_supervisor_path=smoke_supervisor_path,
        smoke_complete_path=smoke_complete_path,
        max_bytes=max_bytes,
        require_free_space=require_free_space)
    snapshot = stage_info['snapshot']
    archive_info = build_immutable_archive(
        stage, archive, snapshot=snapshot)

    probe = Path(str(archive) + '.determinism_probe')
    require_absent_destination(probe, 'Determinism probe archive')
    try:
        probe_info = build_immutable_archive(
            stage, probe, snapshot=snapshot)
        require(probe_info['immutable_archive_sha256']
                == archive_info['immutable_archive_sha256'],
                'Archive digest not deterministic')
        require(probe.read_bytes() == Path(archive).read_bytes(),
                'Determinism probe bytes disagree with archive')
        verified = Path(str(archive) + '.determinism_verified')
        require_absent_destination(verified, 'Determinism verified marker')
        probe.rename(verified)
    except BaseException:
        # Preserve failed probe under its diagnostic identity; do not delete.
        raise

    # Rebind snapshot once more immediately before manifest.
    rebind_stage_to_snapshot(stage, snapshot)
    require(file_sha(archive) == archive_info['immutable_archive_sha256'],
            'Archive digest drifted before manifest')
    manifest_info = write_preparation_manifest(
        manifest, stage_info=stage_info, archive_info=archive_info,
        identity=identity)
    return {
        'status': 'ordinary_dropout_v1_PREPARATION_ONLY',
        'identity': identity,
        'stage': stage_info,
        'archive': archive_info,
        'manifest': manifest_info,
        'launch_approval': False,
        'paid_submission': False,
        'missing_production_gates': list(MISSING_PRODUCTION_GATES),
    }


def _inspect_junit(path):
    """Reconcile suite headers against actual testcase/failure/error/skipped nodes."""
    path = require_nonsymlink_file(path, 'JUnit report')
    root = ET.parse(path).getroot()
    suites = root.findall('.//testsuite')
    require(bool(suites), 'Full JUnit report required')
    header_tests = sum(int(s.get('tests', 0)) for s in suites)
    header_failures = sum(int(s.get('failures', 0)) for s in suites)
    header_errors = sum(int(s.get('errors', 0)) for s in suites)
    header_skipped = sum(int(s.get('skipped', 0)) for s in suites)
    cases = root.findall('.//testcase')
    element_failures = root.findall('.//failure')
    element_errors = root.findall('.//error')
    element_skipped = root.findall('.//skipped')
    require(len(cases) == header_tests,
            'JUnit header tests count disagrees with actual testcase elements')
    require(header_failures == 0 and len(element_failures) == 0,
            'JUnit failures present in header or case elements')
    require(header_errors == 0 and len(element_errors) == 0,
            'JUnit errors present in header or case elements')
    require(header_skipped == 0 and len(element_skipped) == 0,
            'JUnit skipped present in header or case elements')
    for case in cases:
        require(case.find('failure') is None and case.find('error') is None
                and case.find('skipped') is None,
                f'JUnit case carries failure/error/skipped: {case.get("name")}')
    return header_tests, header_failures, header_errors, header_skipped


def normalize_archive_member_name(name):
    """Strip a single optional trailing slash used by some tar directory entries."""
    require(type(name) is str and name, 'Archive member name required')
    if name.endswith('/') and name != '/':
        return name[:-1]
    return name


def require_safe_archive_member_name(name, label='Archive member'):
    """Refuse absolute, traversal, non-canonical, or empty archive member names."""
    require(type(name) is str and name, f'{label} name required')
    require('\0' not in name and '\\' not in name,
            f'{label} unsafe character refused: {name!r}')
    require(not name.startswith('/'), f'{label} absolute path refused: {name}')
    bare = normalize_archive_member_name(name)
    require(bare, f'{label} empty name refused')
    path = Path(bare)
    require(not path.is_absolute(), f'{label} absolute path refused: {name}')
    require('..' not in path.parts and '.' not in path.parts,
            f'{label} traversal/dot segment refused: {name}')
    require(bare == path.as_posix(),
            f'{label} non-canonical name refused: {name}')
    require(name == bare or name == bare + '/',
            f'{label} non-canonical trailing form refused: {name}')
    return bare


def allowed_archive_directories(file_rels):
    """Exact ancestor directory set of allowlisted file members only."""
    dirs = set()
    for relative in file_rels:
        parts = Path(relative).parts
        require(parts, f'Empty archive file relative refused: {relative}')
        cursor = []
        for part in parts[:-1]:
            cursor.append(part)
            dirs.add('/'.join(cursor))
    return dirs


def inspect_archive_member_layout(tar, expected_files):
    """Validate ALL tar members: types, unique safe names, exact dir ancestors.

    Does not extract to disk. Directory entries must equal exactly the ancestor
    directories of allowlisted files — no arbitrary/traversal/duplicate dirs.
    """
    expected_files = set(expected_files)
    allowed_dirs = allowed_archive_directories(expected_files)
    all_members = list(tar.getmembers())
    normalized_names = []
    file_members = []
    dir_members = []
    for info in all_members:
        bare = require_safe_archive_member_name(info.name)
        normalized_names.append(bare)
        require(not info.issym() and not info.islnk(),
                f'Archive symlink/hardlink member refused: {info.name}')
        require(info.isfile() or info.isdir(),
                f'Archive member type refused: {info.name}')
        if info.isdir():
            require(info.name == bare or info.name == bare + '/',
                    f'Archive directory name form refused: {info.name}')
            dir_members.append(info)
        else:
            require(info.name == bare,
                    f'Archive file name must not use directory slash form: {info.name}')
            file_members.append(info)
    require(len(normalized_names) == len(set(normalized_names)),
            'Duplicate archive members refused (files or directories)')
    file_names = [normalize_archive_member_name(info.name) for info in file_members]
    require(len(file_names) == len(set(file_names)),
            'Duplicate archive file members refused')
    require(set(file_names) == expected_files,
            'Archive file member set must equal exact allowlist; '
            f'drift={sorted(set(file_names) ^ expected_files)}')
    require(len(file_members) == len(expected_files),
            'Archive file member count disagrees with allowlist')
    dir_names = {normalize_archive_member_name(info.name) for info in dir_members}
    require(dir_names == allowed_dirs,
            'Archive directories must equal exact file-ancestor set only; '
            f'drift={sorted(dir_names ^ allowed_dirs)}')
    require(len(dir_members) == len(allowed_dirs),
            'Duplicate or missing archive directory members refused')
    return file_members, dir_members


def verify_archive_members_against_stage(archive_path, source_root, *,
                                         packaging_source_files,
                                         training_source_sha256):
    """Fail-closed: archive must be tar.gz whose member bytes match current stage."""
    archive_path = require_nonsymlink_file(archive_path, 'archive_path')
    source_root = require_nonsymlink_directory(source_root, 'source_root')
    expected = set(packaging_source_files)
    fibroid_rels = {
        f'fibroid/{path.name}'
        for path in sorted((source_root / 'fibroid').glob('*.py'))
        if path.is_file() and not path.is_symlink()}
    expected |= fibroid_rels
    expected |= {LOCAL_SMOKE_SUPERVISOR_REL, LOCAL_SMOKE_COMPLETE_REL}
    live_inventory = inventory_regular_files(source_root)
    require(set(live_inventory) == expected,
            'Stage inventory must equal exact21+fibroid+two local smoke paths; '
            f'drift={sorted(set(live_inventory) ^ expected)}')
    try:
        tar = tarfile.open(archive_path, 'r:gz')
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ValueError(
            f'Archive must be a readable gzipped tar of stage sources: {exc}') from exc
    with tar:
        file_members, _dirs = inspect_archive_member_layout(tar, expected)
        for info in file_members:
            extracted = tar.extractfile(info)
            require(extracted is not None, f'Archive member unreadable: {info.name}')
            payload = extracted.read()
            live = require_nonsymlink_file(
                source_root / info.name, info.name).read_bytes()
            require(payload == live,
                    f'Archive member bytes disagree with current stage: {info.name}')
            digest = hashlib.sha256(payload).hexdigest()
            require(digest == live_inventory[info.name],
                    f'Archive/stage digest disagreement: {info.name}')
            if info.name in packaging_source_files:
                require(digest == packaging_source_files[info.name],
                        f'Archive packaging member digest mismatch: {info.name}')
            elif info.name == LOCAL_SMOKE_SUPERVISOR_REL:
                require(digest == c.SMOKE_SUPERVISOR_SHA,
                        'Archive supervisor evidence digest mismatch')
            elif info.name == LOCAL_SMOKE_COMPLETE_REL:
                require(digest == c.SMOKE_COMPLETE_SHA,
                        'Archive complete evidence digest mismatch')
    require(pkg.staged_fibroid_digest(source_root) == training_source_sha256
            == c.parent.SOURCE,
            'Stage fibroid digest mismatch while binding archive')
    require(file_sha(source_root / LOCAL_SMOKE_SUPERVISOR_REL) == c.SMOKE_SUPERVISOR_SHA,
            'Staged local supervisor evidence mismatch')
    require(file_sha(source_root / LOCAL_SMOKE_COMPLETE_REL) == c.SMOKE_COMPLETE_SHA,
            'Staged local complete evidence mismatch')


def require_accepted_smoke_apps(apps):
    """Offline/smoke-only idle snapshot. NOT valid live observation evidence."""
    require(type(apps) is list and len(apps) > 0,
            'Non-empty supplied apps snapshot required')
    for app in apps:
        require(type(app) is dict, 'App snapshot entries must be dicts')
        require(app.get('app_id') == ACCEPTED_SMOKE_APP_ID,
                'Supplied apps must use the accepted resource-smoke app_id; '
                f'got {app.get("app_id")}')
        require(app.get('state') == 'stopped' and str(app.get('tasks')) == '0',
                'Supplied apps must be stopped with zero tasks')


def require_live_idle_apps(apps):
    """Fresh live idle inventory: successful empty list is valid; smoke rows not required.

    Never fabricates a stopped smoke app. Active/uncertain entries fail closed.
    """
    require(type(apps) is list, 'Live apps observation must be a list')
    for app in apps:
        require(type(app) is dict, 'Live app observation entries must be dicts')
        require(type(app.get('app_id')) is str and app.get('app_id'),
                'Live app observation requires app_id')
        require(app.get('state') == 'stopped' and str(app.get('tasks')) == '0',
                'Active or uncertain live app; no overlap')


def prelaunch_validation(
        *,
        review,
        source_files,
        packaging_source_files,
        packaging_helper_sha256,
        ledger,
        apps,
        campaign_root,
        source_root,
        proposal,
        tests,
        junit_sha,
        archive_sha,
        source_review_sha,
        freshness,
        archive_path,
        junit_path,
        source_review_path,
        smoke_supervisor_path,
        smoke_complete_path,
        now_unix=None):
    """Pure local validation of supplied facts and real evidence files.

    Does not import Modal. Does not create stage/archive/approval artifacts.
    apps=[] / missing freshness / hash-only echoes without files fail closed.
    Supplied freshness is NOT a claim that a live check was performed.
    """
    require('modal' not in sys.modules,
            'prelaunch_validation must not run with modal loaded')
    require(campaign_root is not None, 'campaign_root required')
    require(source_root is not None, 'source_root required')
    require(proposal is not None, 'proposal required')
    require(tests is not None, 'tests required')
    require(junit_sha is not None, 'junit_sha required')
    require(archive_sha is not None, 'archive_sha required')
    require(source_review_sha is not None, 'source_review_sha required')
    require(packaging_helper_sha256 is not None,
            'packaging_helper_sha256 required')
    require(type(packaging_source_files) is dict,
            'packaging_source_files required')
    require(None not in packaging_source_files.values(),
            'Omitted/None packaging evidence refused')
    require_accepted_smoke_apps(apps)
    require(freshness is not None and type(freshness) is dict,
            'freshness snapshot required')
    require(archive_path is not None, 'archive_path required')
    require(junit_path is not None, 'junit_path required')
    require(source_review_path is not None, 'source_review_path required')
    require(smoke_supervisor_path is not None, 'smoke_supervisor_path required')
    require(smoke_complete_path is not None, 'smoke_complete_path required')

    observed = freshness.get('observed_unix')
    require(type(observed) in (int, float) and math.isfinite(observed),
            'freshness.observed_unix required')
    clock = time.time() if now_unix is None else now_unix
    require(type(clock) in (int, float) and math.isfinite(clock),
            'now_unix must be finite')
    require(observed <= clock,
            'freshness.observed_unix must not be in the future')
    age = clock - observed
    require(0 <= age <= MAX_FRESHNESS_AGE_SECONDS,
            f'freshness snapshot stale or invalid age={age}')
    require(freshness.get('apps') == apps,
            'freshness.apps must equal supplied apps snapshot')
    require(freshness.get('campaign_root') == str(Path(campaign_root)),
            'freshness.campaign_root binding mismatch')
    require(freshness.get('source_root') == str(Path(source_root)),
            'freshness.source_root binding mismatch')
    ledger_bytes = json.dumps(ledger, sort_keys=True, separators=(',', ':')).encode()
    ledger_digest = hashlib.sha256(ledger_bytes).hexdigest()
    require(freshness.get('ledger_sha256') == ledger_digest,
            'freshness.ledger_sha256 mismatch vs supplied ledger')
    require(freshness.get('output_identity_present')
            == c.output_identity_present(campaign_root),
            'freshness.output_identity_present mismatch')

    archive_file = require_nonsymlink_file(archive_path, 'archive_path')
    require(file_sha(archive_file) == archive_sha,
            'archive_path bytes mismatch archive_sha')
    junit_file = require_nonsymlink_file(junit_path, 'junit_path')
    require(file_sha(junit_file) == junit_sha,
            'junit_path bytes mismatch junit_sha')
    source_review_file = require_nonsymlink_file(
        source_review_path, 'source_review_path')
    require(file_sha(source_review_file) == source_review_sha,
            'source_review_path bytes mismatch source_review_sha')
    supervisor_file = require_nonsymlink_file(
        smoke_supervisor_path, 'smoke_supervisor_path')
    complete_file = require_nonsymlink_file(
        smoke_complete_path, 'smoke_complete_path')
    require(file_sha(supervisor_file) == c.SMOKE_SUPERVISOR_SHA,
            'smoke supervisor evidence hash mismatch')
    require(file_sha(complete_file) == c.SMOKE_COMPLETE_SHA,
            'smoke complete evidence hash mismatch')

    # Stage-local evidence must match even if separately supplied paths are intact.
    staged_supervisor = require_nonsymlink_file(
        Path(source_root) / LOCAL_SMOKE_SUPERVISOR_REL,
        'staged local smoke supervisor')
    staged_complete = require_nonsymlink_file(
        Path(source_root) / LOCAL_SMOKE_COMPLETE_REL,
        'staged local smoke complete')
    require(file_sha(staged_supervisor) == c.SMOKE_SUPERVISOR_SHA,
            'Staged local supervisor evidence drift')
    require(file_sha(staged_complete) == c.SMOKE_COMPLETE_SHA,
            'Staged local complete evidence drift')

    xml_tests, xml_fail, xml_err, xml_skip = _inspect_junit(junit_file)
    require(xml_fail == 0 and xml_err == 0 and xml_skip == 0,
            'JUnit must report zero failures/errors/skips')
    require(xml_tests == tests == review.get('tests_passed'),
            'JUnit/test count/review tests_passed disagreement')
    require(xml_tests >= MIN_FULL_SUITE_TESTS,
            f'Full-suite floor {MIN_FULL_SUITE_TESTS} not met')

    note = json.loads(source_review_file.read_text())
    require(note.get('status') == SOURCE_REVIEW_PASSED_STATUS,
            'source review must have independent_source_review_passed status')
    require(note.get('execution') == c.NAME,
            'source review execution mismatch')
    require(note.get('source_files') == source_files,
            'source review source_files mismatch')
    require(note.get('packaging_source_files') == packaging_source_files,
            'source review packaging_source_files mismatch')
    require(note.get('test_report_sha256') == junit_sha,
            'source review test_report_sha256 mismatch')
    require(note.get('immutable_archive_sha256') == archive_sha,
            'source review immutable_archive_sha256 mismatch')
    require(note.get('tests_passed') == tests,
            'source review tests_passed mismatch')
    require(note.get('full_repository_suite') is True,
            'source review must attest full_repository_suite')
    require(note.get('launch_approval') is False,
            'source review must not grant launch_approval')

    pkg.check_packaging_source_files(
        source_files, packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256)
    c.check_review(
        review, source_files, tests=tests, junit_sha=junit_sha,
        archive_sha=archive_sha, source_review_sha=source_review_sha)
    require(review.get('packaging_source_files') == packaging_source_files,
            'review.packaging_source_files mismatch')
    require(review.get('packaging_helper_sha256') == packaging_helper_sha256,
            'review.packaging_helper_sha256 mismatch')
    require(review.get('immutable_archive_sha256') == archive_sha,
            'review archive binding mismatch')
    c.check_resource_receipt(review, proposal)
    c.check_idle(apps)
    require_accepted_smoke_apps(apps)
    c.refuse_existing_output(campaign_root)
    c.check_budget_capacity(
        ledger, output_exists=c.output_identity_present(campaign_root))
    verified = pkg.verify_packaging_source_files(
        source_root, source_files, packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256)
    require(verified == packaging_source_files,
            'On-disk packaging sources disagree during prelaunch validation')
    verify_archive_members_against_stage(
        archive_path, source_root,
        packaging_source_files=packaging_source_files,
        training_source_sha256=review.get('training_source_sha256', c.parent.SOURCE))
    require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
            and budget_v3.BUFFER == 10.0,
            'Approved budget_v3 150/140/10 required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0,
            'Frozen budget_v2 must remain unchanged')
    return {
        'status': 'ordinary_dropout_v1_prelaunch_validated_local_only',
        'execution': c.NAME,
        'job': c.JOB,
        'reserve_usd': c.RESERVE,
        'packaging_source_files': verified,
        'source_files': dict(source_files),
        'immutable_archive_sha256': archive_sha,
        'freshness_observed_unix': observed,
        'launch_approval': False,
        'paid_submission': False,
        'writes': False,
        'network': False,
        'note': (
            'Local prelaunch validation only under reviewed budget_v3. Not '
            'authorization to submit. Live freshness checks, remote ledger '
            'amendment/readback, final external review, and paid submission '
            'remain separate gates.'),
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            'Offline ordinary_dropout_v1 launch PREPARATION only. '
            'No paid submission path. Fixed own checkout/outputs only.'))
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser(
        'prepare',
        help=(
            'Create isolated stage + deterministic archive + PREPARATION_ONLY '
            'manifest using fixed own REPO/OUT paths only'))
    sub.add_parser(
        'validate-help',
        help='Explain pure prelaunch_validation (programmatic; no artifact writes)')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        # Fixed production identity/paths only — no caller-selected overrides.
        result = prepare_offline(
            checkout_root=EXPECTED_REPO,
            stage_root=DEFAULT_STAGE_ROOT,
            archive_path=DEFAULT_ARCHIVE_PATH,
            manifest_path=DEFAULT_MANIFEST_PATH,
            check_git=True,
            require_free_space=True,
        )
        print(json.dumps({
            'status': result['status'],
            'manifest_path': result['manifest']['manifest_path'],
            'manifest_sha256': result['manifest']['manifest_sha256'],
            'archive_path': result['archive']['archive_path'],
            'immutable_archive_sha256': result['archive']['immutable_archive_sha256'],
            'stage_root': result['stage']['stage_root'],
            'launch_approval': False,
            'paid_submission': False,
            'missing_production_gates': result['missing_production_gates'],
        }, indent=2, sort_keys=True))
        return 0
    if args.command == 'validate-help':
        print(json.dumps({
            'entry': 'campaigns.elva_20261127.launch_dropout.prelaunch_validation',
            'paid_submission': False,
            'launch_approval': False,
            'budget': {'total': 100.0, 'cap': 90.0, 'buffer': 10.0},
            'required_freshness_fields': [
                'observed_unix', 'apps', 'campaign_root', 'source_root',
                'ledger_sha256', 'output_identity_present'],
            'required_evidence_files': [
                'archive_path', 'junit_path', 'source_review_path',
                'smoke_supervisor_path', 'smoke_complete_path'],
            'note': (
                'Call prelaunch_validation(...) programmatically with supplied '
                'review/ledger/apps/campaign_root/freshness and real evidence '
                'files. No Modal. No writes on failure. apps=[] refused. '
                'Current authority refuses RESERVE≈44.966667 against '
                '~4.333333 remaining.'),
        }, indent=2, sort_keys=True))
        return 0
    raise ValueError(f'Unknown command: {args.command}')


if __name__ == '__main__':
    raise SystemExit(main())
