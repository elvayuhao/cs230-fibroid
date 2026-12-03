"""Offline v2 preparation ONLY. No SDK, network, ledger writes or submitting CLI.

The immutable candidate and all supplied checks remain LOCAL evidence. A
PREPARATION_ONLY manifest is not successful cleanup, independent acceptance,
authenticated freshness, paid authority, or an experiment completion marker.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import shutil
import stat
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

from campaigns.elva_20261127 import budget_v4 as budget
from campaigns.elva_20261127 import dropout_packaging_contract_v2 as pkg
from campaigns.elva_20261127 import dropout_production_contract_v2 as c
from campaigns.elva_20261127 import dropout_runtime_gate_v2 as gate

REPO = Path(__file__).absolute().parents[2]
OUT_REL = 'campaigns/elva_20261127/run_outputs'
LOCAL_EVIDENCE_REL = OUT_REL + '/dropout_v2_resource_evidence'
FLOOR_BYTES = 5 * 1024 ** 3
HEADROOM_BYTES = 16 * 1024 ** 2
MAX_STAGE_BYTES = 4 * 1024 ** 2
MAX_TAR_BYTES = 8 * 1024 ** 2
STATUS = 'ordinary_dropout_v2_PREPARATION_ONLY'
MISSING_GATES = ('current_full_repository_tests', 'independent_source_resource_review',
                 'immutable_image_and_host_archive_external_review',
                 'authenticated_fresh_own_app_ledger_output_private_wandb_observations',
                 'separately_reviewed_live_host', 'full_reservation_and_durable_ids')
ACCEPTED_ADDONS = {
    pkg.PACKAGING_HELPER_REL: '915edc766d318664083eebd38c41bc39fc40ce52faf25fc6bb51ce87fb44e40f',
    'campaigns/elva_20261127/dropout_production_worker_v2.py':
        'e31f96c6b8cf666d8a765fef211bd4a7d4c480644bd4c578a043902309518d54',
    'campaigns/elva_20261127/modal_dropout_v2.py':
        '6cce4baa3520f84c64da02b68b7ed52e4133790ba99e60e5421a9d7dca9aed33',
    pkg.AUDIT_PILOT_REL: pkg.AUDIT_PILOT_SHA256,
}
EVIDENCE_SHA = {'smoke_supervisor.json': c.SMOKE_SUPERVISOR_SHA,
                'smoke_complete.json': c.SMOKE_COMPLETE_SHA,
                'failed_v1.json': c.FAILED_V1_SHA,
                'probe_observation.json': c.PROBE_OBSERVATION_SHA,
                'probe_acceptance.json': c.PROBE_ACCEPTANCE_SHA}
PROBE_READBACK_SHA = 'e2113a7123e3a2c9e648650d2f0e25f06622472c48e3959764942c28e9bafe70'
AMENDMENT_REVIEW_SHA = 'fed40b708d95e6cd4198f352eb5e4633193b0a3ef85642b1709aafbc8325bb86'


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def safe_rel(name):
    require(type(name) is str and name and '\\' not in name and '\0' not in name,
            'Safe relative name required')
    p = Path(name)
    require(not p.is_absolute() and p.as_posix() == name and
            all(x not in ('', '.', '..') for x in name.split('/')), 'Canonical relative name required')
    return p


def space(path, planned=0):
    require(type(planned) is int and 0 <= planned <= MAX_TAR_BYTES, 'Bounded planned bytes required')
    free = shutil.disk_usage(path).free
    require(free >= FLOOR_BYTES + HEADROOM_BYTES + planned, 'Retain >=5GiB and bounded staging headroom')
    return free


class OwnedTree:
    """Nofollow descriptors and original name/inode tokens; no overwrite/delete."""
    def __init__(self, parent):
        self.parent = Path(parent)
        self.fds, self.bindings, self.dirs = [], [], {}
        try:
            fd = gate._open_chain(self.parent, self.fds)
            self.bindings = [(Path(*self.parent.parts[:i+1]), gate._identity(x), None)
                             for i, x in enumerate(self.fds)]
            self.dirs[self.parent] = fd
            self.verify()
        except BaseException as exc: raise gate._close_all(self.fds, exc)

    def verify(self):
        gate._verify_bindings(self.bindings)

    def mkdir(self, path):
        path = Path(path)
        require(path.parent in self.dirs and path not in self.dirs, 'Owned immediate child required')
        self.verify(); space(self.parent)
        parent = self.dirs[path.parent]
        os.mkdir(path.name, 0o700, dir_fd=parent)
        fd = os.open(path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        self.fds.append(fd); self.dirs[path] = fd
        self.bindings.append((path, gate._identity(fd), None))
        os.fsync(parent); self.verify()

    def write(self, path, raw):
        path = Path(path)
        require(path.parent in self.dirs and type(raw) is bytes and len(raw) <= MAX_TAR_BYTES,
                'Bounded bytes under owned directory required')
        self.verify(); space(self.parent, len(raw))
        fd, error, tokens = None, None, []
        try:
            fd = os.open(path.name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=self.dirs[path.parent])
            identity = gate._identity(fd)
            at = 0
            while at < len(raw):
                n = os.write(fd, raw[at:]); require(n > 0, 'Exclusive short write'); at += n
            os.fsync(fd); os.fsync(self.dirs[path.parent])
            item = os.fstat(fd)
            tokens = [(path, identity, (item.st_size, item.st_mtime_ns, item.st_ctime_ns))]
            os.lseek(fd, 0, os.SEEK_SET)
            got = bytearray()
            while len(got) <= len(raw):
                part = os.read(fd, min(65536, len(raw) + 1 - len(got)))
                if not part: break
                got.extend(part)
            require(bytes(got) == raw, 'Exclusive write readback mismatch')
            self.verify(); gate._verify_bindings(tokens)
        except BaseException as exc: error = exc
        error = gate._close_all([] if fd is None else [fd], error)
        try: self.verify(); gate._verify_bindings(tokens)
        except BaseException as exc:
            if error is None: error = exc
            else: error.add_note('Secondary write verification: ' + repr(exc))
        if error is not None: raise error
        self.bindings.extend(tokens)
        return {'path': str(path), 'sha256': sha(raw), 'bytes': len(raw), 'bindings': tokens}

    def close(self, primary=None):
        primary = gate._close_all(self.fds, primary)
        try: self.verify()
        except BaseException as exc:
            if primary is None: primary = exc
            else: primary.add_note('Secondary owned cleanup: ' + repr(exc))
        return primary


def metadata(root):
    """Saved exact observations only; never a new live query or ledger write."""
    out = Path(root) / OUT_REL
    records = []
    def read(name, digest=None):
        item = pkg.read_bound(out / name, expected_sha256=digest, parse_json=True)
        records.append(item); return item
    supervisor = read('dropout_smoke_v1_supervisor_review.json', c.SMOKE_SUPERVISOR_SHA)
    complete = read('remote/dropout_smoke_v1/SMOKE_COMPLETE.json', c.SMOKE_COMPLETE_SHA)
    failed = read('ordinary_dropout_v1_cloud_failure_readback_20261202.json')
    observed = read('dropout_runtime_probe_v1_actual_readback_20261203.json', PROBE_READBACK_SHA)
    accepted = read('dropout_runtime_probe_v1_independent_acceptance_20261203.json', c.PROBE_ACCEPTANCE_SHA)
    authorization = read('budget_authorization_200_20261202.json', budget.TRUSTED_AUTHORIZATION_SHA256)
    amendment = read('budget200_actual_independent_review_20261203.json', AMENDMENT_REVIEW_SHA)
    payloads = {'smoke_supervisor.json': supervisor['raw'], 'smoke_complete.json': complete['raw'],
        'failed_v1.json': failed['json']['failure']['FAILED.json']['raw'].encode(),
        'probe_observation.json': observed['json']['artifacts'][
            '/elva_campaign_20261127/dropout_runtime_probe_v1/observation/RUNTIME_OBSERVATION.json']['raw_utf8'].encode(),
        'probe_acceptance.json': accepted['raw']}
    require({n: sha(raw) for n, raw in payloads.items()} == EVIDENCE_SHA, 'Exact raw evidence required')
    c.assert_smoke_metadata(supervisor['json'], complete['json'])
    c.assert_recovery_metadata(*(json.loads(payloads[n]) for n in
        ('failed_v1.json', 'probe_observation.json', 'probe_acceptance.json')))
    ledger_raw = observed['json']['observations']['ledger']['stdout'].encode()
    ledger = json.loads(ledger_raw); c.check_ledger_bytes(ledger_raw, ledger)
    c.check_budget_capacity(ledger, output_exists=False)
    bindings = [token for item in records for token in item['bindings']]
    gate._verify_bindings(bindings)
    return {'payloads': payloads, 'bindings': bindings,
            'budget': {'total': budget.TOTAL, 'operating': budget.CAP, 'buffer': budget.BUFFER,
                'settled': c.BASELINE_SETTLED, 'reserved': 0., 'remaining_operating': budget.CAP-c.BASELINE_SETTLED,
                'ledger_sha256': sha(ledger_raw), 'history_counts': dict(c.BASELINE_COUNTS),
                'authorization_sha256': authorization['sha256'], 'amendment_review_sha256': amendment['sha256'],
                'historical_readback_sha256': observed['sha256'], 'new_live_observation': False,
                'conservative_allocations_not_provider_invoice': True}}


def collect_inputs(checkout_root, evidence_root):
    root = Path(checkout_root); records = {}; bindings = []
    for rel in pkg.packaging_candidate_rels():
        item = pkg.read_bound(root / rel, expected_sha256=c.FROZEN_FILES.get(rel, ACCEPTED_ADDONS.get(rel)))
        records[rel] = item['raw']; bindings.extend(item['bindings'])
    loaded = pkg.read_bound(Path(__file__).absolute())
    require(records[pkg.LAUNCHER_REL] == loaded['raw'] and records[pkg.LAUNCHER_REL],
            'Actual loaded launcher bytes required; no placeholder')
    bindings.extend(loaded['bindings']); pkg.refuse_diagnostic_launcher(root / pkg.LAUNCHER_REL, records[pkg.LAUNCHER_REL])
    full = {rel: sha(raw) for rel, raw in records.items()}
    pkg.check_packaging_source_files({rel: full[rel] for rel in c.FILES}, full,
                                    packaging_helper_sha256=full[pkg.PACKAGING_HELPER_REL])
    pkg.verify_loaded_modules(REPO, full, [sys.modules[__name__], pkg, c, budget, gate])
    fibroid_namespace = pkg.tree_namespace(root / 'fibroid')
    require(pkg.staged_fibroid_digest(root) == c.parent.SOURCE, 'Frozen fibroid required')
    for path in sorted((root / 'fibroid').glob('*.py')):
        item = pkg.read_bound(path); records['fibroid/' + path.name] = item['raw']; bindings.extend(item['bindings'])
    proof = metadata(evidence_root); bindings.extend(proof['bindings'])
    records.update({LOCAL_EVIDENCE_REL + '/' + name: raw for name, raw in proof['payloads'].items()})
    require(sum(map(len, records.values())) <= MAX_STAGE_BYTES, 'Planned stage exceeds fixed bound')
    result = {'payloads': records, 'bindings': bindings, 'checkout_root': root,
              'fibroid_namespace': fibroid_namespace, 'packaging_source_files': full,
              'source_files': {rel: full[rel] for rel in c.FILES}, 'budget': proof['budget']}
    rebind_inputs(result)
    return result


def rebind_inputs(inputs):
    gate._verify_bindings(inputs['bindings'])
    require(pkg.tree_namespace(inputs['checkout_root'] / 'fibroid') == inputs['fibroid_namespace'],
            'Original fibroid namespace changed')
    gate._verify_bindings(inputs['bindings'])


def directories(payloads):
    result = set()
    for name in payloads:
        parts = safe_rel(name).parts
        result.update('/'.join(parts[:i]) for i in range(1, len(parts)))
    return result


def snapshot_stage(stage, payloads):
    namespace = pkg.tree_namespace(stage, ignore_pycache=False)
    expected = {'.'} | set(payloads) | directories(payloads)
    require(set(namespace) == expected, 'Exact stage files and ancestor directories required')
    bindings = []
    for name, raw in sorted(payloads.items()):
        item = pkg.read_bound(stage / name, expected_sha256=sha(raw))
        require(item['raw'] == raw, 'Stage bytes differ'); bindings.extend(item['bindings'])
    require(pkg.staged_fibroid_digest(stage) == c.parent.SOURCE, 'Staged fibroid changed')
    gate._verify_bindings(bindings)
    require(pkg.tree_namespace(stage, ignore_pycache=False) == namespace, 'Stage namespace changed during snapshot')
    return {'root': stage, 'namespace': namespace, 'bindings': bindings}


def rebind_stage(snapshot):
    gate._verify_bindings(snapshot['bindings'])
    require(pkg.tree_namespace(snapshot['root'], ignore_pycache=False) == snapshot['namespace'],
            'Retained stage namespace changed')
    gate._verify_bindings(snapshot['bindings'])


def snapshot_destination(destination, stage_snapshot, archive_item, manifest_item):
    """Exact destination entry set and identities through final cleanup.

    Late extras, empty directories, aliases and same-byte inode replacements are
    refused. Foreign files are never deleted, overwritten or claimed.
    """
    destination = Path(destination)
    namespace = pkg.tree_namespace(destination, ignore_pycache=False)
    expected = {'.', 'source.tar.gz', 'PREPARATION_ONLY.json'}
    for name in stage_snapshot['namespace']:
        expected.add('stage' if name == '.' else 'stage/' + name)
    require(set(namespace) == expected, 'Exact preparation destination entries required')
    bindings = list(archive_item['bindings']) + list(manifest_item['bindings']) + list(stage_snapshot['bindings'])
    gate._verify_bindings(bindings)
    require(pkg.tree_namespace(destination, ignore_pycache=False) == namespace,
            'Destination namespace changed during snapshot')
    return {'root': destination, 'namespace': namespace, 'bindings': bindings,
            'stage': stage_snapshot, 'archive': archive_item, 'manifest': manifest_item}


def rebind_destination(snapshot):
    gate._verify_bindings(snapshot['bindings'])
    require(pkg.tree_namespace(snapshot['root'], ignore_pycache=False) == snapshot['namespace'],
            'Retained preparation destination changed')
    rebind_stage(snapshot['stage'])
    gate._verify_bindings(snapshot['bindings'])


def archive_bytes(payloads):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(directories(payloads)):
            item = tarfile.TarInfo(name); item.type = tarfile.DIRTYPE; item.mode = 0o755; tar.addfile(item)
        for name, raw in sorted(payloads.items()):
            item = tarfile.TarInfo(name); item.mode = 0o644; item.size = len(raw)
            tar.addfile(item, io.BytesIO(raw))
    require(len(buf.getvalue()) <= MAX_TAR_BYTES, 'Tar byte bound exceeded')
    output = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=output, mtime=0) as gz: gz.write(buf.getvalue())
    require(len(output.getvalue()) <= pkg.MAX_BOUND_BYTES, 'Compressed archive byte bound exceeded')
    return output.getvalue()


def inspect_archive(raw, payloads):
    require(type(raw) is bytes and len(raw) <= pkg.MAX_BOUND_BYTES, 'Bounded archive bytes required')
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode='rb') as gz: expanded = gz.read(MAX_TAR_BYTES + 1)
    require(len(expanded) <= MAX_TAR_BYTES, 'Expanded archive bound exceeded')
    expected_dirs = directories(payloads); seen = set(); files = set(); dirs = set()
    with tarfile.open(fileobj=io.BytesIO(expanded), mode='r:') as tar:
        for member in tar:
            name = member.name; safe_rel(name)
            require(name not in seen and len(seen) < 256 and not member.pax_headers,
                    'Duplicate, excessive or extended archive member refused')
            seen.add(name)
            if member.isdir():
                require(name in expected_dirs and member.size == 0, 'Unexpected archive directory')
                dirs.add(name)
            else:
                require(member.isreg() and name in payloads and member.size == len(payloads[name]),
                        'Unexpected archive file/type/size')
                require(tar.extractfile(member).read(member.size+1) == payloads[name], 'Archive payload differs')
                files.add(name)
    require(files == set(payloads) and dirs == expected_dirs, 'Exact archive closure required')
    require(raw == archive_bytes(payloads), 'Canonical deterministic archive required')
    return sha(raw)


def preparation_manifest(inputs, archive_sha):
    return {'status': STATUS, 'execution': c.NAME, 'job': c.JOB, 'preparation_only': True,
        'launch_approval': False, 'supervisor_acceptance': False, 'paid_submission': False,
        'live_observations_performed': False, 'ledger_writes': False,
        'missing_production_gates': list(MISSING_GATES), 'source_files': inputs['source_files'],
        'packaging_source_files': inputs['packaging_source_files'], 'training_source_sha256': c.parent.SOURCE,
        'evidence_sha256': EVIDENCE_SHA, 'budget': inputs['budget'],
        'stage_inventory_sha256': {n: sha(b) for n, b in inputs['payloads'].items()},
        'archive_sha256': archive_sha, 'reserve_required_not_reserved': c.RESERVE,
        'failed_v1_root_cause': 'UNKNOWN', 'probe_scope': 'metadata_only_not_old_failure_reconstruction',
        'independent_artifact_acceptance_required': True}


def prepare_offline(*, destination, checkout_root=REPO, evidence_root=REPO):
    """One absent-only local artifact identity. Never submits or mutates ledger."""
    destination = Path(destination)
    owner = OwnedTree(destination.parent); primary = None; result = None
    try:
        require(destination.is_absolute() and '..' not in destination.parts
                and not destination.exists() and not destination.is_symlink(), 'Absent local destination required')
        inputs = collect_inputs(Path(checkout_root), Path(evidence_root))
        raw = archive_bytes(inputs['payloads'])
        space(destination.parent, sum(map(len, inputs['payloads'].values())) + len(raw))
        rebind_inputs(inputs); owner.verify(); owner.mkdir(destination)
        stage = destination / 'stage'; owner.mkdir(stage)
        for name in sorted(directories(inputs['payloads']), key=lambda x: (len(Path(x).parts), x)):
            owner.mkdir(stage / name)
        for name, data in sorted(inputs['payloads'].items()):
            rebind_inputs(inputs); owner.write(stage / name, data)
        snapshot = snapshot_stage(stage, inputs['payloads'])
        archive = owner.write(destination / 'source.tar.gz', raw)
        actual_archive = pkg.read_bound(destination / 'source.tar.gz', expected_sha256=archive['sha256'])
        inspect_archive(actual_archive['raw'], inputs['payloads'])
        rebind_stage(snapshot); rebind_inputs(inputs); owner.verify()
        manifest_value = preparation_manifest(inputs, archive['sha256'])
        manifest = owner.write(destination / 'PREPARATION_ONLY.json', encoded(manifest_value))
        actual_manifest = pkg.read_bound(destination / 'PREPARATION_ONLY.json',
                                        expected_sha256=manifest['sha256'], parse_json=True)
        require(actual_manifest['json'] == manifest_value, 'Manifest readback differs')
        dest_snapshot = snapshot_destination(destination, snapshot, actual_archive, actual_manifest)
        rebind_destination(dest_snapshot); rebind_inputs(inputs); owner.verify()
        result = {'status': STATUS, 'destination': str(destination), 'stage': str(stage),
                  'archive_sha256': archive['sha256'], 'manifest_sha256': manifest['sha256'],
                  'launch_approval': False, 'paid_submission': False}
    except BaseException as exc: primary = exc
    primary = owner.close(primary)
    try:
        if result is not None:
            rebind_inputs(inputs); rebind_destination(dest_snapshot)
        owner.verify()
    except BaseException as exc:
        if primary is None: primary = exc
        else: primary.add_note('Secondary preparation cleanup: ' + repr(exc))
    if primary is not None:
        primary.partial_preparation_not_accepted = True
        primary.preparation_destination = str(destination)
        raise primary
    return result


def inspect_junit(raw):
    require(type(raw) is bytes and 0 < len(raw) <= pkg.MAX_BOUND_BYTES, 'Bounded JUnit bytes required')
    require(b'<!DOCTYPE' not in raw and b'<!ENTITY' not in raw, 'DTD/entity refused')
    root = ET.fromstring(raw)
    suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
    require(root.tag in ('testsuites', 'testsuite') and suites
            and not any(s.findall('testsuite') for s in suites), 'Flat actual JUnit suite required')
    cases = [case for suite in suites for case in suite.findall('testcase')]
    require(cases and len(cases) == len({(x.get('classname'), x.get('name')) for x in cases}),
            'Nonempty unique JUnit cases required')
    require(sum(int(s.get('tests', '-1')) for s in suites) == len(cases), 'JUnit header count differs')
    for key in ('failures', 'errors', 'skipped'):
        require(all(s.get(key) == '0' for s in suites), 'JUnit nonzero or missing outcome')
    require(not any(root.findall('.//' + name) for name in ('failure', 'error', 'skipped')),
            'Actual JUnit testcase failure/error/skip')
    require(all(x.get('name') and x.get('classname') for x in cases), 'JUnit identities required')
    return len(cases)


def verify_supplied_facts(*, archive_path, junit_path, source_review_path, source_review_sha256,
                          source_root, test_root, apps, ledger_raw, freshness, now_unix, campaign_root):
    """Supplied TEST-SUBSET consistency only. Never live, independent, or fullrepo.

    suite_scope='full_repository_tests' is refused outright and is never rewritten
    into an accepted subset label. A later real full-repository suite plus
    independent review remain mandatory gates outside this helper.
    """
    require(type(freshness) is dict and type(now_unix) in (int, float) and math.isfinite(now_unix),
            'Supplied finite freshness required')
    observed = freshness.get('observed_unix')
    require(type(observed) in (int, float) and math.isfinite(observed)
            and 0 <= now_unix-observed <= 1800, 'Supplied facts stale or future')
    require(type(apps) is list and freshness.get('apps') == apps, 'Supplied apps binding required')
    c.check_idle(apps)
    c.check_ledger_bytes(ledger_raw, json.loads(ledger_raw))
    require(freshness.get('ledger_sha256') == sha(ledger_raw)
            and freshness.get('source_root') == str(Path(source_root))
            and freshness.get('campaign_root') == str(Path(campaign_root)), 'Supplied identity binding differs')
    c.refuse_existing_output(campaign_root)
    inputs = collect_inputs(Path(source_root), REPO)
    archive = pkg.read_bound(Path(archive_path), expected_sha256=None)
    inspect_archive(archive['raw'], inputs['payloads'])
    junit = pkg.read_bound(Path(junit_path)); count = inspect_junit(junit['raw'])
    review = pkg.read_bound(Path(source_review_path), expected_sha256=source_review_sha256, parse_json=True)
    note = review['json']; tests = {}
    test_namespace = pkg.tree_namespace(Path(test_root))
    test_bindings = []
    for name, item in test_namespace.items():
        if name != '.' and stat.S_ISREG(item[2]):
            record = pkg.read_bound(Path(test_root)/name); tests[name] = record['sha256']; test_bindings.extend(record['bindings'])
    require(note.get('suite_scope') != 'full_repository_tests',
            'suite_scope full_repository_tests refused; supplied subset only')
    require(tests and note.get('status') == 'supplied_test_subset_binding_note'
            and note.get('execution') == c.NAME and note.get('suite_scope') == 'supplied_test_subset'
            and note.get('test_collection_root') == 'supplied_test_subset'
            and note.get('test_source_files') == tests
            and note.get('packaging_source_files') == inputs['packaging_source_files']
            and note.get('test_report_sha256') == junit['sha256']
            and note.get('tests_passed') == count and note.get('immutable_archive_sha256') == archive['sha256']
            and note.get('launch_approval') is False
            and note.get('full_repository_verified') is False,
            'Supplied test-subset source/test/archive binding required')
    evidence_bindings = test_bindings + archive['bindings'] + junit['bindings'] + review['bindings']
    rebind_inputs(inputs)
    require(pkg.tree_namespace(Path(test_root)) == test_namespace, 'Test source namespace changed')
    gate._verify_bindings(evidence_bindings)
    c.refuse_existing_output(campaign_root)
    # Final output-check callbacks must not accept same-byte inode replacements.
    rebind_inputs(inputs)
    require(pkg.tree_namespace(Path(test_root)) == test_namespace,
            'Test source namespace changed after final output check')
    gate._verify_bindings(evidence_bindings)
    return {'status': 'supplied_evidence_consistent_LOCAL_ONLY', 'tests': count,
            'full_repository_verified': False,
            'live_observations_performed': False, 'launch_approval': False, 'paid_submission': False,
            'writes': False, 'ledger_writes': False,
            'independent_review_claimed': False}

# Deliberately no executable CLI, SDK loader, credentials, process launch or paid path.
