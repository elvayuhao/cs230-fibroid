"""Source-bound one-shot $200 amendment driver, NOT a training launcher.

Import is offline. Only live_entry constructs the fixed NativeRunner, after
actual-byte review gates. simulate uses an explicitly injected inert runner and
labels every outer record synthetic. Neither path retries an uncertain call.
The external review binds the completed archive; it is not inside that archive.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import time
import xml.etree.ElementTree as ET

from campaigns.elva_20261127 import budget200_transport as t

m, b = t.amendment, t.b
REPO, OUT = m.REPO, m.OUT
PREFIX = 'campaigns/elva_20261127/'
EXECUTION = b.AUTH_ID + '_execution'
OWN_SOURCE = PREFIX + 'budget200_execution.py'
OWN_TEST = 'tests/test_budget200_execution.py'
MEMBERS = tuple(sorted([
    PREFIX + name for name in ('budget_v2.py', 'budget_v3.py', 'budget_v4.py',
        'amend_budget_200_20261202.py', 'budget200_transport.py', 'budget200_execution.py')
] + ['tests/' + name for name in ('test_budget_v4.py',
        'test_amend_budget_200_20261202.py', 'test_budget200_transport.py',
        'test_budget200_execution.py')] + [PREFIX + 'run_outputs/budget_authorization_200_20261202.json']))
PRIOR_PACKET = 'ordinary_dropout_v1_cloud_failure_readback_20261202.json'
PRIOR_PACKET_SHA = 'b744680b052a037eb2270f606634ebba24b171f5ff564bff406a52173a478326'
SOURCE_REVIEW = 'budget200_independent_source_review_20261202.json'
SOURCE_REVIEW_SHA = 'adfce5b87f8963031cc28951382aa4e429906ed5dd0d3b446cda1c23fba3e63c'
BASELINE = 'budget200_independent_review_repairs_20261202.json'
BASELINE_SHA = '5b6fb311f862e32a7dca16b065972eb5c12c4e43c899dad0087f8ecaa7604ae0'
MAX_FILE = 16 * 1024**2
MAX_JOURNAL = 16 * 1024**2
MAX_CALLS = 40
REVIEW_STATUS = 'ACCEPTED_ONE_TIME_200_AMENDMENT_SOURCE_NO_TRAINING'


def digest(value):
    b.require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value), 'Actual SHA256 required')
    return value


def close_fd(fd):
    primary = sys.exc_info()[1]
    try:
        os.close(fd)
    except BaseException as secondary:
        if primary is None:
            raise
        primary.add_note('Secondary descriptor close failure: ' + type(secondary).__name__)


def raw_file(path, limit=MAX_FILE, *, allow_empty=False):
    path = Path(path)
    b.require(path.is_absolute() and path == path.resolve()
              and not any(p.is_symlink() for p in (path, *path.parents)),
              'Canonical nonsymlink file required')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        import stat
        b.require(stat.S_ISREG(info.st_mode) and (0 if allow_empty else 1) <= info.st_size <= limit,
                  'Bounded regular file required')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            raw = stream.read(limit + 1)
        b.require(len(raw) == info.st_size and len(raw) <= limit, 'Stable bounded file bytes required')
        b.require((info.st_dev, info.st_ino) == (path.stat().st_dev, path.stat().st_ino), 'File identity drift')
        return raw
    finally:
        close_fd(fd)


def selected(root, relative):
    b.require(type(relative) is str and relative and not relative.startswith('/')
              and all(x not in ('', '.', '..') for x in relative.split('/')), 'Canonical relative member required')
    return Path(root) / relative


def output_file(root, relative):
    path = selected(root, relative)
    b.require(path.parent == root / PREFIX / 'run_outputs', 'Fixed own output evidence layout required')
    return path


def verify_archive(path, files, root):
    raw = raw_file(path)
    import io
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        members = archive.getmembers()
        b.require(len(members) == len(MEMBERS) and len({x.name for x in members}) == len(MEMBERS),
                  'Exact archive members, no duplicate')
        b.require(set(x.name for x in members) == set(MEMBERS), 'Exact eleven-member archive closure required')
        for item in members:
            b.require(item.isfile() and not item.issym() and not item.islnk()
                      and not item.pax_headers and 0 < item.size <= MAX_FILE,
                      'Only bounded plain regular archive members allowed')
            content = archive.extractfile(item).read(MAX_FILE + 1)
            b.require(b.digest(content) == files[item.name]
                      and content == raw_file(selected(root, item.name)), 'Archived/current byte mismatch')
    return b.digest(raw)


def validate(review_path, review_sha256, *, root=REPO):
    """Offline actual-byte gates. Synthetic fixtures do not constitute live review."""
    root = Path(root)
    m.root_path(root / PREFIX / 'run_outputs')
    review_path = Path(review_path)
    b.require(review_path.parent == root / PREFIX / 'run_outputs', 'Own campaign review required')
    raw = raw_file(review_path)
    b.require(b.digest(raw) == digest(review_sha256), 'External review byte drift')
    review = json.loads(raw)
    b.require(type(review) is dict and review.get('schema') == 'elva_budget200_execution_review_v1'
              and review.get('status') == REVIEW_STATUS
              and review.get('reviewer') == '/root/readonly_campaign_review'
              and review.get('authority') == b.AUTH_ID, 'Independent one-time source review required')
    files = review.get('files')
    b.require(type(files) is dict and set(files) == set(MEMBERS), 'Exact reviewed eleven-file map required')
    for name, expected in files.items():
        b.require(b.digest(raw_file(selected(root, name))) == digest(expected), 'Reviewed source/evidence drift: ' + name)
    authorization = raw_file(root / PREFIX / 'run_outputs/budget_authorization_200_20261202.json')
    b.require(b.digest(authorization) == b.TRUSTED_AUTHORIZATION_SHA256, 'Saved numeric authority required')
    old_review = raw_file(root / PREFIX / 'run_outputs' / SOURCE_REVIEW)
    b.require(b.digest(old_review) == SOURCE_REVIEW_SHA, 'Accepted budget source review required')
    for name, expected in json.loads(old_review)['source_test_files'].items():
        b.require(files[name] == expected, 'Accepted budget sources remain frozen')
    packet = raw_file(root / PREFIX / 'run_outputs' / PRIOR_PACKET)
    b.require(b.digest(packet) == PRIOR_PACKET_SHA, 'Actual prior failure/ledger packet required')
    prior = json.loads(packet)['ledger']['raw'].encode()
    candidate = m.encoded(b.amendment(prior, authorization))
    archive = review.get('archive')
    b.require(type(archive) is dict and set(archive) == {'path', 'sha256'}, 'Archive evidence required')
    b.require(verify_archive(output_file(root, archive['path']), files, root) == digest(archive['sha256']),
              'Reviewed archive hash mismatch')
    report = review.get('full_repository_tests')
    b.require(type(report) is dict and set(report) == {'path', 'sha256', 'cases', 'files'}, 'Full test evidence required')
    baseline_raw = raw_file(root / PREFIX / 'run_outputs' / BASELINE)
    b.require(b.digest(baseline_raw) == digest(review.get('baseline_sha256')) == BASELINE_SHA,
              'Baseline hash binding required')
    baseline = json.loads(baseline_raw)['files_after']
    b.require(type(baseline) is dict and len(baseline) == 205, 'Frozen205 baseline required')
    expected_names = set(baseline) | {OWN_SOURCE, OWN_TEST}
    test_files = report['files']
    b.require(type(test_files) is dict and set(test_files) == expected_names, 'Exact207 test/source bindings required')
    for name, expected in test_files.items():
        b.require(name in (OWN_SOURCE, OWN_TEST) or expected == baseline[name], 'Frozen source changed')
        # The frozen package includes legitimate empty __init__.py files; their
        # exact empty-byte digest is still bound. Evidence itself stays nonempty.
        b.require(b.digest(raw_file(selected(root, name), allow_empty=True)) == digest(expected),
                  'Test-bound source drift: ' + name)
    xml_raw = raw_file(output_file(root, report['path']))
    b.require(b.digest(xml_raw) == digest(report['sha256']), 'JUnit hash mismatch')
    xml = ET.fromstring(xml_raw)
    cases = list(xml.iter('testcase'))
    b.require(type(report['cases']) is int and report['cases'] >= 2584 and len(cases) == report['cases'],
              'Actual full repository testcase count required')
    b.require(not any(list(xml.iter(tag)) for tag in ('failure', 'error', 'skipped')), 'JUnit failure/error/skip refused')
    for suite in xml.iter('testsuite'):
        b.require(all(int(suite.get(k, '0')) == 0 for k in ('failures', 'errors', 'skipped')), 'Failed suite counts refused')
    b.require(any(x.get('classname') == 'tests.test_budget200_execution' for x in cases), 'Execution tests absent')
    # External review is deliberately NOT an archive member: no circular selfhash.
    return dict(review_sha256=b.digest(raw), files=files, test_files=test_files,
                prior=prior, authorization=authorization, candidate=candidate)


class Journal:
    """Exclusive fsynced request/result journal. Every result precedes continuation."""
    def __init__(self, root, provenance, review_sha256):
        root = m.root_path(root)
        b.require(provenance in ('synthetic_inert_adapters', 'real_fixed_provider_metadata_io'), 'Explicit provenance required')
        b.require(not os.path.lexists(root / m.DIRECTORY), 'Older IO attempt exists; reconcile')
        self.root = root
        self.path = root / EXECUTION
        self.provenance = provenance
        self.sequence = 0
        self.write_intent = False
        self.fd = None
        self.receipts = {}
        parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.mkdir(EXECUTION, 0o700, dir_fd=parent)
            os.fsync(parent)
            self.fd = os.open(EXECUTION, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            self.identity = (os.fstat(self.fd).st_dev, os.fstat(self.fd).st_ino)
            self.save('claim.json', m.encoded(dict(schema='budget200_execution_claim_v1',
                provenance=provenance, review_sha256=review_sha256, authority=b.AUTH_ID,
                status='claimed_no_retry_not_amended', created_unix=time.time(), paid_functions=0)))
        except BaseException:
            if self.fd is not None:
                close_fd(self.fd); self.fd = None
            raise
        finally:
            try:
                close_fd(parent)
            except BaseException:
                if self.fd is not None:
                    close_fd(self.fd); self.fd = None
                raise

    def check(self):
        b.require(not any(p.is_symlink() for p in (self.path, *self.path.parents)), 'Journal alias refused')
        actual = self.path.stat()
        b.require((actual.st_dev, actual.st_ino) == self.identity, 'Owned journal identity changed')
        for name, (identity, expected) in self.receipts.items():
            path = self.path / name
            b.require(path.is_file() and not path.is_symlink(), 'Journal receipt missing/aliased: ' + name)
            actual = path.stat()
            b.require((actual.st_dev, actual.st_ino) == identity
                      and b.digest(raw_file(path, MAX_JOURNAL)) == expected,
                      'Journal receipt identity/bytes changed: ' + name)
        b.require(shutil.disk_usage(self.root).free - 2 * MAX_JOURNAL >= m.FLOOR, 'Retain5GiB before transport')

    def save(self, name, raw):
        self.check()
        b.require(re.fullmatch(r'(claim|verified|failure|[0-9]{3}_(request|result|error))\.json', name), 'Fixed journal name required')
        b.require(type(raw) is bytes and 0 < len(raw) <= MAX_JOURNAL, 'Bounded journal record required')
        fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
        try:
            with os.fdopen(fd, 'wb', closefd=False) as stream:
                stream.write(raw); stream.flush(); os.fsync(fd)
            os.lseek(fd, 0, os.SEEK_SET)
            pieces = []
            while block := os.read(fd, 65536): pieces.append(block)
            b.require(b''.join(pieces) == raw, 'Actual journal byte readback mismatch')
            actual = os.fstat(fd)
            identity = (actual.st_dev, actual.st_ino)
        finally:
            close_fd(fd)
        os.fsync(self.fd)
        self.receipts[name] = (identity, b.digest(raw))
        self.check()

    def close(self):
        if self.fd is not None:
            os.close(self.fd); self.fd = None


def wire_value(value):
    if type(value) is bytes:
        b.require(len(value) <= t.MAX_STREAM, 'Bounded raw result required')
        return dict(bytes_base64=base64.b64encode(value).decode(), sha256=b.digest(value), length=len(value))
    if type(value) is dict:
        b.require(all(type(k) is str for k in value), 'String record keys required')
        return {k: wire_value(v) for k, v in value.items()}
    if type(value) in (list, tuple): return [wire_value(v) for v in value]
    b.require(value is None or type(value) in (str, int, bool)
              or (type(value) is float and math.isfinite(value)), 'Serializable raw result required')
    return value


class RecordedRunner:
    def __init__(self, runner, journal, check):
        self.runner, self.journal, self.check = runner, journal, check

    def run(self, argv, payload=b'', *, timeout, limit):
        self.check()
        j = self.journal
        b.require(j.sequence < MAX_CALLS and argv in (t.branch_command(), t.profile_command(), t.sdk_command()),
                  'Bounded exact transport command required')
        j.sequence += 1
        stem = f'{j.sequence:03}'
        if argv == t.sdk_command() and json.loads(payload).get('operation') == 'upload':
            j.write_intent = True  # Conservative intent, not proof of dispatch or mutation.
        j.save(stem + '_request.json', m.encoded(dict(provenance=j.provenance,
            request=wire_value(dict(argv=argv, payload=payload, timeout=timeout, limit=limit)),
            status='intent_before_dispatch_outcome_not_known')))
        try:
            result = self.runner.run(argv, payload, timeout=timeout, limit=limit)
        except BaseException as primary:
            try:
                j.save(stem + '_error.json', m.encoded(dict(provenance=j.provenance,
                    status='call_raised_no_retry_raw_result_unavailable', type=type(primary).__name__,
                    error=str(primary)[:1500], notes=list(getattr(primary, '__notes__', []))[:10])))
            except BaseException as secondary:
                primary.add_note('Secondary raw error persistence failure: ' + type(secondary).__name__)
            raise
        # Includes failed exit codes, raw stderr, stdout and upload acknowledgements.
        # Persistence failure prevents any caller/next operation from consuming success.
        j.save(stem + '_result.json', m.encoded(dict(provenance=j.provenance, result=wire_value(result))))
        return result


def _execute(review_path, review_sha256, *, root, runner, provenance):
    gates = validate(review_path, review_sha256, root=root)
    out = root / PREFIX / 'run_outputs'
    j = Journal(out, provenance, gates['review_sha256'])
    try:
        def unchanged():
            j.check()
            current = validate(review_path, review_sha256, root=root)
            b.require(current == gates, 'Reviewed gate drift during execution')
        transport = t.Transport(RecordedRunner(runner, j, unchanged),
            prior_bytes=gates['prior'], authorization_bytes=gates['authorization'])
        receipt = m.apply_once(volume=transport, observe=transport.observe,
                              auth_bytes=gates['authorization'], output_root=j.path)
        # Separate fresh client calls, not the lifecycle's previous readback cached in memory.
        observation = transport.observe()
        expected = (gates['candidate'], gates['prior'], gates['candidate'])
        raw = [m.read(transport, path) for path in t.TARGETS]
        b.require(tuple(raw) == expected, 'Independent exact ledger/backups readback mismatch')
        m.idle(observation, time.time())
        b.validate_authority(json.loads(raw[0]))
        verified = dict(status='same_ledger_200_exact_readback_verified', provenance=provenance,
            synthetic=provenance == 'synthetic_inert_adapters', receipt=receipt,
            independent_readback=dict(zip(t.TARGETS, map(b.digest, raw))),
            final_authenticated_idle=observation, review_sha256=review_sha256,
            raw_transport_calls=j.sequence, no_training=True, conservative_allocations_not_invoice=True)
        j.save('verified.json', m.encoded(verified))
        return verified
    except BaseException as primary:
        try:
            j.save('failure.json', m.encoded(dict(status='execution_failed_reconcile_no_retry',
                provenance=provenance, type=type(primary).__name__, error=str(primary)[:1500],
                notes=list(getattr(primary, '__notes__', []))[:10], any_upload_intent=j.write_intent,
                possible_remote_mutation=j.write_intent, verified=False, no_training=True)))
        except BaseException as secondary:
            primary.add_note('Secondary execution failure persistence: ' + type(secondary).__name__)
        raise
    finally:
        primary = sys.exc_info()[1]
        try: j.close()
        except BaseException as secondary:
            if primary is not None: primary.add_note('Secondary journal close: ' + type(secondary).__name__)
            else: raise


def simulate(review_path, review_sha256, *, root, inert_runner):
    """Explicit synthetic adapter path; never accepts NativeRunner or writes own OUT."""
    root = Path(root)
    b.require(root != REPO and root == root.resolve() and root.is_relative_to(OUT), 'Synthetic own-campaign stage only')
    b.require(not isinstance(inert_runner, t.NativeRunner), 'Native runner refused in simulation')
    return _execute(review_path, review_sha256, root=root, runner=inert_runner,
                    provenance='synthetic_inert_adapters')


def live_entry(review_path, review_sha256):
    """Actual fixed-target entry. A numeric approval alone cannot pass these gates."""
    validate(review_path, review_sha256)
    b.require(Path.cwd() == REPO and Path.cwd() == Path.cwd().resolve(), 'Fixed checkout cwd required')
    b.require(os.environ.get('MODAL_PROFILE') == t.PROFILE
              and not any(k in os.environ for k in t.FORBIDDEN_OVERRIDES), 'Fixed provider credential source required')
    t.canonical_file(t.SDK, t.SDK_SHA); t.canonical_file(t.CLI, t.CLI_SHA)
    for module in (b.v3.v2, b.v3, b, m, t):
        path = REPO / PREFIX / (module.__name__.rsplit('.', 1)[-1] + '.py')
        b.require(Path(module.__file__) == path, 'Loaded source origin mismatch')
    b.require(Path(__file__) == REPO / OWN_SOURCE, 'Loaded execution source origin mismatch')
    return _execute(Path(review_path), review_sha256, root=REPO, runner=t.NativeRunner(),
                    provenance='real_fixed_provider_metadata_io')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='One-time reviewed $200 metadata amendment; never a training launch.')
    parser.add_argument('--review', required=True, type=Path)
    parser.add_argument('--review-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(live_entry(args.review, args.review_sha256), sort_keys=True))
