"""One-shot v2 host. LOCAL development; existence is not launch approval.

Only the explicit submit entry can load the real SDK. Import and all offline
checks are stdlib-only. A fresh process loads reviewed staged scientific modules;
no module eviction, source aliases, caller runtime, or synthetic-to-live switch.
The host never writes a remote ledger. UNKNOWN retains the attempt and IDs.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import uuid
import xml.etree.ElementTree as ET

REPO = Path('/Users/elvayu/cs230-fibroid-elva')
OUT_REL = 'campaigns/elva_20261127/run_outputs'
HOST_REL = 'campaigns/elva_20261127/dropout_live_submission_v2.py'
HOST_FILES = (HOST_REL, 'tests/test_dropout_live_submission_v2.py',
              'tests/test_dropout_v2_live_binding.py')
NAME, JOB = 'ordinary_dropout_v2', '20261203_ordinary_dropout_v2'
PROFILE, ENVIRONMENT = 'elvayu20', 'main'
BRANCH = 'elva/cs230-uterine-fibroid'
OUTPUT_VOLUME = 'umd-fibroid-elva-runs'
LEDGER = '/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
PARENT = '/elva_campaign_20261127'
BASELINE = 'fe32899db9dd206e4f5d0e3851657353dec50aba967b7970f501a7a1a379d510'
SDK_VERSION = '1.6.3'
SERVER = 'https://api.modal.com,https://api.modal2.com'
WB_BASE = 'https://api.forge.coreweave.com'
WB_ENTITY, WB_PROJECT = 'elvayu-stanford-university', 'umd-fibroid'
MAX_BYTES, MAX_TOTAL = 4 * 1024**2, 64 * 1024**2
FRESH_SECONDS = 120
FROZEN_RECEIPT = OUT_REL + '/dropout_v2_launch_main_handoff_review_20261203.json'
FROZEN_RECEIPT_SHA = 'e2d230e395cb6fbe87e1ba6882a3a3bc1d0150b98de453bc984b96828b4a56ee'
LAUNCH_SHA = 'a9aac3d9b2503fad04b53fae9a41e6842babead36fa7e9425bb14be2b4afbcf8'
EVIDENCE_FILES = ('production-review.json', 'source-review.json', 'resource-proposal.json',
                  'collection.json', 'test-run.json', 'full-tests.xml', 'host-source.tar.gz')
TEST_ENV = {'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1', 'PYTEST_ADDOPTS': None,
            'PYTEST_PLUGINS': None, 'PYTHONDONTWRITEBYTECODE': '1'}

# A separate bounded READ-ONLY child avoids an unbounded DNS/slow HTTPS stream
# blocking the host. No SDK, training, run creation, credentials in argv/output,
# retries, or provider cancellation. A timeout kills only this local reader.
WB_READ_SCRIPT = r'''
import base64,json,netrc,sys,urllib.request
try:
    credentials=netrc.netrc().authenticators('api.forge.coreweave.com')
    if credentials is None or not credentials[2]: raise ValueError('credential unavailable')
    token=base64.b64encode(('api:'+credentials[2]).encode()).decode()
    url='https://api.forge.coreweave.com/graphql'
    request=urllib.request.Request(url,method='POST',headers={
        'Authorization':'Basic '+token,'Content-Type':'application/json'},data=json.dumps({
        'query':'query { project(name: "umd-fibroid", entityName: "elvayu-stanford-university") { name access } }'
    }).encode())
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs): raise ValueError('redirect refused')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(request,timeout=30) as response:
        if response.status!=200 or response.url!=url: raise ValueError('HTTP identity/status mismatch')
        raw=response.read(4*1024**2+1)
    if not 0<len(raw)<=4*1024**2: raise ValueError('response limit')
    raw.decode('utf8')
    sys.stdout.buffer.write(raw);sys.stdout.buffer.flush()
except BaseException as exc:
    # Do not print credential-bearing exception/request/header representations.
    sys.stderr.write('Fixed private-project reader failed: '+type(exc).__name__+'\n')
    sys.exit(1)
'''


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def valid_sha(value):
    return type(value) is str and len(value) == 64 and all(x in '0123456789abcdef' for x in value)


def safe_rel(name):
    require(type(name) is str and name and '\\' not in name and '\0' not in name,
            'Safe relative name required')
    require(not name.startswith('/') and all(x not in ('', '.', '..') for x in name.split('/')),
            'Canonical relative name required')
    return Path(name)


def secondary(primary, label, exc):
    if primary is None: return exc
    if primary is not exc: primary.add_note(label + ': ' + repr(exc)[:2000])
    return primary


class ReadSet:
    """Read/hash/parse the same bytes, retain every ancestor and file identity."""
    def __init__(self):
        self.tokens, self.bytes, self.total = {}, {}, 0

    def bind(self, path, item, *, file=False):
        token = (item.st_dev, item.st_ino, stat.S_IFMT(item.st_mode))
        if file: token += (item.st_size, item.st_mtime_ns, item.st_ctime_ns)
        prior = self.tokens.setdefault(Path(path), token)
        require(prior == token, 'Retained evidence inode/signature changed: ' + str(path))

    def verify(self):
        for path, expected in self.tokens.items():
            item = path.lstat()
            token = (item.st_dev, item.st_ino, stat.S_IFMT(item.st_mode))
            if len(expected) == 6: token += (item.st_size, item.st_mtime_ns, item.st_ctime_ns)
            require(token == expected, 'Retained evidence namespace changed: ' + str(path))

    def read(self, path, digest=None):
        path = Path(path)
        require(path.is_absolute() and '..' not in path.parts, 'Absolute evidence path required')
        fds, error, raw = [], None, None
        try:
            current = Path(path.anchor)
            fd = os.open(current, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW); fds.append(fd)
            self.bind(current, os.fstat(fd))
            for part in path.parent.parts[1:]:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                fds.append(fd); current /= part; self.bind(current, os.fstat(fd))
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd); fds.append(fd)
            item = os.fstat(fd)
            require(stat.S_ISREG(item.st_mode) and 0 <= item.st_size <= MAX_BYTES,
                    'Bounded regular evidence required')
            self.bind(path, item, file=True)
            parts, size = [], 0
            while size <= MAX_BYTES:
                part = os.read(fd, min(65536, MAX_BYTES + 1 - size))
                if not part: break
                parts.append(part); size += len(part)
            raw = b''.join(parts)
            require(len(raw) == item.st_size and len(raw) <= MAX_BYTES, 'Evidence changed while reading')
            require(digest is None or valid_sha(digest) and sha(raw) == digest, 'Evidence SHA mismatch')
            if path not in self.bytes:
                self.total += len(raw); require(self.total <= MAX_TOTAL, 'Total metadata bound exceeded')
            require(self.bytes.setdefault(path, raw) == raw, 'Retained evidence bytes changed')
            self.verify()
        except BaseException as exc: error = exc
        for fd in reversed(fds):
            try: os.close(fd)
            except BaseException as exc: error = secondary(error, 'evidence close', exc)
        try: self.verify()
        except BaseException as exc: error = secondary(error, 'evidence post-close', exc)
        if error is not None: raise error
        return raw

    def json(self, path, digest=None):
        raw = self.read(path, digest)
        result = json.loads(raw)
        self.verify()
        return result


def tree(root):
    """Exact namespace, excluding only Python's non-source cache directories."""
    root = Path(root); result = {}; stack = [root]
    while stack:
        path = stack.pop(); item = path.lstat()
        require(stat.S_ISDIR(item.st_mode) or stat.S_ISREG(item.st_mode), 'Namespace alias/type refused')
        if path.name == '__pycache__': continue
        result[path.relative_to(root).as_posix()] = (item.st_dev, item.st_ino, stat.S_IFMT(item.st_mode))
        if stat.S_ISDIR(item.st_mode): stack.extend(sorted(path.iterdir(), reverse=True))
    return result


def python_map(root, evidence):
    namespace = tree(root)
    values = {name: sha(evidence.read(root / name)) for name, item in namespace.items()
              if stat.S_ISREG(item[2]) and name.endswith('.py')}
    require(tree(root) == namespace, 'Python namespace changed')
    return values, namespace


def junit_id(nodeid):
    parts = nodeid.split('::')
    require(len(parts) >= 2 and parts[0].startswith('tests/') and parts[0].endswith('.py'),
            'Fixed tests node ID required')
    safe_rel(parts[0]); require(all(parts), 'Empty node ID component')
    return ('.'.join([parts[0][:-3].replace('/', '.')] + parts[1:-1]), parts[-1])


def test_commands(repo):
    prefix = ['.conda-env/bin/python', '-B', '-m', 'pytest', '-c', '/dev/null',
              '-p', 'no:cacheprovider', '--rootdir=' + str(repo)]
    return prefix + ['--collect-only', '-q', 'tests'], prefix + ['-q', 'tests']


def verify_full_repository(collection, run, xml, test_files, source_files, *, repo):
    """Consistency of externally reviewed DURABLE facts, never starts pytest.

    Complete source namespace and unfiltered commands are bound independently
    in the final external review. A caller boolean/count is never completeness.
    """
    collect_argv, run_prefix = test_commands(repo)
    require(type(collection) is dict and type(run) is dict, 'Actual collection/run records required')
    for value, schema in ((collection, 'dropout_v2_full_collection_v1'), (run, 'dropout_v2_full_run_v1')):
        require(value.get('schema') == schema and value.get('cwd') == str(repo)
                and value.get('rootdir') == str(repo) and value.get('test_root') == 'tests'
                and value.get('environment') == TEST_ENV and value.get('exit_code') == 0
                and type(value.get('exit_code')) is int and value.get('deselected') == 0,
                'Unfiltered fixed full repository configuration required')
        require(value.get('test_files') == test_files and value.get('source_files') == source_files,
                'Full repository source/test byte maps differ')
        require(value.get('config') == {'path': '/dev/null', 'sha256': sha(b'')}
                and type(value.get('plugins')) is list and value['plugins']
                and all(type(x) is dict and set(x) == {'name', 'version', 'origin_sha256'}
                        and type(x['name']) is str and type(x['version']) is str
                        and valid_sha(x['origin_sha256']) for x in value['plugins']),
                'Explicit plugin/config byte identities required')
    require(collection['plugins'] == run['plugins'], 'Collection/run plugins disagree')
    require(collection.get('argv') == collect_argv, 'Filtered/subset collection command refused')
    argv = run.get('argv')
    require(type(argv) is list and len(argv) == len(run_prefix) + 2 and argv[:len(run_prefix)] == run_prefix,
            'Filtered/subset run command refused')
    require(argv[-2].startswith('--junitxml=') and argv[-1].startswith('--basetemp='),
            'Bound actual JUnit and fresh basetemp command required')
    for arg in argv[-2:]:
        path = Path(arg.split('=', 1)[1])
        require(path.is_absolute() and path.parent == repo / OUT_REL and '..' not in path.parts,
                'Full suite artifacts must be fixed own output children')
    nodes = collection.get('nodeids')
    require(type(nodes) is list and nodes and all(type(n) is str for n in nodes)
            and len(set(nodes)) == len(nodes) and run.get('nodeids') == nodes,
            'One-to-one unique collection/run node IDs required')
    expected_modules = {n for n in test_files if Path(n).name.startswith('test_') and n.endswith('.py')}
    require({n.split('::')[0] for n in nodes} == expected_modules,
            'Every fixed repository test module must be collected; subset refused')
    identities = [junit_id(n) for n in nodes]
    require(len(set(identities)) == len(identities), 'Ambiguous JUnit node mapping refused')
    require(type(xml) is bytes and 0 < len(xml) <= MAX_BYTES
            and b'<!DOCTYPE' not in xml and b'<!ENTITY' not in xml, 'Bounded plain JUnit required')
    root = ET.fromstring(xml)
    suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
    require(root.tag in ('testsuites', 'testsuite') and suites
            and not any(s.findall('testsuite') for s in suites), 'Flat JUnit suites required')
    cases = [case for suite in suites for case in suite.findall('testcase')]
    actual = [(case.get('classname'), case.get('name')) for case in cases]
    require(len(actual) == len(nodes) and len(set(actual)) == len(actual) and set(actual) == set(identities),
            'Exact one-to-one full collection/JUnit outcomes required')
    require(sum(int(s.get('tests', '-1')) for s in suites) == len(nodes), 'JUnit count disagrees')
    require(all(s.get(k) == '0' for s in suites for k in ('failures', 'errors', 'skipped'))
            and not any(root.findall('.//' + k) for k in ('failure', 'error', 'skipped')),
            'Every collected test must pass without skip/error/failure')
    require(run.get('junit_sha256') == sha(xml), 'Run/JUnit byte binding mismatch')
    return len(nodes)


def archive_matches(raw, payloads):
    require(type(raw) is bytes and len(raw) <= MAX_BYTES, 'Bounded archive required')
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz: plain = gz.read(8 * MAX_BYTES + 1)
    require(len(plain) <= 8 * MAX_BYTES, 'Expanded archive limit')
    dirs = {p.as_posix() for n in payloads for p in Path(n).parents if p != Path('.')}
    seen, files = set(), set()
    with tarfile.open(fileobj=io.BytesIO(plain), mode='r:') as tar:
        for member in tar:
            safe_rel(member.name)
            require(member.name not in seen and not member.pax_headers and len(seen) < 1024,
                    'Archive duplicate/extension/member limit')
            seen.add(member.name)
            if member.isdir():
                require(member.name in dirs and member.size == 0, 'Unexpected archive directory')
            else:
                require(member.isfile() and member.name in payloads
                        and member.size == len(payloads[member.name]), 'Unexpected archive member/type/size')
                require(tar.extractfile(member).read(member.size + 1) == payloads[member.name], 'Archive bytes differ')
                files.add(member.name)
    require(files == set(payloads), 'Exact archive file closure required')


def _candidate(preparation, review_path, expected_sha, *, repo):
    """Pure bootstrap: all source/archive/test/review byte gates before imports."""
    repo, preparation, review_path = map(Path, (repo, preparation, review_path))
    require(preparation.parent == repo / OUT_REL and review_path.parent == repo / OUT_REL,
            'Fixed own output direct-child preparation/review required')
    require(valid_sha(expected_sha), 'Explicit external review SHA required')
    evidence = ReadSet(); review = evidence.json(review_path, expected_sha)
    require(review.get('schema') == 'dropout_v2_host_final_review_v1'
            and review.get('execution') == NAME and review.get('job') == JOB
            and review.get('status') == 'independently_reviewed_for_one_v2_dispatch'
            and review.get('preparation') == preparation.name,
            'Distinct independently bound v2 final review required')
    require(set(review.get('files', {})) == set(EVIDENCE_FILES), 'Exact final evidence members required')
    require(all(valid_sha(v) for v in review['files'].values())
            and valid_sha(review.get('manifest_sha256')), 'Every evidence SHA must be explicit')
    records = {n: evidence.read(preparation / n, review['files'][n]) for n in EVIDENCE_FILES}
    manifest = evidence.json(preparation / 'PREPARATION_ONLY.json', review.get('manifest_sha256'))
    require(manifest.get('status') == 'ordinary_dropout_v2_PREPARATION_ONLY'
            and manifest.get('paid_submission') is False and manifest.get('launch_approval') is False,
            'Historical preparation marker cannot become launch authority')
    image_map = manifest.get('stage_inventory_sha256')
    require(type(image_map) is dict and 29 < len(image_map) < 128 and all(valid_sha(v) for v in image_map.values())
            and valid_sha(manifest.get('archive_sha256')), 'Bound actual image inventory required')
    payloads = {n: evidence.read(preparation / 'stage' / safe_rel(n), digest) for n, digest in image_map.items()}
    archive = evidence.read(preparation / 'source.tar.gz', manifest.get('archive_sha256'))
    archive_matches(archive, payloads)
    stage_namespace = tree(preparation / 'stage')
    expected_entries = {'.'} | set(payloads) | {p.as_posix() for n in payloads for p in Path(n).parents if p != Path('.')}
    require(set(stage_namespace) == expected_entries, 'Exact staged namespace required')
    preparation_namespace = tree(preparation)
    require(set(preparation_namespace) == {'.', 'stage', 'source.tar.gz', 'PREPARATION_ONLY.json'}
            | set(EVIDENCE_FILES) | {'stage/' + n for n in expected_entries if n != '.'},
            'Preparation exact root namespace required')
    hosts = {n: evidence.read(repo / n) for n in HOST_FILES}; archive_matches(records['host-source.tar.gz'], hosts)
    require(payloads.get('campaigns/elva_20261127/launch_dropout_v2.py') is not None
            and sha(payloads['campaigns/elva_20261127/launch_dropout_v2.py']) == LAUNCH_SHA,
            'Accepted actual launcher, not placeholder')
    frozen = evidence.json(repo / FROZEN_RECEIPT, FROZEN_RECEIPT_SHA)['files_after']
    require(len(frozen) == 236, 'All236 frozen source/test bindings required')
    for name, digest in frozen.items(): evidence.read(repo / safe_rel(name), digest)
    source_files = {}
    for root in (repo / 'campaigns/elva_20261127', repo / 'fibroid'):
        for path in sorted(root.glob('*.py')):
            source_files[path.relative_to(repo).as_posix()] = sha(evidence.read(path))
    tests, test_namespace = python_map(repo / 'tests', evidence)
    test_files = {'tests/' + n: digest for n, digest in tests.items()}
    collection, run = (json.loads(records[n]) for n in ('collection.json', 'test-run.json'))
    count = verify_full_repository(collection, run, records['full-tests.xml'], test_files, source_files, repo=repo)
    note = json.loads(records['source-review.json'])
    require(note.get('schema') == 'dropout_v2_independent_complete_source_review_v1'
            and note.get('status') == 'independent_source_resource_review_passed'
            and note.get('source_files') == source_files and note.get('test_files') == test_files
            and note.get('host_files') == {n: sha(v) for n, v in hosts.items()}
            and note.get('packaging_source_files') == manifest.get('packaging_source_files')
            and note.get('artifact_hashes') == {n: sha(records[n]) for n in
                ('collection.json', 'test-run.json', 'full-tests.xml', 'host-source.tar.gz', 'resource-proposal.json')}
            and note.get('image_archive_sha256') == sha(archive), 'Complete independently reviewed actual evidence required')
    require(review.get('provenance') == note.get('provenance')
            and review['provenance'] in ('independent_real_evidence', 'synthetic_fixture'), 'Explicit matching evidence provenance')
    sdk = review.get('sdk_binding', {})
    origin = repo / '.conda-env/lib/python3.11/site-packages/modal/__init__.py'
    require(sdk.get('version') == SDK_VERSION and sdk.get('origin') == str(origin)
            and valid_sha(sdk.get('origin_sha256')), 'Fixed installed SDK binding')
    evidence.read(origin, sdk.get('origin_sha256'))
    evidence.verify()
    return dict(repo=repo, root=preparation, stage=preparation / 'stage', review_path=review_path,
                review_sha=expected_sha, review=review, evidence=evidence, records=records, manifest=manifest,
                payloads=payloads, stage_namespace=stage_namespace, preparation_namespace=preparation_namespace,
                test_namespace=test_namespace,
                source_files=source_files, test_files=test_files, tests=count)


def rebind(ctx):
    ctx['evidence'].verify()
    require(tree(ctx['root']) == ctx['preparation_namespace'], 'Preparation changed after gate')
    require(tree(ctx['stage']) == ctx['stage_namespace'], 'Stage changed after gate')
    require(tree(ctx['repo'] / 'tests') == ctx['test_namespace'], 'Test namespace changed after gate')
    paths = {p.relative_to(ctx['repo']).as_posix() for root in
             (ctx['repo'] / 'campaigns/elva_20261127', ctx['repo'] / 'fibroid') for p in root.glob('*.py')}
    require(paths == set(ctx['source_files']), 'Source namespace changed after gate')
    ctx['evidence'].verify()


def staged_dependencies(ctx):
    """Only in a fresh process, after stdlib bootstrap proved actual staged bytes."""
    require(not any(n == 'fibroid' or n.startswith('fibroid.') or n == 'campaigns'
                    or n.startswith('campaigns.') for n in sys.modules), 'Fresh scientific import process required')
    rebind(ctx); sys.path.insert(0, str(ctx['stage']))
    deps = {key: importlib.import_module('campaigns.elva_20261127.' + name) for key, name in {
        'prep': 'launch_dropout_v2', 'pkg': 'dropout_packaging_contract_v2',
        'c': 'dropout_production_contract_v2', 'budget': 'budget_v4'}.items()}
    ctx['deps'] = deps
    prep, pkg, c = deps['prep'], deps['pkg'], deps['c']
    inputs = prep.collect_inputs(ctx['repo'], ctx['repo'])
    require(inputs['payloads'] == ctx['payloads'], 'Actual fixed29/fibroid/five raw evidence mismatch')
    require(ctx['manifest'] == prep.preparation_manifest(inputs, sha(ctx['evidence'].bytes[ctx['root'] / 'source.tar.gz'])),
            'Actual preparation manifest mismatch')
    production = json.loads(ctx['records']['production-review.json'])
    c.check_review(production, inputs['source_files'], tests=ctx['tests'],
        junit_sha=sha(ctx['records']['full-tests.xml']), archive_sha=ctx['manifest']['archive_sha256'],
        source_review_sha=sha(ctx['records']['source-review.json']))
    require(production['packaging_source_files'] == inputs['packaging_source_files'], 'Production full29 map mismatch')
    pkg.check_packaging_source_files(production['source_files'], production['packaging_source_files'],
                                     packaging_helper_sha256=production['packaging_helper_sha256'])
    c.check_resource_receipt(production, json.loads(ctx['records']['resource-proposal.json']))
    ctx['production'] = production; ctx['inputs'] = inputs
    verify_origins(ctx); rebind(ctx)
    return deps


def verify_origins(ctx):
    for name, module in list(sys.modules.items()):
        if name.startswith('campaigns.elva_20261127.') or name == 'fibroid' or name.startswith('fibroid.'):
            path = Path(getattr(module, '__file__', '')).absolute()
            require(path.is_relative_to(ctx['stage']), 'Loaded scientific module escaped reviewed stage')
            relative = path.relative_to(ctx['stage']).as_posix()
            require(relative in ctx['payloads'], 'Loaded module outside exact image closure')
            ctx['evidence'].read(path, sha(ctx['payloads'][relative]))
    rebind(ctx)


def native_environment():
    require(not any(k.startswith('MODAL_') and k not in ('MODAL_PROFILE', 'MODAL_ENVIRONMENT') for k in os.environ),
            'Credential/config/server Modal override refused, including empty values')
    require(os.environ.get('MODAL_PROFILE') == PROFILE
            and os.environ.get('MODAL_ENVIRONMENT', ENVIRONMENT) == ENVIRONMENT, 'Explicit own profile/main required')
    for name, expected in (('WANDB_BASE_URL', WB_BASE), ('WANDB_ENTITY', WB_ENTITY), ('WANDB_PROJECT', WB_PROJECT)):
        require(name not in os.environ or os.environ[name] == expected, 'W&B identity override refused')
    require(not any(k.startswith('WANDB_') and k not in ('WANDB_BASE_URL', 'WANDB_ENTITY', 'WANDB_PROJECT')
                    for k in os.environ), 'W&B credential/config override refused; fixed netrc credentials only')


def _bounded_process(argv, *, cwd, timeout, limit):
    """Bounded local read-only child lifecycle; caller supplies only fixed commands."""
    started = time.monotonic(); process = subprocess.Popen(argv, cwd=cwd, shell=False,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    selector = selectors.DefaultSelector(); output = {'stdout': bytearray(), 'stderr': bytearray()}; error = None; result = None
    try:
        for name in output: selector.register(getattr(process, name), selectors.EVENT_READ, name)
        while selector.get_map():
            require(time.monotonic() - started < timeout, 'Identity command timeout')
            for key, _ in selector.select(.05):
                block = os.read(key.fileobj.fileno(), min(4096, limit + 1))
                if not block: selector.unregister(key.fileobj); continue
                output[key.data].extend(block); require(len(output[key.data]) <= limit, 'Identity stream limit')
        code = process.wait(timeout=max(.01, timeout - (time.monotonic() - started)))
        result = {k: bytes(v).decode() for k, v in output.items()}; result['exit_code'] = code
    except BaseException as exc: error = exc
    try:
        if process.poll() is None: process.kill(); process.wait(timeout=5)
    except BaseException as exc: error = secondary(error, 'identity process cleanup', exc)
    for closer in (selector.close, process.stdout.close, process.stderr.close):
        try: closer()
        except BaseException as exc: error = secondary(error, 'identity stream cleanup', exc)
    if error is not None: raise error
    return result


def bounded_command(argv, *, cwd):
    require(argv == ['git', 'branch', '--show-current'], 'Fixed read-only identity command required')
    result = _bounded_process(argv, cwd=cwd, timeout=10, limit=4096)
    require(result['exit_code'] == 0 and result['stdout'].strip() == BRANCH, 'Fixed checkout branch required')
    return result


def valid_id(value, prefix):
    return type(value) is str and value.startswith(prefix) and 8 < len(value) <= 100 and all(
        ch.isascii() and (ch.isalnum() or ch == '-') for ch in value)


def validate_observations(value, ctx, *, now, owned_app=None):
    require(set(value) == {'identity', 'apps', 'ledger', 'inventory', 'wandb', 'identity_after'},
            'Complete authenticated raw observations required')
    for key, item in value.items():
        require(type(item) is dict and type(item.get('raw')) is str and item['raw'].strip()
                and len(item['raw'].encode()) <= MAX_BYTES and type(item.get('exit_code')) is int
                and item['exit_code'] == 0 and item.get('workspace') == PROFILE
                and item.get('identity_method') == ('authenticated_fixed_project' if key == 'wandb' else 'same_client_WorkspaceNameLookup'),
                'Authenticated successful bounded raw observation required')
        stamp = item.get('observed_unix')
        require(type(stamp) in (int, float) and math.isfinite(stamp) and 0 <= now - stamp <= FRESH_SECONDS,
                'Fresh observation required')
    require(value['identity']['raw'] == PROFILE and value['identity_after']['raw'] == PROFILE, 'Own identity changed')
    apps = json.loads(value['apps']['raw']); require(type(apps) is list, 'App array required'); seen = set()
    for row in apps:
        require(type(row) is dict and set(row) == {'app_id', 'state', 'tasks'}
                and valid_id(row['app_id'], 'ap-') and row['app_id'] not in seen
                and type(row['tasks']) is int and row['tasks'] == 0, 'Unique task-free actual app rows required')
        seen.add(row['app_id'])
        require(row['state'] == 'stopped' or row['app_id'] == owned_app, 'Foreign active/unknown app blocks dispatch')
    ledger_raw = value['ledger']['raw'].encode(); c = ctx['deps']['c']
    c.check_ledger_bytes(ledger_raw, json.loads(ledger_raw)); c.check_budget_capacity(json.loads(ledger_raw), output_exists=False)
    inventory = json.loads(value['inventory']['raw']); require(type(inventory) is list, 'Actual parent directory array required')
    paths = set()
    for row in inventory:
        require(type(row) is dict and set(row) == {'path', 'type', 'size'}, 'Explicit inventory row required')
        raw = row['path']; require(type(raw) is str, 'Inventory path string required')
        name = raw[1:] if raw.startswith('/') else raw; safe_rel(name)
        require(Path(name).parent.as_posix() == PARENT.lstrip('/') and name not in paths
                and row['type'] in (1, 2, 3, 4, 5) and type(row['size']) is int and row['size'] >= 0,
                'Exact direct-child inventory required')
        paths.add(name)
    require(PARENT.lstrip('/') + '/' + NAME not in paths, 'Output identity already exists')
    wb = json.loads(value['wandb']['raw'])
    require(wb == {'data': {'project': {'name': WB_PROJECT, 'access': 'PRIVATE'}}}, 'Actual PRIVATE own W&B query required')
    return sha(ledger_raw)


class NativeSession:
    """One authenticated SDK client and synchronizer loop for reads/run/spawn."""
    def __init__(self, ctx): self.ctx, self.client, self.sdk = ctx, None, None

    def check_config(self):
        native_environment()
        require(self.config.get('server_url') == SERVER and not self.config.get('override_headers'),
                'Resolved server/credential headers override refused')

    async def authenticate(self, client=None):
        self.check_config()
        if client is None: client = await self.client_type.from_env()
        response = await client._stub.WorkspaceNameLookup(self.Empty(), retry=None, timeout=3)
        require(response.username == PROFILE, 'Authenticated own workspace required, not profile echo')
        return client

    def connect(self):
        native_environment(); verify_origins(self.ctx)
        if self.client is not None: self.check_config(); return
        require(not any(n == 'modal' or n.startswith('modal.') for n in sys.modules), 'Fresh SDK import required')
        binding = self.ctx['review']['sdk_binding']; dist = importlib.metadata.distribution('modal')
        origin = Path(dist.locate_file('modal/__init__.py'))
        require(dist.version == SDK_VERSION and str(origin) == binding['origin'], 'Installed SDK origin/version changed')
        self.ctx['evidence'].read(origin, binding['origin_sha256'])
        sdk = importlib.import_module('modal')
        require(Path(sdk.__file__) == origin and sdk.__version__ == SDK_VERSION, 'Loaded SDK differs')
        from modal.client import _Client
        from modal.volume import _Volume
        from modal.config import config
        from modal._utils.async_utils import synchronizer
        from modal_proto import api_pb2
        from google.protobuf.empty_pb2 import Empty
        self.sdk, self.client_type, self.volume_type = sdk, _Client, _Volume
        self.config, self.api, self.Empty = config, api_pb2, Empty
        self.check_config()
        async def auth(client=None): return await asyncio.wait_for(self.authenticate(client), timeout=40)
        async def read(client, kind): return await asyncio.wait_for(self.read_async(client, kind), timeout=40)
        self.blocking_auth, self.blocking_read = synchronizer.create_blocking(auth), synchronizer.create_blocking(read)
        self.client = self.blocking_auth()

    async def read_async(self, client, kind):
        started = time.time(); await self.authenticate(client)
        if kind == 'identity': raw = PROFILE
        elif kind == 'apps':
            response = await client._stub.AppList(self.api.AppListRequest(environment_name=ENVIRONMENT), retry=None, timeout=10)
            rows = []
            for x in response.apps:
                require(len(rows) < 4096, 'Bounded app inventory required')
                rows.append(dict(app_id=x.app_id, tasks=x.n_running_tasks,
                    state='stopped' if x.state == self.api.APP_STATE_STOPPED else 'active_or_unknown'))
            raw = encoded(rows).decode()
        else:
            require(kind in ('ledger', 'inventory'), 'Fixed read-only operation required')
            volume = self.volume_type.from_name(OUTPUT_VOLUME, environment_name=ENVIRONMENT,
                                                client=client, create_if_missing=False)
            parts, total = [], 0
            if kind == 'ledger':
                async for part in volume.read_file(LEDGER):
                    require(type(part) is bytes, 'Actual raw volume bytes required')
                    total += len(part); require(total <= MAX_BYTES, 'Bounded ledger stream required'); parts.append(part)
                raw = b''.join(parts).decode('utf8')
            else:
                async for entry in volume.iterdir(PARENT, recursive=False):
                    row = dict(path=entry.path, type=entry.type, size=entry.size)
                    total += len(encoded(row)); require(total <= MAX_BYTES and len(parts) < 4096, 'Bounded inventory stream')
                    parts.append(row)
                raw = encoded(parts).decode()
        require(len(raw.encode()) <= MAX_BYTES and 0 <= time.time() - started <= 40, 'Bounded metadata read')
        return dict(raw=raw, exit_code=0, workspace=PROFILE, identity_method='same_client_WorkspaceNameLookup', observed_unix=started)

    def wandb_read(self):
        """Raw fixed project query, hard local process deadline; never a W&B run."""
        native_environment(); started = time.time()
        value = _bounded_process([str(REPO / '.conda-env/bin/python'), '-I', '-B', '-c', WB_READ_SCRIPT],
                                 cwd=REPO, timeout=40, limit=MAX_BYTES)
        require(value['exit_code'] == 0 and not value['stderr'] and value['stdout'].strip()
                and 0 <= time.time() - started <= 40, 'Bounded W&B response required')
        return dict(raw=value['stdout'], exit_code=0, workspace=PROFILE,
                    identity_method='authenticated_fixed_project', observed_unix=started)

    def collect(self):
        result = {}
        try:
            self.connect()
            for kind in ('identity', 'apps', 'ledger', 'inventory'):
                result[kind] = self.blocking_read(self.client, kind)
            result['wandb'] = self.wandb_read(); result['identity_after'] = self.blocking_read(self.client, 'identity')
        except BaseException as exc:
            exc.partial_observations = result
            raise
        return result


class NativeBackend:
    def __init__(self, session): self.session, self.app = session, None

    def build(self, ctx):
        self.session.connect(); self.session.blocking_auth(self.session.client); rebind(ctx)
        module = importlib.import_module('campaigns.elva_20261127.modal_dropout_v2')
        verify_origins(ctx)
        require(module.REPO == ctx['stage'] and module.app.name == 'umd-fibroid-elva-ordinary-dropout-v2'
                and module.c.NAME == NAME and module.c.JOB == JOB and module.c.TIMEOUT == 79740
                and module.c.STARTUP == 300 and module.WORKER_MODULE.endswith('dropout_production_worker_v2'),
                'Actual staged fixed wrapper declaration required')
        raw = module.experiment.get_raw_f()
        require(raw.__module__ == module.__name__ and raw.__name__ == 'experiment'
                and Path(raw.__code__.co_filename) == ctx['stage'] / 'campaigns/elva_20261127/modal_dropout_v2.py',
                'Actual fixed wrapper function origin required')
        self.wrapper, self.app, self.function = module, module.app, module.experiment

    def context(self):
        self.session.blocking_auth(self.session.client)
        return self.app.run(client=self.session.client, detach=True, interactive=False, environment_name=ENVIRONMENT)

    def app_id(self): return None if self.app is None else self.app.app_id

    def spawn(self, ctx):
        self.session.check_config()
        return self.function.spawn(ctx['records']['production-review.json'].decode(), sha(ctx['records']['production-review.json']))


class InertBackend:
    """Separate test protocol; submit never accepts an adapter/approval boolean."""
    def build(self, ctx): raise NotImplementedError
    def context(self): raise NotImplementedError
    def app_id(self): raise NotImplementedError
    def spawn(self, ctx): raise NotImplementedError


class InertObserver:
    def collect(self): raise NotImplementedError


class Attempt:
    def __init__(self, ctx):
        self.path = ctx['repo'] / OUT_REL / 'ordinary_dropout_v2_host_attempt'
        self.owner = ctx['deps']['prep'].OwnedTree(self.path.parent)
        self.records = {}; self.closed = False
        try: self.owner.mkdir(self.path); self.verify()
        except BaseException as exc: raise self.owner.close(exc)

    def verify(self):
        self.owner.verify()
        require(set(tree(self.path)) == {'.'} | set(self.records), 'Exact owned attempt entries required')
        for name, raw in self.records.items():
            got = ReadSet().read(self.path / name, sha(raw)); require(got == raw, 'Owned receipt readback mismatch')
        self.owner.verify()

    def write(self, name, value):
        require(not self.closed and Path(name).name == name, 'Open owned basename required')
        self.verify(); raw = encoded(value)
        self.owner.write(self.path / name, raw)
        self.records[name] = raw; self.verify()

    def close(self, primary=None):
        self.closed = True; primary = self.owner.close(primary)
        try: self.verify()
        except BaseException as exc: primary = secondary(primary, 'attempt post-close', exc)
        return primary


def _dispatch(ctx, backend, observer, *, synthetic, now):
    require((synthetic and isinstance(backend, InertBackend) and isinstance(observer, InertObserver))
            or (not synthetic and type(backend) is NativeBackend and type(observer) is NativeSession
                and backend.session is observer), 'Coherent typed real/inert path required')
    rebind(ctx)
    require(shutil.disk_usage(ctx['repo']).free >= 5 * 1024**3 + 16 * 1024**2, 'Retain5GiB free')
    attempt = Attempt(ctx)
    base = dict(execution=NAME, job=JOB, owner=uuid.uuid4().hex, synthetic=synthetic,
                provider_activity_possible=not synthetic, review_sha256=ctx['review_sha'],
                remote_ledger_written_by_host=False, training_complete=False, artifact_audit_accepted=False)
    app_id = call_id = None; started = entered = False; manager = None; error = None; result = None
    try:
        attempt.write('CLAIM.json', {**base, 'status': 'exclusive_nonretryable_host_attempt'})
        observed = observer.collect(); validate_observations(observed, ctx, now=now())
        attempt.write('PREBUILD_OBSERVATIONS.json', {**base, 'observations': observed})
        rebind(ctx); attempt.verify(); backend.build(ctx); rebind(ctx); attempt.verify()
        manager = backend.context(); manager.__enter__(); entered = True
        app_id = backend.app_id()
        attempt.write('OBSERVED_APP_ID.json', {**base, 'raw_id': str(app_id)[:200], 'raw_type': type(app_id).__name__})
        require(valid_id(app_id, 'ap-'), 'Actual owned app ID required')
        attempt.write('APP_ID.json', {**base, 'app_id': app_id})
        fresh = observer.collect(); validate_observations(fresh, ctx, now=now(), owned_app=app_id)
        rebind(ctx); attempt.verify()
        attempt.write('PRESPAWN_OBSERVATIONS.json', {**base, 'app_id': app_id, 'observations': fresh})
        attempt.write('SPAWN_INTENT.json', {**base, 'status': 'outcome_may_be_unknown_no_retry', 'app_id': app_id})
        rebind(ctx); attempt.verify()
        if not synthetic: verify_origins(ctx)
        validate_observations(fresh, ctx, now=now(), owned_app=app_id)
        started = True; call = backend.spawn(ctx)  # Exactly one. No get/retry/cancel.
        call_id = call.object_id
        attempt.write('OBSERVED_CALL_ID.json', {**base, 'raw_id': str(call_id)[:200], 'raw_type': type(call_id).__name__})
        require(valid_id(call_id, 'fc-'), 'Actual FunctionCall ID required')
        attempt.write('FUNCTION_CALL_ID.json', {**base, 'app_id': app_id, 'function_call_id': call_id})
        attempt.verify(); rebind(ctx)
    except BaseException as exc: error = exc
    if entered:
        try: manager.__exit__(type(error) if error else None, error, error.__traceback__ if error else None)
        except BaseException as exc: error = secondary(error, 'provider context exit', exc)
    if error is None:
        result = {**base, 'status': 'synthetic_dispatch_only' if synthetic else 'submitted_pending_cloud_audit',
                  'app_id': app_id, 'function_call_id': call_id}
        try: attempt.write('DISPATCH_RETURNED.json', result); rebind(ctx)
        except BaseException as exc: error = exc
    if error is not None:
        if app_id is None:
            try: app_id = backend.app_id()
            except BaseException as exc: error = secondary(error, 'partial app identity', exc)
        error.observed_ids = {'app_id': app_id, 'function_call_id': call_id}
        error.add_note('Observed v2 IDs: ' + json.dumps(error.observed_ids, default=str))
        try:
            attempt.write('FAILED_OR_UNCERTAIN.json', {**base, 'status': 'reconcile_read_only_without_retry',
                'spawn_started': started, 'observed_ids': error.observed_ids, 'error': repr(error)[:3000],
                'secondary_errors': list(getattr(error, '__notes__', [])),
                'partial_observations': getattr(error, 'partial_observations', {})})
        except BaseException as exc: error = secondary(error, 'failure receipt', exc)
    error = attempt.close(error)
    try: rebind(ctx)
    except BaseException as exc: error = secondary(error, 'final evidence cleanup', exc)
    if error is not None:
        error.observed_ids = {'app_id': app_id, 'function_call_id': call_id}
        error.reconciliation_required = True
        raise error
    return result


def submit(preparation, final_review, expected_sha):
    """Real one-shot entry, fixed repo/identity; no injectable live adapters."""
    require(Path(__file__).absolute() == REPO / HOST_REL, 'Fixed own host origin required')
    native_environment()
    ctx = _candidate(preparation, final_review, expected_sha, repo=REPO)
    require(ctx['review']['provenance'] == 'independent_real_evidence', 'Synthetic evidence refused by real entry')
    bounded_command(['git', 'branch', '--show-current'], cwd=REPO)
    staged_dependencies(ctx)
    session = NativeSession(ctx)
    return _dispatch(ctx, NativeBackend(session), session, synthetic=False, now=time.time)


def exercise_inert(ctx, backend, observer, *, now):
    require(ctx['review']['provenance'] == 'synthetic_fixture', 'Explicit synthetic evidence required')
    return _dispatch(ctx, backend, observer, synthetic=True, now=now)


def main():
    parser = argparse.ArgumentParser(description='Reviewed distinct v2 one-shot host; never retries')
    parser.add_argument('preparation'); parser.add_argument('final_review'); parser.add_argument('expected_sha')
    args = parser.parse_args()
    print(json.dumps(submit(args.preparation, args.final_review, args.expected_sha), sort_keys=True))


if __name__ == '__main__': main()
