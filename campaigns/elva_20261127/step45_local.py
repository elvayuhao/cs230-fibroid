"""Fixed, one-shot, private local Step4/5 execution. No provider or SDK path.

Generic byte/array primitives below also serve inert synthetic tests; main()
selects only fixed real paths, MPS and the reviewed full nine-arm protocol.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from campaigns.elva_20261127 import step45_science as science
from campaigns.elva_20261127 import step4_exploratory as pilot
from fibroid.paired_continuation import source_digest

ROOT = Path('/Users/elvayu/cs230-fibroid-elva')
CAMPAIGN = ROOT / 'campaigns/elva_20261127'
OUTPUT = CAMPAIGN / 'run_outputs/step45_full_local_v1'
IDENTITY = 'step45_full_local_v1'
REVIEW = CAMPAIGN / 'run_outputs/step45_local_final_review_20261203.json'
SPLIT = CAMPAIGN / 'run_outputs/remote/paired_repair_v2/results/split_ids.json'
SPLIT_SHA = '5b6885e219fc12718684a5c63a0c1c675645f1651a86a36edf7ad8c8e90c8754'
CACHE_MANIFEST = CAMPAIGN / 'run_outputs/remote/paired_repair_v2/results/cache_inventory.json'
CACHE_SHA = 'ef7bca79e9fcb1b2a156e6db1c8570dd7625698e6b03f724d3f990b45038ff5d'
NUMERIC = CAMPAIGN / 'run_outputs/step4_numeric_inventory_20261203.json'
NUMERIC_BASE = ROOT / 'campaigns/elva_20261116/run_outputs/stage3_qc_energy_matched_v1/cases'
CACHES = dict(train=CAMPAIGN / 'run_outputs/paired_preflight/train_cache',
    validation=ROOT / 'campaigns/elva_20261116/run_outputs/results_browser_20261124/validation_cache')
W0 = ROOT / 'campaigns/elva_20261116/run_outputs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'
FIBROID_SHA = '4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540'
SECONDS = 48 * 3600
MAXIMUM = 64 * 1024**2
SOURCE_NAMES = ('step45_local.py', 'audit_step45.py', 'step45_science.py', 'step4_exploratory.py')
TEST_NAMES = ('test_step45_local.py', 'test_audit_step45.py', 'test_step45_science.py')
EVIDENCE_MAXIMUM=32*1024**2
NODE_PROPERTY='step45_exact_nodeid_sha256'
HISTORICAL_GIT_IDS=(
    'tests/test_dropout_live_submission.py::test_production_gates_refuse_synthetic_fixture_and_now_unix',
    'tests/test_dropout_live_supervisor.py::test_public_live_mode_reaches_inert_dispatch_with_truthful_pristine_labels')
HISTORICAL_GIT_INPUTS=dict(cwd=str(ROOT),branch='elva/cs230-uterine-fibroid',
    origin='https://github.com/Lorain777/cs230-fibroid-elva.git',
    boundary='subprocess.check_output',phase='call',live_ownership_evidence=False)


def identity(path):
    s = Path(path).lstat()
    if stat.S_ISLNK(s.st_mode): raise ValueError('Symlink forbidden')
    return s.st_dev, s.st_ino, stat.S_IFMT(s.st_mode)


def ancestors(path):
    p = Path(path).absolute()
    return {q: identity(q) for q in (p, *p.parents)}


def assert_paths(bound):
    if any(identity(p) != v for p, v in bound.items()):
        raise RuntimeError('Owned input/output namespace changed')


def read_bound(path, expected=None, maximum=MAXIMUM):
    """Hash and parse the same bounded bytes; retain pathname identities."""
    path = Path(path).absolute(); bound = ancestors(path); fd = None; failure=None; secondary=[]
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > maximum:
            raise ValueError('Bounded regular file required')
        if (st.st_dev, st.st_ino, stat.S_IFMT(st.st_mode)) != bound[path]:
            raise RuntimeError('Input replaced before read')
        chunks=[];remaining=maximum+1
        while remaining:
            part=os.read(fd,min(1024**2,remaining))
            if not part:break
            chunks.append(part);remaining-=len(part)
        raw=b''.join(chunks)
        if len(raw) != st.st_size or len(raw) > maximum or (expected and science.sha(raw) != expected):
            raise ValueError('Input bytes/hash/size mismatch')
        assert_paths(bound)
    except BaseException as e:failure=e
    finally:
        if fd is not None:
            try:os.close(fd)
            except BaseException as e:secondary.append(e)
        try:assert_paths(bound)
        except BaseException as e:secondary.append(e)
    if failure and secondary:raise BaseExceptionGroup('Input and cleanup errors',[failure,*secondary])
    if failure:raise failure
    if secondary:raise BaseExceptionGroup('Input cleanup errors',secondary)
    return raw, dict(path=str(path), sha256=science.sha(raw), bound=bound, maximum=maximum)


def rebind(token):
    assert_paths(token['bound'])
    raw, _ = read_bound(token['path'], token['sha256'], token['maximum'])
    assert_paths(token['bound'])
    return raw


def parsed(raw):
    return json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


class OwnedDirectory:
    """Single exclusive local attempt; never adopt an existing execution root."""
    def __init__(self, path):
        self.path = Path(path).absolute(); parent = ancestors(self.path.parent)
        self.path.mkdir(mode=0o700); assert_paths(parent)
        self.bound = ancestors(self.path); self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.closed = False
        os.fsync(self.fd)
        fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try: os.fsync(fd)
        finally: os.close(fd)
        self.check()

    def check(self):
        if self.closed: raise RuntimeError('Closed namespace')
        assert_paths(self.bound)
        st = os.fstat(self.fd)
        if (st.st_dev, st.st_ino, stat.S_IFMT(st.st_mode)) != self.bound[self.path]:
            raise RuntimeError('Owned directory descriptor mismatch')

    def write(self, name, raw):
        if Path(name).name != name or name in ('', '.', '..'): raise ValueError('Flat record name required')
        self.check(); fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
        created = os.fstat(fd)
        try:
            with os.fdopen(os.dup(fd), 'wb') as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        finally: os.close(fd)
        os.fsync(self.fd); self.check()
        actual, token = read_bound(self.path/name, science.sha(raw))
        if token['bound'][self.path/name][:2] != (created.st_dev, created.st_ino) or actual != raw:
            raise RuntimeError('Created record identity/readback mismatch')
        return token

    def json(self, name, value, settings):
        return self.write(name, science.json_bytes(science.labeled(value, settings.synthetic_only)))

    def close(self):
        if self.closed: return
        try: self.check()
        finally: os.close(self.fd); self.closed = True
        assert_paths(self.bound)


def ranking_inputs(split):
    raw, token = read_bound(NUMERIC, pilot.INVENTORY_SHA)
    inventory = parsed(raw); expected = {}
    for pid in pilot.PIDS:
        for method in pilot.METHODS:
            p = NUMERIC_BASE / pid / method / 'record.json'
            expected[str(p.relative_to(ROOT))] = (pid, method)
    rows = inventory['records']
    if len(rows) != 24 or {r['path'] for r in rows} != set(expected): raise ValueError('Numeric inventory membership')
    records = {}; tokens = [token]; hashes = {}
    for row in rows:
        raw, t = read_bound(ROOT/row['path'], row['sha256'], 8*1024**2)
        records[expected[row['path']]] = parsed(raw); tokens.append(t); hashes[row['path']] = t['sha256']
    ranking = science.build_ranking(records, split)
    for t in tokens: rebind(t)
    return ranking, tokens, hashes


def load_sealed_cases(split, manifest, roots, seal, settings):
    """Array primitive. Real main supplies fixed roots and an actually written seal."""
    raw = rebind(seal); science.decode_ranking(raw, seal['sha256'], split, settings)
    counts = (4,2,1) if settings.synthetic_only else (204,36,60)
    science.validate_split(split, counts)
    rows = manifest['files']; expected = {(g,p) for g in ('train','validation') for p in split[g]}
    if len(rows) != len(expected) or {(r['split'],r['patient']) for r in rows} != expected:
        raise ValueError('Exact 204+36 manifest membership required')
    index = {(r['split'],r['patient']): r for r in rows}; groups={}; tokens=[]
    for group in ('train','validation'):
        groups[group]=[]
        for pid in split[group]:
            rebind(seal)  # Must precede every binary read, including first val.
            row=index[group,pid]; raw,t=read_bound(roots[group]/f'{pid}.npz',row['sha256'])
            if len(raw)!=row['bytes']:raise ValueError('Cache byte count')
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                image=z['image'].copy(); mask=z['mask'].copy(); voxel=float(z['voxel_ml'])
            if list(image.shape)!=row['shape']:raise ValueError('Cache shape versus archived manifest')
            rebind(t); rebind(seal); tokens.append(t)
            groups[group].append(dict(id=pid,image=torch.from_numpy(image),labels=torch.from_numpy(mask),
                myoma=torch.from_numpy(mask==3),voxel_ml=voxel))
    science.validate_cases(groups['train'],groups['validation'],split,settings)
    return groups,tokens


def source_inventory():
    if source_digest()!=FIBROID_SHA:raise ValueError('Frozen fibroid source changed')
    paths=[CAMPAIGN/n for n in SOURCE_NAMES]+sorted((ROOT/'fibroid').glob('*.py'))
    paths += [ROOT/'tests'/n for n in TEST_NAMES]
    paths += [CAMPAIGN/'STEP45_FULL_PROTOCOL.md', CAMPAIGN/'STEP45_LOCAL_EXECUTION_SCOPE.md']
    return {str(p.relative_to(ROOT)):science.sha(read_bound(p)[0]) for p in paths}


def repository_inventory():
    """Current fixed Python test/source namespace, excluding runtime artifacts."""
    paths=set()
    for folder in ('tests','fibroid','campaigns/elva_20261127','campaigns/elva_20261116'):
        paths.update((ROOT/folder).glob('*.py'))
    paths.update((ROOT/'tests').rglob('*.py'))
    paths.update(ROOT.glob('*.py'))
    out={str(p.relative_to(ROOT)):science.sha(read_bound(p)[0]) for p in sorted(paths)}
    for name in ('pytest.ini','.pytest.ini','pyproject.toml','setup.cfg','tox.ini','conftest.py'):
        p=ROOT/name;out[name]=science.sha(read_bound(p)[0]) if p.exists() else None
    return out


def junit_key(nodeid):
    # Pinned pytest8.3.4 mangle_test_address/bin_xml_escape conventions.
    path,bracket,param=nodeid.partition('[');names=path.split('::')
    names[0]=re.sub(r'\.py$','',names[0].replace('/','.'));names[-1]+=bracket+param
    illegal='[^\u0009\u000a\u000d\u0020-\u007e\u0080-\ud7ff\ue000-\ufffd\u10000-\u10ffff]'
    def escape(match):
        i=ord(match.group());return f'#x{i:02X}' if i<=255 else f'#x{i:04X}'
    return '.'.join(names[:-1]),re.sub(illegal,escape,names[-1])


def verify_full_repository(meta_raw,nodes_raw,xml_raw,current):
    """Durable evidence verifier. Does not import or execute pytest/collection."""
    if any(len(raw)>EVIDENCE_MAXIMUM for raw in (meta_raw,nodes_raw,xml_raw)) or b'<!DOCTYPE' in xml_raw:
        raise ValueError('Oversized/unsafe evidence; no truncation accepted')
    meta=parsed(meta_raw);nodes=parsed(nodes_raw)
    if meta.get('schema')!='step45-fullrepo-v1' or meta.get('status')!='FULL_REPOSITORY_PASSED_SAME_PROCESS':
        raise ValueError('Full repository evidence schema/status')
    if meta.get('before')!=current or meta.get('after')!=current or meta.get('exitcode')!=0:
        raise ValueError('Test/source snapshot or exitcode mismatch')
    if meta.get('pytest_version')!='8.3.4' or meta.get('root')!=str(ROOT) or meta.get('config_file') is not None:
        raise ValueError('Unreviewed pytest runtime/config')
    if meta.get('env')!={'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':None,'PYTEST_PLUGINS':None}:
        raise ValueError('Unreviewed pytest environment')
    args=meta.get('args',[])
    if len(args)!=6 or args[:4]!=['tests','-q','-p','no:cacheprovider'] or not args[4].startswith('--junitxml=') or not args[5].startswith('--basetemp='):
        raise ValueError('Filtered/changed full repository invocation')
    if meta.get('deselected')!=0 or meta.get('collection_errors')!=0 or meta.get('nodes_sha256')!=science.sha(nodes_raw) or meta.get('junit_sha256')!=science.sha(xml_raw):
        raise ValueError('Collection or raw evidence mismatch')
    if not isinstance(nodes,list) or not nodes or not all(type(n)is str and n.startswith('tests/') for n in nodes) or len(nodes)!=len(set(nodes)):
        raise ValueError('Exact unique raw test IDs required')
    if any(n.split('::')[0] not in current for n in nodes):raise ValueError('Node outside fixed source namespace')
    if (meta.get('historical_git_fixture')!={'nodeids':list(HISTORICAL_GIT_IDS),'inputs':HISTORICAL_GIT_INPUTS}
            or not set(HISTORICAL_GIT_IDS)<=set(nodes)):
        raise ValueError('Exact disclosed historical Git fixture required; not live ownership evidence')
    hashes=[science.sha(n.encode('utf-8')) for n in nodes]
    if len(set(hashes))!=len(nodes) or meta.get('count')!=len(nodes):raise ValueError('Node digest/count mismatch')
    keys=[junit_key(n) for n in nodes]
    if len(set(keys))!=len(keys):raise ValueError('JUnit classname/name collision')
    outcomes=meta.get('outcomes',{})
    if set(outcomes)!=set(hashes) or any(v!=['setup:passed','call:passed','teardown:passed'] for v in outcomes.values()):
        raise ValueError('Missing/duplicate/nonpassing phase outcomes')
    cases=list(ET.fromstring(xml_raw).iter('testcase'))
    if len(cases)!=len(nodes):raise ValueError('JUnit count mismatch')
    expected=dict(zip(hashes,keys));seen=set()
    for case in cases:
        if any(case.find(n)is not None for n in ('failure','error','skipped')):raise ValueError('Nonpassing JUnit outcome')
        props=[p.get('value') for p in case.findall('./properties/property') if p.get('name')==NODE_PROPERTY]
        if len(props)!=1 or props[0] not in expected or props[0] in seen:raise ValueError('Duplicate/missing/mismatched exact node mapping')
        seen.add(props[0])
        if (case.get('classname'),case.get('name'))!=expected[props[0]]:raise ValueError('Exact nodeid to JUnit mismatch')
    if seen!=set(hashes):raise ValueError('Unmatched test IDs')
    return dict(count=len(nodes),junit_sha256=science.sha(xml_raw),nodes_sha256=science.sha(nodes_raw))


def verify_source_archive(raw,sources):
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        members=archive.getmembers()
        if len(members)!=len(sources) or {x.name for x in members}!=set(sources):raise ValueError('Archive exact source closure')
        for member in members:
            if not member.isfile() or member.size>MAXIMUM or member.name.startswith('/') or '..' in Path(member.name).parts:
                raise ValueError('Archive member type/path')
            data=archive.extractfile(member).read(MAXIMUM+1)
            if len(data)!=member.size or science.sha(data)!=sources[member.name]:raise ValueError('Archive source bytes')


def require_review(raw, sources):
    d=parsed(raw)
    if d.get('status')!='ACCEPT_LOCAL_FULL_EXECUTION' or d.get('identity')!=IDENTITY or d.get('sources')!=sources:
        raise ValueError('Actual independent final source review required')
    resource=d.get('resource',{})
    if resource!=dict(device='mps',threads=4,deadline_seconds=SECONDS,initial_free_gib=15,retain_free_gib=5,paid_usd=0):
        raise ValueError('Fixed local resource contract mismatch')
    observations={};tokens=[]
    for k in ('full_repository_evidence','postrepair_mps_evidence','source_archive','independent_review_receipt'):
        record=d.get(k,{})
        rel=Path(record.get('path',''))
        if rel.is_absolute() or '..' in rel.parts or not str(rel).startswith('campaigns/elva_20261127/run_outputs/'):
            raise ValueError('Review artifact path outside allowlist')
        value,t=read_bound(ROOT/rel,record['sha256'],maximum=EVIDENCE_MAXIMUM)
        observations[k]=value;tokens.append(t)
    meta=parsed(observations['full_repository_evidence']);parts=[]
    for key in ('nodes','junit'):
        record=meta[key];rel=Path(record['path'])
        if rel.is_absolute() or '..' in rel.parts or not str(rel).startswith('campaigns/elva_20261127/run_outputs/'):
            raise ValueError('Fullrepo artifact outside fixed output namespace')
        value,t=read_bound(ROOT/rel,record['sha256'],EVIDENCE_MAXIMUM);parts.append(value);tokens.append(t)
    verify_full_repository(observations['full_repository_evidence'],*parts,repository_inventory())
    parity=parsed(observations['postrepair_mps_evidence'])
    if parity.get('status')!='POSTREPAIR_SYNTHETIC_MPS_PARITY_AND_AUDIT_PASSED' or parity.get('updates')!=216 or parity.get('device')!='mps' or parity.get('probability_max_abs_error')!=0 or parity.get('synthetic_only')is not True:
        raise ValueError('Post-repair chosen-device full-loop parity missing')
    for name in ('step45_science.py','audit_step45.py'):
        rel=str((CAMPAIGN/name).relative_to(ROOT))
        if parity['source_sha256'].get(rel)!=sources[rel]:raise ValueError('Parity scientific source drift')
    independent=parsed(observations['independent_review_receipt'])
    if independent.get('status')!='ACCEPT_LOCAL_SOURCE_RESOURCE_EVIDENCE' or independent.get('sources')!=sources or independent.get('reviewer')!='Authorized Cursor Independent review of launch':
        raise ValueError('Independent source/resource/evidence receipt mismatch')
    if independent.get('evidence_sha256')!={k:d[k]['sha256'] for k in ('full_repository_evidence','postrepair_mps_evidence','source_archive')}:
        raise ValueError('Independent receipt does not bind actual evidence')
    verify_source_archive(observations['source_archive'],sources)
    for token in tokens:rebind(token)
    return d,tokens


def free_bytes():
    v=os.statvfs(ROOT);return v.f_bavail*v.f_frsize


@contextmanager
def runtime_limits(owner, seconds=SECONDS):
    """A bounded local job; preserve attempt and failure on interruption."""
    stopped=threading.Event(); trouble=[]
    def alarm(signum, frame):
        raise RuntimeError(trouble[0] if trouble else 'Local hard deadline/interruption; no automatic retry')
    old={s:signal.getsignal(s) for s in (signal.SIGALRM,signal.SIGTERM)}
    for s in old:signal.signal(s,alarm)
    signal.setitimer(signal.ITIMER_REAL,seconds)
    def watch():
        while not stopped.wait(2):
            try:
                owner.check()
                if free_bytes()<5.5*2**30:raise RuntimeError('Local disk reserve reached; stopping before5GiB')
            except BaseException as e:
                trouble.append(str(e));os.kill(os.getpid(),signal.SIGTERM);return
    thread=threading.Thread(target=watch,daemon=True);thread.start()
    try:yield
    finally:
        stopped.set();thread.join(timeout=3);signal.setitimer(signal.ITIMER_REAL,0)
        for s,h in old.items():signal.signal(s,h)


def run_local():
    """No path/backend/resume/approval boolean parameters and no network fallback."""
    from campaigns.elva_20261127 import audit_step45
    if Path(__file__).absolute()!=CAMPAIGN/'step45_local.py' or Path(science.__file__).absolute()!=CAMPAIGN/'step45_science.py' or Path(audit_step45.__file__).absolute()!=CAMPAIGN/'audit_step45.py':
        raise ValueError('Loaded source origin mismatch')
    branch=subprocess.run(['git','branch','--show-current'],cwd=ROOT,check=True,capture_output=True,text=True,timeout=5).stdout.strip()
    if branch!='elva/cs230-uterine-fibroid':raise ValueError('Wrong branch')
    if free_bytes()<15*2**30:raise RuntimeError('Need15GiB initial free space')
    if not torch.backends.mps.is_available():raise RuntimeError('Reviewed MPS unavailable; no fallback')
    if any(k in os.environ for k in ('PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH')):
        raise ValueError('Unreviewed MPS environment override')
    sources=source_inventory();review_raw,review_token=read_bound(REVIEW);review,evidence_tokens=require_review(review_raw,sources)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    # Lock is retained as a permanent attempt record. Existing file forbids retry.
    lock_path=CAMPAIGN/'run_outputs/step45_full_local_v1.lock'
    lock_fd=os.open(lock_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.write(lock_fd,science.json_bytes(dict(identity=IDENTITY,pid=os.getpid(),no_resume=True)));os.fsync(lock_fd)
    parent_fd=os.open(lock_path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(parent_fd)
    finally:os.close(parent_fd)
    owner=None;failure=None;secondary=[];tokens=list(evidence_tokens);settings=science.Settings();started=time.monotonic()
    try:
        owner=OwnedDirectory(OUTPUT)
        with runtime_limits(owner):
            owner.json('ATTEMPT.json',dict(identity=IDENTITY,pid=os.getpid(),sources=sources,review_sha256=science.sha(review_raw),
                device='mps',torch=str(torch.__version__),python=sys.version,threads=4,deterministic=True,
                deadline_seconds=SECONDS,started_unix=time.time(),paid_usd=0,no_resume=True),settings)
            raw,t=read_bound(SPLIT,SPLIT_SHA);split=parsed(raw);tokens.append(t)
            raw,t=read_bound(CACHE_MANIFEST,CACHE_SHA);manifest=parsed(raw);tokens.append(t)
            ranking,rank_tokens,numeric_hashes=ranking_inputs(split);tokens+=rank_tokens
            seal=owner.write('ranking.json',science.json_bytes(ranking))
            owner.json('RANKING_SEALED.json',dict(ranking_sha256=seal['sha256'],numeric_inputs=numeric_hashes,
                validation_binary_files_opened=0,test_binary_files_opened=0),settings)
            groups,data_tokens=load_sealed_cases(split,manifest,CACHES,seal,settings);tokens+=data_tokens
            raw,t=read_bound(W0,pilot.W0_SHA);tokens.append(t)
            initial=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)['model']
            owner.json('INPUTS_READY.json',dict(split=split,cache_manifest_sha256=CACHE_SHA,raw_w0_sha256=pilot.W0_SHA,
                loaded_files=[dict(path=x['path'],sha256=x['sha256']) for x in data_tokens],
                ranking_sha256=seal['sha256'],test_binary_files_opened=0),settings)
            owner.check();rebind(review_token)
            if source_inventory()!=sources:raise RuntimeError('Source changed before training')
            science.run_study(groups['train'],groups['validation'],split,initial,rebind(seal),seal['sha256'],OUTPUT/'study',
                device='mps',settings=settings,deadline=started+SECONDS)
            owner.check()
            result=audit_step45.audit(OUTPUT/'study',groups['train'],groups['validation'],split,initial,rebind(seal),
                seal['sha256'],settings=settings,device='mps',deadline=started+SECONDS)
            for t in [review_token,seal,*tokens]:rebind(t)
            if source_inventory()!=sources:raise RuntimeError('Source changed during experiment')
            owner.json('MAIN_AUDIT.json',result,settings)
            owner.json('COMPLETE_PENDING_INDEPENDENT_REVIEW.json',dict(identity=IDENTITY,
                status='TRAINED_AND_MAIN_AUDITED_PENDING_INDEPENDENT_REVIEW',source_hashes=sources,
                all9arms=True,updates=31428,paid_usd=0,full_study_accepted=False,seconds=time.monotonic()-started),settings)
    except BaseException as e:
        failure=e
        if owner:
            try:owner.json('FAILED.json',dict(identity=IDENTITY,error=f'{type(e).__name__}: {e}',no_automatic_retry=True),settings)
            except BaseException as x:secondary.append(x)
    finally:
        if owner:
            try:owner.close()
            except BaseException as e:secondary.append(e)
        try:os.close(lock_fd)
        except BaseException as e:secondary.append(e)
    if failure and secondary:raise BaseExceptionGroup('Primary execution and cleanup errors',[failure,*secondary])
    if failure:raise failure
    if secondary:raise BaseExceptionGroup('Local cleanup errors',secondary)


if __name__=='__main__':
    if len(sys.argv)!=1:raise SystemExit('No overrides supported')
    run_local()
