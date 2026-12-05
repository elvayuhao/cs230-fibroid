"""One-shot zero-cloud completion in a NEW owned local execution namespace.

No user-selectable input, donor, backend, arm, epoch, retry or approval switch.
The failed execution remains immutable. Source/evidence review gates real IO.
"""
from __future__ import annotations

import ctypes
import fcntl
import io
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import time

import torch

from campaigns.elva_20261127 import step45_local as old
from campaigns.elva_20261127 import step45_science as s, audit_step45 as audit
from campaigns.elva_20261127 import step45_completion as completion

ROOT, CAMPAIGN = old.ROOT, old.CAMPAIGN
BASE = CAMPAIGN/'run_outputs'
IDENTITY = 'step45_completion_local_v1'
OUTPUT = BASE/IDENTITY
DONOR = BASE/'step45_full_local_v1'
INVENTORY = BASE/'step45_disk_stop_inventory_20261204.json'
INVENTORY_SHA = '56dd9e566e114f99167260f81d44ddc279fd743e6bd4e10df03699ca871f46ea'
ROOT_FAILURE_SHA = 'e3f17f451678d78629b7f07f2c64fcab9e4ee44f46b1657c01c96e91d728268a'
STUDY_FAILURE_SHA = 'c5de198f5125225224d24e1290d577d00bcc993afef597e20cc0285f552c5002'
PARTIAL_SHA = 'ac962390817a27a7288d4e3b2e6a06c43710f140413e097ac17bece8a0dd19f7'
RANKING_SHA = '468b2031ffebc76c61930e176172f222c0cc3f723eeb31e4b86a7dba0352130e'
REVIEW = BASE/'step45_completion_final_review_20261204.json'
FROZEN = BASE/'step45_fullrepo_local_v2_20261203/evidence.json'
FROZEN_SHA = '040e7a0dd27c0f5539fde3130352b69eca3caa0922d894d009decf6b291cc21a'
SECONDS = 24*3600
RESOURCE = dict(device='mps', threads=4, deadline_seconds=SECONDS, initial_free_gib=15,
    stop_free_gib=5.5, retain_free_gib=5, paid_usd=0, new_optimizer_updates=7566,
    inherited_optimizer_updates=23862, completed_protocol_updates=31428)
NEW_SOURCES = ('campaigns/elva_20261127/step45_completion.py',
    'campaigns/elva_20261127/step45_completion_local.py', 'tests/test_step45_completion.py',
    'tests/test_step45_completion_local.py', 'campaigns/elva_20261127/STEP45_COMPLETION_SCOPE.md')


def source_inventory():
    sources = old.source_inventory()
    for name in NEW_SOURCES:
        sources[name] = s.sha(old.read_bound(ROOT/name)[0])
    return sources


def verify_frozen():
    raw, token = old.read_bound(FROZEN, FROZEN_SHA, old.EVIDENCE_MAXIMUM)
    expected = old.parsed(raw)['after']
    current = old.repository_inventory()
    if any(current.get(name) != value for name, value in expected.items()):
        raise ValueError('Frozen prior source/test inventory changed')
    old.rebind(token)
    return token


def evidence(record):
    name = Path(record['path'])
    if name.is_absolute() or '..' in name.parts or not str(name).startswith('campaigns/elva_20261127/run_outputs/'):
        raise ValueError('Evidence outside fixed output namespace')
    return old.read_bound(ROOT/name, record['sha256'], old.EVIDENCE_MAXIMUM)


def require_review(raw, sources):
    d = old.parsed(raw)
    if (d.get('identity') != IDENTITY or d.get('status') != 'ACCEPT_LOCAL_COMPLETION_EXECUTION'
            or d.get('sources') != sources or d.get('resource') != RESOURCE
            or d.get('donor_inventory_sha256') != INVENTORY_SHA):
        raise ValueError('Exact independently accepted completion review required')
    observations, tokens = {}, []
    keys = ('full_repository_evidence', 'cpu_mps_parity', 'source_archive', 'independent_review_receipt')
    for key in keys:
        observations[key], token = evidence(d[key]); tokens.append(token)
    full = old.parsed(observations['full_repository_evidence'])
    nodes, nt = evidence(full['nodes']); xml, xt = evidence(full['junit']); tokens += [nt, xt]
    old.verify_full_repository(observations['full_repository_evidence'], nodes, xml, old.repository_inventory())
    old.verify_source_archive(observations['source_archive'], sources)
    parity = old.parsed(observations['cpu_mps_parity'])
    if (parity.get('status') != 'CPU_MPS_COMPLETION_PARITY_AND_AUDIT_PASSED'
            or parity.get('synthetic_only') is not True or parity.get('new_updates_per_device') != 52
            or parity.get('uninterrupted_updates_per_device') != 216
            or parity.get('devices') != ['cpu', 'mps'] or parity.get('all_state_optimizer_rng_streams_equal') is not True
            or parity.get('probability_max_abs_error') != 0):
        raise ValueError('Actual exact CPU and MPS continuation parity required')
    for name in ('step45_completion.py', 'step45_science.py', 'audit_step45.py'):
        rel = str((CAMPAIGN/name).relative_to(ROOT))
        if parity['sources'].get(rel) != sources[rel]: raise ValueError('Parity source drift')
    independent = old.parsed(observations['independent_review_receipt'])
    if (independent.get('status') != 'ACCEPT_LOCAL_COMPLETION_SOURCE_RESOURCE_EVIDENCE'
            or independent.get('reviewer') != 'Authorized Cursor Independent review of launch'
            or independent.get('identity') != IDENTITY or independent.get('sources') != sources
            or independent.get('resource') != RESOURCE
            or independent.get('evidence_sha256') != {k:d[k]['sha256'] for k in keys[:-1]}):
        raise ValueError('Independent final binding missing')
    for token in tokens: old.rebind(token)
    return d, tokens


def clone_one(source, destination):
    """Descriptor-relative APFS clone; no hardlink, overwrite or copy fallback."""
    if sys.platform != 'darwin': raise RuntimeError('Reviewed APFS clone platform required')
    source, destination = Path(source).absolute(), Path(destination).absolute()
    raw, token = old.read_bound(source)
    parents = old.ancestors(destination.parent)
    fds, primary, secondary = [], None, []
    created = None
    try:
        src = os.open(source, os.O_RDONLY|os.O_NOFOLLOW); fds.append(src)
        parent = os.open(destination.parent, os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW); fds.append(parent)
        if old.identity(source) != token['bound'][source]: raise RuntimeError('Donor replaced before clone')
        st = os.fstat(src)
        if (st.st_dev,st.st_ino,stat.S_IFMT(st.st_mode)) != token['bound'][source]: raise RuntimeError('Donor FD differs')
        try: os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError: pass
        else: raise FileExistsError('Clone destination already exists')
        lib = ctypes.CDLL(None, use_errno=True)
        fn = lib.fclonefileat
        fn.argtypes = (ctypes.c_int,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint32)
        fn.restype = ctypes.c_int
        if fn(src, parent, os.fsencode(destination.name), 1) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(destination))
        dest = os.open(destination.name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=parent);fds.append(dest)
        st = os.fstat(dest);created = (st.st_dev,st.st_ino,stat.S_IFMT(st.st_mode))
        if created[:2] == token['bound'][source][:2]: raise RuntimeError('Writable donor alias refused')
        os.fsync(dest);os.fsync(parent)
        old.assert_paths(parents)
        actual, result = old.read_bound(destination, token['sha256'])
        if actual != raw or result['bound'][destination] != created: raise RuntimeError('Clone bytes/identity differ')
        old.rebind(token)
    except BaseException as exc: primary = exc
    finally:
        for fd in reversed(fds):
            try: os.close(fd)
            except BaseException as exc: secondary.append(exc)
        try:
            old.assert_paths(parents);old.rebind(token)
            if created is not None:
                if old.identity(destination) != created: raise RuntimeError('Clone replaced during cleanup')
                old.read_bound(destination, token['sha256'])
        except BaseException as exc: secondary.append(exc)
    if primary and secondary: raise BaseExceptionGroup('Clone primary and cleanup failure',[primary,*secondary])
    if primary: raise primary
    if secondary: raise BaseExceptionGroup('Clone cleanup failure',secondary)
    return result


class Donor:
    def __init__(self, root, inventory, cases):
        self.root=Path(root).absolute();self.bound=old.ancestors(self.root);self.tokens={}
        self.records=inventory['files']
        expected={'ATTEMPT.json','FAILED.json','INPUTS_READY.json','RANKING_SEALED.json','ranking.json','study/FAILED.json'}
        expected|={'study/'+n for n in completion.donor_names(cases)}
        if set(self.records)!=expected: raise ValueError('Donor inventory not exact fixed boundary')
        actual=set()
        for p in self.root.rglob('*'):
            if p.is_symlink(): raise ValueError('Aliased donor')
            self.bound[p]=old.identity(p)
            if p.is_file():actual.add(str(p.relative_to(self.root)))
            elif not p.is_dir():raise ValueError('Nonregular donor')
        if actual!=expected:raise ValueError('Donor missing/extra/partial next epoch')
        for name in sorted(expected):self.raw(name)

    def raw(self,name):
        if name not in self.records:raise ValueError('Unreviewed donor file')
        row=self.records[name];path=self.root/name
        raw,token=old.read_bound(path,row['sha256'])
        st=path.stat()
        if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)!=(row['device'],row['inode'],row['bytes'],row['mtime_ns']):
            raise RuntimeError('Donor differs from preserved current observation')
        for p,ident in token['bound'].items():
            if p in self.bound and ident!=self.bound[p]:raise RuntimeError('Donor namespace replaced')
        self.tokens[name]=token
        return raw

    def finish(self):
        old.assert_paths(self.bound)
        if {str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file()}!=set(self.records):
            raise RuntimeError('Donor namespace changed')
        for p in self.root.rglob('*'):
            if p.is_symlink() or p not in self.bound:raise RuntimeError('New donor object')
        for token in self.tokens.values():old.rebind(token)
        old.assert_paths(self.bound)


def materialize(donor, destination, cases):
    destination=Path(destination).absolute();parent=old.ancestors(destination.parent)
    destination.mkdir(mode=0o700);old.assert_paths(parent)
    bound=old.ancestors(destination);clones={}
    for name in sorted(completion.donor_names(cases)):
        target=destination/name
        for directory in reversed(target.parent.parents):
            if directory==destination or destination in directory.parents:
                if directory not in bound:
                    directory.mkdir();bound[directory]=old.identity(directory)
        if target.parent not in bound:
            target.parent.mkdir();bound[target.parent]=old.identity(target.parent)
        old.assert_paths(bound)
        raw=donor.raw('study/'+name)
        token=clone_one(donor.root/'study'/name,target)
        if token['sha256']!=s.sha(raw):raise RuntimeError('Clone differs from bound donor')
        clones[name]=token
    for token in clones.values():old.rebind(token)
    for path in sorted(bound, key=lambda p: len(p.parts), reverse=True):
        if path==destination or destination in path.parents:
            fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            try:os.fsync(fd)
            finally:os.close(fd)
    old.assert_paths(bound);donor.finish()
    return clones


def ensure_idle_power():
    branch=subprocess.run(['git','branch','--show-current'],cwd=ROOT,check=True,capture_output=True,text=True,timeout=5).stdout.strip()
    if branch!='elva/cs230-uterine-fibroid':raise RuntimeError('Wrong branch')
    power=subprocess.run(['pmset','-g','batt'],check=True,capture_output=True,text=True,timeout=5).stdout
    if "Now drawing from 'AC Power'" not in power:raise RuntimeError('Verified AC power required')
    lines=subprocess.run(['ps','-axo','pid=,command='],check=True,capture_output=True,text=True,timeout=5).stdout.splitlines()
    for line in lines:
        fields=line.strip().split(None,1)
        if len(fields)!=2 or int(fields[0])==os.getpid():continue
        if any(f'-m campaigns.elva_20261127.{name}' in fields[1] for name in ('step45_local','step45_completion_local')):
            raise RuntimeError('Another local study process exists')
    return power.strip()


def run_local():
    if Path(__file__).absolute()!=CAMPAIGN/'step45_completion_local.py' or Path(completion.__file__).absolute()!=CAMPAIGN/'step45_completion.py':
        raise RuntimeError('Loaded completion origins differ')
    power=ensure_idle_power()
    if old.free_bytes()<15*2**30:raise RuntimeError('Need15GiB actual initial free space')
    if not torch.backends.mps.is_available():raise RuntimeError('Reviewed MPS unavailable')
    if any(k in os.environ for k in ('PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH')):
        raise RuntimeError('Unreviewed MPS override')
    frozen=verify_frozen();sources=source_inventory()
    review_raw,rt=old.read_bound(REVIEW);review,proofs=require_review(review_raw,sources)
    inv_raw,it=old.read_bound(INVENTORY,INVENTORY_SHA,old.EVIDENCE_MAXIMUM);inventory=old.parsed(inv_raw)
    failures=[]
    for path,expected in ((DONOR/'FAILED.json',ROOT_FAILURE_SHA),(DONOR/'study/FAILED.json',STUDY_FAILURE_SHA)):
        raw,t=old.read_bound(path,expected);failures.append(t)
        if old.parsed(raw)['error']!='RuntimeError: Local disk reserve reached; stopping before5GiB':raise RuntimeError('Wrong failure reason')
    ar,at=old.read_bound(DONOR/'ATTEMPT.json',inventory['files']['ATTEMPT.json']['sha256']);attempt=old.parsed(ar)
    if attempt['identity']!='step45_full_local_v1' or attempt['sources']!=old.source_inventory():raise RuntimeError('Donor attempt/source differs')
    try:os.kill(attempt['pid'],0)
    except ProcessLookupError:pass
    else:raise RuntimeError('Old PID still exists; reconcile without retry')
    lr,lt=old.read_bound(BASE/'step45_full_local_v1.lock');lock=old.parsed(lr)
    if lock!={'identity':'step45_full_local_v1','pid':attempt['pid'],'no_resume':True}:raise RuntimeError('Old permanent lock differs')
    if attempt['torch']!=str(torch.__version__) or attempt['python']!=sys.version or attempt['device']!='mps':raise RuntimeError('Donor runtime differs')
    if inventory['files']['study/cf_schedule/epochs/epoch_10.pt']['sha256']!=PARTIAL_SHA or inventory['ranking_sha256']!=RANKING_SHA:
        raise RuntimeError('Pinned continuation boundary differs')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    lock_path=BASE/(IDENTITY+'.lock')
    lock_fd=os.open(lock_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.write(lock_fd,s.json_bytes(dict(identity=IDENTITY,pid=os.getpid(),no_resume=True)));os.fsync(lock_fd)
    fd=os.open(BASE,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
    owner=None;primary=None;secondary=[];started=time.monotonic();settings=s.Settings()
    tokens=[frozen,rt,it,at,lt,*proofs,*failures];donor=None
    try:
        owner=old.OwnedDirectory(OUTPUT)
        with old.runtime_limits(owner,seconds=SECONDS):
            owner.json('ATTEMPT.json',dict(identity=IDENTITY,failed_donor='step45_full_local_v1',pid=os.getpid(),
                started_unix=time.time(),sources=sources,review_sha256=s.sha(review_raw),resource=RESOURCE,
                power=power,torch=str(torch.__version__),python=sys.version,platform=platform.platform(),
                aggregate_cross_attempt=True,donor_execution_remains_failed=True,no_resume=True),settings)
            split_raw,t=old.read_bound(old.SPLIT,old.SPLIT_SHA);tokens.append(t);split=old.parsed(split_raw)
            manifest_raw,t=old.read_bound(old.CACHE_MANIFEST,old.CACHE_SHA);tokens.append(t);manifest=old.parsed(manifest_raw)
            ranking,rank_tokens,numeric_hashes=old.ranking_inputs(split);tokens+=rank_tokens
            rank_raw=s.json_bytes(ranking)
            if s.sha(rank_raw)!=RANKING_SHA:raise ValueError('Original sealed TRAIN ranking differs')
            seal=owner.write('ranking.json',rank_raw);tokens.append(seal)
            owner.json('RANKING_SEALED.json',dict(ranking_sha256=RANKING_SHA,numeric_inputs=numeric_hashes,
                validation_binary_files_opened=0,test_binary_files_opened=0),settings)
            groups,data_tokens=old.load_sealed_cases(split,manifest,old.CACHES,seal,settings);tokens+=data_tokens
            wr,wt=old.read_bound(old.W0,old.pilot.W0_SHA);tokens.append(wt)
            initial=torch.load(io.BytesIO(wr),map_location='cpu',weights_only=True)['model']
            donor=Donor(DONOR,inventory,groups['validation'])
            if donor.raw('ranking.json')!=rank_raw or donor.raw('study/ranking.json')!=rank_raw:raise ValueError('Donor ranking bytes differ')
            clones=materialize(donor,OUTPUT/'study',groups['validation'])
            provenance=owner.json('DONOR_PROVENANCE.json',dict(identity=IDENTITY,scientific_identity=s.IDENTITY,
                failed_donor='step45_full_local_v1',donor_inventory_sha256=INVENTORY_SHA,
                donor_failure_sha256=ROOT_FAILURE_SHA,donor_study_failure_sha256=STUDY_FAILURE_SHA,
                donor_attempt_sha256=s.sha(ar),donor_lock_sha256=s.sha(lr),donor_still_failed=True,
                cloned_files={n:t['sha256'] for n,t in clones.items()},independent_inodes=True,
                inherited_updates=23862,new_planned_updates=7566,partial_hashes_observed_after_stop=True),settings)
            tokens.append(provenance)
            owner.check();ensure_idle_power()
            if source_inventory()!=sources:raise RuntimeError('Source drift before completion')
            if old.free_bytes()<15*2**30:raise RuntimeError('Need15GiB after loading/materialization')
            completion.run_completion(groups['train'],groups['validation'],split,initial,old.rebind(seal),RANKING_SHA,
                OUTPUT/'study',settings=settings,device='mps',deadline=started+SECONDS)
            result=audit.audit(OUTPUT/'study',groups['train'],groups['validation'],split,initial,old.rebind(seal),RANKING_SHA,
                settings=settings,device='mps',deadline=started+SECONDS)
            donor.finish()
            for token in [*tokens,*clones.values()]:old.rebind(token)
            if source_inventory()!=sources:raise RuntimeError('Source drift during completion')
            owner.json('MAIN_AUDIT.json',result,settings)
            owner.json('COMPLETE_PENDING_INDEPENDENT_REVIEW.json',dict(identity=IDENTITY,
                status='CROSS_ATTEMPT_TRAINED_AND_MAIN_AUDITED_PENDING_REVIEW',full_study_accepted=False,
                old_execution_remains_failed=True,new_updates=7566,inherited_updates=23862,total_protocol_updates=31428,
                sources=sources,paid_usd=0,seconds=time.monotonic()-started),settings)
    except BaseException as exc:
        primary=exc
        if owner:
            try:owner.json('FAILED.json',dict(identity=IDENTITY,error=f'{type(exc).__name__}: {exc}',no_automatic_retry=True),settings)
            except BaseException as second:secondary.append(second)
    finally:
        if owner:
            try:owner.close()
            except BaseException as exc:secondary.append(exc)
        try:os.close(lock_fd)
        except BaseException as exc:secondary.append(exc)
    if primary and secondary:raise BaseExceptionGroup('Completion primary and cleanup failure',[primary,*secondary])
    if primary:raise primary
    if secondary:raise BaseExceptionGroup('Completion cleanup failure; pending marker is NOT acceptance',secondary)
    # Returned only after successful descriptor cleanup, retained as actual host
    # stdout evidence. Marker alone never constitutes independent acceptance.
    print(json.dumps(dict(identity=IDENTITY,host_cleanup_succeeded=True,independent_acceptance=False)),flush=True)


if __name__=='__main__':
    if len(sys.argv)!=1:raise SystemExit('No overrides supported')
    run_local()
