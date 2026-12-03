"""Synthetic stage/review and inert transport ONLY; no live entry is executed."""
import base64
import copy
import gzip
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import xml.etree.ElementTree as ET

import pytest

from campaigns.elva_20261127 import budget200_execution as e
from tests.test_budget200_transport import InertRunner, PRIOR, AUTH, CANDIDATE

HISTORICAL_PROBE_ARCHIVE = e.OUT / 'runtime_probe_pre200_B1_B4_20261203T001500.tar.gz'
HISTORICAL_PROBE_SHA = 'b79cd0b9ce1e3625afe2dc61b61e80980277a532240f2a12cf6dab6e62b968a4'
HISTORICAL_PROBE_NAMES = frozenset(
    [e.PREFIX+'dropout_runtime_probe_'+part+'.py' for part in ('host','worker','wrapper')]
    + ['tests/test_dropout_runtime_probe_'+part+'.py' for part in ('host','worker','wrapper')])


def historical_probe_bytes(baseline, path=HISTORICAL_PROBE_ARCHIVE, *, expected_sha=HISTORICAL_PROBE_SHA):
    """Historical fixture data ONLY, never an execution guard or live path.

    The real staged fixture always uses the pinned defaults. Parser negatives
    supply explicitly synthetic archives/digests to reach structural checks.
    """
    path=Path(path)
    if any(p.is_symlink() for p in (path,*path.parents)):
        raise ValueError('Historical fixture archive alias')
    if not path.is_file() or path.stat().st_size>1024**2:
        raise ValueError('Missing/large historical fixture archive')
    raw=path.read_bytes()
    if len(raw)>1024**2 or e.b.digest(raw)!=expected_sha:
        raise ValueError('Historical fixture archive hash')
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as compressed:
        plain=compressed.read(1024**2+1)
    if len(plain)>1024**2:
        raise ValueError('Historical fixture expanded archive bound')
    found={}
    with tarfile.open(fileobj=io.BytesIO(plain),mode='r:') as archive:
        for member in archive:
            if (member.name not in HISTORICAL_PROBE_NAMES or member.name in found
                    or not member.isfile() or member.pax_headers
                    or not 0<member.size<=256*1024):
                raise ValueError('Historical fixture exact member/type closure')
            data=archive.extractfile(member).read(256*1024+1)
            if len(data)!=member.size or e.b.digest(data)!=baseline[member.name]:
                raise ValueError('Historical fixture baseline member hash')
            found[member.name]=data
        if archive.pax_headers or set(found)!=HISTORICAL_PROBE_NAMES:
            raise ValueError('Historical fixture incomplete member closure')
    return found


def fixture_source_bytes(name,baseline,historical):
    if name in historical:
        return historical[name]
    path=e.REPO/name
    if any(p.is_symlink() for p in (path,*path.parents)):
        raise ValueError('Historical fixture source alias')
    raw=path.read_bytes()
    if name in baseline and e.b.digest(raw)!=baseline[name]:
        raise ValueError('Unrelated historical fixture source drift: '+name)
    return raw


def write_json(path, value):
    path.write_bytes(e.m.encoded(value))
    return e.b.digest(path.read_bytes())


@pytest.fixture
def staged(tmp_path):
    # --basetemp MUST be a fresh own-campaign path, never default /tmp.
    assert tmp_path.is_relative_to(e.OUT)
    root = tmp_path / 'stage'
    out = root / e.PREFIX / 'run_outputs'
    out.mkdir(parents=True)
    baseline = json.loads((e.OUT / e.BASELINE).read_bytes())['files_after']
    historical=historical_probe_bytes(baseline)
    current_probe={n:(e.REPO/n).read_bytes() for n in HISTORICAL_PROBE_NAMES}
    names = set(baseline) | set(e.MEMBERS)
    for name in names:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(fixture_source_bytes(name,baseline,historical))
    for name in (e.PRIOR_PACKET, e.SOURCE_REVIEW, e.BASELINE):
        shutil.copyfile(e.OUT / name, out / name)
    files = {n: e.b.digest((root / n).read_bytes()) for n in e.MEMBERS}
    archive = out / 'synthetic_candidate.tar.gz'
    with tarfile.open(archive, 'w:gz', format=tarfile.USTAR_FORMAT) as tar:
        for name in e.MEMBERS:
            raw = (root / name).read_bytes()
            info = tarfile.TarInfo(name); info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    # Fixture evidence ONLY: append a synthetic case to the real prior report.
    # This is never a current real fullsuite report or production acceptance.
    xml = ET.fromstring((e.OUT / 'budget200_review_fullrepo_20261202T2348_tests.xml').read_bytes())
    ET.SubElement(xml, 'testcase', classname='tests.test_budget200_execution', name='synthetic_fixture_only')
    report = out / 'synthetic_fullsuite.xml'
    ET.ElementTree(xml).write(report)
    tests = dict(baseline)
    tests.update({n: files[n] for n in (e.OWN_SOURCE, e.OWN_TEST)})
    review = dict(schema='elva_budget200_execution_review_v1', status=e.REVIEW_STATUS,
        reviewer='/root/readonly_campaign_review', authority=e.b.AUTH_ID, files=files,
        baseline_sha256=e.BASELINE_SHA,
        archive=dict(path=str(archive.relative_to(root)), sha256=e.b.digest(archive.read_bytes())),
        full_repository_tests=dict(path=str(report.relative_to(root)),
            sha256=e.b.digest(report.read_bytes()), cases=len(list(xml.iter('testcase'))), files=tests))
    path = out / 'synthetic_external_review.json'
    write_json(path, review)
    try:
        yield root, path, review
    finally:
        assert all((e.REPO/n).read_bytes()==raw for n,raw in current_probe.items()), 'Current probe checkout changed'


def execute(staged, runner=None):
    root, path, _ = staged
    return e.simulate(path, e.b.digest(path.read_bytes()), root=root,
                      inert_runner=runner if runner is not None else InertRunner())


def journal(staged):
    return staged[0] / e.PREFIX / 'run_outputs' / e.EXECUTION


def test_full_inert_composition_has_durable_raw_receipts_and_separate_readback(staged):
    runner = InertRunner()
    result = execute(staged, runner)
    assert result['synthetic'] and result['provenance'] == 'synthetic_inert_adapters'
    assert result['receipt']['total'] == 200 and result['no_training']
    assert runner.files[e.m.LEDGER] == CANDIDATE
    records = sorted(journal(staged).glob('*_result.json'))
    requests = sorted(journal(staged).glob('*_request.json'))
    assert len(records) == len(requests) == len(runner.calls) == result['raw_transport_calls']
    assert len(runner.calls) <= e.MAX_CALLS
    for index, (record, request) in enumerate(zip(records, requests)):
        saved = json.loads(record.read_bytes())['result']
        value = saved['stdout']
        raw = base64.b64decode(value['bytes_base64'], validate=True)
        assert e.b.digest(raw) == value['sha256'] and len(raw) == value['length']
        inp = json.loads(request.read_bytes())['request']
        assert base64.b64decode(inp['payload']['bytes_base64']) == runner.calls[index][1]
    assert runner.uploads == [e.t.TARGETS[1], e.t.TARGETS[2], e.t.TARGETS[0]]
    assert json.loads((journal(staged) / 'verified.json').read_bytes()) == result
    assert runner.calls[-1][1] == e.t.request_bytes(dict(operation='read', path=e.t.TARGETS[2]))


@pytest.mark.parametrize('field,value', [('status', 'PREPARATION_ONLY'), ('reviewer', 'Main'),
    ('authority', 'other'), ('files', None), ('archive', None), ('full_repository_tests', None),
    ('baseline_sha256', '0'*64)])
def test_incomplete_or_unaccepted_review_before_claim_and_provider(staged, field, value):
    root, path, review = staged
    review[field] = value; write_json(path, review)
    runner = InertRunner()
    with pytest.raises(RuntimeError): execute(staged, runner)
    assert not runner.calls and not journal(staged).exists()


@pytest.mark.parametrize('name', [e.OWN_SOURCE, e.OWN_TEST, e.PREFIX+'budget_v4.py',
    e.PREFIX+'run_outputs/budget_authorization_200_20261202.json',
    e.PREFIX+'run_outputs/'+e.PRIOR_PACKET, e.PREFIX+'run_outputs/'+e.SOURCE_REVIEW,
    e.PREFIX+'run_outputs/'+e.BASELINE])
def test_drift_rejected_before_provider(staged, name):
    target = staged[0] / name
    target.write_bytes(target.read_bytes()+b' ')
    runner = InertRunner()
    with pytest.raises(RuntimeError): execute(staged, runner)
    assert not runner.calls and not journal(staged).exists()


@pytest.mark.parametrize('kind', ['failure', 'error', 'skipped', 'summary', 'count', 'no_own_case'])
def test_actual_junit_failure_or_missing_execution_rejected(staged, kind):
    root, path, review = staged
    report = root / review['full_repository_tests']['path']
    tree = ET.fromstring(report.read_bytes())
    if kind in ('failure', 'error', 'skipped'): ET.SubElement(next(tree.iter('testcase')), kind)
    elif kind == 'summary': next(tree.iter('testsuite')).set('failures', '1')
    elif kind == 'count': review['full_repository_tests']['cases'] += 1
    else:
        for item in tree.iter('testcase'):
            if item.get('classname') == 'tests.test_budget200_execution': item.set('classname', 'missing')
    ET.ElementTree(tree).write(report)
    review['full_repository_tests']['sha256'] = e.b.digest(report.read_bytes())
    write_json(path, review)
    runner = InertRunner()
    with pytest.raises(RuntimeError): execute(staged, runner)
    assert not runner.calls


@pytest.mark.parametrize('kind', ['extra', 'duplicate', 'directory', 'symlink', 'changed', 'missing'])
def test_archive_exact_closure(staged, kind):
    root, path, review = staged
    archive = root / review['archive']['path']
    with tarfile.open(archive, 'w:gz', format=tarfile.USTAR_FORMAT) as tar:
        for number, name in enumerate(e.MEMBERS):
            if kind == 'missing' and number == 0: continue
            raw = (root / name).read_bytes()
            info = tarfile.TarInfo(name); info.size = len(raw)
            if number == 0:
                if kind == 'symlink': info.type = tarfile.SYMTYPE; info.linkname = '/other'; info.size = 0
                elif kind == 'directory': info.type = tarfile.DIRTYPE; info.size = 0
                elif kind == 'changed': raw = b'changed'; info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        if kind in ('extra', 'duplicate'):
            info = tarfile.TarInfo('extra' if kind == 'extra' else e.MEMBERS[0]); info.size = 1
            tar.addfile(info, io.BytesIO(b'x'))
    review['archive']['sha256'] = e.b.digest(archive.read_bytes()); write_json(path, review)
    with pytest.raises(RuntimeError): execute(staged)
    assert not journal(staged).exists()


@pytest.mark.parametrize('kind', ['source', 'review', 'output_parent', 'dangling_attempt'])
def test_aliases_and_foreign_attempt_refused(staged, kind):
    root, path, _ = staged
    if kind == 'source':
        target=root/e.OWN_SOURCE; target.unlink(); target.symlink_to(e.REPO/e.OWN_SOURCE)
    elif kind == 'review':
        copy_path=path.with_suffix('.copy'); path.rename(copy_path); path.symlink_to(copy_path)
    elif kind == 'output_parent':
        out=path.parent; moved=out.with_name('moved'); out.rename(moved); out.symlink_to(moved)
    else: journal(staged).symlink_to(root/'absent')
    runner=InertRunner()
    with pytest.raises((RuntimeError, FileExistsError)): execute(staged,runner)
    assert not runner.calls


def test_duplicate_execution_no_provider_and_no_overwrite(staged):
    execute(staged)
    before=(journal(staged)/'claim.json').read_bytes()
    runner=InertRunner()
    with pytest.raises(FileExistsError): execute(staged,runner)
    assert not runner.calls and (journal(staged)/'claim.json').read_bytes()==before


def test_request_persistence_failure_is_zero_dispatch(staged,monkeypatch):
    original=e.Journal.save
    def save(self,name,raw):
        if name.endswith('_request.json'): raise OSError('request persist')
        return original(self,name,raw)
    monkeypatch.setattr(e.Journal,'save',save)
    runner=InertRunner()
    with pytest.raises(OSError,match='request persist'): execute(staged,runner)
    assert not runner.calls and (journal(staged)/'failure.json').exists()


def test_result_persistence_failure_blocks_later_calls(staged,monkeypatch):
    original=e.Journal.save
    def save(self,name,raw):
        if name.endswith('_result.json'): raise OSError('result persist')
        return original(self,name,raw)
    monkeypatch.setattr(e.Journal,'save',save)
    runner=InertRunner()
    with pytest.raises(OSError,match='result persist'): execute(staged,runner)
    assert len(runner.calls)==1 and not runner.uploads
    assert (journal(staged)/'001_request.json').exists()


def test_primary_and_secondary_failures_retained_no_retry(staged,monkeypatch):
    class Fail(InertRunner):
        def run(self,*args,**kwargs):
            self.calls.append(args); raise TimeoutError('primary')
    original=e.Journal.save
    def save(self,name,raw):
        if name.endswith('_error.json') or name=='failure.json': raise OSError('secondary')
        return original(self,name,raw)
    monkeypatch.setattr(e.Journal,'save',save)
    runner=Fail()
    with pytest.raises(TimeoutError,match='primary') as caught: execute(staged,runner)
    assert len(runner.calls)==1 and len(caught.value.__notes__)==2
    assert (journal(staged)/'001_request.json').exists()


def test_uncertain_upload_keeps_claim_and_observed_bytes_no_retry(staged):
    runner=InertRunner(); runner.fail='after_write'
    with pytest.raises(TimeoutError): execute(staged,runner)
    assert runner.files[e.m.LEDGER]==CANDIDATE and runner.uploads.count(e.m.LEDGER)==1
    failure=json.loads((journal(staged)/'failure.json').read_bytes())
    assert failure['possible_remote_mutation'] and not failure['verified']
    assert list(journal(staged).glob('*_error.json'))
    with pytest.raises(FileExistsError): execute(staged,InertRunner())


def test_final_separate_readback_detects_drift(staged):
    class Drift(InertRunner):
        def run(self,argv,payload,**kwargs):
            result=super().run(argv,payload,**kwargs)
            if argv==e.t.sdk_command() and json.loads(payload).get('operation')=='observe' and e.m.LEDGER in self.uploads:
                self.files[e.m.LEDGER]=PRIOR
            return result
    runner=Drift()
    with pytest.raises(RuntimeError,match='Independent exact'): execute(staged,runner)
    assert not (journal(staged)/'verified.json').exists()
    assert (journal(staged)/e.m.DIRECTORY/'receipt.json').exists()


def test_source_change_between_calls_blocks_next_dispatch(staged):
    class Drift(InertRunner):
        def run(self,*args,**kwargs):
            result=super().run(*args,**kwargs)
            target=staged[0]/e.OWN_SOURCE; target.write_bytes(target.read_bytes()+b' ')
            return result
    runner=Drift()
    with pytest.raises(RuntimeError,match='drift'): execute(staged,runner)
    assert len(runner.calls)==1


def test_parent_fsync_before_any_provider(staged,monkeypatch):
    original=e.os.fsync; events=[]
    def fsync(fd): events.append('fsync'); return original(fd)
    monkeypatch.setattr(e.os,'fsync',fsync)
    class Check(InertRunner):
        def run(self,*args,**kwargs):
            assert len(events)>=5
            assert (journal(staged)/'claim.json').exists()
            assert list(journal(staged).glob('*_request.json'))
            return super().run(*args,**kwargs)
    execute(staged,Check())


@pytest.mark.parametrize('kind', ['claim_changed', 'claim_removed', 'claim_replaced', 'request_symlink', 'result_changed'])
def test_prior_owned_receipts_must_remain_actual_bytes(staged, kind):
    class Tamper(InertRunner):
        def run(self,*args,**kwargs):
            result=super().run(*args,**kwargs)
            directory=journal(staged)
            if kind=='claim_changed': (directory/'claim.json').write_bytes(b'foreign')
            elif kind=='claim_removed': (directory/'claim.json').unlink()
            elif kind=='claim_replaced':
                target=directory/'claim.json'; raw=target.read_bytes()
                target.rename(directory/'old_claim.txt'); target.write_bytes(raw)
            elif kind=='request_symlink':
                target=next(directory.glob('*_request.json'))
                elsewhere=directory/'foreign.txt'; elsewhere.write_bytes(target.read_bytes())
                target.unlink(); target.symlink_to(elsewhere)
            elif len(self.calls)==2:
                next(directory.glob('*_result.json')).write_bytes(b'foreign')
            return result
    runner=Tamper()
    with pytest.raises(RuntimeError,match='receipt|Journal'): execute(staged,runner)
    assert len(runner.calls)==(2 if kind=='result_changed' else 1)
    assert not runner.uploads


def test_parent_fsync_failure_retains_claim_directory_no_provider(staged,monkeypatch):
    def fail(_): raise OSError('parent fsync')
    monkeypatch.setattr(e.os,'fsync',fail)
    runner=InertRunner()
    with pytest.raises(OSError,match='parent fsync'): execute(staged,runner)
    assert journal(staged).is_dir() and not runner.calls


def test_write_fsync_error_retains_secondary_close_error(tmp_path,monkeypatch):
    j=e.Journal(tmp_path,'synthetic_inert_adapters','0'*64)
    original_close=e.os.close
    calls=[]
    primary_started=[]
    def close(fd):
        original_close(fd); calls.append(fd)
        if primary_started and len(primary_started)==1:
            primary_started.append('closed'); raise OSError('secondary close')
    def fsync(_):
        primary_started.append('fsync'); raise RuntimeError('primary fsync')
    monkeypatch.setattr(e.os,'close',close)
    monkeypatch.setattr(e.os,'fsync',fsync)
    try:
        with pytest.raises(RuntimeError,match='primary fsync') as caught:
            j.save('001_request.json',b'{}')
        assert any('close' in n for n in caught.value.__notes__)
    finally: j.close()


def test_simulation_refuses_native_runner(staged):
    with pytest.raises(RuntimeError,match='Native runner'):
        execute(staged,e.t.NativeRunner())
    assert not journal(staged).exists()


def test_live_entry_missing_review_never_constructs_native(tmp_path,monkeypatch):
    def forbidden(): raise AssertionError('No real runner')
    monkeypatch.setattr(e.t,'NativeRunner',forbidden)
    with pytest.raises((RuntimeError,FileNotFoundError)):
        e.live_entry(tmp_path/'missing.json','0'*64)


def test_fresh_import_rejects_all_modal_modules():
    code='''import sys,importlib.abc
class NoModal(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name=="modal" or name.startswith("modal."): raise AssertionError("SDK forbidden")
sys.meta_path.insert(0,NoModal())
sys.path.insert(0,"/Users/elvayu/cs230-fibroid-elva")
from campaigns.elva_20261127 import budget200_execution
assert not any(k=="modal" or k.startswith("modal.") for k in sys.modules)
print("offline import passed")
'''
    result=subprocess.run([str(e.t.PYTHON),'-I','-B','-c',code],capture_output=True,timeout=10)
    assert result.returncode==0 and result.stdout==b'offline import passed\n'


def test_archived_probe_fixture_is_historical_not_current_checkout(staged):
    baseline=json.loads((e.OUT/e.BASELINE).read_bytes())['files_after']
    history=historical_probe_bytes(baseline)
    assert set(history)==HISTORICAL_PROBE_NAMES
    for name,raw in history.items():
        assert e.b.digest(raw)==baseline[name]
        assert (staged[0]/name).read_bytes()==raw
        assert (e.REPO/name).read_bytes()!=raw
    e.validate(staged[1],e.b.digest(staged[1].read_bytes()),root=staged[0])
    assert not journal(staged).exists()


@pytest.mark.parametrize('name',sorted(HISTORICAL_PROBE_NAMES))
def test_staged_historical_probe_drift_still_blocks_before_any_call(staged,name):
    target=staged[0]/name;target.write_bytes(target.read_bytes()+b'changed')
    runner=InertRunner()
    with pytest.raises(RuntimeError,match='Test-bound source drift'):
        execute(staged,runner)
    assert runner.calls==[] and not journal(staged).exists()


@pytest.mark.parametrize('kind',['missing_file','corrupt','symlink','dangling','ancestor_alias'])
def test_historical_fixture_archive_path_and_actual_digest_refused(tmp_path,kind):
    baseline=json.loads((e.OUT/e.BASELINE).read_bytes())['files_after']
    path=tmp_path/'fixture.tar.gz'
    if kind=='corrupt': path.write_bytes(HISTORICAL_PROBE_ARCHIVE.read_bytes()+b'changed')
    elif kind in ('symlink','dangling'):
        path.symlink_to(HISTORICAL_PROBE_ARCHIVE if kind=='symlink' else tmp_path/'absent')
    elif kind=='ancestor_alias':
        target=tmp_path/'real';target.mkdir();(target/'fixture.tar.gz').write_bytes(HISTORICAL_PROBE_ARCHIVE.read_bytes())
        alias=tmp_path/'alias';alias.symlink_to(target);path=alias/'fixture.tar.gz'
    with pytest.raises(ValueError,match='Historical|historical'):
        historical_probe_bytes(baseline,path)


@pytest.mark.parametrize('kind',['missing','extra','duplicate','changed','directory','symlink','hardlink','pax','traversal'])
def test_historical_fixture_exact_six_member_bytes_and_types(tmp_path,kind):
    baseline=json.loads((e.OUT/e.BASELINE).read_bytes())['files_after']
    history=historical_probe_bytes(baseline);path=tmp_path/'synthetic_parser_only.tar.gz'
    with tarfile.open(path,'w:gz',format=tarfile.PAX_FORMAT if kind=='pax' else tarfile.USTAR_FORMAT) as archive:
        for i,(name,data) in enumerate(sorted(history.items())):
            if i==0 and kind=='missing': continue
            member=tarfile.TarInfo('../outside.py' if i==0 and kind=='traversal' else name)
            if i==0:
                if kind=='changed': data=b'changed'
                elif kind=='directory': member.type=tarfile.DIRTYPE;data=b''
                elif kind in ('symlink','hardlink'):
                    member.type=tarfile.SYMTYPE if kind=='symlink' else tarfile.LNKTYPE
                    member.linkname='/foreign';data=b''
                elif kind=='pax': member.pax_headers={'comment':'unexpected metadata'}
            member.size=len(data);archive.addfile(member,io.BytesIO(data))
        if kind in ('extra','duplicate'):
            name='extra.py' if kind=='extra' else sorted(history)[0]
            member=tarfile.TarInfo(name);data=history.get(name,b'extra')
            member.size=len(data);archive.addfile(member,io.BytesIO(data))
    with pytest.raises(ValueError,match='Historical fixture'):
        historical_probe_bytes(baseline,path,expected_sha=e.b.digest(path.read_bytes()))


def test_unrelated_current_baseline_drift_is_not_replaced_from_history(tmp_path,monkeypatch):
    baseline=json.loads((e.OUT/e.BASELINE).read_bytes())['files_after']
    historical=historical_probe_bytes(baseline);name=e.PREFIX+'budget_v4.py'
    target=tmp_path/name;target.parent.mkdir(parents=True);target.write_bytes(b'foreign bytes')
    monkeypatch.setattr(e,'REPO',tmp_path)
    with pytest.raises(ValueError,match='Unrelated historical fixture source drift'):
        fixture_source_bytes(name,baseline,historical)
