"""Offline v2 preparation against real source/metadata; no SDK/network/pixels."""
import ast
import copy
import gzip
import hashlib
import io
import json
import os
import shutil
import tarfile
from pathlib import Path

import pytest

from campaigns.elva_20261127 import launch_dropout_v2 as m
from tests.test_dropout_production_contract_v2 import ledger_raw

REPO = Path(__file__).absolute().parents[1]


@pytest.fixture
def inputs():
    return m.collect_inputs(REPO, REPO)


@pytest.fixture
def prepared(tmp_path):
    return m.prepare_offline(destination=tmp_path/'preparation')


def test_actual_roundtrip_is_only_preparation(prepared, inputs):
    root=Path(prepared['destination']);stage=root/'stage'
    manifest=json.loads((root/'PREPARATION_ONLY.json').read_bytes())
    assert manifest==m.preparation_manifest(inputs,prepared['archive_sha256'])
    assert prepared['launch_approval'] is prepared['paid_submission'] is False
    assert manifest['budget']['settled']==pytest.approx(131.63333333333333)
    assert manifest['budget']['remaining_operating']==pytest.approx(58.36666666666667)
    assert manifest['budget']['ledger_sha256']==m.c.BASELINE_RAW_SHA
    assert manifest['budget']['new_live_observation'] is False
    assert len(manifest['source_files'])==27 and len(manifest['packaging_source_files'])==29
    for name, digest in m.EVIDENCE_SHA.items():
        assert m.sha((stage/m.LOCAL_EVIDENCE_REL/name).read_bytes())==digest
    raw=(root/'source.tar.gz').read_bytes()
    assert raw[4:8]==b'\0'*4 and m.inspect_archive(raw,inputs['payloads'])==prepared['archive_sha256']
    assert raw==m.archive_bytes(inputs['payloads'])
    assert (stage/'fibroid/__init__.py').read_bytes()==b''
    assert set(p.name for p in root.iterdir())=={'stage','source.tar.gz','PREPARATION_ONLY.json'}


def test_existing_artifact_identity_never_reused(prepared):
    root=Path(prepared['destination']);before=(root/'PREPARATION_ONLY.json').read_bytes()
    with pytest.raises(ValueError):m.prepare_offline(destination=root)
    assert (root/'PREPARATION_ONLY.json').read_bytes()==before


@pytest.mark.parametrize('kind',['directory','file','dangling','ancestor'])
def test_existing_or_alias_destination_is_refused(tmp_path,kind):
    target=tmp_path/'dest'
    if kind=='directory':target.mkdir()
    elif kind=='file':target.write_bytes(b'preserve')
    elif kind=='dangling':target.symlink_to(tmp_path/'missing')
    else:
        real=tmp_path/'real';real.mkdir();target.symlink_to(real,target_is_directory=True);target=target/'nested'
    with pytest.raises((ValueError,OSError)):m.prepare_offline(destination=target)
    if kind=='file':assert target.read_bytes()==b'preserve'
    if kind=='ancestor':assert list(real.iterdir())==[]


@pytest.mark.parametrize('target',['checkout','evidence'])
def test_input_ancestor_alias_never_followed(tmp_path,target):
    alias=tmp_path/'alias';alias.symlink_to(REPO,target_is_directory=True)
    with pytest.raises((ValueError,OSError)):
        m.prepare_offline(destination=tmp_path/'out',**{target+'_root':alias})
    assert not (tmp_path/'out').exists()


def test_bounds_refuse_before_creating_destination(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'MAX_STAGE_BYTES',1)
    with pytest.raises(ValueError,match='bound'):m.prepare_offline(destination=tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_disk_floor_is_not_a_skip_option(tmp_path,monkeypatch):
    monkeypatch.setattr(m.shutil,'disk_usage',lambda p:shutil._ntuple_diskusage(10**10,10**10,1024))
    with pytest.raises(ValueError,match='5GiB'):m.prepare_offline(destination=tmp_path/'out')
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('fault',['missing','extra','changed','nested','file_alias','directory_alias','dangling'])
def test_actual_stage_exact_namespace(prepared,inputs,fault,tmp_path):
    stage=Path(prepared['stage']);victim=stage/m.pkg.LAUNCHER_REL
    if fault=='missing':victim.unlink()
    elif fault=='extra':(stage/'extra.txt').write_bytes(b'new')
    elif fault=='changed':victim.write_bytes(b'changed')
    elif fault=='nested':(stage/'empty_extra').mkdir()
    elif fault=='directory_alias':
        original=stage/'fibroid';moved=tmp_path/'oldfibroid';original.rename(moved);original.symlink_to(moved,target_is_directory=True)
    else:
        raw=victim.read_bytes();victim.unlink();other=tmp_path/'foreign'
        if fault=='file_alias':other.write_bytes(raw)
        victim.symlink_to(other)
    with pytest.raises((ValueError,OSError)):m.snapshot_stage(stage,inputs['payloads'])


@pytest.mark.parametrize('fault',['missing_file','missing_dir','duplicate_file','duplicate_dir','extra_file',
    'extra_dir','traversal','absolute','dot','double_slash','symlink','hardlink','fifo','payload','size'])
def test_archive_all_members_are_checked(inputs,fault):
    raw=m.archive_bytes(inputs['payloads']);buf=io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as src,tarfile.open(fileobj=buf,mode='w') as dst:
        members=src.getmembers();files=[x for x in members if x.isreg()];dirs=[x for x in members if x.isdir()]
        for item in members:
            if fault=='missing_file' and item==files[0]:continue
            if fault=='missing_dir' and item==dirs[0]:continue
            payload=src.extractfile(item).read() if item.isreg() else None
            if item==files[0] and fault=='payload':payload=b'x'*len(payload)
            if item==files[0] and fault=='size':
                item=copy.copy(item);payload+=b'x';item.size=len(payload)
            dst.addfile(item,io.BytesIO(payload) if payload is not None else None)
        if fault in ('duplicate_file','duplicate_dir'):
            item=files[0] if fault=='duplicate_file' else dirs[0]
            dst.addfile(item,src.extractfile(item) if item.isreg() else None)
        elif fault in ('extra_file','extra_dir','traversal','absolute','dot','double_slash','symlink','hardlink','fifo'):
            name={'traversal':'../escape','absolute':'/escape','dot':'./extra','double_slash':'bad//extra'}.get(fault,'extra')
            item=tarfile.TarInfo(name)
            item.type={'extra_dir':tarfile.DIRTYPE,'symlink':tarfile.SYMTYPE,'hardlink':tarfile.LNKTYPE,'fifo':tarfile.FIFOTYPE}.get(fault,tarfile.REGTYPE)
            item.linkname='/outside';dst.addfile(item,io.BytesIO(b'') if item.isreg() else None)
    with pytest.raises((ValueError,OSError,tarfile.TarError)):
        m.inspect_archive(gzip.compress(buf.getvalue(),mtime=0),inputs['payloads'])


def xml_bytes(fault=None):
    case='<testcase classname="tests.test_launch_dropout_v2" name="synthetic_0" />'
    if fault in ('failure','error','skipped'):case=case.replace(' />','><'+fault+'/></testcase>')
    if fault=='duplicate':case+=case
    count=2 if fault=='duplicate' else 1
    if fault=='missing':case=''
    return f'<testsuites><testsuite tests="{count}" failures="0" errors="0" skipped="0">{case}</testsuite></testsuites>'.encode()


@pytest.mark.parametrize('fault',['failure','error','skipped','missing','duplicate'])
def test_actual_junit_cases_not_header_echo(fault):
    with pytest.raises(ValueError):m.inspect_junit(xml_bytes(fault))


def test_junit_is_parsed_from_given_bytes():
    assert m.inspect_junit(xml_bytes())==1
    with pytest.raises(ValueError):m.inspect_junit(b'<!DOCTYPE doc><testsuites/>')


def supplied(tmp_path,prepared):
    junit=tmp_path/'synthetic.xml';junit.write_bytes(xml_bytes())
    test_root=tmp_path/'synthetic_tests';test_root.mkdir();(test_root/'test_launch_dropout_v2.py').write_bytes(b'# synthetic local evidence only\n')
    full=json.loads((Path(prepared['destination'])/'PREPARATION_ONLY.json').read_bytes())['packaging_source_files']
    note=dict(status='supplied_test_subset_binding_note',execution=m.c.NAME,suite_scope='supplied_test_subset',
        test_collection_root='supplied_test_subset',
        test_source_files={'test_launch_dropout_v2.py':m.sha((test_root/'test_launch_dropout_v2.py').read_bytes())},
        packaging_source_files=full,test_report_sha256=m.sha(junit.read_bytes()),tests_passed=1,
        immutable_archive_sha256=prepared['archive_sha256'],launch_approval=False,
        full_repository_verified=False)
    review=tmp_path/'synthetic_review.json';review.write_bytes(m.encoded(note));campaign=tmp_path/'campaign';campaign.mkdir()
    raw=ledger_raw();freshness=dict(observed_unix=999.,apps=[],ledger_sha256=m.sha(raw),source_root=str(REPO),campaign_root=str(campaign))
    return dict(archive_path=Path(prepared['destination'])/'source.tar.gz',junit_path=junit,
        source_review_path=review,source_review_sha256=m.sha(review.read_bytes()),source_root=REPO,
        test_root=test_root,apps=[],ledger_raw=raw,freshness=freshness,now_unix=1000.,campaign_root=campaign)


def test_consistent_supplied_synthetic_facts_never_live_or_paid(tmp_path,prepared):
    kw=supplied(tmp_path,prepared);result=m.verify_supplied_facts(**kw)
    assert result['status']=='supplied_evidence_consistent_LOCAL_ONLY'
    assert result['full_repository_verified'] is False
    assert result['independent_review_claimed'] is False
    assert all(result[k] is False for k in ['writes','ledger_writes','paid_submission','launch_approval','live_observations_performed'])
    note=json.loads(kw['source_review_path'].read_bytes())
    assert note['suite_scope']=='supplied_test_subset'
    assert note['test_collection_root']=='supplied_test_subset'
    assert note['full_repository_verified'] is False


def test_one_file_one_case_self_labeled_full_repository_tests_is_rejected(tmp_path,prepared):
    """One synthetic test file + one case cannot claim full_repository_tests."""
    kw=supplied(tmp_path,prepared)
    note=json.loads(kw['source_review_path'].read_bytes())
    assert note['suite_scope']=='supplied_test_subset' and note['tests_passed']==1
    assert len(note['test_source_files'])==1
    note['suite_scope']='full_repository_tests'
    note['test_collection_root']='tests'
    note['status']='independent_source_review_passed'
    note.pop('full_repository_verified',None)
    kw['source_review_path'].write_bytes(m.encoded(note))
    kw['source_review_sha256']=m.sha(kw['source_review_path'].read_bytes())
    with pytest.raises(ValueError,match='full_repository_tests|subset|suite_scope'):
        m.verify_supplied_facts(**kw)


@pytest.mark.parametrize('fault',['stale','future','none','nan','missing','apps','active','ledger','source','output','review','junit','test_source'])
def test_supplied_fact_binding_and_identity_fail_closed(tmp_path,prepared,fault):
    kw=supplied(tmp_path,prepared)
    if fault=='stale':kw['freshness']['observed_unix']=-10000
    elif fault=='future':kw['freshness']['observed_unix']=1001
    elif fault=='none':kw['freshness']=None
    elif fault=='nan':kw['now_unix']=float('nan')
    elif fault=='missing':kw['freshness'].pop('ledger_sha256')
    elif fault=='apps':kw['apps']=None
    elif fault=='active':kw['apps']=[{'state':'running','tasks':1}];kw['freshness']['apps']=kw['apps']
    elif fault=='ledger':kw['ledger_raw']=b'{}'
    elif fault=='source':kw['freshness']['source_root']='foreign'
    elif fault=='output':(kw['campaign_root']/m.c.NAME).symlink_to(tmp_path/'absent')
    elif fault=='review':kw['source_review_path'].write_bytes(b'{}')
    elif fault=='junit':kw['junit_path'].write_bytes(xml_bytes('failure'))
    else:(kw['test_root']/'test_launch_dropout_v2.py').write_bytes(b'changed')
    with pytest.raises((ValueError,RuntimeError,OSError)):m.verify_supplied_facts(**kw)


def test_no_live_capabilities_or_vacuous_assertions():
    source=Path(m.__file__).read_text();tree=ast.parse(source)
    assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and ('modal' in ast.unparse(n) or 'subprocess' in ast.unparse(n)) for n in ast.walk(tree))
    assert all(not hasattr(m,name) for name in ['main','submit','spawn','experiment','load_sdk'])
    for node in ast.walk(ast.parse(Path(__file__).read_text())):
        if isinstance(node,ast.Assert):
            assert not (isinstance(node.test,ast.BoolOp) and isinstance(node.test.op,ast.Or)
                and any(isinstance(v,ast.Constant) and v.value is True for v in node.test.values))
