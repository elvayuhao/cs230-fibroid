"""Actual-byte metadata and new-v2 contract regressions; no provider or MRI."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from campaigns.elva_20261127 import dropout_production_contract_v2 as c
from tests import test_dropout_production_contract_v2 as own

REPO = Path(__file__).resolve().parents[1]


def args(tmp_path):
    (tmp_path / 'campaign').mkdir()
    (tmp_path / 'source').mkdir()
    item = own.review()
    return dict(review=item, source_files=item['source_files'],
                ledger=own.fitting_ledger(), ledger_raw=own.ledger_raw(),
                apps=[], campaign_root=tmp_path/'campaign',
                source_root=tmp_path/'source', proposal=own.proposal(), **own._bindings())


def test_actual_ledger_current_budget_and_full_failed_cost_preserved():
    ledger = own.fitting_ledger()
    before = c.budget_v4.canonical(ledger)
    assert c.check_ledger_bytes(own.ledger_raw(), ledger) == c.BASELINE_RAW_SHA
    assert c.check_budget_capacity(ledger) == pytest.approx(13.4)
    assert ledger['estimated_spent_usd'] == pytest.approx(131.63333333333333)
    assert ledger['reserved_usd'] == 0
    assert ledger['remaining_operating_usd'] == pytest.approx(58.36666666666667)
    assert ledger['buffer_usd'] == 10
    assert {k:len(ledger[k]) for k in c.BASELINE_COUNTS} == c.BASELINE_COUNTS
    failed = [r for r in ledger['entries'] if r['job']=='20261201_ordinary_dropout_v1']
    assert len(failed) == 1 and failed[0]['estimated_usd'] == c.RESERVE
    assert c.budget_v4.canonical(ledger) == before


@pytest.mark.parametrize('field', list(c.BASELINE_COUNTS))
@pytest.mark.parametrize('kind', ['remove', 'alter', 'append'])
def test_no_history_loss_change_or_extra_operation(field, kind):
    item = own.fitting_ledger()
    if kind == 'remove':
        item[field].pop()
    elif kind == 'alter':
        item[field][-1]['synthetic_mutation'] = True
    else:
        item[field].append(copy.deepcopy(item[field][-1]))
    before = repr(item)
    with pytest.raises((ValueError, RuntimeError)):
        c.check_budget_capacity(item)
    assert repr(item) == before


@pytest.mark.parametrize('raw', [None, b'', b'{}', 'not bytes'])
def test_raw_ledger_required(raw):
    with pytest.raises(ValueError):
        c.check_ledger_bytes(raw, own.fitting_ledger())


def test_raw_digest_and_decoded_identity_both_required():
    raw = own.ledger_raw()
    with pytest.raises(ValueError):
        c.check_ledger_bytes(raw + b' ', own.fitting_ledger())
    item = own.fitting_ledger()
    item['remaining_operating_usd'] += 1
    with pytest.raises(ValueError, match='disagree'):
        c.check_ledger_bytes(raw, item)


@pytest.mark.parametrize('cap', [100.,150.])
def test_old_authority_refused_not_projected(cap):
    item = own.fitting_ledger()
    item.update(authorized_total_usd=cap, operating_cap_usd=cap-10)
    before = repr(item)
    with pytest.raises((ValueError, RuntimeError)):
        c.check_budget_capacity(item)
    assert repr(item) == before


@pytest.mark.parametrize('output', [None, 0, 1, '', 'False', []])
def test_output_observation_must_be_boolean(output):
    with pytest.raises(ValueError, match='Boolean'):
        c.check_budget_capacity(own.fitting_ledger(), output_exists=output)


def test_worker_sole_new_reserve_preserves_complete_probe_prefix():
    item = own.sole_open_ledger()
    assert c.check_open_reservation(item)
    assert item['remaining_operating_usd'] == pytest.approx(13.4)
    for key,count in c.BASELINE_COUNTS.items():
        assert c._digest(item[key][:count]) == c.BASELINE_HASHES[key]
    item['reservations'][16]['purpose'] = 'changed after probe'
    with pytest.raises(ValueError, match='historical prefix'):
        c.check_open_reservation(item)


@pytest.mark.parametrize('field', ['entries','reservations'])
def test_worker_refuses_unrelated_post_baseline_history(field):
    item = own.sole_open_ledger()
    extra = {'job':'extra_synthetic', 'estimated_usd':0.}
    if field == 'reservations':
        extra = {'job':'extra_synthetic', 'open':False, 'reserved_usd':1., 'timeout_s':1}
    item[field].append(extra)
    c.budget_v4.refresh(item)
    with pytest.raises(ValueError, match='Exact current history'):
        c.check_open_reservation(item)


@pytest.mark.parametrize('field,value', [
    ('production_layout', {'results':'ordinary_dropout_v2/study/results'}),
    ('baseline_ledger_sha256', '0'*64), ('baseline_counts', {}),
    ('baseline_history_sha256',{}), ('budget_authorization_sha256','0'*64),
    ('budget_authority', {'total':150., 'operating':140., 'buffer':10.}),
    ('failed_v1_root_cause','GPU name'), ('probe_scope','training_approved'),
    ('runtime_gate_required_before_data',False),
])
def test_new_review_bindings_cannot_be_substituted(field,value):
    item = own.review()
    item[field] = value
    with pytest.raises(ValueError):
        c.check_review(item,item['source_files'],**own._bindings())


def test_exact_current_paths_and_immutable_base_sources():
    root = c.CANONICAL_RUNS/c.OUTPUT_RELATIVE
    assert c.JOB == '20261203_ordinary_dropout_v2'
    assert c.LAYOUT == dict(execution_root=str(root),
        runtime_gate=str(root/'runtime_gate'),study=str(root/'study'),results=str(root/'results'))
    assert len(c.FILES)==len(set(c.FILES))==27
    assert len(c.FROZEN_FILES)==23
    for rel,sha in c.FROZEN_FILES.items():
        assert hashlib.sha256((REPO/rel).read_bytes()).hexdigest()==sha
    for old in ('dropout_production_contract.py','dropout_production_worker.py',
                'modal_dropout.py','launch_dropout.py'):
        assert 'campaigns/elva_20261127/'+old not in c.FILES
    assert not any(Path(n).name.startswith('dropout_runtime_probe_') for n in c.FILES)
    assert 'campaigns/elva_20261127/audit_pilot.py' not in c.FILES  # separate packaging dependency
    assert {Path(rel).name for rel in c.FUTURE_SOURCES} == {
        'dropout_production_worker_v2.py', 'modal_dropout_v2.py', 'launch_dropout_v2.py'}
    item=own.review()
    item['source_files']['campaigns/elva_20261127/dropout_runtime_gate_v2.py']='0'*64
    with pytest.raises(ValueError,match='frozen'):
        c.check_review(item,item['source_files'],**own._bindings())


def test_actual_recovery_bytes_and_false_rootcause_claims():
    blobs={n:own.recovery_raw(n) for n in
           (c.FAILED_V1_REL,c.PROBE_OBSERVATION_REL,c.PROBE_ACCEPTANCE_REL)}
    for rel,raw in blobs.items():
        assert hashlib.sha256(raw).hexdigest()==c.PRIOR[rel]
    failed,observed,accepted=[json.loads(raw) for raw in blobs.values()]
    c.assert_recovery_metadata(failed,observed,accepted)
    for target,key,value in (
        (failed,'error','success'), (failed,'execution',c.NAME),
        (observed,'failed_v1_values_reconstructed',True),
        (observed,'training_performed',True), (observed,'synthetic_fixture',True),
        (observed,'launch_approval',True), (observed,'pixels_read',1),
        (observed,'optimizer_updates',1), (observed,'field_differences',{}),
        (accepted,'status','training_approved')):
        original=copy.deepcopy(target)
        target[key]=value
        with pytest.raises(ValueError):
            c.assert_recovery_metadata(failed,observed,accepted)
        target.clear();target.update(original)


@pytest.mark.parametrize('field', ['campaign_root','source_root','proposal','tests',
    'junit_sha','archive_sha','source_review_sha','ledger_raw'])
@pytest.mark.parametrize('mode', ['omit','none'])
def test_required_evidence_cannot_be_omitted(tmp_path,field,mode):
    kw=args(tmp_path)
    if mode=='omit':kw.pop(field)
    else:kw[field]=None
    with pytest.raises((ValueError,TypeError,RuntimeError)):
        c.validate(**kw)


def test_raw_drift_before_any_source_or_prior_access(tmp_path,monkeypatch):
    kw=args(tmp_path);kw['ledger_raw']+=b' '
    def forbidden(*a,**k):raise AssertionError('should not read source/evidence')
    monkeypatch.setattr(c,'check_prior',forbidden)
    monkeypatch.setattr(c,'verify_source_files',forbidden)
    with pytest.raises(ValueError,match='raw ledger'):
        c.validate(**kw)


def test_real_current_stage_refuses_missing_future_paths(tmp_path):
    stage=tmp_path/'stage';stage.mkdir()
    for rel in c.FILES:
        if rel in c.FUTURE_SOURCES:continue
        dest=stage/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((REPO/rel).read_bytes())
    item=own.review()
    item['source_files'].update({rel:hashlib.sha256((stage/rel).read_bytes()).hexdigest()
                                for rel in c.FILES if rel not in c.FUTURE_SOURCES})
    with pytest.raises(ValueError):
        c.verify_source_files(stage,item)


def test_actual_staged_scientific_import_forbids_all_modal_wandb(tmp_path):
    stage=tmp_path/'scientific_stage';stage.mkdir()
    for rel in (*c.FROZEN_FILES,'campaigns/elva_20261127/dropout_production_contract_v2.py',
                'campaigns/elva_20261127/audit_pilot.py'):
        dest=stage/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((REPO/rel).read_bytes())
    shutil.copytree(REPO/'fibroid',stage/'fibroid',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    code="""import importlib.abc, pathlib, sys
class NoProvider(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('modal','wandb'): raise AssertionError(fullname)
sys.meta_path.insert(0,NoProvider())
from campaigns.elva_20261127 import dropout_production_contract_v2 as c
root=pathlib.Path.cwd()
for mod in (c,c.runner,c.bounded,c.budget_v4,c.parent,c.p):
    assert pathlib.Path(mod.__file__).is_relative_to(root), mod.__file__
assert 'modal' not in sys.modules and 'wandb' not in sys.modules
assert c.NAME=='ordinary_dropout_v2' and len(c.FILES)==27
print('staged-scientific-NoProvider-PASS')
"""
    result=subprocess.run([sys.executable,'-B','-c',code],cwd=stage,
                          text=True,capture_output=True,timeout=40)
    assert result.returncode==0,result.stdout+result.stderr
    assert result.stdout.strip()=='staged-scientific-NoProvider-PASS'


def test_original_negative_test_names_and_unchanged_guards_retained():
    old=ast.parse((REPO/'tests/test_dropout_production_contract.py').read_text())
    new=ast.parse((REPO/'tests/test_dropout_production_contract_v2.py').read_text())
    oldnames={n.name for n in old.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')}
    newnames={n.name for n in new.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')}
    oldnames.remove('test_budget_authority_uses_v3_keeps_frozen_v2')
    assert oldnames <= newnames
    original=ast.parse((REPO/'campaigns/elva_20261127/dropout_production_contract.py').read_text())
    current=ast.parse(Path(c.__file__).read_text())
    a={n.name:ast.dump(n,include_attributes=False) for n in original.body if isinstance(n,ast.FunctionDef)}
    b={n.name:ast.dump(n,include_attributes=False) for n in current.body if isinstance(n,ast.FunctionDef)}
    for name in ('require','valid_hash','assert_smoke_metadata','check_resource_receipt',
                 'check_idle','output_identity_paths','output_identity_present','refuse_existing_output'):
        assert a[name]==b[name],name
    assert hashlib.sha256((REPO/'campaigns/elva_20261127/dropout_production_contract.py').read_bytes()).hexdigest() == '33c6f69356be8aa2308592ee03fede933074def75619494ec9f37a3c4db4ab24'


def stage_prior_metadata(tmp_path, monkeypatch):
    root=tmp_path/'prior';root.mkdir()
    hashes={}
    for rel in c.PRIOR:
        dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if rel in (c.FAILED_V1_REL,c.PROBE_OBSERVATION_REL,c.PROBE_ACCEPTANCE_REL):
            raw=own.recovery_raw(rel)
        elif rel==c.SMOKE_SUPERVISOR_REL:
            raw=(own.OUT/'dropout_smoke_v1_supervisor_review.json').read_bytes()
        elif rel==c.SMOKE_COMPLETE_REL:
            raw=(own.OUT/'remote/dropout_smoke_v1/SMOKE_COMPLETE.json').read_bytes()
        else:
            raw=('synthetic metadata fixture '+rel).encode()
        dest.write_bytes(raw);hashes[rel]=hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(c,'PRIOR',hashes)
    return root


@pytest.mark.parametrize('rel',[c.FAILED_V1_REL,c.PROBE_OBSERVATION_REL,c.PROBE_ACCEPTANCE_REL])
def test_parsed_provenance_is_same_actual_hashed_bytes(tmp_path,monkeypatch,rel):
    root=stage_prior_metadata(tmp_path,monkeypatch)
    target=root/rel;original=c.p.file_sha256;mutated=[]
    def mutate_after_hash(path):
        result=original(path)
        if Path(path)==target and not mutated:
            item=json.loads(target.read_bytes())
            item['unchecked_provenance_tampering']='must not return accepted original hash'
            target.write_text(json.dumps(item));mutated.append(True)
        return result
    monkeypatch.setattr(c.p,'file_sha256',mutate_after_hash)
    with pytest.raises(ValueError,match='evidence|Evidence|changed|binding'):
        c.check_prior(root)
    assert mutated==[True]


@pytest.mark.parametrize('phase',['read','parse','close'])
@pytest.mark.parametrize('kind',['file','directory','ancestor','symlink'])
def test_metadata_namespace_rebound_after_read_parse_and_cleanup(tmp_path,monkeypatch,phase,kind):
    root=stage_prior_metadata(tmp_path,monkeypatch)
    target=root/c.PROBE_OBSERVATION_REL;raw=target.read_bytes();changed=[]
    inode=(target.stat().st_dev,target.stat().st_ino)
    def change():
        if changed:return
        changed.append(True)
        if kind=='file':
            target.rename(target.with_suffix('.original'))
            target.write_bytes(raw)
        elif kind=='symlink':
            original=target.with_suffix('.original');target.rename(original)
            target.symlink_to(original)
        else:
            directory=target.parent if kind=='directory' else root
            directory.rename(directory.with_name(directory.name+'_original'))
            target.parent.mkdir(parents=True)
            target.write_bytes(raw)
    if phase=='read':
        real=c.os.read
        def read(fd,n):
            item=c.os.fstat(fd);result=real(fd,n)
            if (item.st_dev,item.st_ino)==inode:change()
            return result
        monkeypatch.setattr(c.os,'read',read)
    elif phase=='parse':
        real=c.json.loads
        def parse(value,*a,**k):
            result=real(value,*a,**k)
            if value==raw:change()
            return result
        monkeypatch.setattr(c.json,'loads',parse)
    else:
        real=c.os.close
        def close(fd):
            item=c.os.fstat(fd);result=real(fd)
            if (item.st_dev,item.st_ino)==inode:change()
            return result
        monkeypatch.setattr(c.os,'close',close)
    with pytest.raises(ValueError,match='binding|changed'):
        c._read_bound_evidence(root,c.PROBE_OBSERVATION_REL)
    assert changed==[True]


def test_metadata_read_failure_keeps_secondary_close_error(tmp_path,monkeypatch):
    root=stage_prior_metadata(tmp_path,monkeypatch)
    target=root/c.PROBE_OBSERVATION_REL
    inode=(target.stat().st_dev,target.stat().st_ino)
    real_read,real_close=c.os.read,c.os.close
    def read(fd,n):
        item=c.os.fstat(fd)
        if (item.st_dev,item.st_ino)==inode:raise OSError('primary metadata read failure')
        return real_read(fd,n)
    def close(fd):
        item=c.os.fstat(fd);real_close(fd)
        if (item.st_dev,item.st_ino)==inode:raise OSError('secondary metadata close failure')
    monkeypatch.setattr(c.os,'read',read);monkeypatch.setattr(c.os,'close',close)
    with pytest.raises(OSError,match='primary metadata read failure') as caught:
        c._read_bound_evidence(root,c.PROBE_OBSERVATION_REL)
    assert any('secondary metadata close failure' in n for n in caught.value.__notes__)


def test_metadata_imported_gate_helpers_never_measure_or_consume(tmp_path,monkeypatch):
    root=stage_prior_metadata(tmp_path,monkeypatch)
    def forbidden(*a,**k):raise AssertionError('runtime/data consumer invoked')
    monkeypatch.setattr(c.runtime_gate,'prepare_production_data_v2',forbidden)
    assert c.check_prior(root)['failed_v1_root_cause']=='UNKNOWN'
