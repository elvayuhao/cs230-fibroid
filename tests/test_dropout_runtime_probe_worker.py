"""New metadata worker local tests. All mounts/ownership are synthetic."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from campaigns.elva_20261127 import budget_v4
from campaigns.elva_20261127 import dropout_runtime_probe_package as package
from campaigns.elva_20261127 import dropout_runtime_probe_worker as w


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


@pytest.fixture
def fixed(tmp_path):
    """Actual source bytes, saved historical ledger prefix, fake new reservation."""
    stage = tmp_path / 'source'
    values = package.snapshot(package.REPO)
    for name in [*w.FIXED_EXTRA, w.WORKER_REL]:
        values[name] = (package.REPO / name).read_bytes()
    for name, raw in values.items():
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    archive = package.archive_bytes(values)
    review = dict(schema='dropout_metadata_probe_review_v1', execution=w.NAME, job=w.JOB,
        resources=copy.deepcopy(w.RESOURCES), reservation_max_usd=w.RESERVE,
        baseline_ledger_sha256=w.BASELINE_LEDGER_SHA, failed_v1_record_sha256=w.FAILED_RECORD_SHA,
        scope='new_runtime_metadata_only_no_v1_reconstruction',
        source_files={n: w.sha(raw) for n, raw in values.items()},
        source_archive_sha256=w.sha(archive), full_test_report_sha256='1'*64,
        tests_passed=1, source_review_sha256='2'*64)  # synthetic evidence, never a launch review
    review_raw = encoded(review); review_sha = w.sha(review_raw)
    baseline = (package.OUTPUTS / '20261202_user_total_200_execution/20261202_user_total_200_amendment/candidate.json').read_bytes()
    assert w.sha(baseline) == w.BASELINE_LEDGER_SHA
    ledger = json.loads(baseline)
    attempt = 'a' * 32
    ledger['reservations'].append(dict(job=w.JOB, open=True, reserved_usd=1.0,
        timeout_s=900, created_unix=1.0, purpose='metadata_only_no_pixels_no_training',
        attempt_id=attempt, review_sha256=review_sha))
    budget_v4.refresh(ledger)
    ledger_raw = encoded(ledger); ledger_sha = w.sha(ledger_raw)
    ledger_path = tmp_path / 'synthetic_ledger.json'; ledger_path.write_bytes(ledger_raw)
    own = tmp_path / 'synthetic_own'; own.mkdir()
    (own / 'review.json').write_bytes(review_raw)
    (own / 'source.tar.gz').write_bytes(archive)
    (own / 'CLAIM.json').write_bytes(encoded(dict(schema='metadata_probe_owned_claim_v1',
        execution=w.NAME, job=w.JOB, attempt_id=attempt, review_sha256=review_sha,
        acquired_ledger_sha256=ledger_sha)))
    return dict(stage=stage, values=values, archive=archive, review=review, review_raw=review_raw,
                review_sha=review_sha, ledger=ledger, ledger_raw=ledger_raw, ledger_sha=ledger_sha,
                ledger_path=ledger_path, own=own, attempt=attempt)


def test_real_sources_archive_and_owned_prefix(fixed, monkeypatch):
    monkeypatch.setattr(w, 'SOURCE_ROOT', fixed['stage'])
    monkeypatch.setattr(w, '__file__', str(fixed['stage'] / w.WORKER_REL))
    review = w.verify_review(fixed['review_raw'], fixed['review_sha'])
    values = w.verify_sources(review)
    assert len(values) == 49 and values == fixed['values']
    w.verify_archive(fixed['archive'], review, values)
    ledger = w.verify_reservation(fixed['ledger_raw'], fixed['ledger_sha'],
                                 fixed['attempt'], fixed['review_sha'], budget_v4)
    assert ledger['estimated_spent_usd'] == pytest.approx(130.63333333333333)
    assert ledger['reserved_usd'] == 1
    assert ledger['remaining_operating_usd'] == pytest.approx(58.366666666666674)
    assert len(ledger['authorization_amendments']) == 3
    assert fixed['ledger_path'].read_bytes() == fixed['ledger_raw']


@pytest.mark.parametrize('kind', ['identity', 'timeout', 'gpu', 'reserve_bool', 'missing_evidence',
                                 'bad_count', 'extra_field', 'wrong_sha'])
def test_bad_review_refused(fixed, kind):
    obj = copy.deepcopy(fixed['review'])
    if kind == 'identity': obj['execution'] = 'ordinary_dropout_v1'
    elif kind == 'timeout': obj['resources']['timeout_seconds'] = 79740
    elif kind == 'gpu': obj['resources']['gpu'] = 'A100'
    elif kind == 'reserve_bool': obj['reservation_max_usd'] = True
    elif kind == 'missing_evidence': obj['source_review_sha256'] = None
    elif kind == 'bad_count': obj['tests_passed'] = True
    elif kind == 'extra_field': obj['skip_guards'] = True
    raw = encoded(obj)
    expected = '0'*64 if kind == 'wrong_sha' else w.sha(raw)
    with pytest.raises(ValueError): w.verify_review(raw, expected)


@pytest.mark.parametrize('kind', ['extra', 'missing', 'changed', 'symlink', 'directory'])
def test_bad_staged_source_refused(fixed, monkeypatch, tmp_path, kind):
    monkeypatch.setattr(w, 'SOURCE_ROOT', fixed['stage'])
    monkeypatch.setattr(w, '__file__', str(fixed['stage'] / w.WORKER_REL))
    path = fixed['stage'] / 'campaigns/elva_20261127/audit_pilot.py'
    if kind == 'extra': (fixed['stage'] / 'unreviewed.py').write_text('x=1')
    elif kind == 'missing': path.rename(tmp_path / 'retained.py')
    elif kind == 'changed': path.write_bytes(path.read_bytes() + b'\n# changed\n')
    elif kind == 'symlink':
        saved = tmp_path / 'retained.py'; path.rename(saved); path.symlink_to(saved)
    else: (fixed['stage'] / 'unreviewed_empty_directory').mkdir()
    with pytest.raises(ValueError): w.verify_sources(fixed['review'])


@pytest.mark.parametrize('kind', ['foreign_owner', 'other_open', 'closed', 'wrong_amount',
    'wrong_timeout', 'changed_history', 'changed_review', 'bad_summary', 'raw_sha'])
def test_bad_reservation_refused(fixed, kind):
    obj = copy.deepcopy(fixed['ledger']); row = obj['reservations'][-1]
    if kind == 'foreign_owner': row['attempt_id'] = 'b'*32
    elif kind == 'other_open': obj['reservations'].append({**row, 'job': 'foreign'})
    elif kind == 'closed': row['open'] = False
    elif kind == 'wrong_amount': row['reserved_usd'] = 0.5
    elif kind == 'wrong_timeout': row['timeout_s'] = 1000
    elif kind == 'changed_history': obj['entries'][-1]['estimated_usd'] = 0.0
    elif kind == 'changed_review': row['review_sha256'] = '0'*64
    elif kind == 'bad_summary': obj['remaining_operating_usd'] += 1
    raw = encoded(obj)
    digest = '0'*64 if kind == 'raw_sha' else w.sha(raw)
    with pytest.raises((ValueError, RuntimeError)):
        w.verify_reservation(raw, digest, fixed['attempt'], fixed['review_sha'], budget_v4)


def test_real_archive_source_mismatch_rejected(fixed):
    values = dict(fixed['values']); values[w.WORKER_REL] += b'\n# drift\n'
    raw = package.archive_bytes(values)
    review = {**fixed['review'], 'source_archive_sha256': w.sha(raw)}
    with pytest.raises(ValueError, match='size|bytes'):
        w.verify_archive(raw, review, fixed['values'])


CHILD = r'''
import copy, importlib, json, socket, sys
from pathlib import Path
sys.dont_write_bytecode = True
stage, own, ledger = map(Path, sys.argv[1:4])
review_sha, ledger_sha, attempt, scenario = sys.argv[4:8]
sys.path.insert(0, str(stage))
from campaigns.elva_20261127 import dropout_runtime_probe_worker as w
w.SOURCE_ROOT=stage; w.OWN=own; w.LEDGER=ledger  # synthetic local mounts only
with w.scientific_only():
    from campaigns.elva_20261127 import dropout_runtime_evidence as h
    env, compute = h.pipeline.measure_runtime()  # actual CPU metadata, zero GPU/pixel calls
    assert compute['gpu'] is None
    expected = json.loads(json.dumps({'environment':env,'compute':compute}))
    if scenario in ('mismatch','secondary'):
        expected['compute']['gpu'] = 'SYNTHETIC-EXPECTED-GPU-NOT-CLOUD'
    h.data.verified_roots=lambda:{'parent':Path('/SYNTHETIC-NONEXISTENT-PARENT')}
    h.parent.load_parent_binding=lambda _: {'config':copy.deepcopy(expected)}
    def prohibited(*a,**k): raise AssertionError('Prohibited model/data/network operation')
    h.data.torch.load=prohibited; h.runner.np.load=prohibited; h.runner.UNet=prohibited
    h.runner.run_dropout_pair=prohibited; h.pipeline.run_production_pipeline=prohibited
    h.parent.load_production_data=prohibited; h.data.prepare_production_data=prohibited
    socket.create_connection=prohibited
    if scenario in ('ledger_drift','review_drift','source_drift'):
        original=h.record_runtime_observation
        def changed(*a):
            result=original(*a)
            target={'ledger_drift':ledger,'review_drift':own/'review.json',
                    'source_drift':stage/'campaigns/elva_20261127/audit_pilot.py'}[scenario]
            target.write_bytes(target.read_bytes()+b'\n')
            return result
        h.record_runtime_observation=changed
    if scenario=='secondary':
        original_write=w.write_new
        def fail(path,value):
            if path.name=='WORKER_FAILED.json': raise OSError('secondary failure record')
            return original_write(path,value)
        w.write_new=fail
    try:
        result=w.run_probe(review_sha,ledger_sha,attempt)
    except ValueError as exc:
        assert scenario not in ('match','duplicate'), str(exc)
        if scenario in ('mismatch','secondary'): assert str(exc)=='Archived compute mismatch'
        elif scenario=='ledger_drift': assert 'ledger changed' in str(exc)
        elif scenario=='review_drift': assert 'Review changed' in str(exc)
        else: assert 'Source byte mismatch' in str(exc)
        assert (own/'observation/RUNTIME_OBSERVATION.json').is_file()
        assert not (own/'PROBE_RESULT_PENDING_REVIEW.json').exists()
        if scenario=='secondary':
            assert isinstance(exc.__cause__,OSError)
            assert any('secondary failure record' in n for n in exc.__notes__)
        else:
            f=json.loads((own/'WORKER_FAILED.json').read_text())
            assert f['type']=='ValueError' and f['error']==str(exc)
        print(json.dumps({'scenario':scenario,'original_failure_preserved':True}))
    else:
        assert scenario in ('match','duplicate')
        assert result['status']=='new_runtime_metadata_pending_supervisor'
        assert result['supervisor_acceptance'] is False and result['launch_approval'] is False
        assert result['optimizer_updates']==result['pixels_read']==0
        before=(own/'PROBE_RESULT_PENDING_REVIEW.json').read_bytes()
        if scenario=='duplicate':
            try: w.run_probe(review_sha,ledger_sha,attempt)
            except ValueError as e: assert 'never resume' in str(e)
            else: raise AssertionError('Duplicate worker entered')
            assert (own/'PROBE_RESULT_PENDING_REVIEW.json').read_bytes()==before
        print(json.dumps({'scenario':scenario,'pending_only':True}))
assert not any(n=='modal' or n.startswith('modal.') or n=='wandb' or n.startswith('wandb.')
               or n.startswith('fibroid.modal_') for n in sys.modules)
'''


@pytest.mark.parametrize('scenario', ['match','mismatch','duplicate','secondary',
                                     'ledger_drift','review_drift','source_drift'])
def test_actual_staged_worker_metadata_flow(fixed, tmp_path, scenario):
    original = fixed['ledger_path'].read_bytes()
    result = subprocess.run([sys.executable,'-I','-B','-c',CHILD,str(fixed['stage']),
        str(fixed['own']),str(fixed['ledger_path']),fixed['review_sha'],fixed['ledger_sha'],
        fixed['attempt'],scenario],cwd=tmp_path,capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    summary=json.loads(result.stdout)
    assert summary['scenario']==scenario
    if scenario!='ledger_drift': assert fixed['ledger_path'].read_bytes()==original
    packet=json.loads((fixed['own']/'observation/RUNTIME_OBSERVATION.json').read_text())
    assert packet['observed']['compute']['gpu'] is None
    assert packet['failed_v1_values_reconstructed'] is False


def test_worker_does_not_import_provider_or_write_on_import():
    assert not any(hasattr(w,n) for n in ('app','spawn','modal','wandb'))
    assert w.RESERVE == (w.RESOURCES['timeout_seconds']+w.RESOURCES['startup_seconds'])/3600*2+0.5
    assert w.NAME!='ordinary_dropout_v1' and w.JOB!='20261201_ordinary_dropout_v1'


PREFLIGHT_CHILD = r'''
import json, sys, types
from pathlib import Path
stage,own,ledger=map(Path,sys.argv[1:4])
review_sha,ledger_sha,attempt,scenario=sys.argv[4:8]
sys.path.insert(0,str(stage)); sys.dont_write_bytecode=True
from campaigns.elva_20261127 import dropout_runtime_probe_worker as w
w.SOURCE_ROOT=stage; w.OWN=own; w.LEDGER=ledger
if scenario in ('modal','wandb'):
    sys.modules[scenario]=types.ModuleType(scenario)  # inert contamination only
elif scenario=='foreign_claim':
    p=own/'CLAIM.json'; d=json.loads(p.read_text()); d['attempt_id']='b'*32
    p.write_text(json.dumps(d))
elif scenario=='claim_extra':
    p=own/'CLAIM.json'; d=json.loads(p.read_text()); d['approved']=True
    p.write_text(json.dumps(d))
elif scenario=='extra_output': (own/'existing').write_text('never overwrite')
elif scenario=='ledger_changed': ledger.write_bytes(ledger.read_bytes()+b'\n')
elif scenario=='bad_attempt': attempt='ordinary_dropout_v1'
elif scenario=='review_alias':
    p=own/'review.json'; saved=own.parent/'retained_review.json'
    p.rename(saved); p.symlink_to(saved)
elif scenario=='foreign_module':
    m=types.ModuleType('campaigns.elva_20261127.foreign')
    m.__file__='/UNREVIEWED/foreign.py'; sys.modules[m.__name__]=m
before=ledger.read_bytes()
try: w.run_probe(review_sha,ledger_sha,attempt)
except ValueError: pass
else: raise AssertionError('Preflight should have refused')
assert not (own/'WORKER_STARTED.json').exists()
assert not (own/'observation').exists()
assert not (own/'PROBE_RESULT_PENDING_REVIEW.json').exists()
assert ledger.read_bytes()==before
assert 'campaigns.elva_20261127.dropout_runtime_evidence' not in sys.modules
print('preflight_refused_before_scientific_import')
'''


@pytest.mark.parametrize('scenario',['modal','wandb','foreign_claim','claim_extra',
    'extra_output','ledger_changed','bad_attempt','review_alias','foreign_module'])
def test_preflight_blocks_before_metadata_import(fixed,tmp_path,scenario):
    result=subprocess.run([sys.executable,'-I','-B','-c',PREFLIGHT_CHILD,str(fixed['stage']),
        str(fixed['own']),str(fixed['ledger_path']),fixed['review_sha'],fixed['ledger_sha'],
        fixed['attempt'],scenario],cwd=tmp_path,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    assert result.stdout.strip()=='preflight_refused_before_scientific_import'


@pytest.mark.parametrize('kind',['duplicate','symlink','traversal','directory','missing'])
def test_archive_member_boundaries(fixed,kind):
    output=io.BytesIO()
    with tarfile.open(fileobj=output,mode='w:gz') as tar:
        for name,raw in fixed['values'].items():
            if kind=='missing' and name==w.WORKER_REL: continue
            info=tarfile.TarInfo(name); info.size=len(raw)
            tar.addfile(info,io.BytesIO(raw))
        if kind!='missing':
            name={'duplicate':w.WORKER_REL,'symlink':'link','traversal':'../escape',
                  'directory':'extra_directory'}[kind]
            info=tarfile.TarInfo(name)
            if kind=='symlink': info.type=tarfile.SYMTYPE; info.linkname=w.WORKER_REL
            if kind=='directory': info.type=tarfile.DIRTYPE
            tar.addfile(info,io.BytesIO(b''))
    raw=output.getvalue()
    review={**fixed['review'],'source_archive_sha256':w.sha(raw)}
    with pytest.raises(ValueError): w.verify_archive(raw,review,fixed['values'])


def test_exclusive_receipt_and_failed_fsync_preserve_claim(tmp_path,monkeypatch):
    path=tmp_path/'receipt.json'
    real_fsync=os.fsync
    def fail(_): raise OSError('synthetic disk sync failure')
    monkeypatch.setattr(w.os,'fsync',fail)
    with pytest.raises(OSError,match='disk sync'): w.write_new(path,{'status':'partial'})
    partial=path.read_bytes()
    monkeypatch.setattr(w.os,'fsync',real_fsync)
    with pytest.raises(ValueError,match='Existing'): w.write_new(path,{'status':'overwrite'})
    assert path.read_bytes()==partial
    alias=tmp_path/'alias.json'; alias.symlink_to(tmp_path/'absent.json')
    with pytest.raises(ValueError,match='Existing'): w.write_new(alias,{})


@pytest.mark.parametrize('module',['budget_v4.py','audit_pilot.py'])
def test_missing_budget_or_scientific_dependency_is_not_silent_closure_expansion(fixed,monkeypatch,tmp_path,module):
    monkeypatch.setattr(w,'SOURCE_ROOT',fixed['stage'])
    monkeypatch.setattr(w,'__file__',str(fixed['stage']/w.WORKER_REL))
    (fixed['stage']/'campaigns/elva_20261127'/module).rename(tmp_path/module)
    with pytest.raises(ValueError,match='Extra or missing'): w.verify_sources(fixed['review'])


def test_actual150_authority_cannot_be_used_for_new_worker(fixed):
    old=json.loads((package.OUTPUTS/'ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_text())['ledger']['raw'].encode()
    with pytest.raises(RuntimeError,match='authorization'):
        w.verify_reservation(old,w.sha(old),fixed['attempt'],fixed['review_sha'],budget_v4)
