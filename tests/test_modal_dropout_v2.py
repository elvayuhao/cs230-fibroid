"""V2 wrapper tests: inert SDK/volume/child, synthetic data only, no live access.

Default child executes the real accepted worker against a schema fixture pipeline.
This proves host/worker binding, NOT production training or complete launch closure.
"""
import copy
import hashlib
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v4
from campaigns.elva_20261127 import dropout_production_contract_v2 as c
from campaigns.elva_20261127 import dropout_production_worker_v2 as worker
from campaigns.elva_20261127 import dropout_packaging_contract_v2 as pkg
from tests.test_modal_dropout import _install_fake_modal, _FakeVolume, _FakeImage, Proc
from tests.test_dropout_packaging_contract_v2 import stage_tree
from tests.test_dropout_production_contract_v2 import ledger_raw, recovery_raw, OUT
from tests.test_dropout_production_worker_v2 import make_review, fake_pipeline_return

REPO = Path(__file__).resolve().parents[1]


def load_wrapper(monkeypatch):
    sdk = _install_fake_modal(monkeypatch)
    sdk.is_local = lambda: False  # explicitly remote declaration, not local build proof
    name = 'campaigns.elva_20261127.modal_dropout_v2'
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


def actual_evidence(rel):
    if rel == c.SMOKE_COMPLETE_REL:
        return (OUT / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json').read_bytes()
    if rel == c.SMOKE_SUPERVISOR_REL:
        return (OUT / 'dropout_smoke_v1_supervisor_review.json').read_bytes()
    return recovery_raw(rel)


@pytest.fixture
def case(tmp_path, monkeypatch):
    m = load_wrapper(monkeypatch)
    runs = (tmp_path / 'runs').resolve(); runs.mkdir()
    root = runs / c.CAMPAIGN; root.mkdir()
    own = root / c.NAME
    source, base, full = stage_tree(tmp_path / 'stage')
    ledger = runs / worker.LEDGER_RELATIVE; ledger.parent.mkdir()
    ledger.write_bytes(ledger_raw())
    evidence = source / 'resource-evidence'; evidence.mkdir()
    for name, (rel, expected) in m.EVIDENCE.items():
        raw = actual_evidence(rel); assert hashlib.sha256(raw).hexdigest() == expected
        (evidence / name).write_bytes(raw)
    for mod, fields in (
        (m, {'ROOT': root, 'OWN': own, 'LEDGER': ledger, 'SOURCE': source,
             'JOURNAL': ledger.parent / (c.JOB + '_ledger_journal'), 'RESOURCE_EVIDENCE_DIR': evidence}),
        (c, {'CANONICAL_RUNS': runs, 'SOURCE': source}),
        (worker, {'ROOT': root, 'OWN': own, 'STUDY': own/'study', 'RESULTS': own/'results',
                  'FIXED_REVIEW': own/'review.json'}),
        (worker.pipe, {'EXECUTION_ROOT': own, 'STUDY_ROOT': own/'study', 'RESULTS_ROOT': own/'results'}),
        (worker.gate, {'EVIDENCE_ROOT': own/'runtime_gate'}),
    ):
        for name, value in fields.items(): monkeypatch.setattr(mod, name, value)
    monkeypatch.setattr(c, 'LAYOUT', {k: str(own if k=='execution_root' else own/k)
                                    for k in ('execution_root','runtime_gate','study','results')})
    # Independent staged-import tests cover origins; local harness cannot claim staged origins.
    monkeypatch.setattr(pkg, 'verify_loaded_modules', lambda *args: None)
    monkeypatch.setattr(m, 'verify_mounts', lambda: ('inert mount fixture', {}))
    monkeypatch.setattr(worker.data, 'verified_roots', lambda: {})
    monkeypatch.setattr(worker.env, 'require_pinned_remote_cpu', lambda: None)
    monkeypatch.setattr(worker.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(worker.pipe, '_check_runtime_binding', lambda *a: None)
    prior = {'fixture_prior': True, 'failed_v1_root_cause': 'UNKNOWN'}
    monkeypatch.setattr(c, 'check_prior', lambda root: copy.deepcopy(prior))
    review = make_review(base); raw = json.dumps(review); expected = m.digest(raw.encode())
    volume = _FakeVolume('umd-fibroid-elva-runs')
    state = {'calls': 0, 'pipeline': 0, 'process': None}
    def pipeline(study, **kwargs):
        state['pipeline'] += 1
        assert kwargs['reviewed_execution_sources'] == full
        assert kwargs['sink_factory'] is None and kwargs['source_root'] == source
        return fake_pipeline_return(study)
    monkeypatch.setattr(worker.pipe, 'run_production_pipeline', pipeline)
    def popen(cmd, env=None):
        state['calls'] += 1
        assert cmd == ['python','-B','-m',m.WORKER_MODULE,'--review',str(own/'review.json'),
                       '--expected-review-sha256', expected]
        assert env['PYTHONDONTWRITEBYTECODE'] == '1'
        assert env['WANDB_ENTITY'] == 'elvayu-stanford-university'
        assert env['WANDB_PROJECT'] == 'umd-fibroid'
        assert (m.JOURNAL/'reserve_confirmed.json').is_file()
        worker.worker(own/'review.json', expected)
        state['process'] = Proc()
        return state['process']
    return dict(m=m, root=root, own=own, ledger=ledger, source=source, evidence=evidence,
                review=review, raw=raw, expected=expected, volume=volume, popen=popen,
                state=state, prior=prior, full=full)


def invoke(case, **overrides):
    options = dict(volume=case['volume'], popen=case['popen'], sleep=lambda _: None)
    options.update(overrides)
    return case['m'].experiment_body(case['raw'], case['expected'], **options)


def ledger(case):
    return json.loads(case['ledger'].read_bytes())


def assert_not_success(case):
    # Presence of a retained candidate is deliberately NOT acceptance.
    files = list(case['own'].glob('WRAPPER_FAILED_attempt_*.json')) if case['own'].is_dir() else []
    if files:
        assert all(json.loads(p.read_bytes())['successful_wrapper_return'] is False for p in files)
    assert not (case['own']/'AUDIT_PASSED.json').exists()


def test_real_worker_bridge_success_pending_only(case):
    result = invoke(case)
    assert result['status'] == 'complete_pending_supervisor'
    assert result['supervisor_acceptance'] is False and result['launch_approval'] is False
    assert case['state']['calls'] == case['state']['pipeline'] == 1
    value = ledger(case); before = json.loads(ledger_raw())
    assert value['entries'][:-1] == before['entries']
    assert value['reservations'][:-1] == before['reservations']
    assert value['authorization_amendments'] == before['authorization_amendments']
    assert value['estimated_spent_usd'] == pytest.approx(176.6)
    assert value['remaining_operating_usd'] == pytest.approx(13.4)
    assert not any(x['open'] for x in value['reservations'])
    packet = json.loads((case['own']/case['m'].COMPLETE_NAME).read_bytes())
    assert packet['results_root'] == str(case['own']/'results')
    assert len(packet['packaging_source_files']) == 29
    for arm in c.runner.ARMS:
        assert packet['pipeline']['audit']['arm_results'][arm]['streams']['checked_batches'] == 3492


def test_declaration_fixed_resources_and_no_blind_cli(case):
    m=case['m']; kw=m.app.functions['experiment'].kwargs
    assert m.app.name == 'umd-fibroid-elva-ordinary-dropout-v2'
    assert not m.app.include_source and m.app.entrypoint is None
    assert not hasattr(m, 'launch') and m.experiment.spawn_calls == []
    assert kw['gpu']=='A10G' and kw['cpu']==(4,4) and kw['memory']==(16384,16384)
    assert kw['timeout']==79740 and kw['startup_timeout']==300 and kw['retries']==0
    assert kw['max_containers']==1 and kw['include_source'] is False
    assert kw['volumes']['/data'].read_only is True
    assert kw['volumes']['/runs'].name=='umd-fibroid-elva-runs'
    assert kw['secrets']==[{'secret':'wandb'}]
    assert m.image.packages==('torch==2.5.1','numpy==2.1.3','scipy==1.14.1','wandb==0.19.8','tqdm==4.67.1','pillow==11.0.0')
    assert set(inspect.signature(m.experiment.fn).parameters)=={'review_json','expected_review_sha256'}
    for key in ('source_root','campaign_root','skip_budget_fit_check','runtime','data','model','sink'):
        assert key not in inspect.signature(m.experiment_body).parameters


@pytest.mark.parametrize('fault',['wrong_hash','no_map','none_helper','changed_source','changed_fibroid',
                                 'extra_source','missing_launcher','changed_evidence','ledger_drift'])
def test_preflight_failure_starts_nothing(case,fault):
    before=case['ledger'].read_bytes()
    if fault=='wrong_hash': case['expected']='0'*64
    elif fault=='no_map': case['review'].pop('packaging_source_files')
    elif fault=='none_helper': case['review']['packaging_helper_sha256']=None
    elif fault=='changed_source': (case['source']/pkg.AUDIT_PILOT_REL).write_text('changed')
    elif fault=='changed_fibroid': (case['source']/'fibroid/losses.py').write_text('changed')
    elif fault=='extra_source': (case['source']/'campaigns/extra.py').write_text('extra')
    elif fault=='missing_launcher': (case['source']/pkg.LAUNCHER_REL).unlink()
    elif fault=='changed_evidence': (case['evidence']/'probe_observation.json').write_text('{}')
    elif fault=='ledger_drift': case['ledger'].write_bytes(before+b' '); before=case['ledger'].read_bytes()
    if fault in ('no_map','none_helper'):
        case['raw']=json.dumps(case['review']);case['expected']=case['m'].digest(case['raw'].encode())
    with pytest.raises((ValueError,RuntimeError,OSError,KeyError)): invoke(case)
    assert case['state']['calls']==0 and case['volume'].commits==0
    assert case['ledger'].read_bytes()==before and not case['own'].exists()


@pytest.mark.parametrize('target',['own','journal'])
@pytest.mark.parametrize('kind',['directory','file','dangling_symlink'])
def test_duplicate_identity_never_touched(case,target,kind):
    path=case['own'] if target=='own' else case['m'].JOURNAL
    if kind=='directory': path.mkdir()
    elif kind=='file': path.write_text('foreign')
    else: path.symlink_to(path.parent/'absent')
    before=case['ledger'].read_bytes()
    with pytest.raises((ValueError,OSError)): invoke(case)
    assert case['state']['calls']==case['volume'].commits==0
    assert case['ledger'].read_bytes()==before
    assert path.exists() or path.is_symlink()


def test_nonzero_child_preserves_failure_and_settles_only_owned(case):
    with pytest.raises(ValueError,match='exit must be zero'):
        invoke(case,popen=lambda *a,**k: Proc(returncode=2))
    value=ledger(case);assert value['entries'][-1]['job']==c.JOB
    assert value['entries'][-1]['status']=='failed'
    assert_not_success(case)


def test_partial_child_zero_without_candidate_refused(case):
    with pytest.raises((ValueError,OSError)):
        invoke(case,popen=lambda *a,**k: Proc())
    assert ledger(case)['entries'][-1]['status']=='failed'
    assert_not_success(case)


def test_timeout_kills_only_local_child_no_retry(case):
    clock=[0.];proc=Proc(hang=True);calls=[]
    def sleep(_):clock[0]+=c.TIMEOUT
    def popen(*a,**k):calls.append(1);return proc
    with pytest.raises(TimeoutError):invoke(case,popen=popen,monotonic=lambda:clock[0],sleep=sleep)
    assert len(calls)==1 and proc.terminated
    assert_not_success(case)


def test_popen_primary_and_failure_secondary_retained(case,monkeypatch):
    primary=RuntimeError('PRIMARY_POPEN')
    def popen(*a,**k):raise primary
    def failure(*a,**k):raise OSError('SECONDARY_RECORD')
    monkeypatch.setattr(case['m'],'write_failure',failure)
    with pytest.raises(RuntimeError) as caught:invoke(case,popen=popen)
    assert caught.value is primary and 'SECONDARY_RECORD' in str(primary.__notes__)
    assert any(x['open'] for x in ledger(case)['reservations'])


def test_local_stage_requires_missing_launcher(case,monkeypatch):
    m=case['m'];monkeypatch.setattr(sys.modules['modal'],'is_local',lambda:True)
    # Historical negative fixture must stay absent even after a real future
    # launcher is implemented in the checkout.
    monkeypatch.setattr(m,'REPO',case['source'])
    monkeypatch.setattr(m,'LOCAL_EVIDENCE_DIR',case['evidence'])
    (case['source']/pkg.LAUNCHER_REL).unlink()
    with pytest.raises(FileNotFoundError,match='launch_dropout_v2'):
        m.stage_image(_FakeImage())


def test_real_tiny_pipeline_auditor_schema_still_checked(tmp_path):
    from tests.test_dropout_production_worker_v2 import test_real_tiny_pipeline_auditor_phase_schema
    test_real_tiny_pipeline_auditor_phase_schema(tmp_path)
