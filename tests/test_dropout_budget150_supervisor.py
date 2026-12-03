"""Main's independent budget-integration checks; offline, no MRI/provider calls."""
import ast
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v2, budget_v3 as b
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_packaging_contract as pkg

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'campaigns/elva_20261127'
PREFIX = 'campaigns/elva_20261127/'
OLD18 = {
    'dropout_runner.py', 'matched_dropout.py', 'dropout_mask_audit.py',
    'dropout_checkpoint_audit.py', 'dropout_parent_binding.py',
    'dropout_production_data.py', 'mean_teacher_mount_contract.py',
    'dropout_bounded_sink.py', 'dropout_wandb.py', 'dropout_pipeline.py',
    'audit_dropout.py', 'dropout_resource_bounds.py', 'dropout_resource_plan.py',
    'budget_v2.py', 'dropout_production_contract.py',
    'dropout_production_worker.py', 'modal_dropout.py', 'launch_dropout.py',
}
LAYERS = (
    'dropout_production_contract.py', 'dropout_packaging_contract.py',
    'modal_dropout.py', 'launch_dropout.py', 'dropout_submission.py',
    'dropout_provider_transport.py', 'dropout_dispatch_integration.py',
)


def raw_prior():
    return (BASE / 'run_outputs' /
            f'dropout_smoke_ledger_{b.TRUSTED_PRIOR_LEDGER_SHA256}.json').read_bytes()


def amended():
    return b.amendment(raw_prior(), (BASE / 'run_outputs' /
                       'budget_authorization_150_20261202.json').read_bytes())


def opened():
    ledger = amended()
    ledger['reservations'].append(dict(
        job=c.JOB, open=True, reserved_usd=c.RESERVE,
        timeout_s=c.TIMEOUT + c.STARTUP))
    return b.refresh(ledger)


def test_maps_are_exact_additions_not_replacements():
    assert set(c.FILES) == {PREFIX + x for x in OLD18 | {'budget_v3.py'}}
    assert len(c.FILES) == 19
    assert set(pkg.packaging_candidate_rels()) == set(c.FILES) | {
        PREFIX + 'audit_pilot.py', PREFIX + 'dropout_packaging_contract.py'}
    assert len(pkg.packaging_candidate_rels()) == 21
    from campaigns.elva_20261127 import dropout_dispatch_integration as d
    assert len(d.HOST_DISPATCH_SIX_FILES) == 6
    assert not set(d.HOST_DISPATCH_SIX_FILES) & set(pkg.packaging_candidate_rels())


@pytest.mark.parametrize('name', LAYERS)
def test_no_runtime_calls_to_old_budget_adapter(name):
    tree = ast.parse((BASE / name).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert not (isinstance(node.func.value, ast.Name)
                        and node.func.value.id == 'budget_v2'), name


@pytest.mark.parametrize('name,digest', [
    ('budget_v2.py', '63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2'),
    ('budget_v3.py', '09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77'),
    ('dropout_production_worker.py', '5dea73ae0205f2599b30821e3d50f52512facbf187cba5490f2036ddbfe1fc23'),
    ('dropout_pipeline.py', '7cdf838a99318496e57a39a3f3c8b85d71f58dd80790d1e7fef0306cbe0c0d7d'),
    ('audit_pilot.py', '71f9a33df6fb32f068a2b70d28c0f505de1cb2c1e665ef4babe8814ad0c99d8b'),
])
def test_completed_or_unleased_source_unchanged(name, digest):
    assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == digest


def test_actual_history_capacity_then_reservation_then_settlement():
    prior = json.loads(raw_prior())
    ledger = amended()
    before = copy.deepcopy(ledger)
    assert c.check_budget_capacity(ledger) == pytest.approx(9.36666666666666)
    assert ledger == before
    ledger = opened()
    assert c.check_open_reservation(ledger) is True
    assert ledger['entries'] == prior['entries']
    assert ledger['reservations'][:15] == prior['reservations']
    ledger['reservations'][-1]['open'] = False
    ledger['entries'].append(dict(job=c.JOB, estimated_usd=c.RESERVE))
    b.refresh(ledger)
    assert ledger['estimated_spent_usd'] == pytest.approx(130.63333333333333)
    assert ledger['reserved_usd'] == 0
    assert ledger['remaining_operating_usd'] == pytest.approx(9.36666666666666)
    assert ledger['buffer_usd'] == 10
    assert ledger['entries'][:16] == prior['entries']
    assert ledger['reservations'][:15] == prior['reservations']
    with pytest.raises((ValueError, RuntimeError)):
        c.check_budget_capacity(ledger)


def test_actual_old_authority_is_not_implicitly_migrated():
    ledger = json.loads(raw_prior())
    before = copy.deepcopy(ledger)
    with pytest.raises((ValueError, RuntimeError)):
        c.check_budget_capacity(ledger)
    assert ledger == before
    assert budget_v2.TOTAL == 100 and budget_v2.CAP == 90


def test_buffer_never_licenses_full_reserve():
    ledger = amended()
    ledger['entries'].append(dict(job='synthetic_extra_after_trusted_history',
                                  estimated_usd=9.5))
    b.refresh(ledger)
    assert ledger['remaining_operating_usd'] < c.RESERVE
    assert ledger['remaining_operating_usd'] + ledger['buffer_usd'] > c.RESERVE
    with pytest.raises((ValueError, RuntimeError)):
        c.check_budget_capacity(ledger)


@pytest.mark.parametrize('field', ['entries', 'reservations', 'authorization_amendments'])
def test_worker_reservation_gate_rejects_rewritten_history(field):
    ledger = opened()
    ledger[field][0]['main_tamper_probe'] = True
    with pytest.raises((ValueError, RuntimeError)):
        c.check_open_reservation(ledger)


@pytest.mark.parametrize('field,value', [
    ('reserved_usd', c.RESERVE - 1), ('timeout_s', c.TIMEOUT),
    ('job', 'another_synthetic_job'), ('open', False),
])
def test_worker_requires_exact_reserved_job(field, value):
    ledger = opened()
    ledger['reservations'][-1][field] = value
    b.refresh(ledger)
    with pytest.raises((ValueError, RuntimeError)):
        c.check_open_reservation(ledger)


@pytest.fixture
def clean_fake_modules():
    names = ('modal', 'campaigns.elva_20261127.modal_dropout')
    old = {name: sys.modules.pop(name, None) for name in names}
    yield
    for name in names:
        sys.modules.pop(name, None)
        if old[name] is not None:
            sys.modules[name] = old[name]


def test_real_host_gate_rejects_actual_old_ledger_before_attempt(tmp_path, clean_fake_modules):
    from tests.test_dropout_dispatch_integration import _dispatch_kwargs
    from campaigns.elva_20261127 import dropout_dispatch_integration as d
    from campaigns.elva_20261127 import dropout_submission as s
    from campaigns.elva_20261127 import dropout_provider_transport as t
    ledger = json.loads(raw_prior())
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=ledger)
    before = copy.deepcopy(ledger)
    with pytest.raises((ValueError, RuntimeError)):
        d.run_durable_host_dispatch(**kw)
    assert kw['loader'].calls == []
    assert not (out / s.ATTEMPT_NAME).exists()
    assert not (out / t.TRANSPORT_CLAIM_NAME).exists()
    assert ledger == before


def test_real_inert_dispatch_preserves_amended_spending(tmp_path, clean_fake_modules):
    from tests.test_dropout_dispatch_integration import _dispatch_kwargs
    from campaigns.elva_20261127 import dropout_dispatch_integration as d
    ledger = amended()
    before = copy.deepcopy(ledger)
    kw, _, _, _ = _dispatch_kwargs(tmp_path, ledger=ledger)
    result = d.run_durable_host_dispatch(**kw)
    assert result['synthetic'] and not result['paid_submission']
    assert not result['training_claimed']
    assert ledger == before == kw['ledger']
    assert ledger['estimated_spent_usd'] == pytest.approx(85.66666666666666)
    assert ledger['reserved_usd'] == 0


@pytest.fixture
def fake_wrapper_case(tmp_path, monkeypatch, clean_fake_modules):
    from tests.test_modal_dropout_supervisor import isolated
    return isolated.__wrapped__(tmp_path, monkeypatch)


def test_actual_wrapper_fake_worker_reserves_and_settles_full_amount(fake_wrapper_case):
    from tests.test_modal_dropout_supervisor import invoke
    case = fake_wrapper_case
    prior = json.loads(case['ledger'].read_text())
    assert prior == amended()
    observations = []
    produce = case['produce']

    def observe_before_worker(cmd, env=None):
        ledger = json.loads(case['ledger'].read_text())
        assert c.check_open_reservation(ledger) is True
        assert ledger['entries'] == prior['entries']
        assert ledger['reservations'][:-1] == prior['reservations']
        assert ledger['reserved_usd'] == pytest.approx(c.RESERVE)
        assert ledger['remaining_operating_usd'] == pytest.approx(9.36666666666666)
        assert case['volume'].commits > 0
        observations.append('committed_reservation_before_fake_worker')
        return produce(cmd, env=env)

    result = invoke(case, popen=observe_before_worker)
    assert observations == ['committed_reservation_before_fake_worker']
    assert result['status'] == 'complete_pending_supervisor'
    assert result['supervisor_acceptance'] is False
    ledger = json.loads(case['ledger'].read_text())
    assert ledger['entries'][:16] == prior['entries']
    assert ledger['reservations'][:15] == prior['reservations']
    assert ledger['authorization_amendments'] == prior['authorization_amendments']
    assert ledger['estimated_spent_usd'] == pytest.approx(130.63333333333333)
    assert ledger['reserved_usd'] == 0
    assert ledger['remaining_operating_usd'] == pytest.approx(9.36666666666666)
    assert ledger['buffer_usd'] == 10
    assert len(ledger['entries']) == 17 and len(ledger['reservations']) == 16


def test_actual_wrapper_raw100_refusal_has_zero_commit_worker_or_reservation(fake_wrapper_case):
    from tests.test_modal_dropout_supervisor import invoke
    case = fake_wrapper_case
    case['ledger'].write_bytes(raw_prior())
    before = case['ledger'].read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        invoke(case)
    assert case['calls'] == 0
    assert case['volume'].commits == 0
    assert case['ledger'].read_bytes() == before
    assert not (case['root'] / c.NAME).exists()


@pytest.mark.parametrize('missing', [None, 'budget_v3.py', 'audit_pilot.py'])
def test_fresh_scientific_import_with_modal_really_blocked(tmp_path, missing):
    stage = tmp_path / 'scientific_stage'
    for rel in pkg.packaging_candidate_rels():
        if rel == PREFIX + str(missing):
            continue
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)
    (stage / 'fibroid').mkdir()
    for source in (ROOT / 'fibroid').glob('*.py'):
        shutil.copyfile(source, stage / 'fibroid' / source.name)
    script = r'''
import importlib, importlib.abc, pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
class NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'modal' or fullname.startswith('modal.'):
            raise ImportError('MAIN_MODAL_FORBIDDEN')
sys.meta_path.insert(0, NoModal())
for name in ('modal', 'modal.volume'):
    try:
        importlib.import_module(name)
    except ImportError as exc:
        assert str(exc) == 'MAIN_MODAL_FORBIDDEN'
    else:
        raise AssertionError('Modal blocker inactive')
for name in ('budget_v3', 'dropout_production_worker', 'audit_pilot',
             'dropout_packaging_contract'):
    importlib.import_module('campaigns.elva_20261127.' + name)
for name, module in tuple(sys.modules.items()):
    assert name != 'modal' and not name.startswith('modal.'), name
    if name in ('campaigns', 'fibroid') or name.startswith(('campaigns.', 'fibroid.')):
        paths = [pathlib.Path(module.__file__)] if getattr(module, '__file__', None) else []
        paths.extend(pathlib.Path(x) for x in getattr(module, '__path__', []))
        assert paths and all(p.resolve().is_relative_to(root) for p in paths), (name, paths)
print('MAIN_REAL_NOMODAL_SCIENTIFIC_STAGE_OK')
'''
    result = subprocess.run(
        [sys.executable, '-I', '-B', '-c', script, str(stage)],
        cwd=tmp_path, capture_output=True, text=True, timeout=45)
    output = result.stdout + result.stderr
    if missing is None:
        assert result.returncode == 0, output
        assert 'MAIN_REAL_NOMODAL_SCIENTIFIC_STAGE_OK' in result.stdout
    else:
        assert result.returncode != 0, output
        assert missing.removesuffix('.py') in output, output
