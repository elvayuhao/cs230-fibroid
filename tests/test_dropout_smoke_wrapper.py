"""Execute actual wrapper function AST with synthetic SDK/process boundaries."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaigns.elva_20261127 import dropout_smoke_contract as c
from test_dropout_smoke_contract import review

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def wrapper(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    root.mkdir()
    ledger_path = tmp_path / 'ledger.json'
    ledger = c.budget_v2.amendment({'entries': [{'estimated_usd': 30., 'job': 'prior'}],
        'reservations': [], 'estimated_spent_usd': 30., 'reserved_usd': 0.,
        'remaining_operating_usd': 10.}, 'd' * 64)
    ledger['entries'].append({'estimated_usd': 54., 'job': 'prior_native'})
    c.budget_v2.refresh(ledger)
    ledger_path.write_text(json.dumps(ledger))
    source = tmp_path / 'source'
    for relative in c.FILES:
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('synthetic source')
    monkeypatch.setattr(c, 'SOURCE', source)
    monkeypatch.setattr(c, 'verify_source_files', lambda *a: {})
    monkeypatch.setattr(c, 'check_prior', lambda *a: {})
    events = []
    namespace = dict(c=c, ROOT=root, LEDGER=ledger_path,
        json=json, os=os, Path=Path,
        output_volume=SimpleNamespace(commit=lambda: events.append('commit')),
        time=SimpleNamespace(monotonic=lambda: 1., time=lambda: 100., sleep=lambda _: None))
    tree = ast.parse((REPO / 'campaigns/elva_20261127/modal_dropout_smoke.py').read_text())
    functions = [copy.deepcopy(node) for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in ('save_ledger', 'profile')]
    for node in functions:
        node.decorator_list = []
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])),
                 '<actual-wrapper-functions>', 'exec'), namespace)
    return namespace, ledger_path, root, events


def fake_process(namespace, *, mode='complete'):
    def popen(command, **kwargs):
        root = namespace['ROOT'] / c.NAME
        ledger = json.loads(namespace['LEDGER'].read_text())
        c.check_open_reservation(ledger)
        assert command[1:3] == ['-m', 'campaigns.elva_20261127.dropout_smoke_worker']
        assert command[-4] == '--review'
        assert command[-2] == '--expected-review-sha256'
        assert (root / 'review.json').is_file()
        if mode == 'complete':
            (root / 'SMOKE_COMPLETE.json').write_text(json.dumps({
                'status': 'dropout_resource_smoke_complete_pending_independent_review',
                'execution': c.NAME, 'smoke_weights_reused': False}))
        if mode == 'wrong':
            (root / 'SMOKE_COMPLETE.json').write_text('{}')
        return SimpleNamespace(returncode=0 if mode != 'failed' else 1, poll=lambda: 0)
    namespace['subprocess'] = SimpleNamespace(Popen=popen)


def invoke(namespace):
    raw = json.dumps(review())
    return namespace['profile'](raw, hashlib.sha256(raw.encode()).hexdigest())


def test_success_settles_only_own_reservation_and_preserves_history(wrapper):
    namespace, file, root, events = wrapper
    before = json.loads(file.read_text())
    fake_process(namespace)
    result = invoke(namespace)
    after = json.loads(file.read_text())
    assert result['status'] == 'complete_pending_independent_review'
    assert after['entries'][:-1] == before['entries']
    assert after['entries'][-1]['estimated_usd'] == c.RESERVE
    assert after['entries'][-1]['job'] == c.JOB
    assert after['reserved_usd'] == 0 and not after['reservations'][-1]['open']
    assert after['estimated_spent_usd'] == pytest.approx(84 + c.RESERVE)
    assert not (root / c.NAME / 'FAILED.json').exists()
    assert len(events) >= 4


@pytest.mark.parametrize('mode', ['failed', 'wrong', 'missing'])
def test_worker_failure_preserved_and_conservatively_settled(wrapper, mode):
    namespace, file, root, events = wrapper
    fake_process(namespace, mode=mode)
    with pytest.raises(ValueError):
        invoke(namespace)
    after = json.loads(file.read_text())
    assert after['entries'][-1]['status'] == 'failed'
    assert after['entries'][-1]['estimated_usd'] == c.RESERVE
    assert after['reserved_usd'] == 0
    assert (root / c.NAME / 'FAILED.json').is_file()


def test_duplicate_output_does_not_reserve_overwrite_or_spawn(wrapper):
    namespace, file, root, events = wrapper
    existing = root / c.NAME
    existing.mkdir()
    preserved = existing / 'prior.txt'
    preserved.write_text('keep')
    before = file.read_bytes()
    namespace['subprocess'] = SimpleNamespace(Popen=lambda *a, **k: pytest.fail('spawn'))
    with pytest.raises(RuntimeError, match='Existing job/output'):
        invoke(namespace)
    assert file.read_bytes() == before and preserved.read_text() == 'keep'
    assert not (existing / 'FAILED.json').exists()


def test_hash_failure_does_not_reserve_or_spawn(wrapper):
    namespace, file, root, events = wrapper
    before = file.read_bytes()
    with pytest.raises(ValueError, match='hash'):
        namespace['profile']('{}', 'a' * 64)
    assert file.read_bytes() == before and not (root / c.NAME).exists()


def test_source_failure_does_not_reserve_or_spawn(wrapper, monkeypatch):
    namespace, file, root, events = wrapper
    before = file.read_bytes()
    def fail(*args):
        raise ValueError('source mismatch')
    monkeypatch.setattr(c, 'verify_source_files', fail)
    with pytest.raises(ValueError, match='source'):
        invoke(namespace)
    assert file.read_bytes() == before and not (root / c.NAME).exists()


def test_original_worker_failure_not_overwritten(wrapper):
    namespace, file, root, events = wrapper
    def popen(*args, **kwargs):
        (root / c.NAME / 'FAILED.json').write_text('{"original_worker":true}')
        return SimpleNamespace(returncode=1, poll=lambda: 1)
    namespace['subprocess'] = SimpleNamespace(Popen=popen)
    with pytest.raises(ValueError):
        invoke(namespace)
    assert (root / c.NAME / 'FAILED.json').read_text() == '{"original_worker":true}'
    assert (root / c.NAME / 'WRAPPER_FAILED.json').is_file()


def test_timeout_terminates_worker_before_settlement(wrapper):
    namespace, file, root, events = wrapper
    state = {'terminated': False}
    def popen(*a, **k):
        def terminate():
            state['terminated'] = True
            events.append('terminated')
        return SimpleNamespace(poll=lambda: None if not state['terminated'] else 1,
            terminate=terminate, wait=lambda **k: 1)
    ticks = iter([1., 2., 1700., 1701.])
    namespace['time'] = SimpleNamespace(monotonic=lambda: next(ticks),
                                       time=lambda: 100., sleep=lambda _: None)
    namespace['subprocess'] = SimpleNamespace(Popen=popen, TimeoutExpired=TimeoutError)
    with pytest.raises(TimeoutError, match='deadline'):
        invoke(namespace)
    assert state['terminated']
    assert json.loads(file.read_text())['reserved_usd'] == 0
    assert events.index('terminated') < len(events) - 1
