"""V2-only composition guards; inert metadata, synthetic CPU tensors, no SDK/MRI."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from campaigns.elva_20261127 import dropout_pipeline_v2 as pipe
from campaigns.elva_20261127 import dropout_runtime_gate_v2 as gate
from campaigns.elva_20261127 import dropout_wandb_v2 as logger
from campaigns.elva_20261127 import dropout_bounded_sink_v2 as bounded
from tests.test_dropout_runtime_gate_v2 import fixed

ROOT = Path(__file__).resolve().parents[1]


def source_manifest():
    names = set(gate._sources()) - {'fibroid'}
    names.update(('dropout_pipeline_v2.py', 'dropout_runner_v2.py', 'audit_dropout_v2.py',
                  'dropout_bounded_sink_v2.py', 'dropout_wandb_v2.py'))
    return {str(Path('campaigns/elva_20261127') / name): hashlib.sha256(
        (ROOT / 'campaigns/elva_20261127' / name).read_bytes()).hexdigest()
        for name in sorted(names)}


def setup_paths(execution, monkeypatch):
    execution = Path(execution)
    execution.mkdir(exist_ok=True)
    monkeypatch.setattr(pipe, 'EXECUTION_ROOT', execution)
    monkeypatch.setattr(pipe, 'STUDY_ROOT', execution / 'study')
    monkeypatch.setattr(pipe, 'RESULTS_ROOT', execution / 'results')
    monkeypatch.setattr(gate, 'EVIDENCE_ROOT', execution / 'runtime_gate')
    monkeypatch.setattr(logger, 'CANONICAL_OUTPUT_ROOT', execution / 'results')
    monkeypatch.setattr(pipe.torch.cuda, 'is_available', lambda: True)


@pytest.fixture
def production(fixed, monkeypatch):
    setup_paths(fixed['output'].parent, monkeypatch)
    fixed['binding'].update(parent_streams={}, split={}, cache_inventory={})
    return fixed


def entry(**kwargs):
    return pipe.run_production_pipeline(pipe.STUDY_ROOT,
        reviewed_execution_sources=source_manifest(), source_root=ROOT, **kwargs)


def test_fixed_constants_and_no_supplied_runtime_consumer_bypass():
    root = pipe.data.CANONICAL_RUNS / 'elva_campaign_20261127' / 'ordinary_dropout_v2'
    assert pipe.EXECUTION_ROOT == root
    assert pipe.STUDY_ROOT == root / 'study'
    assert pipe.RESULTS_ROOT == logger.CANONICAL_OUTPUT_ROOT == root / 'results'
    assert gate.EVIDENCE_ROOT == root / 'runtime_gate'
    assert set(inspect.signature(pipe.run_production_pipeline).parameters) == {
        'study_root', 'reviewed_execution_sources', 'source_root', 'sink_factory', 'device'}
    assert not hasattr(pipe, 'measure_runtime')
    assert bounded.maximum_pair_logging_seconds() == 3060
    assert logger.ENTITY == 'elvayu-stanford-university' and logger.PROJECT == 'umd-fibroid'
    assert pipe.runner.EXECUTION == pipe.audit.EXECUTION == logger.EXECUTION == 'ordinary_dropout_v2'


def test_actual_gate_then_fixed_data_then_compositor_same_objects(production, monkeypatch):
    calls = production['calls']
    original_gate = gate.prepare_production_data_v2
    returned = []
    def gate_call():
        calls.append('gate')
        result = original_gate()
        returned.append(result)
        return result
    monkeypatch.setattr(gate, 'prepare_production_data_v2', gate_call)
    def expected(*, prepared, reviewed_execution_sources, source_root):
        assert prepared is returned[0]['data']
        calls.append('expected')
        return dict(fixture_mode='production', reviewed_execution_sources=reviewed_execution_sources,
                    source_root=str(source_root))
    monkeypatch.setattr(pipe, 'build_production_expected', expected)
    def compose(study, **kwargs):
        calls.append('pair-boundary')
        assert returned[0]['environment'] is production['observed']['environment']
        assert returned[0]['compute'] is production['observed']['compute']
        assert study == pipe.STUDY_ROOT and not pipe.RESULTS_ROOT.exists()
        binding = kwargs['expected']['runtime_gate']
        assert binding['receipt']['path'] == str(gate.EVIDENCE_ROOT / gate.evidence.REPORT)
        assert binding['packet']['observed'] == production['observed']
        assert kwargs['sink_factory'] is pipe.production_sink_factory
        assert kwargs['fixture_mode'] == 'production'
        return {'synthetic_boundary_only': True}
    monkeypatch.setattr(pipe, '_compose_train_and_audit', compose)
    original = gate.data.prepare_production_data
    def consume(**kwargs):
        payload = original(**kwargs)
        payload.update(train=[], validation=[], initial_state={}, w0_path=Path('/never'),
                       launch_approval=False, writes=False, test_pixels_loaded=0)
        return payload
    monkeypatch.setattr(gate.data, 'prepare_production_data', consume)
    assert entry() == {'synthetic_boundary_only': True}
    assert calls == ['gate', 'measure', 'guard', 'consumer', 'expected', 'pair-boundary']
    assert not pipe.RESULTS_ROOT.exists() and not pipe.STUDY_ROOT.exists()


@pytest.mark.parametrize('which', ['study', 'results', 'runtime_gate'])
@pytest.mark.parametrize('kind', ['directory', 'file', 'dangling_symlink'])
def test_existing_sibling_blocks_before_measurement_or_consumer(production, which, kind):
    path = pipe.EXECUTION_ROOT / which
    if kind == 'directory': path.mkdir()
    elif kind == 'file': path.write_text('retained')
    else: path.symlink_to(path.parent / 'missing')
    with pytest.raises(ValueError, match='already exists'):
        entry()
    assert production['calls'] == []
    assert os.path.lexists(path)


def test_other_study_path_or_source_manifest_blocks_before_gate(production):
    with pytest.raises(ValueError, match='Fixed v2'):
        pipe.run_production_pipeline(pipe.EXECUTION_ROOT / 'other',
            reviewed_execution_sources=source_manifest(), source_root=ROOT)
    manifest = source_manifest()
    del manifest['campaigns/elva_20261127/dropout_runtime_gate_v2.py']
    with pytest.raises(ValueError, match='Actual loaded'):
        pipe.run_production_pipeline(pipe.STUDY_ROOT,
            reviewed_execution_sources=manifest, source_root=ROOT)
    assert production['calls'] == []


@pytest.mark.parametrize('failure', ['measurement', 'strict_guard', 'consumer', 'measurement_and_persist'])
def test_gate_or_data_failure_preserves_record_and_absent_results(production, monkeypatch, failure):
    primary = RuntimeError('original ' + failure)
    if failure in ('measurement', 'measurement_and_persist'):
        monkeypatch.setattr(gate.pipeline, 'measure_runtime', lambda: (_ for _ in ()).throw(primary))
        if failure == 'measurement_and_persist':
            monkeypatch.setattr(gate, '_persist', lambda *_: (_ for _ in ()).throw(OSError('secondary persistence')))
    elif failure == 'strict_guard':
        production['observed']['compute']['gpu'] = 'DIFFERENT'
    else:
        def fail(**_):
            production['calls'].append('consumer-failure')
            raise primary
        monkeypatch.setattr(gate.data, 'prepare_production_data', fail)
    with pytest.raises((RuntimeError, ValueError)) as caught:
        entry()
    if failure != 'strict_guard': assert caught.value is primary
    if failure == 'measurement_and_persist':
        assert isinstance(primary.__cause__, OSError)
        assert any('secondary persistence' in note for note in primary.__notes__)
    else:
        assert (gate.EVIDENCE_ROOT / gate.evidence.REPORT).is_file()
    assert not pipe.STUDY_ROOT.exists() and not pipe.RESULTS_ROOT.exists()
    assert 'pair-boundary' not in production['calls']


@pytest.mark.parametrize('kind', ['path', 'sha', 'bytes', 'file_identity', 'directory_identity',
                                  'actual_file', 'actual_directory', 'typed_object', 'packet_source'])
def test_returned_gate_receipt_cannot_replace_actual_saved_evidence(production, monkeypatch, kind):
    real = gate.prepare_production_data_v2
    def corrupt():
        result = real()
        receipt = result['runtime_receipt']
        if kind == 'path': receipt['path'] = '/caller/fake/RUNTIME_OBSERVATION.json'
        elif kind == 'sha': receipt['sha256'] = '0' * 64
        elif kind == 'bytes': receipt['bytes'] += 1
        elif kind in ('file_identity', 'directory_identity'): receipt[kind][1] += 1
        elif kind == 'actual_file': (gate.EVIDENCE_ROOT / gate.evidence.REPORT).write_text('{}')
        elif kind == 'actual_directory':
            gate.EVIDENCE_ROOT.rename(gate.EVIDENCE_ROOT.with_name('retained-original'))
            gate.EVIDENCE_ROOT.mkdir()
        elif kind == 'typed_object': result['compute']['cudnn_deterministic'] = 1
        else:
            path = gate.EVIDENCE_ROOT / gate.evidence.REPORT
            packet = json.loads(path.read_bytes())
            packet['source_sha256']['dropout_runtime_gate_v2.py'] = '0' * 64
            raw = json.dumps(packet).encode()
            path.write_bytes(raw)
            receipt.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        return result
    monkeypatch.setattr(gate, 'prepare_production_data_v2', corrupt)
    with pytest.raises((ValueError, OSError)):
        entry()
    assert not pipe.RESULTS_ROOT.exists() and not pipe.STUDY_ROOT.exists()
    assert production['calls'] == ['measure', 'guard', 'consumer']


def test_readback_primary_and_secondary_close_failures_preserved(production, monkeypatch):
    result = gate.prepare_production_data_v2()
    receipt = result['runtime_receipt']
    primary = OSError('primary receipt read')
    real_verify, real_close = gate._verify_receipt, os.close
    # Establish valid receipt with the actual verifier, then fault only the
    # pipeline's own subsequent descriptor read/cleanup (not a replaced receipt).
    def verified(value):
        real_verify(value)
        monkeypatch.setattr(pipe.os, 'read', lambda *_: (_ for _ in ()).throw(primary))
        def close(fd): real_close(fd); raise OSError('secondary receipt close')
        monkeypatch.setattr(pipe.os, 'close', close)
    monkeypatch.setattr(gate, '_verify_receipt', verified)
    with pytest.raises(OSError) as caught:
        pipe._read_gate_packet(receipt)
    assert caught.value is primary
    assert any('secondary receipt close' in note for note in primary.__notes__)


@pytest.fixture
def composed(production, monkeypatch):
    """Real gate/expected/compositor, inert pair/auditor ONLY; not training evidence."""
    production['binding']['config'].update(copy.deepcopy(pipe.runner.PRODUCTION_FIXED), arm='control')
    original_consumer = gate.data.prepare_production_data
    def consume(**kwargs):
        payload = original_consumer(**kwargs)
        payload.update(train=[], validation=[], initial_state={},
                       w0_path=Path('/never/read/weights'), launch_approval=False,
                       writes=False, test_pixels_loaded=0)
        return payload
    monkeypatch.setattr(gate.data, 'prepare_production_data', consume)
    def pair(root, **kwargs):
        production['calls'].append('pair-double')
        assert root == pipe.RESULTS_ROOT == logger.CANONICAL_OUTPUT_ROOT
        assert pipe.STUDY_ROOT.is_dir() and not root.exists()
        assert kwargs['fixture_mode'] == 'production'
        assert kwargs['sink_factory'] is pipe.production_sink_factory
        root.mkdir()
        for arm in pipe.runner.ARMS: (root / arm).mkdir()
        return dict(launch_approval=False, acceptance_marker=False, synthetic_double=True)
    def audit(root, **kwargs):
        production['calls'].append('audit-double')
        assert root == pipe.RESULTS_ROOT
        assert kwargs['expected']['runtime_gate']['packet']['observed'] == production['observed']
        return dict(status='dropout_artifacts_checked_local_preparation', arms=list(pipe.audit.ARMS),
                    optimizer_updates_performed_by_auditor=0, launch_approval=False,
                    acceptance_marker_written=False, synthetic_double=True)
    monkeypatch.setattr(pipe.runner, 'run_dropout_pair', pair)
    monkeypatch.setattr(pipe.audit, 'audit_dropout_study', audit)
    return production


def test_production_compositor_actual_branch_uses_siblings_and_retains_gate(composed):
    result = entry()
    assert composed['calls'] == ['measure', 'guard', 'consumer', 'pair-double', 'audit-double']
    assert result['study_root'] == str(pipe.STUDY_ROOT)
    assert result['results_root'] == str(pipe.RESULTS_ROOT)
    assert result['pair']['synthetic_double'] and result['audit']['synthetic_double']
    assert not (pipe.STUDY_ROOT / 'results').exists()
    assert result['runtime_gate']['receipt']['path'] == str(gate.EVIDENCE_ROOT / gate.evidence.REPORT)
    saved = json.loads((pipe.STUDY_ROOT / pipe.COMPLETE_NAME).read_bytes())
    assert saved == result
    assert saved['launch_approval'] is saved['acceptance_marker'] is False


@pytest.mark.parametrize('stage', ['pair', 'audit'])
@pytest.mark.parametrize('secondary', [False, True])
def test_compositor_primary_and_failure_record_errors_keep_gate(composed, monkeypatch, stage, secondary):
    original = RuntimeError('original ' + stage)
    def fail(*args, **kwargs): raise original
    monkeypatch.setattr(pipe.runner if stage == 'pair' else pipe.audit,
                        'run_dropout_pair' if stage == 'pair' else 'audit_dropout_study', fail)
    if secondary:
        monkeypatch.setattr(pipe, '_write_pipeline_failure',
                            lambda *_a, **_k: (_ for _ in ()).throw(OSError('secondary failed record')))
    with pytest.raises(RuntimeError) as caught:
        entry()
    assert caught.value is original
    assert (gate.EVIDENCE_ROOT / gate.evidence.REPORT).is_file()
    assert not (pipe.STUDY_ROOT / pipe.COMPLETE_NAME).exists()
    if secondary: assert 'secondary failed record' in original.pipeline_failure_record_error
    else: assert (pipe.STUDY_ROOT / pipe.FAILED_NAME).is_file()
    if stage == 'pair': assert not pipe.RESULTS_ROOT.exists()


def test_primary_training_failure_not_replaced_by_rng_cleanup(composed, monkeypatch):
    primary = RuntimeError('primary train')
    monkeypatch.setattr(pipe.runner, 'run_dropout_pair',
                        lambda *_a, **_k: (_ for _ in ()).throw(primary))
    monkeypatch.setattr(pipe.runner, 'restore_full_rng',
                        lambda *_: (_ for _ in ()).throw(OSError('secondary rng restore')))
    with pytest.raises(RuntimeError) as caught:
        entry()
    assert caught.value is primary
    assert any('secondary rng restore' in n for n in primary.__notes__)


@pytest.mark.parametrize('stage', ['pair', 'audit'])
@pytest.mark.parametrize('replacement', ['directory', 'symlink'])
def test_replaced_study_never_receives_completion_or_failure(composed, monkeypatch, stage, replacement):
    target = pipe.runner if stage == 'pair' else pipe.audit
    function = 'run_dropout_pair' if stage == 'pair' else 'audit_dropout_study'
    original = getattr(target, function)
    foreign = pipe.EXECUTION_ROOT / 'foreign'
    foreign.mkdir()
    moved = pipe.EXECUTION_ROOT / 'retained-owned-study'
    def replace(*args, **kwargs):
        result = original(*args, **kwargs)
        pipe.STUDY_ROOT.rename(moved)
        if replacement == 'directory': pipe.STUDY_ROOT.mkdir()
        else: pipe.STUDY_ROOT.symlink_to(foreign, target_is_directory=True)
        return result
    monkeypatch.setattr(target, function, replace)
    with pytest.raises((ValueError, OSError), match='binding|identity|owned|symlink'):
        entry()
    assert list(foreign.iterdir()) == [] and list(pipe.STUDY_ROOT.iterdir()) == []
    assert not (moved / pipe.COMPLETE_NAME).exists()
    assert (gate.EVIDENCE_ROOT / gate.evidence.REPORT).is_file()


def test_replaced_study_and_primary_pair_failure_preserves_original(composed, monkeypatch):
    primary = RuntimeError('pair failed while study replaced')
    def replace_and_fail(*args, **kwargs):
        pipe.STUDY_ROOT.rename(pipe.EXECUTION_ROOT / 'retained-owned-study')
        pipe.STUDY_ROOT.mkdir()
        raise primary
    monkeypatch.setattr(pipe.runner, 'run_dropout_pair', replace_and_fail)
    with pytest.raises(RuntimeError) as caught:
        entry()
    assert caught.value is primary
    assert list(pipe.STUDY_ROOT.iterdir()) == []
    assert 'binding' in primary.pipeline_failure_record_error or 'identity' in primary.pipeline_failure_record_error


def test_successful_composition_rng_cleanup_failure_invalidates_completion(composed, monkeypatch):
    original = pipe.runner.restore_full_rng
    count = []
    def restore(state):
        count.append(1)
        original(state)
        if len(count) == 2: raise OSError('final rng cleanup')
    monkeypatch.setattr(pipe.runner, 'restore_full_rng', restore)
    with pytest.raises(OSError, match='final rng cleanup'):
        entry()
    assert not (pipe.STUDY_ROOT / pipe.COMPLETE_NAME).exists()
    assert json.loads((pipe.STUDY_ROOT / pipe.FAILED_NAME).read_bytes())['stage'] == 'cleanup'
    assert len(list(pipe.STUDY_ROOT.glob('PIPELINE_COMPLETE_rejected_*.json'))) == 1


@pytest.mark.parametrize('replaced', [False, True])
def test_study_descriptor_cleanup_failure_never_writes_foreign_path(composed, monkeypatch, replaced):
    opening, close = pipe._open_study_owner, os.close
    owners, once = [], []
    def opened(path):
        owner = opening(path)
        owners.append(owner)
        return owner
    def closing(fd):
        close(fd)
        if (owners and fd == owners[0]['fds'][-1] and not once
                and (pipe.STUDY_ROOT / pipe.COMPLETE_NAME).exists()):
            once.append(True)
            if replaced:
                pipe.STUDY_ROOT.rename(pipe.EXECUTION_ROOT / 'retained-study-after-complete')
                pipe.STUDY_ROOT.mkdir()
            raise OSError('owned descriptor close')
    monkeypatch.setattr(pipe, '_open_study_owner', opened)
    monkeypatch.setattr(pipe.os, 'close', closing)
    with pytest.raises(OSError, match='owned descriptor close') as caught:
        entry()
    assert once
    if replaced:
        assert list(pipe.STUDY_ROOT.iterdir()) == []
        assert any('binding' in note for note in caught.value.__notes__)
    else:
        assert not (pipe.STUDY_ROOT / pipe.COMPLETE_NAME).exists()
        assert (pipe.STUDY_ROOT / pipe.FAILED_NAME).is_file()


@pytest.mark.parametrize('operation', ['write', 'read', 'fsync', 'close'])
def test_owned_metadata_io_failure_retains_claim(production, monkeypatch, operation):
    pipe.STUDY_ROOT.mkdir()
    owner = pipe._open_study_owner(pipe.STUDY_ROOT)
    original = getattr(pipe.os, operation)
    primary = OSError('owned ' + operation)
    def fail(*args, **kwargs):
        if operation == 'close': original(*args, **kwargs)
        raise primary
    try:
        with monkeypatch.context() as patch:
            patch.setattr(pipe.os, operation, fail)
            with pytest.raises(OSError) as caught:
                pipe._owned_json(owner, 'SYNTHETIC_IO.json', {'fixture': True})
            assert caught.value is primary
        assert (pipe.STUDY_ROOT / 'SYNTHETIC_IO.json').is_file()
        with pytest.raises(FileExistsError):
            pipe._owned_json(owner, 'SYNTHETIC_IO.json', {'do_not_overwrite': True})
    finally:
        failure = gate._close_all(owner['fds'], None)
        assert failure is None


@pytest.mark.parametrize('operation', ['write', 'read', 'close'])
@pytest.mark.parametrize('replacement', ['directory', 'symlink'])
def test_owned_metadata_writes_stay_on_original_descriptor_during_namespace_race(
        production, monkeypatch, operation, replacement):
    pipe.STUDY_ROOT.mkdir()
    owner = pipe._open_study_owner(pipe.STUDY_ROOT)
    original = getattr(pipe.os, operation)
    moved, foreign = pipe.EXECUTION_ROOT / 'retained-owned', pipe.EXECUTION_ROOT / 'foreign'
    foreign.mkdir()
    once = []
    def race(*args, **kwargs):
        if not once:
            once.append(True)
            pipe.STUDY_ROOT.rename(moved)
            if replacement == 'directory': pipe.STUDY_ROOT.mkdir()
            else: pipe.STUDY_ROOT.symlink_to(foreign, target_is_directory=True)
        return original(*args, **kwargs)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(pipe.os, operation, race)
            with pytest.raises(ValueError, match='binding'):
                pipe._owned_json(owner, 'SYNTHETIC_IO.json', {'fixture': True})
        assert list(foreign.iterdir()) == [] and list(pipe.STUDY_ROOT.iterdir()) == []
        assert (moved / 'SYNTHETIC_IO.json').is_file()
    finally:
        failure = gate._close_all(owner['fds'], None)
        assert failure is None


@pytest.mark.parametrize('operation', ['fsync', 'read', 'close'])
@pytest.mark.parametrize('same_bytes', [False, True])
def test_named_completion_replacement_cannot_pass_old_fd_readback(composed, monkeypatch, operation, same_bytes):
    original = getattr(pipe.os, operation)
    once = []
    destination = pipe.STUDY_ROOT / pipe.COMPLETE_NAME
    retained = pipe.EXECUTION_ROOT / 'retained-written-completion.json'
    def race(fd, *args, **kwargs):
        # Only the production completion's final directory fsync or actual
        # file read/close; earlier gate/consumer IO is untouched.
        if not once and destination.is_file():
            info = os.fstat(fd)
            actual = destination.stat()
            target = ((operation == 'fsync' and info.st_ino == pipe.STUDY_ROOT.stat().st_ino)
                      or (operation != 'fsync' and info.st_ino == actual.st_ino))
            if target:
                once.append(True)
                raw = destination.read_bytes()
                destination.rename(retained)
                destination.write_bytes(raw if same_bytes else b'{"foreign":true}')
        return original(fd, *args, **kwargs)
    monkeypatch.setattr(pipe.os, operation, race)
    with pytest.raises(ValueError, match='binding|identity'):
        entry()
    assert once and retained.is_file()
    assert not destination.exists()
    assert (pipe.STUDY_ROOT / pipe.FAILED_NAME).is_file()


def test_logger_rejects_v1_config():
    from tests.test_dropout_wandb_v2 import production_cfg
    cfg, _ = production_cfg()
    cfg['execution'] = 'ordinary_dropout_v1'
    with pytest.raises(ValueError):
        logger.validate_config(Path('/never/v1'), cfg)


def test_fresh_process_imports_without_modal_or_wandb():
    script = '''
import sys, importlib.abc
class NoProvider(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('modal', 'wandb', 'wandb_gql'):
            raise AssertionError('provider import: ' + fullname)
sys.meta_path.insert(0, NoProvider())
from campaigns.elva_20261127 import dropout_pipeline_v2 as p
from campaigns.elva_20261127 import dropout_wandb_v2 as w
assert p.EXECUTION == w.EXECUTION == 'ordinary_dropout_v2'
assert p.RESULTS_ROOT == w.CANONICAL_OUTPUT_ROOT
assert not any(x.split('.')[0] in ('modal', 'wandb') for x in sys.modules)
'''
    result = subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT,
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('name,changes', [
    ('dropout_wandb', [('from campaigns.elva_20261127.dropout_runner import (',
                       'from campaigns.elva_20261127.dropout_runner_v2 import (')]),
    ('dropout_bounded_sink', [('from campaigns.elva_20261127.dropout_wandb import PrivateSink',
                              'from campaigns.elva_20261127.dropout_wandb_v2 import PrivateSink')]),
])
def test_logger_sink_only_exact_scoped_import_deltas(name, changes):
    path = ROOT / 'campaigns/elva_20261127'
    before = (path / (name + '.py')).read_text()
    for old, new in changes:
        assert before.count(old) == 1
        before = before.replace(old, new)
    assert (path / (name + '_v2.py')).read_text() == before


def test_original_pipeline_algorithms_and_all_own_negatives_retained():
    path = ROOT / 'campaigns/elva_20261127'
    old = ast.parse((path / 'dropout_pipeline.py').read_text())
    new = ast.parse((path / 'dropout_pipeline_v2.py').read_text())
    old_functions = {n.name: ast.dump(n) for n in old.body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: ast.dump(n) for n in new.body if isinstance(n, ast.FunctionDef)}
    allowed_changed = {'measure_runtime', '_compose_train_and_audit', 'run_production_pipeline',
                       '_write_pipeline_failure', '_record_owned_failure'}
    for name, body in old_functions.items():
        if name not in allowed_changed: assert new_functions[name] == body, name
    old_tests = ast.parse((ROOT / 'tests/test_dropout_pipeline.py').read_text())
    new_tests = ast.parse((ROOT / 'tests/test_dropout_pipeline_v2.py').read_text())
    functions = {n.name: ast.dump(n) for n in new_tests.body if isinstance(n, ast.FunctionDef)}
    for node in old_tests.body:
        if isinstance(node, ast.FunctionDef) and node.name != 'test_production_entry_uses_prepare_production_data_only':
            assert functions[node.name] == ast.dump(node), node.name
