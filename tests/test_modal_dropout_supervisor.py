"""Independent offline wrapper lifecycle checks; no live SDK or patient pixels.

Fake declaration helpers are shared, but these assertions and pending records
are independently built from the frozen real worker schema. In-memory counters
are orchestration fixtures, NOT evidence of completed production training.
"""
import copy
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_production_worker as worker
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from tests.test_modal_dropout import _load_wrapper, _FakeVolume, make_review, fitting_ledger
from tests.test_dropout_production_worker_supervisor import schema_packet


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    mod = _load_wrapper(monkeypatch)
    runs = (tmp_path / 'volume').resolve(); runs.mkdir()
    root = runs / c.CAMPAIGN; root.mkdir()
    source = (tmp_path / 'source').resolve(); source.mkdir()
    evidence = source / 'resource-evidence'; evidence.mkdir()
    for src, name in ((mod.LOCAL_SMOKE_SUPERVISOR, 'dropout_smoke_v1_supervisor_review.json'),
                      (mod.LOCAL_SMOKE_COMPLETE, 'SMOKE_COMPLETE.json')):
        (evidence / name).write_bytes(src.read_bytes())
    repo = Path(__file__).resolve().parents[1]
    packaging_sources = {}
    for name in pkg.packaging_candidate_rels():
        path = source / name; path.parent.mkdir(parents=True, exist_ok=True)
        if name == pkg.LAUNCHER_REL and not (repo / name).exists():
            path.write_text('def synthetic_launcher():\n    return None\n')
        else:
            shutil.copyfile(repo / name, path)
        packaging_sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for original in (repo / 'fibroid').glob('*.py'):
        target = source / 'fibroid' / original.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(original, target)
    sources = {rel: packaging_sources[rel] for rel in c.FILES}
    ledger = runs / 'elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
    ledger.parent.mkdir(); ledger.write_text(json.dumps(fitting_ledger()))
    monkeypatch.setattr(mod, 'ROOT', root)
    monkeypatch.setattr(mod, 'OWN', root / c.NAME)
    monkeypatch.setattr(mod, 'LEDGER', ledger)
    monkeypatch.setattr(mod, 'SOURCE', source)
    monkeypatch.setattr(mod, 'RESOURCE_EVIDENCE_DIR', evidence)
    monkeypatch.setattr(c, 'SOURCE', source)
    monkeypatch.setattr(c, 'CANONICAL_RUNS', runs)
    monkeypatch.setattr(mod.p, 'source_digest', lambda: c.parent.SOURCE)
    monkeypatch.setattr(c, 'verify_source_files', lambda source, review: copy.deepcopy(review['source_files']))
    monkeypatch.setattr(mod.data, 'verified_roots', lambda: {'fixture': 'offline'})
    prior = {'smoke_complete_sha256': c.SMOKE_COMPLETE_SHA,
             'smoke_supervisor_sha256': c.SMOKE_SUPERVISOR_SHA,
             'launch_approval': False}
    monkeypatch.setattr(c, 'check_prior', lambda root: copy.deepcopy(prior))
    review = make_review(
        sources, packaging_source_files=packaging_sources,
        packaging_helper_sha256=packaging_sources[pkg.PACKAGING_HELPER_REL])
    raw = json.dumps(review); digest = hashlib.sha256(raw.encode()).hexdigest()
    vol = _FakeVolume('umd-fibroid-elva-runs')
    case = dict(mod=mod, root=root, source=source, ledger=ledger, volume=vol,
                review=review, raw=raw, digest=digest, calls=0, prior=prior)

    class Process:
        returncode = 0
        def poll(self): return self.returncode
        def terminate(self): self.returncode = -15
        def kill(self): self.returncode = -9
        def wait(self, timeout): return self.returncode

    def produce(cmd, env=None):
        case['calls'] += 1
        own = case['root'] / c.NAME; study = own / 'study'
        study.mkdir(); (study / 'results').mkdir()
        complete = schema_packet(study)
        packet_file = study / 'PIPELINE_COMPLETE.json'
        packet_file.write_text(json.dumps(complete))
        inventory = worker.inventory_tree(own)
        current = json.loads(ledger.read_text())
        packet = dict(
            status='ordinary_dropout_v1_production_complete_pending_supervisor',
            execution=c.NAME, job=c.JOB,
            study_relative=f'{c.CAMPAIGN}/{c.NAME}/study',
            study_root=str(study), results_root=str(study / 'results'),
            review_sha256=digest,
            source_files_sha256=mod.p.json_sha(review['source_files']),
            training_source_sha256=c.parent.SOURCE,
            pipeline_complete_sha256=mod.file_sha(packet_file),
            artifact_inventory=inventory,
            artifact_inventory_sha256=mod.p.json_sha({k:v['sha256'] for k,v in inventory.items()}),
            prior_evidence=prior, pipeline=complete,
            open_reservation=copy.deepcopy(current['reservations'][-1]),
            worker_elapsed_seconds=1., process_peak_rss_bytes=1024,
            peak_ram_mib=1/1024, test_pixels_loaded=0,
            smoke_weights_reused=False, acceptance_marker_written=False,
            launch_approval=False, supervisor_acceptance=False, ledger_writes=False,
            network={'worker_module_opens_sockets': False,
                     'default_production_sink_may_network': True,
                     'pipeline_network': complete['network']}, writes=True)
        (own / mod.COMPLETE_NAME).write_text(json.dumps(packet))
        return Process()
    case.update(produce=produce, Process=Process)
    return case


def invoke(case, **overrides):
    options = dict(volume=case['volume'], popen=case['produce'], sleep=lambda seconds: None,
                   source_root=case['source'], campaign_root=case['root'])
    options.update(overrides)
    return case['mod'].experiment_body(case['raw'], case['digest'], **options)


def no_pending(case):
    p = case['root'] / c.NAME / case['mod'].COMPLETE_NAME
    assert not p.exists() and not p.is_symlink()


def test_no_production_budget_bypass(isolated):
    assert 'skip_budget_fit_check' not in inspect.signature(isolated['mod'].experiment_body).parameters


def test_real_worker_packet_schema_success(isolated):
    result = invoke(isolated)
    assert result['status'] == 'complete_pending_supervisor'
    ledger = json.loads(isolated['ledger'].read_text())
    assert not any(r.get('open') for r in ledger['reservations'])
    assert len([x for x in ledger['entries'] if x.get('job') == c.JOB]) == 1


@pytest.mark.parametrize('fault', [
    'source_files_sha256', 'training_source_sha256', 'pipeline_complete_sha256',
    'artifact_inventory_sha256', 'missing_inventory', 'pipeline_contents',
    'changed_artifact', 'extra_artifact', 'study_root', 'results_root',
    'reservation_changed', 'forbidden_acceptance',
])
def test_pending_record_binds_actual_worker_artifacts(isolated, fault):
    case = isolated; mod = case['mod']
    def tamper(cmd, env=None):
        proc = case['produce'](cmd, env=env)
        own = case['root'] / c.NAME; report = own / mod.COMPLETE_NAME
        packet = json.loads(report.read_text())
        if fault.endswith('sha256'):
            packet[fault] = '0' * 64
        elif fault == 'missing_inventory':
            packet.pop('artifact_inventory')
        elif fault == 'pipeline_contents':
            packet['pipeline']['audit']['arm_results']['control']['streams']['checked_batches'] = 8
        elif fault == 'changed_artifact':
            (own / 'source' / c.FILES[0]).write_text('changed after worker audit')
        elif fault == 'extra_artifact':
            (own / 'unexpected.txt').write_text('not inventoried')
        elif fault in ('study_root', 'results_root'):
            packet[fault] = str(case['root'] / 'different')
        elif fault == 'reservation_changed':
            ledger = json.loads(case['ledger'].read_text())
            ledger['reservations'][-1]['purpose'] = 'modified during subprocess'
            case['ledger'].write_text(json.dumps(ledger))
        elif fault == 'forbidden_acceptance':
            (own / 'AUDIT_PASSED.json').write_text('{}')
        report.write_text(json.dumps(packet))
        return proc
    with pytest.raises((ValueError, RuntimeError, OSError)):
        invoke(case, popen=tamper)
    no_pending(case)
    if fault == 'reservation_changed':
        ledger = json.loads(case['ledger'].read_text())
        assert ledger['reservations'][-1]['open'] is True
        assert ledger['reservations'][-1]['purpose'] == 'modified during subprocess'
        assert not any(e.get('job') == c.JOB for e in ledger['entries'])


@pytest.mark.parametrize('failing_commit', [3, 4])
def test_final_or_settlement_commit_failure_cannot_return_success(isolated, failing_commit):
    case = isolated; vol = case['volume']; count = 0
    def commit():
        nonlocal count
        count += 1
        if count == failing_commit:
            raise OSError('INDEPENDENT_COMMIT_FAILURE')
    vol.commit = commit
    with pytest.raises((ValueError, RuntimeError, OSError)):
        invoke(case)
    no_pending(case)
    ledger = json.loads(case['ledger'].read_text())
    assert any(r.get('open') for r in ledger['reservations'])
    assert not any(e.get('job') == c.JOB for e in ledger['entries'])


def test_original_error_retained_with_all_secondary_commit_notes(isolated):
    case = isolated; count = 0
    def commit():
        nonlocal count
        count += 1
        if count >= 3:
            raise OSError('SECONDARY_COMMIT_FAILURE')
    case['volume'].commit = commit
    primary = RuntimeError('PRIMARY_POPEN_FAILURE')
    def fail(*a, **k): raise primary
    with pytest.raises(RuntimeError) as caught:
        invoke(case, popen=fail)
    assert caught.value is primary
    notes = str(getattr(primary, 'wrapper_secondary_failures', [])) + str(getattr(primary, '__notes__', []))
    assert 'SECONDARY_COMMIT_FAILURE' in notes
    assert any(r.get('open') for r in json.loads(case['ledger'].read_text())['reservations'])


@pytest.mark.parametrize('guard', ['existing_output', 'wrong_review_hash', 'existing_reservation'])
def test_guard_failure_must_not_settle_another_invocation_reservation(isolated, guard):
    case = isolated; mod = case['mod']
    ledger = json.loads(case['ledger'].read_text())
    ledger['reservations'].append(dict(job=c.JOB, open=True, reserved_usd=c.RESERVE,
                                       timeout_s=c.TIMEOUT+c.STARTUP, created_unix=1.,
                                       purpose='owned by a prior invocation'))
    budget_v3.refresh(ledger); case['ledger'].write_text(json.dumps(ledger))
    before = case['ledger'].read_bytes()
    if guard == 'existing_output':
        (case['root'] / c.NAME).mkdir()
        (case['root'] / c.NAME / 'owner.txt').write_text('prior invocation')
    elif guard == 'wrong_review_hash':
        case['digest'] = '0' * 64
    with pytest.raises((ValueError, RuntimeError)):
        invoke(case)
    assert case['ledger'].read_bytes() == before, 'Never settle an unowned reservation in finally'
    assert case['calls'] == 0
    assert case['volume'].commits == 0, 'A failed preflight owns no volume commit'
    assert not (case['root'] / c.NAME / 'FAILED.json').exists()


def test_rollback_io_error_cannot_mask_original_commit_error(isolated, monkeypatch):
    case = isolated; mod = case['mod']; primary = RuntimeError('PRIMARY_COMMIT')
    ledger = json.loads(case['ledger'].read_text())
    original_write = Path.write_bytes
    def write(path, payload):
        if path == case['ledger']:
            raise OSError('SECONDARY_ROLLBACK_IO')
        return original_write(path, payload)
    def commit(): raise primary
    case['volume'].commit = commit
    monkeypatch.setattr(Path, 'write_bytes', write)
    with pytest.raises(RuntimeError) as caught:
        mod.save_ledger(ledger, volume=case['volume'])
    assert caught.value is primary
    notes = str(getattr(primary, 'wrapper_secondary_failures', [])) + str(getattr(primary, '__notes__', []))
    assert 'SECONDARY_ROLLBACK_IO' in notes


@pytest.mark.parametrize('failed_commit_number', [1, 4])
def test_uncertain_rollback_state_is_never_committed_later(
        isolated, monkeypatch, failed_commit_number):
    """The cloud simulation retains only successful commit snapshots."""
    case = isolated
    commits = []
    cloud_snapshots = []
    original_write = Path.write_bytes
    primary = OSError('PRIMARY_VOLUME_COMMIT')

    def write(path, payload):
        if path == case['ledger']:
            raise OSError('UNCERTAIN_LOCAL_ROLLBACK')
        return original_write(path, payload)

    def commit():
        commits.append(json.loads(case['ledger'].read_text()))
        if len(commits) == failed_commit_number:
            raise primary
        cloud_snapshots.append(copy.deepcopy(commits[-1]))

    monkeypatch.setattr(Path, 'write_bytes', write)
    case['volume'].commit = commit
    with pytest.raises((RuntimeError, OSError)):
        invoke(case)
    assert len(commits) == failed_commit_number, 'No later commit after uncertain ledger rollback'
    assert not any(e.get('job') == c.JOB for state in cloud_snapshots
                   for e in state['entries']), 'Uncommitted closure must never reach cloud'
    if failed_commit_number == 1:
        assert case['calls'] == 0
    no_pending(case)


def test_failed_teardown_cannot_settle_live_process(isolated):
    case = isolated; clock = [0.]
    class Alive:
        returncode = None
        def poll(self): return None
        def terminate(self): raise OSError('TERMINATE_FAILED')
        def kill(self): raise OSError('KILL_FAILED')
        def wait(self, timeout): raise OSError('WAIT_FAILED')
    def sleep(seconds): clock[0] += c.TIMEOUT
    with pytest.raises(TimeoutError) as caught:
        invoke(case, popen=lambda *a, **k: Alive(), monotonic=lambda: clock[0], sleep=sleep)
    ledger = json.loads(case['ledger'].read_text())
    assert any(r.get('open') for r in ledger['reservations'])
    assert not any(e.get('job') == c.JOB for e in ledger['entries'])
    notes = str(getattr(caught.value, 'wrapper_secondary_failures', [])) + str(getattr(caught.value, '__notes__', []))
    assert 'TERMINATE_FAILED' in notes


@pytest.mark.parametrize('alias_kind', ['campaign_root', 'source_parent'])
def test_staged_evidence_refuses_parent_aliases(isolated, tmp_path, monkeypatch, alias_kind):
    case = isolated; mod = case['mod']
    if alias_kind == 'campaign_root':
        alias = tmp_path / 'campaign_alias'; alias.symlink_to(case['root'], target_is_directory=True)
        root = alias
    else:
        alias = tmp_path / 'source_alias'; alias.symlink_to(case['source'], target_is_directory=True)
        monkeypatch.setattr(mod, 'RESOURCE_EVIDENCE_DIR', alias / 'resource-evidence')
        root = case['root']
    with pytest.raises((ValueError, RuntimeError)):
        mod.install_staged_resource_evidence(root)


def test_budget_refusal_preserves_ledger_and_starts_no_subprocess(isolated):
    case = isolated
    ledger = json.loads(case['ledger'].read_text())
    prior_entries = copy.deepcopy(ledger['entries'])
    prior_reservations = copy.deepcopy(ledger['reservations'])
    # Append AFTER trusted 16-entry history: stay under CAP140, remaining < RESERVE,
    # but remaining+buffer would cover RESERVE — proving buffer is untouchable.
    # Do NOT append 55.666667 (spent 141.333 > 140 fails refresh before invoke).
    ledger['entries'].append(
        {'estimated_usd': 15.0, 'job': 'synthetic_post_history_charge'})
    budget_v3.refresh(ledger)
    case['ledger'].write_text(json.dumps(ledger))
    assert ledger['entries'][:16] == prior_entries
    assert ledger['reservations'] == prior_reservations
    assert ledger['estimated_spent_usd'] == pytest.approx(100.66666666666667)
    assert ledger['remaining_operating_usd'] == pytest.approx(39.33333333333333)
    assert ledger['remaining_operating_usd'] < c.RESERVE
    assert ledger['buffer_usd'] == 10.0
    assert ledger['remaining_operating_usd'] + ledger['buffer_usd'] > c.RESERVE
    before = case['ledger'].read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        invoke(case)
    assert case['ledger'].read_bytes() == before
    assert case['calls'] == 0
    assert case['volume'].commits == 0
    assert not (case['root'] / c.NAME).exists()


def test_reviewed_provider_mount_alias_is_not_a_child_symlink(isolated, tmp_path, monkeypatch):
    """Modal's /runs alias is allowed only when bound to the reviewed volume."""
    case = isolated; mod = case['mod']
    alias = tmp_path / 'logical_runs'
    alias.symlink_to(c.CANONICAL_RUNS, target_is_directory=True)
    logical_campaign = alias / c.CAMPAIGN
    monkeypatch.setattr(mod, 'ROOT', logical_campaign)
    monkeypatch.setattr(mod, 'OWN', logical_campaign / c.NAME)
    monkeypatch.setattr(mod.data, 'LOGICAL_RUNS', alias)
    monkeypatch.setattr(mod.data, 'CANONICAL_RUNS', c.CANONICAL_RUNS)
    case['root'] = logical_campaign  # Frozen worker emits its reviewed logical paths.
    # Real mount helper must make this distinction; the data-loader mock merely
    # avoids accessing cache/W0/MRI in a synthetic lifecycle test.
    result = invoke(case, campaign_root=logical_campaign)
    assert result['status'] == 'complete_pending_supervisor'


def test_local_image_build_cannot_silently_omit_required_evidence(isolated, monkeypatch, tmp_path):
    mod = isolated['mod']
    monkeypatch.setattr(mod, 'LOCAL_SMOKE_COMPLETE', tmp_path / 'missing.json')
    monkeypatch.setattr(modal := sys.modules['modal'], 'is_local', lambda: True, raising=False)
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        mod.stage_local_resource_evidence_into_image(mod.image)


# Historical pre-budget_v3 base18 only — never confuse with current base19 (c.FILES).
LEGACY_EIGHTEEN_RELS = tuple(
    'campaigns/elva_20261127/' + name for name in (
        'dropout_runner.py',
        'matched_dropout.py',
        'dropout_mask_audit.py',
        'dropout_checkpoint_audit.py',
        'dropout_parent_binding.py',
        'dropout_production_data.py',
        'mean_teacher_mount_contract.py',
        'dropout_bounded_sink.py',
        'dropout_wandb.py',
        'dropout_pipeline.py',
        'audit_dropout.py',
        'dropout_resource_bounds.py',
        'dropout_resource_plan.py',
        'budget_v2.py',
        'dropout_production_contract.py',
        'dropout_production_worker.py',
        'modal_dropout.py',
        'launch_dropout.py',
    ))


def staged_inert_sdk_wrapper_import(tmp_path, *, legacy_eighteen=False, omit_rel=None):
    """Staged wrapper import under inert fake Modal SDK (not MetaPathFinder NoModal).

    Distinct from Main's real NoModal scientific stage. Positive uses exact21;
    legacy base18 remains a separate negative from current base19.
    """
    repo = Path(__file__).resolve().parents[1]
    stage = tmp_path / 'image'
    stage.mkdir()
    if legacy_eighteen:
        rels = list(LEGACY_EIGHTEEN_RELS)
        assert 'campaigns/elva_20261127/budget_v3.py' not in rels
        assert len(rels) == 18
    else:
        rels = list(pkg.packaging_candidate_rels())
        assert len(rels) == 21
        assert 'campaigns/elva_20261127/budget_v3.py' in rels
    if omit_rel is not None:
        rels = [rel for rel in rels if rel != omit_rel]
        assert omit_rel not in rels
    for relative in rels:
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        original = repo / relative
        if original.exists():
            shutil.copyfile(original, target)
        else:
            # Do not imply the future launcher's review/existence gate passed.
            assert relative.endswith('/launch_dropout.py')
            target.write_text('# packaging-only absent-launcher sentinel\n')
    for original in (repo / 'fibroid').glob('*.py'):
        target = stage / 'fibroid' / original.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(original, target)
    evidence = stage / 'resource-evidence'
    evidence.mkdir()
    for relative, name in (
        ('dropout_smoke_v1_supervisor_review.json',
         'dropout_smoke_v1_supervisor_review.json'),
        ('remote/dropout_smoke_v1/SMOKE_COMPLETE.json', 'SMOKE_COMPLETE.json'),
    ):
        shutil.copyfile(repo / 'campaigns/elva_20261127/run_outputs' / relative,
                        evidence / name)
    script = r'''
import importlib, pathlib, sys, types
stage = pathlib.Path(sys.argv[1]).resolve()
repo = pathlib.Path(sys.argv[2]).resolve()
sys.path = [str(stage)] + [p for p in sys.path if p and pathlib.Path(p).resolve() != repo]
added_files = []
class Surface:
    def __init__(self, *a, **k): pass
    def function(self, **kwargs): return lambda fn: fn
    def local_entrypoint(self, **kwargs): return lambda fn: fn
    @classmethod
    def from_name(cls, *a, **k): return cls()
    @classmethod
    def debian_slim(cls, *a, **k): return cls()
    def pip_install(self, *a, **k): return self
    def env(self, *a, **k): return self
    def add_local_file(self, source, destination):
        added_files.append(str(destination))
        return self
    def with_mount_options(self, *a, **k): return self
# Inert SDK surface only — not a MetaPathFinder Modal block.
fake = types.ModuleType('modal')
fake.App = fake.Image = fake.Volume = fake.Secret = Surface
fake.is_local = lambda: False
sys.modules['modal'] = fake
contract = importlib.import_module('campaigns.elva_20261127.dropout_production_contract')
contract.SOURCE = stage
wrapper = importlib.import_module('campaigns.elva_20261127.modal_dropout')
wrapper.verify_image_resource_evidence()
pkg = importlib.import_module('campaigns.elva_20261127.dropout_packaging_contract')
expected = list(pkg.packaging_candidate_rels())
assert len(expected) == 21, expected
for rel in expected:
    path = stage / rel
    if not (path.is_file() and not path.is_symlink()):
        raise AssertionError('missing packaging candidate: ' + rel)
import hashlib as _hashlib
prod = importlib.import_module('campaigns.elva_20261127.dropout_production_contract')
base = {rel: _hashlib.sha256((stage / rel).read_bytes()).hexdigest()
        for rel in prod.FILES}
packaging = {rel: _hashlib.sha256((stage / rel).read_bytes()).hexdigest()
             for rel in expected}
pkg.verify_packaging_source_files(
    stage, base, packaging,
    packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])
expected_campaign = {str(stage / rel) for rel in expected}
actual_campaign = {x for x in added_files if pathlib.Path(x).relative_to(stage).parts[0] == 'campaigns' and x.endswith('.py')}
assert actual_campaign == expected_campaign, (actual_campaign, expected_campaign)
assert not (stage / 'campaigns/elva_20261127/run_outputs').exists()
for name, module in list(sys.modules.items()):
    if name.startswith(('campaigns.elva_20261127.', 'fibroid.')):
        assert pathlib.Path(module.__file__).resolve().is_relative_to(stage), (name, module.__file__)
print('STAGED_INERT_SDK_WRAPPER_IMPORT_OK')
'''
    result = subprocess.run(
        [sys.executable, '-c', script, str(stage), str(repo)],
        cwd=tmp_path, env={**os.environ, 'PYTHONPATH': str(stage)},
        capture_output=True, text=True, timeout=45)
    return result


def test_fresh_remote_style_import_without_checkout_run_outputs(tmp_path):
    """Exact21 inert-SDK wrapper import; not Main's MetaPathFinder NoModal scientific stage."""
    result = staged_inert_sdk_wrapper_import(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'STAGED_INERT_SDK_WRAPPER_IMPORT_OK' in result.stdout


def test_old_eighteen_source_package_remains_incomplete(tmp_path):
    """Distinct legacy base18 (no budget_v3) negative — not the current base19 map."""
    assert len(LEGACY_EIGHTEEN_RELS) == 18
    assert 'campaigns/elva_20261127/budget_v3.py' not in LEGACY_EIGHTEEN_RELS
    assert len(c.FILES) == 19
    result = staged_inert_sdk_wrapper_import(tmp_path, legacy_eighteen=True)
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert ('audit_pilot' in combined or
            'dropout_packaging_contract' in combined or
            'Packaging' in combined or
            '21' in combined or
            'budget_v3' in combined), combined


def test_staged_inert_wrapper_missing_budget_v3_fails(tmp_path):
    result = staged_inert_sdk_wrapper_import(
        tmp_path, omit_rel='campaigns/elva_20261127/budget_v3.py')
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert 'budget_v3' in combined, combined


def test_staged_inert_wrapper_missing_audit_pilot_fails(tmp_path):
    result = staged_inert_sdk_wrapper_import(
        tmp_path, omit_rel='campaigns/elva_20261127/audit_pilot.py')
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert 'audit_pilot' in combined, combined


@pytest.mark.parametrize('fault', [
    'missing_map', 'none_helper', 'changed_helper_hash', 'changed_audit',
    'changed_fibroid', 'extra_source', 'missing_launcher',
])
def test_packaging_preflight_precedes_reservation_and_worker(isolated, fault):
    case = isolated
    before = case['ledger'].read_bytes()
    if fault == 'missing_map':
        case['review'].pop('packaging_source_files')
    elif fault == 'none_helper':
        case['review']['packaging_helper_sha256'] = None
    elif fault == 'changed_helper_hash':
        case['review']['packaging_helper_sha256'] = '0' * 64
    elif fault == 'changed_audit':
        (case['source'] / pkg.AUDIT_PILOT_REL).write_text('# corrupt audit\n')
    elif fault == 'changed_fibroid':
        (case['source'] / 'fibroid/losses.py').write_text('# corrupt model source\n')
    elif fault == 'extra_source':
        (case['source'] / 'campaigns/__init__.py').write_text('# extra source\n')
    elif fault == 'missing_launcher':
        (case['source'] / pkg.LAUNCHER_REL).unlink()
    case['raw'] = json.dumps(case['review'])
    case['digest'] = hashlib.sha256(case['raw'].encode()).hexdigest()
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError, KeyError)):
        invoke(case)
    assert case['calls'] == 0
    assert case['volume'].commits == 0
    assert case['ledger'].read_bytes() == before
    assert not (case['root'] / c.NAME).exists()


@pytest.mark.parametrize('relative', [
    pkg.AUDIT_PILOT_REL, pkg.PACKAGING_HELPER_REL, 'fibroid/losses.py',
])
def test_late_packaging_mutation_rejects_pending_success(isolated, relative):
    case = isolated
    def mutate(cmd, env=None):
        proc = case['produce'](cmd, env=env)
        target = case['source'] / relative
        target.write_text(target.read_text() + '\n# late corruption\n')
        return proc
    with pytest.raises((ValueError, RuntimeError, OSError)):
        invoke(case, popen=mutate)
    assert case['calls'] == 1
    no_pending(case)
    assert (case['root'] / c.NAME / 'WRAPPER_FAILED.json').exists()


def test_saved_execution_snapshot_contains_exact_packaging_sources(isolated):
    case = isolated
    invoke(case)
    copied = case['root'] / c.NAME / 'source'
    assert pkg.verify_packaging_source_files(
        copied, case['review']['source_files'],
        case['review']['packaging_source_files'],
        packaging_helper_sha256=case['review']['packaging_helper_sha256']
    ) == case['review']['packaging_source_files']


@pytest.mark.parametrize('relative', [pkg.AUDIT_PILOT_REL, 'fibroid/losses.py'])
def test_snapshot_must_match_review_even_if_worker_inventories_changed_bytes(isolated, relative):
    case = isolated
    def mutate_before_inventory(cmd, env=None):
        target = case['root'] / c.NAME / 'source' / relative
        target.write_text(target.read_text() + '\n# changed saved source\n')
        return case['produce'](cmd, env=env)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        invoke(case, popen=mutate_before_inventory)
    assert case['calls'] == 1
    no_pending(case)


def test_provider_mapping_is_revalidated_after_worker(isolated, monkeypatch):
    case = isolated
    original = case['mod'].resolve_staging_campaign_root
    def changed_after_worker(root):
        if case['calls']:
            raise ValueError('PROVIDER_MAPPING_CHANGED_AFTER_WORKER')
        return original(root)
    monkeypatch.setattr(case['mod'], 'resolve_staging_campaign_root', changed_after_worker)
    with pytest.raises(ValueError, match='PROVIDER_MAPPING_CHANGED_AFTER_WORKER'):
        invoke(case)
    assert case['calls'] == 1
    no_pending(case)
