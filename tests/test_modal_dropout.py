"""Fake-SDK lifecycle tests for the ordinary Dropout production wrapper.

No live Modal hydrate/spawn, no network, no real campaign ledger mutation, no MRI,
no paid job. Injects a fake ``modal`` module before import.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_pipeline as pipe
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_production_worker as worker
from tests.test_dropout_production_worker_supervisor import schema_packet


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'campaigns/elva_20261127/run_outputs'


class _FakeSecret:
    @staticmethod
    def from_name(name):
        return {'secret': name}


class _FakeVolume:
    def __init__(self, name):
        self.name = name
        self.commits = 0
        self.read_only = False

    @classmethod
    def from_name(cls, name):
        return cls(name)

    def with_mount_options(self, read_only=False):
        self.read_only = read_only
        return self

    def commit(self):
        self.commits += 1


class _FakeImage:
    def __init__(self):
        self.files = []
        self.packages = None
        self.env_vars = None

    @classmethod
    def debian_slim(cls, python_version='3.11'):
        return cls()

    def pip_install(self, *packages):
        self.packages = packages
        return self

    def env(self, mapping):
        self.env_vars = dict(mapping)
        return self

    def add_local_file(self, src, dest):
        self.files.append((str(src), str(dest)))
        return self


class _FakeFn:
    def __init__(self, fn, kwargs):
        self.fn = fn
        self.kwargs = kwargs
        self.spawn_calls = []

    def __call__(self, *a, **k):
        return self.fn(*a, **k)

    def spawn(self, *a, **k):
        self.spawn_calls.append((a, k))
        return types.SimpleNamespace(object_id='fc-fake-test-only')


class _FakeApp:
    def __init__(self, name, include_source=False):
        self.name = name
        self.include_source = include_source
        self.functions = {}
        self.entrypoint = None

    def function(self, **kwargs):
        def deco(fn):
            wrapped = _FakeFn(fn, kwargs)
            self.functions[fn.__name__] = wrapped
            return wrapped
        return deco

    def local_entrypoint(self):
        def deco(fn):
            self.entrypoint = fn
            return fn
        return deco


def _install_fake_modal(monkeypatch):
    fake = types.ModuleType('modal')
    fake.App = _FakeApp
    fake.Image = _FakeImage
    fake.Volume = _FakeVolume
    fake.Secret = _FakeSecret
    monkeypatch.setitem(sys.modules, 'modal', fake)
    return fake


def _load_wrapper(monkeypatch):
    _install_fake_modal(monkeypatch)
    sys.modules.pop('campaigns.elva_20261127.modal_dropout', None)
    return importlib.import_module('campaigns.elva_20261127.modal_dropout')


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fitting_ledger():
    from tests.test_launch_dropout import fitting_ledger as _fitting
    return _fitting()


def current_ledger():
    """Insufficient under v3 after synthetic post-history charge."""
    from tests.test_launch_dropout import current_ledger as _current
    return _current()


def make_review(source_files, *, packaging_source_files, packaging_helper_sha256):
    return dict(
        status=c.REVIEW_STATUS,
        execution=c.NAME,
        job=c.JOB,
        output_relative=c.OUTPUT_RELATIVE,
        canonical_runs=str(c.CANONICAL_RUNS),
        volume_id=c.VOLUME_ID,
        staged_source_root=str(c.SOURCE),
        training_source_sha256=c.parent.SOURCE,
        w0_sha256=c.p.W0_EXPECTED_SHA256,
        source_files=source_files,
        packaging_source_files=packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256,
        required_evidence=copy.deepcopy(c.PRIOR),
        resources=c.RESOURCES,
        timeout_seconds=c.TIMEOUT,
        startup_seconds=c.STARTUP,
        reservation_max_usd=c.RESERVE,
        private_logging_seconds=c.PRIVATE_LOGGING_SECONDS,
        private_logging_was_measured=False,
        updates_per_arm=c.UPDATES_PER_ARM,
        arms=list(c.runner.ARMS),
        production_protocol=c.runner.PRODUCTION_FIXED,
        user_authorized_continuation=True,
        include_source=False,
        invocation='spawn',
        test_pixels_loaded=0,
        smoke_weights_reused=False,
        network_uploads_required=True,
        wandb_access_required='PRIVATE',
        efficacy_claim=False,
        launch_approval=False,
        resource_estimate_hours_note=(
            'conservative ~11h estimate is not a promise or efficacy claim'),
        smoke_complete_sha256=c.SMOKE_COMPLETE_SHA,
        smoke_supervisor_sha256=c.SMOKE_SUPERVISOR_SHA,
        tests_passed=526,
        tests_failed=0,
        tests_errors=0,
        tests_skipped=0,
        test_report_sha256='b' * 64,
        independent_source_review_sha256='c' * 64,
        immutable_archive_sha256='d' * 64,
    )


class Proc:
    def __init__(self, returncode=0, hang=False):
        self.returncode = returncode
        self._hang = hang
        self.terminated = False
        self.killed = False

    def poll(self):
        if self._hang:
            return None
        return self.returncode

    def terminate(self):
        self.terminated = True
        self._hang = False
        self.returncode = -15

    def kill(self):
        self.killed = True
        self._hang = False
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def write_real_pending(mod, own, review, digest, ledger_path, prior):
    """Write frozen worker-schema pending packet (same shape Main supervisor uses)."""
    study = own / 'study'
    study.mkdir(parents=True, exist_ok=True)
    (study / pipe.RESULTS_NAME).mkdir(parents=True, exist_ok=True)
    complete = schema_packet(study)
    packet_file = study / pipe.COMPLETE_NAME
    packet_file.write_text(json.dumps(complete))
    inventory = worker.inventory_tree(own)
    current = json.loads(ledger_path.read_text())
    packet = dict(
        status='ordinary_dropout_v1_production_complete_pending_supervisor',
        execution=c.NAME,
        job=c.JOB,
        study_relative=f'{c.CAMPAIGN}/{c.NAME}/study',
        study_root=str(study),
        results_root=str(study / pipe.RESULTS_NAME),
        review_sha256=digest,
        source_files_sha256=mod.p.json_sha(review['source_files']),
        training_source_sha256=c.parent.SOURCE,
        pipeline_complete_sha256=mod.file_sha(packet_file),
        artifact_inventory=inventory,
        artifact_inventory_sha256=mod.p.json_sha(
            {key: row['sha256'] for key, row in inventory.items()}),
        prior_evidence=prior,
        pipeline=complete,
        open_reservation=copy.deepcopy(current['reservations'][-1]),
        worker_elapsed_seconds=1.0,
        process_peak_rss_bytes=1024,
        peak_ram_mib=1 / 1024,
        test_pixels_loaded=0,
        smoke_weights_reused=False,
        acceptance_marker_written=False,
        launch_approval=False,
        supervisor_acceptance=False,
        ledger_writes=False,
        network={
            'worker_module_opens_sockets': False,
            'default_production_sink_may_network': True,
            'pipeline_network': complete['network'],
        },
        writes=True,
    )
    (own / mod.COMPLETE_NAME).write_text(json.dumps(packet))
    return packet


@pytest.fixture
def wrapper(tmp_path, monkeypatch):
    mod = _load_wrapper(monkeypatch)

    own_vol = (tmp_path / 'runs_vol').resolve()
    own_vol.mkdir()
    campaign = own_vol / c.CAMPAIGN
    campaign.mkdir()
    source = (tmp_path / 'opt_elva').resolve()
    source.mkdir()
    evidence = source / 'resource-evidence'
    evidence.mkdir()
    (evidence / 'dropout_smoke_v1_supervisor_review.json').write_bytes(
        (OUT / 'dropout_smoke_v1_supervisor_review.json').read_bytes())
    (evidence / 'SMOKE_COMPLETE.json').write_bytes(
        (OUT / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json').read_bytes())

    packaging = {}
    for relative in pkg.packaging_candidate_rels():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        real = REPO / relative
        if relative == pkg.LAUNCHER_REL and not real.is_file():
            path.write_text('def synthetic_launcher():\n    return None\n')
        elif real.is_file():
            path.write_bytes(real.read_bytes())
        else:
            path.write_bytes((relative + '\n').encode())
        packaging[relative] = sha_file(path)
    shutil.copytree(
        REPO / 'fibroid', source / 'fibroid',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    inventory = {rel: packaging[rel] for rel in c.FILES}
    helper_sha = packaging[pkg.PACKAGING_HELPER_REL]

    ledger_path = own_vol / 'elva_campaign_20261116' / 'BUDGET_LEDGER_runtime.json'
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(fitting_ledger()))

    volume = _FakeVolume('umd-fibroid-elva-runs')
    prior = {
        'smoke_complete_sha256': c.SMOKE_COMPLETE_SHA,
        'smoke_supervisor_sha256': c.SMOKE_SUPERVISOR_SHA,
        'launch_approval': False,
    }
    monkeypatch.setattr(mod, 'LEDGER', ledger_path)
    monkeypatch.setattr(mod, 'ROOT', campaign)
    monkeypatch.setattr(mod, 'OWN', campaign / c.NAME)
    monkeypatch.setattr(mod, 'SOURCE', source)
    monkeypatch.setattr(mod, 'RESOURCE_EVIDENCE_DIR', evidence)
    monkeypatch.setattr(mod, 'output_volume', volume)
    monkeypatch.setattr(mod.p, 'source_digest', lambda: c.parent.SOURCE)
    monkeypatch.setattr(mod.data, 'verified_roots', lambda: {'ok': True})
    monkeypatch.setattr(
        mod.c, 'verify_source_files',
        lambda root, item: dict(item['source_files']))
    monkeypatch.setattr(mod.c, 'check_prior', lambda root: copy.deepcopy(prior))

    review = make_review(
        inventory, packaging_source_files=packaging,
        packaging_helper_sha256=helper_sha)
    review_json = json.dumps(review)
    expected = hashlib.sha256(review_json.encode()).hexdigest()
    state = {'popen_calls': 0, 'proc': None}
    def fake_popen(cmd, env=None):
        state['popen_calls'] += 1
        assert cmd[:3] == ['python', '-m', mod.WORKER_MODULE]
        assert env['WANDB_ENTITY'] == mod.wandb_cfg.ENTITY
        dest = campaign / c.NAME
        write_real_pending(mod, dest, review, expected, ledger_path, prior)
        state['proc'] = Proc(returncode=0)
        return state['proc']

    return {
        'mod': mod,
        'campaign': campaign,
        'source': source,
        'volume': volume,
        'review': review,
        'review_json': review_json,
        'expected': expected,
        'ledger_path': ledger_path,
        'fake_popen': fake_popen,
        'state': state,
        'evidence': evidence,
        'prior': prior,
    }


def test_no_skip_budget_fit_check_parameter(wrapper):
    import inspect
    assert 'skip_budget_fit_check' not in inspect.signature(
        wrapper['mod'].experiment_body).parameters


def test_decorator_allowlist_and_readonly_input(wrapper):
    mod = wrapper['mod']
    kwargs = mod.app.functions['experiment'].kwargs
    assert kwargs['retries'] == 0
    assert kwargs['include_source'] is False
    assert kwargs['gpu'] == 'A10G'
    assert kwargs['timeout'] == c.TIMEOUT == 79740
    assert kwargs['startup_timeout'] == c.STARTUP == 300
    assert kwargs['cpu'] == (4, 4)
    assert kwargs['memory'] == (16384, 16384)
    assert kwargs['max_containers'] == 1
    assert kwargs['secrets'] == [{'secret': 'wandb'}]
    assert kwargs['volumes']['/data'].read_only is True
    assert kwargs['volumes']['/runs'].name == 'umd-fibroid-elva-runs'
    assert mod.app.include_source is False
    dests = [dest for _, dest in mod.image.files]
    for relative in pkg.packaging_candidate_rels():
        assert any(relative in dest for dest in dests), relative
    assert any(pkg.AUDIT_PILOT_REL in dest for dest in dests)
    assert any(pkg.PACKAGING_HELPER_REL in dest for dest in dests)
    assert any('resource-evidence' in dest for dest in dests)
    assert mod.image.env_vars['PYTHONPATH'] == '/opt/elva'


def test_missing_packaging_map_refuses_before_reserve(wrapper):
    mod = wrapper['mod']
    review = copy.deepcopy(wrapper['review'])
    del review['packaging_source_files']
    review_json = json.dumps(review)
    expected = hashlib.sha256(review_json.encode()).hexdigest()
    with pytest.raises(ValueError, match='packaging_source_files'):
        mod.experiment_body(
            review_json, expected,
            volume=wrapper['volume'], popen=wrapper['fake_popen'],
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    assert wrapper['state']['popen_calls'] == 0
    ledger = json.loads(wrapper['ledger_path'].read_text())
    assert not any(r.get('open') for r in ledger['reservations'])


def test_corrupted_staged_fibroid_refuses_before_reserve(wrapper):
    mod = wrapper['mod']
    target = next((wrapper['source'] / 'fibroid').glob('*.py'))
    target.write_text(target.read_text() + '\n# corrupt\n')
    with pytest.raises(ValueError, match='fibroid|digest|mismatch|SOURCE'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=wrapper['volume'], popen=wrapper['fake_popen'],
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    assert wrapper['state']['popen_calls'] == 0
    ledger = json.loads(wrapper['ledger_path'].read_text())
    assert not any(r.get('open') for r in ledger['reservations'])


def test_post_worker_packaging_mutation_rejects_pending(wrapper):
    mod = wrapper['mod']
    review = wrapper['review']
    expected = wrapper['expected']
    ledger_path = wrapper['ledger_path']
    prior = wrapper['prior']

    def popen(cmd, env=None):
        wrapper['state']['popen_calls'] += 1
        dest = wrapper['campaign'] / c.NAME
        write_real_pending(mod, dest, review, expected, ledger_path, prior)
        helper = wrapper['source'] / pkg.PACKAGING_HELPER_REL
        helper.write_bytes(helper.read_bytes() + b'\n# late\n')
        wrapper['state']['proc'] = Proc(returncode=0)
        return wrapper['state']['proc']

    with pytest.raises(ValueError, match='mutation|mismatch|packaging|digest'):
        mod.experiment_body(
            wrapper['review_json'], expected,
            volume=wrapper['volume'], popen=popen,
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    dest = wrapper['campaign'] / c.NAME
    assert not (dest / mod.COMPLETE_NAME).exists()
    assert (dest / 'WRAPPER_FAILED.json').is_file()
    ledger = json.loads(ledger_path.read_text())
    assert not any(r.get('open') for r in ledger['reservations'])
    failed_entries = [e for e in ledger['entries'] if e.get('job') == c.JOB]
    assert len(failed_entries) == 1
    assert failed_entries[0].get('status') == 'failed'


@pytest.mark.parametrize('relative', [pkg.AUDIT_PILOT_REL, 'fibroid/losses.py'])
def test_owned_source_mutation_before_inventory_rejects_pending(wrapper, relative):
    """Worker-changed OWN/source + fresh inventory must not become success."""
    mod = wrapper['mod']
    review = wrapper['review']
    expected = wrapper['expected']
    ledger_path = wrapper['ledger_path']
    prior = wrapper['prior']

    def popen(cmd, env=None):
        wrapper['state']['popen_calls'] += 1
        dest = wrapper['campaign'] / c.NAME
        target = dest / 'source' / relative
        target.write_bytes(target.read_bytes() + b'\n# changed saved source\n')
        write_real_pending(mod, dest, review, expected, ledger_path, prior)
        wrapper['state']['proc'] = Proc(returncode=0)
        return wrapper['state']['proc']

    with pytest.raises(
            ValueError,
            match='mutation|mismatch|packaging|digest|fibroid|SOURCE'):
        mod.experiment_body(
            wrapper['review_json'], expected,
            volume=wrapper['volume'], popen=popen,
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    dest = wrapper['campaign'] / c.NAME
    assert not (dest / mod.COMPLETE_NAME).exists()
    assert (dest / 'WRAPPER_FAILED.json').is_file()
    assert wrapper['state']['popen_calls'] == 1


def test_success_returns_packaging_before_after(wrapper, monkeypatch):
    mod = wrapper['mod']
    result = mod.experiment_body(
        wrapper['review_json'], wrapper['expected'],
        volume=wrapper['volume'], popen=wrapper['fake_popen'],
        sleep=lambda s: None, campaign_root=wrapper['campaign'],
        source_root=wrapper['source'])
    assert result['status'] == 'complete_pending_supervisor'
    assert result['packaging_before']['phase'] == 'before_worker'
    assert result['packaging_after']['phase'] == 'after_worker'
    assert len(result['packaging_before']['packaging_source_files']) == 21
    assert (result['packaging_before']['packaging_source_files']
            == result['packaging_after']['packaging_source_files'])
    assert 'staged' in result['packaging_after']
    assert 'owned_source' in result['packaging_after']
    owned = mod.canonical_owned_source_root(wrapper['campaign'])
    assert owned == (wrapper['campaign'] / c.NAME / 'source')
    for relative in pkg.packaging_candidate_rels():
        assert (owned / relative).is_file()
    assert pkg.staged_fibroid_digest(owned) == c.parent.SOURCE
    assert pkg.verify_packaging_source_files(
        owned, wrapper['review']['source_files'],
        wrapper['review']['packaging_source_files'],
        packaging_helper_sha256=wrapper['review']['packaging_helper_sha256']
    ) == wrapper['review']['packaging_source_files']


def test_resource_evidence_hash_and_symlink_refused(wrapper):
    mod = wrapper['mod']
    assert mod.verify_image_resource_evidence()['complete'] == c.SMOKE_COMPLETE_SHA
    bad = wrapper['evidence'] / 'SMOKE_COMPLETE.json'
    original = bad.read_bytes()
    bad.write_text('tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        mod.verify_image_resource_evidence()
    bad.write_bytes(original)

    dest = wrapper['campaign'].joinpath(*Path(c.SMOKE_SUPERVISOR_REL).parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(bad)
    with pytest.raises(ValueError, match='symlink|regular|mismatch'):
        mod.install_staged_resource_evidence(wrapper['campaign'])


def test_remote_import_skips_staging_when_explicitly_not_local(wrapper, monkeypatch):
    mod = wrapper['mod']
    monkeypatch.setattr(sys.modules['modal'], 'is_local', lambda: False, raising=False)
    img = mod.stage_local_resource_evidence_into_image(_FakeImage())
    assert img.files == []
    assert mod.verify_image_resource_evidence()['supervisor'] == c.SMOKE_SUPERVISOR_SHA


def test_local_image_build_fails_when_required_evidence_missing(wrapper, monkeypatch, tmp_path):
    mod = wrapper['mod']
    monkeypatch.setattr(sys.modules['modal'], 'is_local', lambda: True, raising=False)
    monkeypatch.setattr(mod, 'LOCAL_SMOKE_COMPLETE', tmp_path / 'missing.json')
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        mod.stage_local_resource_evidence_into_image(_FakeImage())


def test_current_cap_refuses_reserve_before_worker(wrapper):
    mod = wrapper['mod']
    wrapper['ledger_path'].write_text(json.dumps(current_ledger()))
    with pytest.raises(RuntimeError, match='Budget cap|summary mismatch'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=wrapper['volume'], popen=wrapper['fake_popen'],
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    assert wrapper['state']['popen_calls'] == 0
    ledger = json.loads(wrapper['ledger_path'].read_text())
    assert not any(r.get('open') for r in ledger['reservations'])


def test_duplicate_own_identity_refused(wrapper):
    mod = wrapper['mod']
    (wrapper['campaign'] / c.NAME).mkdir()
    with pytest.raises(ValueError, match='duplicate|identity|Existing'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=wrapper['volume'], popen=wrapper['fake_popen'],
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    assert wrapper['state']['popen_calls'] == 0


def test_reserve_before_subprocess_and_success_pending_only(wrapper, monkeypatch):
    mod = wrapper['mod']
    order = []
    real_save = mod.save_ledger

    def save(ledger, *, volume=None):
        order.append('reserve_commit')
        return real_save(ledger, volume=volume or wrapper['volume'])

    def popen(cmd, env=None):
        order.append('popen')
        ledger = json.loads(wrapper['ledger_path'].read_text())
        assert sum(1 for r in ledger['reservations'] if r.get('open')) == 1
        return wrapper['fake_popen'](cmd, env=env)

    monkeypatch.setattr(mod, 'save_ledger', save)
    result = mod.experiment_body(
        wrapper['review_json'], wrapper['expected'],
        volume=wrapper['volume'], popen=popen,
        sleep=lambda s: None, campaign_root=wrapper['campaign'],
        source_root=wrapper['source'])
    assert order.index('reserve_commit') < order.index('popen')
    assert result['status'] == 'complete_pending_supervisor'
    assert result['launch_approval'] is False
    assert result['supervisor_acceptance'] is False
    dest = wrapper['campaign'] / c.NAME
    assert (dest / mod.COMPLETE_NAME).is_file()
    assert not (dest / 'AUDIT_PASSED.json').exists()
    assert not (dest / 'PILOT_COMPLETE.json').exists()
    ledger = json.loads(wrapper['ledger_path'].read_text())
    assert not any(r.get('open') for r in ledger['reservations'])
    assert sum(1 for e in ledger['entries'] if e.get('job') == c.JOB) == 1


def test_nonzero_worker_exit_preserves_failure(wrapper):
    mod = wrapper['mod']

    def popen_fail(cmd, env=None):
        wrapper['state']['popen_calls'] += 1
        return Proc(returncode=2)

    with pytest.raises(ValueError, match='did not complete|PENDING'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=wrapper['volume'], popen=popen_fail,
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    dest = wrapper['campaign'] / c.NAME
    assert (dest / 'WRAPPER_FAILED.json').is_file()
    assert not (dest / mod.COMPLETE_NAME).exists()


def test_timeout_terminates_without_retry(wrapper):
    mod = wrapper['mod']
    clock = {'t': 0.0}

    def mono():
        return clock['t']

    def sleep(seconds):
        clock['t'] += max(float(seconds), c.TIMEOUT)

    def popen(cmd, env=None):
        wrapper['state']['popen_calls'] += 1
        return Proc(hang=True)

    with pytest.raises(TimeoutError, match='deadline|no automatic retry'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=wrapper['volume'], popen=popen,
            monotonic=mono, sleep=sleep,
            campaign_root=wrapper['campaign'], source_root=wrapper['source'])
    assert wrapper['state']['popen_calls'] == 1


def test_partial_completion_without_pending_refused(wrapper):
    mod = wrapper['mod']

    def popen(cmd, env=None):
        wrapper['state']['popen_calls'] += 1
        return Proc(returncode=0)

    with pytest.raises(ValueError, match='did not complete|PENDING'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=wrapper['volume'], popen=popen,
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])


def test_secondary_failure_record_does_not_mask_original(wrapper, monkeypatch):
    mod = wrapper['mod']
    primary = ValueError('PRIMARY_WORKER_FAILURE')

    def popen(cmd, env=None):
        wrapper['state']['popen_calls'] += 1
        raise primary

    def boom_write(*a, **k):
        raise OSError('SECONDARY_IO')

    monkeypatch.setattr(mod, 'write_wrapper_failure', boom_write)
    with pytest.raises(ValueError) as caught:
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=wrapper['volume'], popen=popen,
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    assert caught.value is primary
    assert 'SECONDARY_IO' in str(
        getattr(caught.value, 'wrapper_secondary_failures', []))


def test_final_commit_failure_rejects_pending_and_raises(wrapper):
    mod = wrapper['mod']
    volume = wrapper['volume']
    real_commit = volume.commit
    calls = {'n': 0}

    def flaky_commit():
        calls['n'] += 1
        # 1=reserve, 2=mkdir, 3=final success commit
        if calls['n'] == 3:
            raise OSError('FINAL_COMMIT_FAIL')
        return real_commit()

    volume.commit = flaky_commit
    with pytest.raises(RuntimeError, match='Final output commit failed'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=volume, popen=wrapper['fake_popen'],
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    dest = wrapper['campaign'] / c.NAME
    assert not (dest / mod.COMPLETE_NAME).exists()
    ledger = json.loads(wrapper['ledger_path'].read_text())
    assert any(r.get('open') for r in ledger['reservations'])
    assert not any(e.get('job') == c.JOB for e in ledger['entries'])


def test_settlement_commit_failure_rejects_pending_and_raises(wrapper):
    mod = wrapper['mod']
    volume = wrapper['volume']
    real_commit = volume.commit
    calls = {'n': 0}

    def flaky_commit():
        calls['n'] += 1
        # 1=reserve, 2=mkdir, 3=final, 4=settlement
        if calls['n'] == 4:
            raise OSError('SETTLE_COMMIT_FAIL')
        return real_commit()

    volume.commit = flaky_commit
    with pytest.raises(RuntimeError, match='Settlement commit failed'):
        mod.experiment_body(
            wrapper['review_json'], wrapper['expected'],
            volume=volume, popen=wrapper['fake_popen'],
            sleep=lambda s: None, campaign_root=wrapper['campaign'],
            source_root=wrapper['source'])
    dest = wrapper['campaign'] / c.NAME
    assert not (dest / mod.COMPLETE_NAME).exists()
    ledger = json.loads(wrapper['ledger_path'].read_text())
    assert any(r.get('open') for r in ledger['reservations'])
    assert not any(e.get('job') == c.JOB for e in ledger['entries'])


def test_launch_entrypoint_defined_but_tests_do_not_spawn(wrapper):
    mod = wrapper['mod']
    assert callable(mod.app.entrypoint)
    assert mod.experiment.spawn_calls == []


def test_budget_constants_unchanged_no_150(wrapper):
    assert budget_v3.TOTAL == 150.0
    assert budget_v3.CAP == 140.0
    assert budget_v3.BUFFER == 10.0
    assert budget_v2.TOTAL == 100.0
    assert budget_v2.CAP == 90.0
    assert budget_v2.BUFFER == 10.0
    text = Path(wrapper['mod'].__file__).read_text()
    assert 'authorized_total_usd=150' not in text
    assert 'TOTAL = 150' not in text
    assert 'skip_budget_fit_check' not in text
    assert c.RESERVE == pytest.approx(44.96666666666667)
    rem = current_ledger()['remaining_operating_usd']
    assert rem == pytest.approx(4.333333)
    assert c.RESERVE > rem
