"""Synthetic local guards for the pure Dropout smoke worker.

Monkeypatches known mount/loader/profile/contract boundaries only. These
timings are NOT real cloud measurements and do not approve launch.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from campaigns.elva_20261127 import dropout_smoke_contract as c
from campaigns.elva_20261127 import dropout_smoke_worker as w
from campaigns.elva_20261127 import budget_v2


REPO = Path(__file__).resolve().parents[1]


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_ledger():
    spent = 84.0
    reserve = c.RESERVE
    return {
        'authorized_total_usd': budget_v2.TOTAL,
        'operating_cap_usd': budget_v2.CAP,
        'buffer_usd': budget_v2.BUFFER,
        'estimated_spent_usd': spent,
        'reserved_usd': reserve,
        'remaining_operating_usd': budget_v2.CAP - spent - reserve,
        'authorization_amendments': [{
            'id': budget_v2.AUTH_ID,
            'user_quote': budget_v2.AUTH_QUOTE,
            'additional_usd': 50,
            'prior_authorized_total_usd': 50,
            'new_authorized_total_usd': budget_v2.TOTAL,
        }],
        'entries': [{'job': 'native_detail_v1', 'estimated_usd': spent}],
        'reservations': [{
            'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
            'timeout_s': c.TIMEOUT + c.STARTUP,
        }],
    }


@pytest.fixture
def mounts(tmp_path, monkeypatch):
    inp, own_vol = tmp_path / 'input_volume', tmp_path / 'own_volume'
    inp.mkdir()
    own_vol.mkdir()
    (inp / 'cache256').mkdir()
    monkeypatch.setattr(w.data, 'CANONICAL_DATA', inp)
    monkeypatch.setattr(w.data, 'CANONICAL_RUNS', own_vol)
    monkeypatch.setattr(w.c, 'CANONICAL_RUNS', own_vol)
    monkeypatch.setattr(c, 'CANONICAL_RUNS', own_vol)
    for attr, target, name in [
        ('LOGICAL_DATA', inp, 'data'),
    ]:
        link = tmp_path / name
        link.symlink_to(target, target_is_directory=True)
        monkeypatch.setattr(w.data, attr, link)
    runs = tmp_path / 'runs'
    runs.symlink_to(own_vol, target_is_directory=True)
    monkeypatch.setattr(w.data, 'LOGICAL_RUNS', runs)
    monkeypatch.setattr(w, 'LOGICAL_RUNS', runs)
    monkeypatch.setattr(w, 'ROOT', runs / c.CAMPAIGN)
    monkeypatch.setattr(w, 'OWN', runs / c.CAMPAIGN / c.NAME)
    monkeypatch.setattr(w, 'FIXED_REVIEW', runs / c.CAMPAIGN / c.NAME / 'review.json')
    monkeypatch.setattr(w, 'LEDGER', runs / 'elva_campaign_20261116' / 'BUDGET_LEDGER_runtime.json')

    for name in w.parent.BOUND_FILES:
        path = own_vol / w.data.PARENT_RELATIVE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic path fixture, not decoded')
    w0 = own_vol / w.data.W0_RELATIVE
    w0.parent.mkdir(parents=True)
    torch.save({'model': {'synthetic.weight': torch.ones(1)}}, w0)
    monkeypatch.setattr(w.data, 'W0_SHA256', sha_file(w0))

    ledger_path = own_vol / 'elva_campaign_20261116' / 'BUDGET_LEDGER_runtime.json'
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(synthetic_ledger()))
    return inp, own_vol, runs


@pytest.fixture
def source_root(tmp_path, monkeypatch):
    root = tmp_path / 'opt_elva'
    inventory = {}
    for relative in c.FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        real = REPO / relative
        payload = real.read_bytes() if real.is_file() else (relative + '\n').encode()
        path.write_bytes(payload)
        inventory[relative] = sha_file(path)
    monkeypatch.setattr(w.c, 'SOURCE', root)
    monkeypatch.setattr(c, 'SOURCE', root)
    return root, inventory


def write_review(runs, inventory, **overrides):
    own = runs / c.CAMPAIGN / c.NAME
    own.mkdir(parents=True, exist_ok=True)
    review_path = own / 'review.json'
    body = {
        'status': 'approved_bounded_dropout_resource_smoke',
        'execution': c.NAME,
        'training_source_sha256': w.parent.SOURCE,
        'source_files': dict(inventory),
        'required_evidence': dict(c.PRIOR),
        'resources': dict(c.RESOURCES),
        'timeout_seconds': c.TIMEOUT,
        'startup_seconds': c.STARTUP,
        'reservation_max_usd': c.RESERVE,
        'updates_per_arm': 8,
        'arms': list(w.runner.ARMS),
        'production_protocol': dict(w.runner.PRODUCTION_FIXED),
        'user_authorized_continuation': True,
        'include_source': False,
        'invocation': 'spawn',
        'test_pixels_loaded': 0,
        'smoke_weights_reused': False,
        'network_uploads': False,
        'efficacy_claim': False,
        'tests_passed': 389,
        'tests_failed': 0,
        'tests_errors': 0,
        'tests_skipped': 0,
        'test_report_sha256': 'a' * 64,
        'independent_source_review_sha256': 'b' * 64,
    }
    body.update(overrides)
    if 'source_files' in overrides:
        body['source_files'] = overrides['source_files']
    review_path.write_text(json.dumps(body, sort_keys=True, indent=2) + '\n')
    return review_path, sha_file(review_path)


def synthetic_prepared(own_vol, inp, environment, compute):
    train = [{'id': f't{i:03d}', 'image': torch.zeros(2, 8, 8),
              'labels': torch.zeros(2, 8, 8),
              'myoma': torch.zeros(2, 8, 8, dtype=torch.bool),
              'voxel_ml': 1.0} for i in range(204)]
    val = []
    for i in range(36):
        depth = 23 if i < 32 else 22
        val.append({'id': f'v{i:03d}', 'image': torch.zeros(depth, 8, 8),
                    'labels': torch.zeros(depth, 8, 8),
                    'myoma': torch.zeros(depth, 8, 8, dtype=torch.bool),
                    'voxel_ml': 1.0})
    assert sum(len(case['image']) for case in val) == 824
    inventory = {
        'train': w.parent.case_tensor_inventory(train),
        'validation': w.parent.case_tensor_inventory(val),
    }
    roots = {
        'parent': own_vol / w.data.PARENT_RELATIVE,
        'cache': inp / 'cache256',
        'w0': own_vol / w.data.W0_RELATIVE,
        'mount_proof': {'input': {}, 'output': {}},
    }
    binding = {
        'config': {
            'environment': copy.deepcopy(environment),
            'compute': copy.deepcopy(compute),
            'arm': 'control',
            'additional_epochs': 12,
            'steps_per_epoch': 291,
            'batch_size': 16,
            'seed': 0,
            'matched_dropout_seed': 0,
            'slices': 1,
            'lr': 1e-4,
            'weight_decay': 1e-4,
            'model_channels': [32, 64, 128, 256],
            'split_hash': '0' * 16,
        },
        'split': {
            'train': [case['id'] for case in train],
            'validation': [case['id'] for case in val],
            'test_not_loaded': [f'x{i:03d}' for i in range(60)],
        },
        'parent_streams': {'1': [{'step': i} for i in range(291)]},
        'cache_inventory': {'files': []},
    }
    return {
        'binding': binding,
        'train': train,
        'validation': val,
        'actual_tensor_inventory': inventory,
        'initial_state': {'synthetic.weight': torch.ones(1)},
        'w0_path': roots['w0'],
        'w0_file_sha256': w.data.W0_SHA256,
        'roots': roots,
        'test_pixels_loaded': 0,
        'writes': False,
        'network': False,
        'launch_approval': False,
    }


def install_runtime(monkeypatch, environment=None, compute=None):
    environment = environment or {
        'torch': '2.5.1', 'numpy': '1.26', 'python': '3.11',
        'machine': 'x86_64', 'cpu_capability': 'NO AVX',
        'capability_override': 'default', 'torch_threads': 4,
        'cuda_build': None,
    }
    compute = compute or {
        'cudnn_deterministic': True, 'cudnn_benchmark': False,
        'cudnn_allow_tf32': True, 'matmul_allow_tf32': False, 'gpu': 'NVIDIA A10G',
    }
    monkeypatch.setattr(w.env, 'numerical_environment', lambda: copy.deepcopy(environment))
    monkeypatch.setattr(w.runner, 'measured_compute', lambda: copy.deepcopy(compute))
    monkeypatch.setattr(w.p, 'source_digest', lambda: w.parent.SOURCE)
    return environment, compute


def install_contract_guards(monkeypatch, inventory):
    calls = []

    def verify_source_files(source_root, review):
        calls.append(('verify_source', str(source_root)))
        c.check_review(review, inventory)
        return dict(inventory)

    def check_prior(campaign_root):
        calls.append(('prior', str(campaign_root)))
        return {'native_audit_sha256': c.NATIVE_AUDIT_SHA,
                'parent_stays_incomplete': True, 'writes': False}

    monkeypatch.setattr(w.c, 'verify_source_files', verify_source_files)
    monkeypatch.setattr(w.c, 'check_prior', check_prior)
    # Real check_open_reservation against synthetic ledger file.
    return calls


def install_happy_path(monkeypatch, mounts, source_root, *, fail_profile=False):
    inp, own_vol, runs = mounts
    _, inventory = source_root
    environment, compute = install_runtime(monkeypatch)
    review_path, digest = write_review(runs, inventory)
    prepared = synthetic_prepared(own_vol, inp, environment, compute)
    order = []
    contract_calls = install_contract_guards(monkeypatch, inventory)

    def prepare(**kwargs):
        order.append('prepare')
        assert kwargs['environment'] == environment and kwargs['compute'] == compute
        result = copy.deepcopy(prepared)
        # Match production_data: roots come from verified_roots(), not a parallel invention.
        result['roots'] = w.data.verified_roots()
        result['w0_path'] = result['roots']['w0']
        return result

    def profile_pair(root, **kwargs):
        order.append('profile')
        assert kwargs['mode'] == 'real_data' and kwargs['updates'] == 8
        assert set(kwargs['configs']) == set(w.runner.ARMS)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        if fail_profile:
            raise RuntimeError('synthetic profile failure')
        arms = {}
        for arm in w.runner.ARMS:
            arm_root = root / arm
            arm_root.mkdir()
            (arm_root / 'smoke.pt').write_bytes(b'smoke-checkpoint-' + arm.encode())
            (arm_root / 'smoke_streams.json').write_text('[]')
            qual = arm_root / 'qualitative' / 'final'
            qual.mkdir(parents=True)
            (qual / 'dummy.jpg').write_bytes(b'jpg')
            arms[arm] = {
                'arm': arm, 'measured_updates': 8,
                'input_preflight_epoch_seconds': 0.1,
                'update_seconds': 0.2,
                'update_observations_seconds': [0.2] * 8,
                'validation_all_supplied_seconds': 0.3,
                'w0_all_supplied_seconds': 0.05,
                'export_all_supplied_slices_seconds': 0.4,
                'audit_input_and_mask_batch_seconds': 0.01,
                'audit_infer_and_decode_all_supplied_seconds': 0.5,
                'checkpoint_write_seconds': 0.02,
                'checkpoint_sha256': sha_file(arm_root / 'smoke.pt'),
                'initialization_sha256': 'a' * 64,
                'checkpoint_inspection': {'ok': True},
                'output_audit': {
                    'probability_volumes': 36, 'decoded_montages': 1,
                    'maximum_reinference_error': 0.0, 'image_hashes': {},
                },
                'smoke_weights_reused': False,
                'efficacy_claim': False,
                'private_logging_measured': False,
            }
        result = {
            'status': 'dropout_resource_kernels_measured_not_reviewed',
            'execution': c.NAME, 'mode': 'real_data', 'arms': arms,
            'test_pixels_loaded': 0, 'network': False, 'launch_approval': False,
            'smoke_weights_reused': False, 'efficacy_claim': False,
        }
        w.p.atomic_write_json(root / 'KERNEL_PROFILE.json', result)
        return result

    def reload(*a, **k):
        order.append('reload')
        return {
            'binding': prepared['binding'],
            'train': prepared['train'],
            'validation': prepared['validation'],
            'actual_tensor_inventory': copy.deepcopy(prepared['actual_tensor_inventory']),
            'test_pixels_loaded': 0, 'writes': False,
        }

    monkeypatch.setattr(w.data, 'prepare_production_data', prepare)
    monkeypatch.setattr(w.smoke, 'profile_pair', profile_pair)
    monkeypatch.setattr(w.parent, 'load_production_data', reload)
    monkeypatch.setattr(w.shutil, 'disk_usage',
                        lambda path: SimpleNamespace(
                            free=20 * 1024 ** 3, total=40 * 1024 ** 3, used=20 * 1024 ** 3))
    monkeypatch.setattr(
        w.runner, 'build_dropout_config',
        lambda parent_control, *, arm, fixture_mode='production': {
            'arm': arm, 'dropout_p': w.runner.ARM_P[arm], 'fixture_mode': fixture_mode,
            'execution': w.runner.EXECUTION, 'steps_per_epoch': 291,
        })
    return digest, order, prepared, review_path, contract_calls


def test_staging_import_has_no_modal_dependency():
    mod = importlib.import_module('campaigns.elva_20261127.dropout_smoke_worker')
    source = Path(mod.__file__).read_text()
    assert 'import modal' not in source and 'from modal' not in source
    assert 'modal_dropout_smoke' not in source
    assert 'launch_dropout_smoke' not in source
    assert not hasattr(mod, 'app') and not hasattr(mod, 'launch')


def test_runtime_flags_match_archived_parent_without_mocking_measured_compute():
    parent = json.loads((REPO / 'campaigns/elva_20261127/run_outputs/remote/'
                         'paired_repair_v2/results/control/config.json').read_text())
    original = {key: getattr(torch.backends.cudnn, key)
                for key in ('allow_tf32', 'benchmark', 'deterministic')}
    matmul = torch.backends.cuda.matmul.allow_tf32
    threads = torch.get_num_threads()
    try:
        w.apply_deterministic_runtime()
        actual = w.runner.measured_compute()  # real backend flags, not mocked
        for key in ('cudnn_allow_tf32', 'cudnn_benchmark',
                    'cudnn_deterministic', 'matmul_allow_tf32'):
            assert actual[key] == parent['compute'][key], key
        assert actual['cudnn_allow_tf32'] is True
        assert actual['matmul_allow_tf32'] is False
    finally:
        for key, value in original.items():
            setattr(torch.backends.cudnn, key, value)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.set_num_threads(threads)


def test_private_logging_bound_exact_resource_bounds_schema():
    bound = w.private_logging_bound()
    assert bound == {
        'kind': 'enforced_unix_wall_deadlines_not_measured_upload_time',
        'source_sha256': hashlib.sha256(
            Path(w.bounded_sink.__file__).read_bytes()).hexdigest(),
        'init_seconds': 180, 'epoch_log_seconds': 30,
        'epoch_log_calls_per_arm': 13, 'finish_seconds': 900,
        'failure_cleanup_seconds': 60, 'arms': 2,
        'pair_allowance_seconds': 3060,
    }
    assert 'private_logging_was_measured' not in bound


def test_uses_contract_files_and_name():
    assert w.c.NAME == 'dropout_smoke_v1'
    assert w.c.TIMEOUT == 1800 and w.c.STARTUP == 300
    assert abs(w.c.RESERVE - 1.666667) < 1e-6
    assert len(c.FILES) == 17
    assert 'campaigns/elva_20261127/dropout_smoke_worker.py' in c.FILES
    assert 'campaigns/elva_20261127/launch_dropout_smoke.py' in c.FILES
    assert 'campaigns/elva_20261127/modal_dropout_smoke.py' in c.FILES


def test_cli_flags_match_wrapper_interface():
    source = Path(w.__file__).read_text()
    assert "'--review'" in source or '"--review"' in source
    assert '--expected-review-sha256' in source
    assert 'def worker(' in source


def test_happy_path_pending_review_not_acceptance(mounts, source_root, monkeypatch):
    digest, order, _, review_path, contract_calls = install_happy_path(
        monkeypatch, mounts, source_root)
    report = w.worker(review_path, digest, device='cpu')
    assert order == ['prepare', 'profile', 'reload']
    assert any(call[0] == 'verify_source' for call in contract_calls)
    assert any(call[0] == 'prior' for call in contract_calls)
    assert report['status'] == 'dropout_resource_smoke_complete_pending_independent_review'
    assert report['execution'] == c.NAME
    assert report['smoke_weights_reused'] is False
    assert report['launch_approval'] is False
    assert report['resource_acceptance'] is False
    assert report['reviewed_real_dropout_resource_smoke'] is False
    assert report['private_logging_bound']['pair_allowance_seconds'] == 3060
    assert 'private_logging_was_measured' not in report['private_logging_bound']
    assert report['private_logging_was_measured'] is False
    assert report['shared_input_writes'] is False
    assert report['ledger_writes'] is False
    assert report['own_output_writes'] is True
    assert 'writes' not in report
    assert report['load_and_verify_all_240_seconds'] > 0
    assert report['audit_reload_and_verify_all_240_seconds'] > 0
    assert report['process_peak_rss_bytes'] > 0
    assert report['cloud_free_bytes'] > 0
    assert report['projected_output_bytes'] > 0
    assert math.isfinite(report['peak_ram_mib'])
    own = mounts[2] / c.CAMPAIGN / c.NAME
    assert (own / 'WORKER_STARTED.json').is_file()
    assert (own / 'SMOKE_COMPLETE.json').is_file()


def test_wrong_review_path_before_prepare(mounts, source_root, monkeypatch, tmp_path):
    _, inventory = source_root
    install_runtime(monkeypatch)
    install_contract_guards(monkeypatch, inventory)
    write_review(mounts[2], inventory)
    other = tmp_path / 'other_review.json'
    other.write_text('{}')
    called = []
    monkeypatch.setattr(w.data, 'prepare_production_data',
                        lambda **k: called.append(1) or pytest.fail('prepared'))
    with pytest.raises(ValueError, match='[Cc]anonical|[Ff]ixed'):
        w.worker(other, 'a' * 64, device='cpu')
    assert called == []


def test_wrong_expected_sha_before_prepare(mounts, source_root, monkeypatch):
    _, inventory = source_root
    install_runtime(monkeypatch)
    install_contract_guards(monkeypatch, inventory)
    review_path, _ = write_review(mounts[2], inventory)
    called = []
    monkeypatch.setattr(w.data, 'prepare_production_data',
                        lambda **k: called.append(1) or pytest.fail('prepared'))
    with pytest.raises(ValueError, match='SHA'):
        w.worker(review_path, 'f' * 64, device='cpu')
    assert called == []


@pytest.mark.parametrize('field,value', [
    ('status', 'wrong'),
    ('execution', 'other'),
    ('updates_per_arm', 7),
    ('test_pixels_loaded', 1),
    ('include_source', True),
    ('smoke_weights_reused', True),
    ('resources', {'gpu': 'A10G', 'cpu_max': 4, 'ram_max_mib': 16384, 'retries': 1}),
])
def test_review_rejected_before_prepare(mounts, source_root, monkeypatch, field, value):
    _, inventory = source_root
    install_runtime(monkeypatch)
    install_contract_guards(monkeypatch, inventory)
    review_path, digest = write_review(mounts[2], inventory, **{field: value})
    called = []
    monkeypatch.setattr(w.data, 'prepare_production_data',
                        lambda **k: called.append('prepare') or pytest.fail('prepared'))
    with pytest.raises(ValueError):
        w.worker(review_path, digest, device='cpu')
    assert called == []


def test_empty_source_manifest_rejected(mounts, source_root, monkeypatch):
    install_runtime(monkeypatch)
    install_contract_guards(monkeypatch, {})
    review_path, digest = write_review(mounts[2], {})
    with pytest.raises(ValueError, match='allowlist|source|Exact'):
        w.worker(review_path, digest, device='cpu')


def test_existing_complete_identity_refused(mounts, source_root, monkeypatch):
    digest, _, _, review_path, _ = install_happy_path(monkeypatch, mounts, source_root)
    (review_path.parent / 'SMOKE_COMPLETE.json').write_text('{}')
    with pytest.raises(ValueError, match='[Ee]xisting|identity'):
        w.worker(review_path, digest, device='cpu')


def test_existing_worker_started_refused(mounts, source_root, monkeypatch):
    digest, _, _, review_path, _ = install_happy_path(monkeypatch, mounts, source_root)
    (review_path.parent / 'WORKER_STARTED.json').write_text('{}')
    with pytest.raises(ValueError, match='[Ee]xisting|identity'):
        w.worker(review_path, digest, device='cpu')


def test_failure_preserves_own_failed_marker(mounts, source_root, monkeypatch):
    digest, order, _, review_path, _ = install_happy_path(
        monkeypatch, mounts, source_root, fail_profile=True)
    with pytest.raises(RuntimeError, match='synthetic profile failure'):
        w.worker(review_path, digest, device='cpu')
    assert order == ['prepare', 'profile']
    failed = review_path.parent / 'FAILED.json'
    assert failed.is_file()
    body = json.loads(failed.read_text())
    assert body['type'] == 'RuntimeError'
    assert body['launch_approval'] is False
    assert not (review_path.parent / 'SMOKE_COMPLETE.json').exists()


def test_no_overwrite_second_run(mounts, source_root, monkeypatch):
    digest, _, _, review_path, _ = install_happy_path(monkeypatch, mounts, source_root)
    w.worker(review_path, digest, device='cpu')
    with pytest.raises(ValueError, match='[Ee]xisting|identity'):
        w.worker(review_path, digest, device='cpu')


def test_reload_inventory_mismatch_fails(mounts, source_root, monkeypatch):
    digest, order, prepared, review_path, _ = install_happy_path(
        monkeypatch, mounts, source_root)

    def bad_reload(*a, **k):
        order.append('reload')
        inv = copy.deepcopy(prepared['actual_tensor_inventory'])
        inv['train'][0]['image_sha256'] = 'b' * 64
        return {'actual_tensor_inventory': inv, 'test_pixels_loaded': 0, 'writes': False}

    monkeypatch.setattr(w.parent, 'load_production_data', bad_reload)
    with pytest.raises(ValueError, match='[Ii]nventory'):
        w.worker(review_path, digest, device='cpu')
    assert 'reload' in order


def test_missing_open_reservation_before_prepare(mounts, source_root, monkeypatch):
    _, inventory = source_root
    install_runtime(monkeypatch)
    install_contract_guards(monkeypatch, inventory)
    review_path, digest = write_review(mounts[2], inventory)
    ledger_path = mounts[1] / 'elva_campaign_20261116' / 'BUDGET_LEDGER_runtime.json'
    bad = synthetic_ledger()
    bad['reservations'] = []
    bad['reserved_usd'] = 0
    bad['remaining_operating_usd'] = budget_v2.CAP - bad['estimated_spent_usd']
    ledger_path.write_text(json.dumps(bad))
    called = []
    monkeypatch.setattr(w.data, 'prepare_production_data',
                        lambda **k: called.append(1) or pytest.fail('prepared'))
    with pytest.raises(ValueError, match='reservation'):
        w.worker(review_path, digest, device='cpu')
    assert called == []
