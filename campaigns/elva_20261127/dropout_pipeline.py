"""Ordinary-Dropout train+audit composition — local preparation only.

Composes ``dropout_runner.run_dropout_pair`` then
``audit_dropout.audit_dropout_study``. No Modal/W&B import at module load, no
ledger writes, and no production acceptance markers.

Public ``run_dropout_pipeline`` is synthetic-only. Production must enter through
``run_production_pipeline``, which measures runtime, binds known
``prepare_production_data``, then uses a private compositor.
"""
from __future__ import annotations

import copy
import time
import uuid
from pathlib import Path

import torch

from campaigns.elva_20261127 import audit_dropout as audit
from campaigns.elva_20261127 import dropout_bounded_sink as bounded
from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_runner as runner
from fibroid import paired_augmentation as env
from fibroid import paired_continuation as p
from fibroid.experiment import file_sha256

EXECUTION = runner.EXECUTION
RESULTS_NAME = 'results'
COMPLETE_NAME = 'PIPELINE_COMPLETE.json'
FAILED_NAME = 'PIPELINE_FAILED.json'
REMAINING_GATES = (
    'immutable production worker/wrapper',
    'measured real-data resource smoke review',
    'budget reservation and CAMPAIGN_HOLD',
    'independent cloud/supervisor acceptance',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def clone_state(state):
    out = {}
    for key, value in state.items():
        out[key] = value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
    return out


def assert_study_root_absent(study_root):
    root = Path(study_root)
    require(not root.is_symlink() and not root.exists(),
            'Study output root already exists')


def verify_reviewed_sources(manifest, source_root):
    """Nonempty relative allowlist + on-disk hashes before any training output.

    Rejects a non-canonical source_root and every symlink component on the
    relative source path (intermediate aliases cannot bypass via resolve()).
    """
    audit.assert_reviewed_execution_sources(manifest)
    root = Path(source_root)
    require(root.is_dir() and not root.is_symlink(), 'Canonical source_root required')
    canonical_root = root.resolve(strict=True)
    require(canonical_root == root,
            'source_root must be a canonical path without symlink aliases')
    for name, sha in manifest.items():
        audit.assert_safe_source_path(name)
        cursor = root
        for part in Path(name).parts:
            cursor = cursor / part
            require(not cursor.is_symlink(),
                    f'Reviewed execution source symlink component refused: {name}')
        require(cursor.is_file() and not cursor.is_symlink(),
                f'Missing reviewed execution source: {name}')
        require(cursor.resolve(strict=True) == cursor,
                f'Reviewed execution source must be canonical: {name}')
        require(cursor.is_relative_to(canonical_root),
                f'Reviewed execution source escaped source_root: {name}')
        require(file_sha256(cursor) == sha,
                f'Reviewed execution-source hash mismatch: {name}')
    return p.json_sha(manifest)


def production_sink_factory(out, cfg):
    """Exact bounded private logger adapter; never NullSink or alternate backends."""
    return bounded.BoundedPrivateSink(out, cfg)


def resolve_production_sink_factory(sink_factory):
    """Production accepts ONLY None or the exact production_sink_factory object."""
    if sink_factory is None:
        return production_sink_factory
    require(sink_factory is production_sink_factory,
            'Production accepts only None or exact production_sink_factory; '
            'no aliases, subclasses, lambdas, or unbounded custom sinks')
    return production_sink_factory


def resolve_synthetic_sink_factory(sink_factory):
    return runner.NullSink if sink_factory is None else sink_factory


def measure_runtime():
    """Actual pinned threads/flags then live environment/compute measurement."""
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = env.numerical_environment()
    compute = runner.measured_compute()
    require(environment['torch_threads'] == 4, 'Four CPU threads required before measure')
    return environment, compute


def build_pair_configs(parent_control_config, *, fixture_mode, synthetic_overrides=None):
    control = runner.build_dropout_config(
        parent_control_config, arm='control', fixture_mode=fixture_mode,
        synthetic_overrides=synthetic_overrides)
    dropout = runner.build_dropout_config(
        parent_control_config, arm='ordinary_dropout', fixture_mode=fixture_mode,
        synthetic_overrides=synthetic_overrides)
    return control, dropout


def build_synthetic_expected(*, parent_control_config, parent_streams, split,
                             initial_state, synthetic_overrides):
    control, dropout = build_pair_configs(
        parent_control_config, fixture_mode='synthetic',
        synthetic_overrides=synthetic_overrides)
    digest = runner.parameter_digest(initial_state)
    require(synthetic_overrides.get('initialization_sha256') == digest,
            'Synthetic initialization digest mismatch')
    return {
        'fixture_mode': 'synthetic',
        'production_status': False,
        'control_config': control,
        'ordinary_dropout_config': dropout,
        'parent_streams': copy.deepcopy(parent_streams),
        'split': copy.deepcopy(split),
        'initial_state': clone_state(initial_state),
        'initialization_sha256': digest,
        'launch_approval': False,
        'acceptance_marker': False,
    }


def build_production_expected(*, prepared, reviewed_execution_sources, source_root):
    """Trusted auditor binding from known prepare_production_data only."""
    require(prepared.get('launch_approval') is False, 'Prepared data must not approve launch')
    require(prepared.get('test_pixels_loaded') == 0, 'Prepared data must not load test pixels')
    require(prepared.get('writes') is False, 'Prepared data must not claim shared writes')
    binding = prepared['binding']
    parent_control = binding['config']
    control, dropout = build_pair_configs(parent_control, fixture_mode='production')
    digest = runner.parameter_digest(prepared['initial_state'])
    verify_reviewed_sources(reviewed_execution_sources, source_root)
    require(p.source_digest() == parent.SOURCE, 'Frozen fibroid source mismatch')
    require('production_cache_loader' not in prepared,
            'Arbitrary production cache loader injection refused')
    return {
        'fixture_mode': 'production',
        'control_config': control,
        'ordinary_dropout_config': dropout,
        'parent_streams': copy.deepcopy(binding['parent_streams']),
        'split': copy.deepcopy(binding['split']),
        'initial_state': clone_state(prepared['initial_state']),
        'initialization_sha256': digest,
        'w0_path': str(prepared['w0_path']),
        'parent_binding_root': str(prepared['roots']['parent']),
        'cache_root': str(prepared['roots']['cache']),
        'reviewed_execution_sources': copy.deepcopy(reviewed_execution_sources),
        'source_root': str(Path(source_root).resolve()),
        'legacy_source_sha256': parent.SOURCE,
        'launch_approval': False,
        'acceptance_marker': False,
    }


def _write_pipeline_failure(study_root, payload):
    root = Path(study_root)
    require(root.is_dir() and not root.is_symlink(),
            'Pipeline failure requires an owned study directory')
    # Preserve invalid COMPLETE as uniquely named rejected evidence; never unlink.
    complete = root / COMPLETE_NAME
    if complete.exists() or complete.is_symlink():
        rejected = root / f'PIPELINE_COMPLETE_rejected_{uuid.uuid4().hex}.json'
        complete.rename(rejected)
    record = {
        **payload,
        'attempt_id': uuid.uuid4().hex,
        'execution': EXECUTION,
        'acceptance_marker': False,
        'launch_approval': False,
    }
    attempt = root / f'PIPELINE_FAILED_attempt_{record["attempt_id"]}.json'
    p.atomic_write_json(attempt, record)
    if not (root / FAILED_NAME).exists():
        p.atomic_write_json(root / FAILED_NAME, record)
    require(not (root / COMPLETE_NAME).exists(),
            'Failure must not leave authoritative pipeline complete marker')
    return attempt


def _record_owned_failure(study_root, payload, original):
    """Best-effort failure marker; never hide the original exception."""
    try:
        _write_pipeline_failure(study_root, payload)
    except Exception as write_exc:
        note = f'{type(write_exc).__name__}: {write_exc}'
        try:
            original.pipeline_failure_record_error = note
        except Exception:
            pass
    raise original


def _assert_results_layout(results_root):
    root = Path(results_root)
    require(root.is_dir(), 'Results root missing')
    allowed = set(runner.ARMS) | {'pair_preflight.json', 'PAIR_FAILED.json'}
    for child in root.iterdir():
        require(child.name in allowed,
                f'Unexpected results entry (audit/pipeline metadata must stay outside): {child.name}')


def _compose_train_and_audit(
        study_root,
        *,
        train_cases,
        val_cases,
        parent_control_config,
        parent_streams,
        split,
        expected,
        fixture_mode,
        sink_factory,
        synthetic_overrides=None,
        w0_state=None,
        w0_path=None,
        proof=None,
        device='cpu',
        test_sentinel_paths=()):
    """Private compositor after mode-specific trust binding. Not a public API."""
    study_root = Path(study_root)
    expected = copy.deepcopy(expected)
    caller_rng = runner.capture_full_rng()
    owned = False
    try:
        require(expected.get('fixture_mode') == fixture_mode,
                'Expected fixture_mode disagrees with pipeline mode')
        require(expected.get('launch_approval') is not True
                and expected.get('acceptance_marker') is not True,
                'Expected bindings must not advertise acceptance')
        require('production_cache_loader' not in expected,
                'Arbitrary production cache loader injection refused')
        assert_study_root_absent(study_root)
        audit.validate_expected(expected)

        study_root.mkdir(parents=True, exist_ok=False)
        owned = True
        results_root = study_root / RESULTS_NAME
        timings = {'train_seconds': None, 'audit_seconds': None}

        try:
            try:
                started = time.monotonic()
                pair = runner.run_dropout_pair(
                    results_root,
                    train_cases=train_cases,
                    val_cases=val_cases,
                    parent_control_config=parent_control_config,
                    parent_streams=parent_streams,
                    split=split,
                    fixture_mode=fixture_mode,
                    synthetic_overrides=synthetic_overrides,
                    w0_state=w0_state,
                    w0_path=w0_path,
                    proof=proof,
                    sink_factory=sink_factory,
                    device=device,
                    test_sentinel_paths=test_sentinel_paths)
                timings['train_seconds'] = time.monotonic() - started
            except BaseException as exc:
                _record_owned_failure(study_root, {
                    'stage': 'train',
                    'error': f'{type(exc).__name__}: {exc}',
                }, exc)

            try:
                _assert_results_layout(results_root)
                require(pair.get('launch_approval') is False
                        and pair.get('acceptance_marker') is False,
                        'Runner must not grant acceptance')
            except BaseException as exc:
                _record_owned_failure(study_root, {
                    'stage': 'post_train_checks',
                    'error': f'{type(exc).__name__}: {exc}',
                    'train_complete': True,
                }, exc)

            try:
                started = time.monotonic()
                with runner.isolated_full_rng():
                    study_audit = audit.audit_dropout_study(
                        results_root,
                        expected=expected,
                        train_cases=train_cases,
                        val_cases=val_cases,
                        device=device)
                timings['audit_seconds'] = time.monotonic() - started
            except BaseException as exc:
                _record_owned_failure(study_root, {
                    'stage': 'audit',
                    'error': f'{type(exc).__name__}: {exc}',
                    'train_complete': True,
                }, exc)

            try:
                require(study_audit.get('status')
                        == 'dropout_artifacts_checked_local_preparation',
                        'Exact full-audit status required before pipeline complete')
                require(set(study_audit.get('arms', ())) == set(audit.ARMS),
                        'Full audit must cover both arms before pipeline complete')
                require(study_audit.get('optimizer_updates_performed_by_auditor') == 0,
                        'Auditor must perform zero optimizer updates')
                require(study_audit.get('launch_approval') is False
                        and study_audit.get('acceptance_marker_written') is False,
                        'Auditor must not write acceptance from this helper')
                require(not (results_root / 'AUDIT_PASSED.json').exists()
                        and not (results_root / 'DROPOUT_AUDIT.json').exists()
                        and not (study_root / 'AUDIT_PASSED.json').exists()
                        and not (study_root / 'PILOT_COMPLETE.json').exists(),
                        'Preparation helper must not create acceptance markers')
                complete = {
                    'status': 'ordinary_dropout_pipeline_executed_and_audited_local_preparation',
                    'execution': EXECUTION,
                    'fixture_mode': fixture_mode,
                    'study_root': str(study_root),
                    'results_root': str(results_root),
                    'pair': pair,
                    'audit': study_audit,
                    'timings': {
                        **timings,
                        'resource_measurement': (
                            'synthetic_fixture_timings_not_production'
                            if fixture_mode == 'synthetic'
                            else 'local_wall_clock_not_budget_authority'),
                    },
                    'remaining_gates': list(REMAINING_GATES),
                    'acceptance_marker': False,
                    'launch_approval': False,
                    'network': {
                        'pipeline_module_opens_sockets': False,
                        'injected_sink_may_network': sink_factory is not runner.NullSink,
                        'note': (
                            'NullSink keeps synthetic offline; BoundedPrivateSink may '
                            'perform private W&B I/O under separate logger review.'),
                    },
                    'comparison_status': (
                        'local synthetic/preparation composition only; not launch approval'),
                }
                p.atomic_write_json(study_root / COMPLETE_NAME, complete)
                require(not (study_root / FAILED_NAME).exists(),
                        'Complete marker must not coexist with pipeline failure')
                return complete
            except BaseException as exc:
                _record_owned_failure(study_root, {
                    'stage': 'completion',
                    'error': f'{type(exc).__name__}: {exc}',
                    'train_complete': True,
                    'audit_complete': True,
                }, exc)
        except BaseException:
            raise
    finally:
        runner.restore_full_rng(caller_rng)


def run_dropout_pipeline(
        study_root,
        *,
        train_cases,
        val_cases,
        parent_control_config,
        parent_streams,
        split,
        expected,
        synthetic_overrides=None,
        w0_state=None,
        w0_path=None,
        proof=None,
        sink_factory=None,
        device='cpu',
        test_sentinel_paths=()):
    """Synthetic-only public train+audit composition.

    Production caller data/config/expected is refused; use run_production_pipeline.
    """
    require(expected.get('fixture_mode') == 'synthetic',
            'Public run_dropout_pipeline is synthetic-only; '
            'use run_production_pipeline for production trust binding')
    require(expected.get('production_status') is not True,
            'Synthetic cannot claim production status')
    sink = resolve_synthetic_sink_factory(sink_factory)
    return _compose_train_and_audit(
        study_root,
        train_cases=train_cases,
        val_cases=val_cases,
        parent_control_config=parent_control_config,
        parent_streams=parent_streams,
        split=split,
        expected=expected,
        fixture_mode='synthetic',
        sink_factory=sink,
        synthetic_overrides=synthetic_overrides,
        w0_state=w0_state,
        w0_path=w0_path,
        proof=proof,
        device=device,
        test_sentinel_paths=test_sentinel_paths)


def run_production_pipeline(
        study_root,
        *,
        reviewed_execution_sources,
        source_root,
        sink_factory=None,
        device='cuda'):
    """Production composition: measure runtime, known loader, then private audit.

    Callers cannot supply environment/compute/data/config/expected. CPU device
    cannot masquerade as the cloud production path.
    """
    require(device != 'cpu' and str(device).startswith('cuda'),
            'Production pipeline requires CUDA device; CPU cannot masquerade as cloud')
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Production CUDA required; unavailable device refused')
    assert_study_root_absent(study_root)
    verify_reviewed_sources(reviewed_execution_sources, source_root)
    environment, compute = measure_runtime()
    prepared = data.prepare_production_data(environment=environment, compute=compute)
    # Exact equality: measured values must be what prepare consumed.
    require(prepared['binding']['config']['environment'] == environment,
            'Prepared parent environment differs from measured runtime')
    require(prepared['binding']['config']['compute'] == compute,
            'Prepared parent compute differs from measured runtime')
    expected = build_production_expected(
        prepared=prepared,
        reviewed_execution_sources=reviewed_execution_sources,
        source_root=source_root)
    sink = resolve_production_sink_factory(sink_factory)
    return _compose_train_and_audit(
        study_root,
        train_cases=prepared['train'],
        val_cases=prepared['validation'],
        parent_control_config=prepared['binding']['config'],
        parent_streams=prepared['binding']['parent_streams'],
        split=prepared['binding']['split'],
        expected=expected,
        fixture_mode='production',
        sink_factory=sink,
        w0_state=prepared['initial_state'],
        w0_path=prepared['w0_path'],
        proof=prepared['binding']['cache_inventory'],
        device=device)
