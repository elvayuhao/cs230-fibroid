"""Sequential Mean Teacher pair composition — local preparation only.

Composes control then treatment via the real ``train_arm`` path and runs the
existing independent artifact auditor. This module does not launch Modal/W&B,
reserve budget, or create production acceptance markers.
"""
from __future__ import annotations

import copy
import json
import time
import uuid
from pathlib import Path

import torch

from fibroid import paired_continuation as p
from campaigns.elva_20261127 import mean_teacher_artifact_audit as audit
from campaigns.elva_20261127 import mean_teacher_runner as mtr
from campaigns.elva_20261127.mean_teacher_artifact_audit import (
    EMA_TEACHER_LIMITATION, MISSING_PRODUCTION_GATES)


EXECUTION = 'mean_teacher_v1'
PAIR_FAILURE_NAME = 'PAIR_FAILED.json'
ARMS = ('supervised_control', 'mean_teacher')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def clone_initial_state(initial):
    """Independent tensor copy; never mutate the caller's initialization."""
    out = {}
    for key, value in initial.items():
        if torch.is_tensor(value):
            out[key] = value.detach().clone()
        else:
            out[key] = copy.deepcopy(value)
    return out


def build_parent_labeled_streams_from_cases(train_cases, cfg):
    """Build immutable parent labeled streams BEFORE training (synthetic fixtures).

    Replays ``p.batches`` with the same protocol the runner uses. Production
    parent streams must come from the reviewed labels25 binding instead.
    """
    cfg = copy.deepcopy(cfg)
    streams = {}
    for epoch in range(1, cfg['epochs'] + 1):
        rows = []
        for _images, _targets, record in p.batches(
                train_cases, 1, cfg['batch_size'], epoch, cfg['seed'],
                cfg['steps_per_epoch']):
            rows.append(json.loads(json.dumps(record, sort_keys=True)))
        require(len(rows) == cfg['steps_per_epoch'],
                f'Incomplete synthetic parent stream epoch {epoch}')
        streams[str(epoch)] = rows
    return streams


def _shared_arm_base(*, fixture_mode, digest, partition, environment, compute,
                     source_provenance, parent_evidence_file_sha256,
                     synthetic_protocol=None, parent_config=None):
    partition = {
        'train_ids': list(partition['train_ids']),
        'unused_training_ids': list(partition['unused_training_ids']),
        'validation_ids': list(partition['validation_ids']),
        'test_not_loaded': list(partition['test_not_loaded']),
    }
    flat = (partition['train_ids'] + partition['unused_training_ids']
            + partition['validation_ids'] + partition['test_not_loaded'])
    require(len(set(flat)) == len(flat), 'Pair partition must be disjoint')
    require(environment is not None and compute is not None,
            'Measured environment/compute bindings required')

    if fixture_mode == 'production':
        require(synthetic_protocol is None,
                'Production pair configs refuse synthetic protocol overrides')
        require(parent_config is not None, 'Production requires parent config')
        require(tuple(map(len, (
            partition['train_ids'], partition['unused_training_ids'],
            partition['validation_ids'], partition['test_not_loaded']))) == (51, 153, 36, 60),
            'Production partition counts')
        for key in ('train_ids', 'unused_training_ids', 'validation_ids', 'test_not_loaded'):
            require(partition[key] == list(parent_config[key]),
                    f'Partition drifted from parent config: {key}')
        require(parent_config.get('initialization') == 'random'
                and parent_config.get('pretrained') is False,
                'Parent initialization protocol mismatch')
        require(parent_config.get('initialization_sha256') == digest,
                'Parent/init digest disagreement')
        base = {
            **copy.deepcopy(mtr.PRODUCTION_DEFAULTS),
            **partition,
            'execution': EXECUTION,
            'initialization': 'random',
            'pretrained': False,
            'initialization_sha256': digest,
            'enforce_production_identity': True,
            'enforce_production_counts': True,
            'environment': copy.deepcopy(environment),
            'compute': copy.deepcopy(compute),
            'source_provenance': copy.deepcopy(source_provenance),
            'parent_evidence_file_sha256': copy.deepcopy(parent_evidence_file_sha256),
            'primary_endpoint': 'final_student',
        }
        require(base['epochs'] == 12 and base['steps_per_epoch'] == 291
                and base['batch_size'] == 16, 'Production update budget')
        return base

    require(fixture_mode == 'synthetic', 'Unknown fixture_mode')
    require(synthetic_protocol is not None, 'Synthetic protocol required')
    protocol = copy.deepcopy(synthetic_protocol)
    for banned in ('enforce_production_identity', 'enforce_production_counts'):
        require(not protocol.get(banned),
                'Synthetic protocol must not enable production enforcement')
    counts = tuple(map(len, (
        partition['train_ids'], partition['unused_training_ids'],
        partition['validation_ids'], partition['test_not_loaded'])))
    require(counts != (51, 153, 36, 60)
            or (protocol.get('epochs'), protocol.get('steps_per_epoch')) != (12, 291),
            'Synthetic fixture cannot claim full production counts/budget')
    base = {
        **copy.deepcopy(mtr.PRODUCTION_DEFAULTS),
        **protocol,
        **partition,
        'execution': EXECUTION,
        'initialization': 'random',
        'pretrained': False,
        'initialization_sha256': digest,
        'environment': copy.deepcopy(environment),
        'compute': copy.deepcopy(compute),
        'source_provenance': copy.deepcopy(source_provenance),
        'parent_evidence_file_sha256': copy.deepcopy(parent_evidence_file_sha256 or {}),
        'primary_endpoint': 'final_student',
    }
    base.pop('enforce_production_identity', None)
    base.pop('enforce_production_counts', None)
    return base


def build_pair_expected(
        *,
        fixture_mode,
        initial_state,
        partition,
        parent_labeled_streams,
        source_provenance,
        environment,
        compute,
        parent_config=None,
        parent_evidence_file_sha256=None,
        synthetic_protocol=None,
        forbid_w0=True,
        forbidden_w0_sha256=None,
        require_nonzero_consistency=True):
    """Pure config builder. Copies inputs; never mutates parent/defaults/init."""
    initial_state = clone_initial_state(initial_state)
    digest = mtr.parameter_digest(initial_state)
    parent_streams = copy.deepcopy(parent_labeled_streams)
    require(isinstance(parent_streams, dict) and parent_streams,
            'Immutable parent labeled streams required')
    base = _shared_arm_base(
        fixture_mode=fixture_mode, digest=digest, partition=partition,
        environment=environment, compute=compute,
        source_provenance=source_provenance,
        parent_evidence_file_sha256=parent_evidence_file_sha256,
        synthetic_protocol=synthetic_protocol, parent_config=parent_config)
    control = {
        **copy.deepcopy(base),
        'arm': 'supervised_control',
        'consistency_max_weight': mtr.production_consistency_max_weight('supervised_control'),
    }
    mean_teacher = {
        **copy.deepcopy(base),
        'arm': 'mean_teacher',
        'consistency_max_weight': mtr.production_consistency_max_weight('mean_teacher'),
    }
    if fixture_mode == 'production':
        require(forbid_w0 is True,
                'Production cannot disable forbid_w0')
        require(require_nonzero_consistency is True,
                'Production cannot disable nonzero-consistency guards')
        forbid_w0 = True
        require_nonzero_consistency = True
    expected = {
        'fixture_mode': fixture_mode,
        'initialization_sha256': digest,
        'initialization': 'random',
        'pretrained': False,
        'forbid_w0': bool(forbid_w0),
        'require_nonzero_consistency': bool(require_nonzero_consistency),
        'control_config': control,
        'mean_teacher_config': mean_teacher,
        'parent_labeled_streams': parent_streams,
        'execution': EXECUTION,
        'source_provenance': copy.deepcopy(source_provenance),
        'environment': copy.deepcopy(environment),
        'compute': copy.deepcopy(compute),
        'launch_approval': False,
        'acceptance_marker': False,
    }
    if forbidden_w0_sha256 is not None:
        expected['forbidden_w0_sha256'] = forbidden_w0_sha256
        require(digest != forbidden_w0_sha256, 'Initial state matches forbidden W0')
    if fixture_mode == 'production':
        require(expected['forbid_w0'] is True
                and expected['require_nonzero_consistency'] is True,
                'Production forbid_w0/nonzero-consistency must remain enabled')
    # Fail closed on binding drift before any caller proceeds to execution.
    audit.validate_expected_bindings(expected, initial_state)
    return expected, initial_state


def build_production_pair_expected(*, prepared, source_provenance, forbidden_w0_sha256=None):
    """Compose production arm configs from verified production-data preparation."""
    require(prepared.get('launch_approval') is False,
            'Prepared data must not carry launch approval')
    binding = prepared['parent_binding']
    require(binding.get('status') == 'accepted_parent_metadata_bound_not_launch_approval',
            'Unbound parent metadata')
    parent_cfg = binding['config']
    return build_pair_expected(
        fixture_mode='production',
        initial_state=prepared['initial_state'],
        partition={
            'train_ids': parent_cfg['train_ids'],
            'unused_training_ids': parent_cfg['unused_training_ids'],
            'validation_ids': parent_cfg['validation_ids'],
            'test_not_loaded': parent_cfg['test_not_loaded'],
        },
        parent_labeled_streams=binding['parent_labeled_streams'],
        source_provenance=source_provenance,
        environment=parent_cfg['environment'],
        compute=parent_cfg['compute'],
        parent_config=parent_cfg,
        parent_evidence_file_sha256=binding['file_sha256'],
        forbid_w0=True,
        forbidden_w0_sha256=forbidden_w0_sha256,
        require_nonzero_consistency=True)


def assert_study_root_absent(study_root):
    """Reject any pre-existing path, including empty dirs and dangling symlinks."""
    root = Path(study_root)
    # is_symlink() is True for dangling links even when exists() is False.
    require(not root.is_symlink() and not root.exists(),
            'Study output root already exists')


def replay_parent_streams_before_training(train_cases, cfg, parent_labeled_streams):
    """Replay every parent labeled batch; reject coverage/record mismatches."""
    parent = copy.deepcopy(parent_labeled_streams)
    expected_epochs = {str(i) for i in range(1, cfg['epochs'] + 1)}
    require(set(parent) == expected_epochs,
            'Parent stream epoch coverage mismatch')
    for epoch in range(1, cfg['epochs'] + 1):
        saved = parent[str(epoch)]
        require(isinstance(saved, list), f'Parent stream epoch {epoch} must be a list')
        require(len(saved) == cfg['steps_per_epoch'],
                f'Parent stream length mismatch epoch {epoch}')
        rebuilt = []
        for images, targets, record in p.batches(
                train_cases, 1, cfg['batch_size'], epoch, cfg['seed'],
                cfg['steps_per_epoch']):
            require(torch.isfinite(images).all() and torch.isfinite(targets).all(),
                    f'Nonfinite parent replay tensors epoch {epoch}')
            rebuilt.append(json.loads(json.dumps(record, sort_keys=True)))
            require(all(pid in cfg['train_ids'] for pid, _z in record['identities']),
                    f'Parent replay identity leakage epoch {epoch}')
        require(len(rebuilt) == cfg['steps_per_epoch'],
                f'Parent replay short epoch {epoch}')
        for step, (a, b) in enumerate(zip(rebuilt, saved)):
            require(set(a) == set(b),
                    f'Parent record key set mismatch epoch {epoch} step {step}')
            for key in a:
                require(a[key] == b[key],
                        f'Parent labeled record mismatch epoch {epoch} step {step} key {key}')
        require(p.json_sha(rebuilt) == p.json_sha(saved),
                f'Parent labeled stream digest mismatch epoch {epoch}')
    return {
        'epochs': cfg['epochs'],
        'steps_per_epoch': cfg['steps_per_epoch'],
        'batches_checked': cfg['epochs'] * cfg['steps_per_epoch'],
        'full_record_compare': True,
    }


def preflight_pair(
        study_root,
        *,
        train_cases,
        val_cases,
        unlabeled_cases,
        initial_state,
        expected):
    """Validate bindings/membership/parent streams before any output or sink."""
    caller_rng = mtr.capture_full_rng()
    started = time.monotonic()
    try:
        assert_study_root_absent(study_root)
        digest = audit.validate_expected_bindings(expected, initial_state)
        control = expected['control_config']
        mean_teacher = expected['mean_teacher_config']
        require(control['execution'] == EXECUTION and mean_teacher['execution'] == EXECUTION,
                'Unreviewed pair execution')
        require(control['consistency_max_weight'] == 0.0, 'Control weight must be 0')
        require(mean_teacher['consistency_max_weight'] == 1.0, 'Mean Teacher weight must be 1')
        require(expected.get('launch_approval') is not True
                and expected.get('acceptance_marker') is not True,
                'Pair expected bindings must not advertise acceptance')
        if expected['fixture_mode'] == 'synthetic':
            require(not control.get('enforce_production_identity')
                    and not control.get('enforce_production_counts')
                    and not mean_teacher.get('enforce_production_identity')
                    and not mean_teacher.get('enforce_production_counts'),
                    'Synthetic mode must not enable production enforcement')
        mtr.check_membership(train_cases, val_cases, unlabeled_cases, control)
        mtr.validate_protocol_config(control, initial_state)
        mtr.check_membership(train_cases, val_cases, unlabeled_cases, mean_teacher)
        mtr.validate_protocol_config(mean_teacher, initial_state)
        parent_proof = replay_parent_streams_before_training(
            train_cases, control, expected['parent_labeled_streams'])
        return {
            'initialization_sha256': digest,
            'parent_stream_proof': parent_proof,
            'preflight_seconds': time.monotonic() - started,
            'fixture_mode': expected['fixture_mode'],
            'resource_measurement': (
                'synthetic_fixture_timings_not_production'
                if expected['fixture_mode'] == 'synthetic'
                else 'local_wall_clock_not_budget_authority'),
        }
    finally:
        mtr.restore_full_rng(caller_rng)


def _write_pair_failure(study_root, payload):
    root = Path(study_root)
    require(root.is_dir(), 'Pair failure requires an owned study directory')
    record = {
        **payload,
        'attempt_id': uuid.uuid4().hex,
        'acceptance_marker': False,
        'launch_approval': False,
    }
    # Unique attempt file always; historical PAIR_FAILED.json only inside owned root.
    attempt = root / f'PAIR_FAILED_attempt_{record["attempt_id"]}.json'
    p.atomic_write_json(attempt, record)
    if not (root / PAIR_FAILURE_NAME).exists():
        p.atomic_write_json(root / PAIR_FAILURE_NAME, record)
    return attempt


def run_mean_teacher_pair(
        study_root,
        *,
        train_cases,
        val_cases,
        unlabeled_cases,
        initial_state,
        expected,
        sink_factory=mtr.NullSink,
        device='cpu',
        probability_atol=0.0):
    """Run control then treatment, then independent study audit.

    Returns a study evidence dict. Never creates MEAN_TEACHER_AUDIT.json /
    AUDIT_PASSED or any production acceptance marker.
    """
    study_root = Path(study_root)
    initial_state = clone_initial_state(initial_state)
    expected = copy.deepcopy(expected)
    caller_rng = mtr.capture_full_rng()
    try:
        preflight = preflight_pair(
            study_root,
            train_cases=train_cases,
            val_cases=val_cases,
            unlabeled_cases=unlabeled_cases,
            initial_state=initial_state,
            expected=expected)

        assert_study_root_absent(study_root)
        study_root.mkdir(parents=True, exist_ok=False)
        control_root = study_root / 'supervised_control'
        mt_root = study_root / 'mean_teacher'
        timings = {
            'preflight_seconds': preflight['preflight_seconds'],
            'control_seconds': None,
            'treatment_seconds': None,
            'audit_seconds': None,
            'resource_measurement': preflight['resource_measurement'],
        }

        control_cfg = expected['control_config']
        mt_cfg = expected['mean_teacher_config']
        control_initial = clone_initial_state(initial_state)
        mt_initial = clone_initial_state(initial_state)
        require(mtr.parameter_digest(control_initial) == mtr.parameter_digest(mt_initial)
                == expected['initialization_sha256'],
                'Arm initializations must match trusted digest')

        try:
            started = time.monotonic()
            control_summary = mtr.train_arm(
                train_cases, val_cases, unlabeled_cases, control_initial, control_root,
                control_cfg, device=device, sink_factory=sink_factory)
            timings['control_seconds'] = time.monotonic() - started
        except Exception as exc:
            _write_pair_failure(study_root, {
                'stage': 'control',
                'error': f'{type(exc).__name__}: {exc}',
                'treatment_started': False,
            })
            raise

        try:
            started = time.monotonic()
            mt_summary = mtr.train_arm(
                train_cases, val_cases, unlabeled_cases, mt_initial, mt_root,
                mt_cfg, device=device, sink_factory=sink_factory)
            timings['treatment_seconds'] = time.monotonic() - started
        except Exception as exc:
            _write_pair_failure(study_root, {
                'stage': 'treatment',
                'error': f'{type(exc).__name__}: {exc}',
                'treatment_started': True,
                'control_complete': True,
            })
            raise

        try:
            started = time.monotonic()
            with mtr.isolated_full_rng():
                study_audit = audit.audit_mean_teacher_study(
                    control_root=control_root,
                    mean_teacher_root=mt_root,
                    expected=expected,
                    train_cases=train_cases,
                    val_cases=val_cases,
                    unlabeled_cases=unlabeled_cases,
                    initial_state=initial_state,
                    parent_labeled_streams=expected['parent_labeled_streams'],
                    device=device,
                    probability_atol=probability_atol)
            timings['audit_seconds'] = time.monotonic() - started
        except Exception as exc:
            _write_pair_failure(study_root, {
                'stage': 'audit',
                'error': f'{type(exc).__name__}: {exc}',
                'treatment_started': True,
                'control_complete': True,
                'treatment_complete': True,
            })
            raise

        require(study_audit.get('acceptance_marker') is False
                and study_audit.get('launch_approval') is False,
                'Auditor must not grant acceptance from this preparation helper')
        require(not (study_root / 'MEAN_TEACHER_AUDIT.json').exists(),
                'Preparation helper must not create MEAN_TEACHER_AUDIT.json')
        require(not (study_root / 'AUDIT_PASSED').exists(),
                'Preparation helper must not create AUDIT_PASSED')

        control_compute = control_summary.get('compute_disclosure') or {}
        mt_compute = mt_summary.get('compute_disclosure') or {}
        return {
            'status': 'mean_teacher_pair_executed_and_audited',
            'comparison_status': 'local synthetic/preparation composition only; not launch approval',
            'execution': EXECUTION,
            'fixture_mode': expected['fixture_mode'],
            'study_root': str(study_root),
            'control_root': str(control_root),
            'mean_teacher_root': str(mt_root),
            'initialization_sha256': expected['initialization_sha256'],
            'source_provenance': copy.deepcopy(expected.get('source_provenance')),
            'config_sha256': {
                'control': p.json_sha(control_cfg),
                'mean_teacher': p.json_sha(mt_cfg),
            },
            'control_summary': control_summary,
            'mean_teacher_summary': mt_summary,
            'update_counts': {
                'control': control_summary.get('completed_updates'),
                'mean_teacher': mt_summary.get('completed_updates'),
                'expected_per_arm': control_cfg['epochs'] * control_cfg['steps_per_epoch'],
            },
            'forward_counts': {
                'control': control_compute,
                'mean_teacher': mt_compute,
                'additional_mean_teacher_compute': {
                    'unlabeled_student_forwards': mt_compute.get('unlabeled_student_forwards'),
                    'unlabeled_teacher_forwards': mt_compute.get('unlabeled_teacher_forwards'),
                },
            },
            'timings': timings,
            'preflight': preflight,
            'audit': study_audit,
            'ema_teacher_reconstruction_limit': EMA_TEACHER_LIMITATION,
            'missing_production_gates': list(MISSING_PRODUCTION_GATES),
            'no_clinical_benefit_claim': (
                'Validation-only pilot composition; no clinical or generalization claim.'),
            'acceptance_marker': False,
            'launch_approval': False,
            'writes_training_outputs': True,
            # This composition module opens no sockets itself. An injected
            # PrivateSink (or other non-Null sink) may still perform W&B/network
            # I/O; NullSink tests remain offline.
            'network': {
                'pipeline_module_opens_sockets': False,
                'injected_sink_may_network': sink_factory is not mtr.NullSink,
                'note': (
                    'NullSink keeps the pair offline; injecting PrivateSink '
                    'delegates privacy/network checks to the logger.'),
            },
        }
    finally:
        mtr.restore_full_rng(caller_rng)
