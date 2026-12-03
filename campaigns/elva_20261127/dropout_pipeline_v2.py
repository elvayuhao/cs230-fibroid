"""Ordinary-Dropout train+audit composition — local preparation only.

Composes ``dropout_runner_v2.run_dropout_pair`` then
``audit_dropout_v2.audit_dropout_study``. No Modal/W&B import at module load, no
ledger writes, and no production acceptance markers.

Public ``run_dropout_pipeline`` is synthetic-only. Production must enter through
``run_production_pipeline``, which uses the fixed v2 runtime/data gate once,
rebinds its actual saved evidence, then uses a private compositor. Production
study metadata and results are distinct siblings of the runtime evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import time
import uuid
from pathlib import Path

import torch

from campaigns.elva_20261127 import audit_dropout_v2 as audit
from campaigns.elva_20261127 import dropout_bounded_sink_v2 as bounded
from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_runner_v2 as runner
from campaigns.elva_20261127 import dropout_runtime_gate_v2 as gate
from campaigns.elva_20261127 import dropout_wandb_v2 as logger
from fibroid import paired_continuation as p
from fibroid.experiment import file_sha256

EXECUTION = runner.EXECUTION
EXECUTION_ROOT = data.CANONICAL_RUNS / 'elva_campaign_20261127' / EXECUTION
STUDY_ROOT = EXECUTION_ROOT / 'study'
RESULTS_ROOT = EXECUTION_ROOT / 'results'
GATE_SHA256 = 'd9dfc294aa19f19fa08373108a3e143621e1c89c250c5db32b8a5983ccc2b16d'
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


def _production_paths(study_root, *, before_gate=False):
    """Fixed canonical siblings; never caller-selected or resolved-through aliases."""
    require(Path(study_root) == STUDY_ROOT and STUDY_ROOT == EXECUTION_ROOT / 'study'
            and RESULTS_ROOT == EXECUTION_ROOT / RESULTS_NAME
            and gate.EVIDENCE_ROOT == EXECUTION_ROOT / 'runtime_gate'
            and logger.CANONICAL_OUTPUT_ROOT == RESULTS_ROOT,
            'Fixed v2 study/results/runtime_gate sibling paths required')
    require(EXECUTION_ROOT.is_dir() and not EXECUTION_ROOT.is_symlink()
            and EXECUTION_ROOT.resolve(strict=True) == EXECUTION_ROOT,
            'Future wrapper must create canonical v2 execution root')
    assert_study_root_absent(STUDY_ROOT)
    assert_study_root_absent(RESULTS_ROOT)
    if before_gate:
        assert_study_root_absent(gate.EVIDENCE_ROOT)
    item = EXECUTION_ROOT.stat()
    return [item.st_dev, item.st_ino]


def _production_sources(manifest, source_root):
    verify_reviewed_sources(manifest, source_root)
    root = Path(source_root)
    modules = [runner, audit, bounded, logger, gate, gate.evidence]
    modules.extend(row[0] for row in gate.evidence.FROZEN_MODULES)
    paths = [Path(__file__).absolute()] + [Path(m.__file__).absolute() for m in modules]
    for path in paths:
        relative = Path('campaigns/elva_20261127') / path.name
        require(path == root / relative and manifest.get(str(relative)) == file_sha256(path),
                'Actual loaded production source not bound: ' + path.name)
    require(file_sha256(Path(gate.__file__)) == GATE_SHA256,
            'Accepted runtime gate source changed')
    return gate._sources()


def _read_gate_packet(receipt):
    """Read the exact bounded inode again, rebind all ancestors after cleanup."""
    require(type(receipt) is dict
            and set(receipt) == {'path', 'sha256', 'bytes', 'directory_identity', 'file_identity'}
            and receipt['path'] == str(gate.EVIDENCE_ROOT / gate.evidence.REPORT),
            'Exact fixed runtime receipt path/shape required')
    gate._verify_receipt(receipt)
    fds, names, failure, raw = [], [], None, None
    try:
        root = gate._open_chain(gate.EVIDENCE_ROOT, fds)
        names = [(Path(*gate.EVIDENCE_ROOT.parts[:index + 1]), gate._identity(fd), None)
                 for index, fd in enumerate(fds)]
        require(gate._identity(root) == receipt['directory_identity'], 'Runtime directory drift')
        fd = os.open(gate.evidence.REPORT, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root)
        fds.append(fd)
        item = os.fstat(fd)
        require(stat.S_ISREG(item.st_mode) and gate._identity(fd) == receipt['file_identity'],
                'Runtime file identity drift')
        names.append((gate.EVIDENCE_ROOT / gate.evidence.REPORT, gate._identity(fd),
                      (item.st_size, item.st_mtime_ns, item.st_ctime_ns)))
        raw = os.read(fd, gate.evidence.MAX_BYTES + 1)
        require(len(raw) <= gate.evidence.MAX_BYTES and len(raw) == receipt['bytes']
                and hashlib.sha256(raw).hexdigest() == receipt['sha256'],
                'Actual runtime evidence bytes drift')
        gate._verify_bindings(names)
    except BaseException as exc:
        failure = exc
    failure = gate._close_all(fds, failure)
    try:
        gate._verify_bindings(names)
    except BaseException as exc:
        if failure is None:
            failure = exc
        else:
            failure.add_note('Secondary runtime readback binding error: ' + repr(exc)[:2000])
    if failure is not None:
        raise failure
    return json.loads(raw)


def _validated_gate_binding(handoff, sources):
    require(type(handoff) is dict and handoff.get('execution') == EXECUTION
            and handoff.get('job') == gate.JOB
            and handoff.get('launch_approval') is False
            and handoff.get('training_performed') is False, 'Fixed runtime gate handoff required')
    receipt = handoff['runtime_receipt']
    packet = _read_gate_packet(receipt)
    observed = gate._runtime_values(handoff['environment'], handoff['compute'])
    expected = {key: gate.evidence._runtime_dict(handoff['data']['binding']['config'][key])
                for key in ('environment', 'compute')}
    require(packet.get('schema') == 'dropout_runtime_gate_v2'
            and packet.get('execution') == EXECUTION and packet.get('job') == gate.JOB
            and packet.get('evidence_phase') == 'BEFORE_GUARD_AND_CONSUMER'
            and packet.get('origin') == 'fixed_runtime_measurement'
            and packet.get('status') == 'runtime_observed_pending_guard'
            and packet.get('failure') is None, 'Actual gate packet identity/phase/status mismatch')
    require(gate.evidence._same_typed(packet.get('observed'), observed)
            and gate.evidence._same_typed(packet.get('expected'), expected)
            and gate.evidence._same_typed(expected, observed)
            and packet.get('observed_python_types') == gate._runtime_types(
                handoff['environment'], handoff['compute'])
            and packet.get('field_differences') == {'environment': [], 'compute': []},
            'Gate runtime objects differ from actual typed packet')
    require(packet.get('source_sha256') == sources == gate._sources()
            and packet.get('parent_files') == dict(parent.BOUND_FILES),
            'Gate actual source/parent bindings drift')
    require(all(packet.get(key) is False for key in (
        'synthetic_fixture', 'production_evidence_accepted', 'launch_approval',
        'training_performed', 'failed_v1_values_reconstructed'))
        and packet.get('optimizer_updates') == 0 and packet.get('pixels_read') == 0,
        'Pre-consumer packet cannot claim training or acceptance')
    return {'receipt': copy.deepcopy(receipt), 'packet': packet,
            'scope': 'saved pre-consumer observation only; not proof of zero later reads',
            'launch_approval': False}


def _check_runtime_binding(expected):
    binding = expected['runtime_gate']
    require(gate.evidence._same_typed(_read_gate_packet(binding['receipt']), binding['packet']),
            'Saved runtime evidence changed before/after paired loop')
    require(_production_sources(expected['reviewed_execution_sources'], expected['source_root'])
            == binding['packet']['source_sha256'], 'Production runtime source binding drift')
    require(EXECUTION_ROOT.is_dir() and not EXECUTION_ROOT.is_symlink()
            and EXECUTION_ROOT.resolve(strict=True) == EXECUTION_ROOT,
            'Production execution directory changed')
    item = EXECUTION_ROOT.stat()
    require([item.st_dev, item.st_ino] == expected['execution_directory_identity'],
            'Production execution directory identity drift')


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


def _open_study_owner(study_root):
    fds, failure = [], None
    try:
        gate._open_chain(study_root, fds)
        names = [(Path(*study_root.parts[:index + 1]), gate._identity(fd), None)
                 for index, fd in enumerate(fds)]
        gate._verify_bindings(names)
        return {'fds': fds, 'names': names, 'path': study_root}
    except BaseException as exc:
        failure = gate._close_all(fds, exc)
        raise failure


def _verify_study_owner(owner):
    gate._verify_bindings(owner['names'])


def _owned_json(owner, name, payload):
    """Exclusive writes relative to held owned descriptor, never replacement path."""
    require(Path(name).name == name and name not in ('', '.', '..'), 'Owned metadata basename required')
    _verify_study_owner(owner)
    raw = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    fd, failure, file_binding = None, None, []
    try:
        fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                     dir_fd=owner['fds'][-1])
        offset = 0
        while offset < len(raw):
            count = os.write(fd, raw[offset:])
            require(count > 0, 'Owned metadata short write')
            offset += count
        os.fsync(fd)
        item = os.fstat(fd)
        file_binding = [(owner['path'] / name, gate._identity(fd),
                         (item.st_size, item.st_mtime_ns, item.st_ctime_ns))]
        os.fsync(owner['fds'][-1])
        os.lseek(fd, 0, os.SEEK_SET)
        chunks = []
        remaining = len(raw) + 1
        while remaining:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk: break
            chunks.append(chunk)
            remaining -= len(chunk)
        require(b''.join(chunks) == raw, 'Owned metadata readback mismatch')
        _verify_study_owner(owner)
        gate._verify_bindings(file_binding)
    except BaseException as exc:
        failure = exc
    failure = gate._close_all([] if fd is None else [fd], failure)
    try:
        _verify_study_owner(owner)
        gate._verify_bindings(file_binding)
    except BaseException as exc:
        if failure is None: failure = exc
        else: failure.add_note('Secondary study binding error: ' + repr(exc)[:2000])
    if failure is not None: raise failure
    if name == COMPLETE_NAME:
        owner['completion_binding'] = file_binding


def _write_pipeline_failure(study_root, payload, *, owner=None):
    root = Path(study_root)
    if owner is not None:
        require(owner['path'] == root, 'Owned study path mismatch')
        _verify_study_owner(owner)
    require(root.is_dir() and not root.is_symlink(),
            'Pipeline failure requires an owned study directory')
    # Preserve invalid COMPLETE as uniquely named rejected evidence; never unlink.
    complete = root / COMPLETE_NAME
    if complete.exists() or complete.is_symlink():
        rejected = root / f'PIPELINE_COMPLETE_rejected_{uuid.uuid4().hex}.json'
        if owner is None:
            complete.rename(rejected)
        else:
            os.rename(COMPLETE_NAME, rejected.name,
                      src_dir_fd=owner['fds'][-1], dst_dir_fd=owner['fds'][-1])
    record = {
        **payload,
        'attempt_id': uuid.uuid4().hex,
        'execution': EXECUTION,
        'acceptance_marker': False,
        'launch_approval': False,
    }
    attempt = root / f'PIPELINE_FAILED_attempt_{record["attempt_id"]}.json'
    if owner is None: p.atomic_write_json(attempt, record)
    else: _owned_json(owner, attempt.name, record)
    if not (root / FAILED_NAME).exists():
        if owner is None: p.atomic_write_json(root / FAILED_NAME, record)
        else: _owned_json(owner, FAILED_NAME, record)
    require(not (root / COMPLETE_NAME).exists(),
            'Failure must not leave authoritative pipeline complete marker')
    return attempt


def _record_owned_failure(study_root, payload, original, *, owner=None):
    """Best-effort failure marker; never hide the original exception."""
    try:
        if owner is None: _write_pipeline_failure(study_root, payload)
        else: _write_pipeline_failure(study_root, payload, owner=owner)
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
    owner, primary = None, None
    try:
        require(expected.get('fixture_mode') == fixture_mode,
                'Expected fixture_mode disagrees with pipeline mode')
        require(expected.get('launch_approval') is not True
                and expected.get('acceptance_marker') is not True,
                'Expected bindings must not advertise acceptance')
        require('production_cache_loader' not in expected,
                'Arbitrary production cache loader injection refused')
        assert_study_root_absent(study_root)
        if fixture_mode == 'production':
            require(_production_paths(study_root) == expected['execution_directory_identity'],
                    'Production execution identity changed before composition')
            _check_runtime_binding(expected)
        audit.validate_expected(expected)

        study_root.mkdir(parents=True, exist_ok=False)
        if fixture_mode == 'production':
            owner = _open_study_owner(study_root)
        results_root = RESULTS_ROOT if fixture_mode == 'production' else study_root / RESULTS_NAME
        timings = {'train_seconds': None, 'audit_seconds': None}

        try:
            try:
                if fixture_mode == 'production':
                    _check_runtime_binding(expected)
                    assert_study_root_absent(results_root)
                    _verify_study_owner(owner)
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
                }, exc, owner=owner)

            try:
                if owner is not None: _verify_study_owner(owner)
                _assert_results_layout(results_root)
                require(pair.get('launch_approval') is False
                        and pair.get('acceptance_marker') is False,
                        'Runner must not grant acceptance')
            except BaseException as exc:
                _record_owned_failure(study_root, {
                    'stage': 'post_train_checks',
                    'error': f'{type(exc).__name__}: {exc}',
                    'train_complete': True,
                }, exc, owner=owner)

            try:
                if owner is not None: _verify_study_owner(owner)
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
                }, exc, owner=owner)

            try:
                if fixture_mode == 'production':
                    _check_runtime_binding(expected)
                    _verify_study_owner(owner)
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
                if fixture_mode == 'production':
                    complete['runtime_gate'] = copy.deepcopy(expected['runtime_gate'])
                    complete['execution_directory_identity'] = expected['execution_directory_identity']
                if owner is None: p.atomic_write_json(study_root / COMPLETE_NAME, complete)
                else: _owned_json(owner, COMPLETE_NAME, complete)
                require(not (study_root / FAILED_NAME).exists(),
                        'Complete marker must not coexist with pipeline failure')
                return complete
            except BaseException as exc:
                _record_owned_failure(study_root, {
                    'stage': 'completion',
                    'error': f'{type(exc).__name__}: {exc}',
                    'train_complete': True,
                    'audit_complete': True,
                }, exc, owner=owner)
        except BaseException:
            raise
    except BaseException as exc:
        primary = exc
        raise
    finally:
        cleanup = None
        if owner is not None:
            cleanup = gate._close_all(owner['fds'], None)
            try:
                _verify_study_owner(owner)
                if primary is None:
                    gate._verify_bindings(owner.get('completion_binding', []))
            except BaseException as exc:
                if cleanup is None: cleanup = exc
                else: cleanup.add_note('Secondary study cleanup binding error: ' + repr(exc)[:2000])
        try:
            runner.restore_full_rng(caller_rng)
        except BaseException as exc:
            if cleanup is None: cleanup = exc
            else: cleanup.add_note('Secondary RNG cleanup error: ' + repr(exc)[:2000])
        if owner is not None:
            try:
                _verify_study_owner(owner)
                if primary is None:
                    gate._verify_bindings(owner.get('completion_binding', []))
            except BaseException as exc:
                if cleanup is None: cleanup = exc
                else: cleanup.add_note('Secondary final study binding error: ' + repr(exc)[:2000])
        if cleanup is not None:
            if primary is None:
                # Reopen only if the exact owned namespace still binds. Never
                # fall back to pathname-only writes into a replaced directory.
                recovery_owner = None
                try:
                    if owner is not None:
                        _verify_study_owner(owner)
                        recovery_owner = _open_study_owner(study_root)
                        require(recovery_owner['names'] == owner['names'],
                                'Cleanup recovery study identity mismatch')
                    _write_pipeline_failure(study_root, {
                        'stage': 'cleanup', 'error': repr(cleanup)[:2000]}, owner=recovery_owner)
                except BaseException as exc:
                    cleanup.add_note('Secondary cleanup record error: ' + repr(exc)[:2000])
                finally:
                    if recovery_owner is not None:
                        cleanup = gate._close_all(recovery_owner['fds'], cleanup)
                raise cleanup
            else:
                primary.add_note('Secondary pipeline cleanup error: ' + repr(cleanup)[:2000])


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
    """Production composition: accepted gate once, actual receipt, private audit.

    Callers cannot supply environment/compute/data/config/expected. CPU device
    cannot masquerade as the cloud production path.
    """
    require(device != 'cpu' and str(device).startswith('cuda'),
            'Production pipeline requires CUDA device; CPU cannot masquerade as cloud')
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Production CUDA required; unavailable device refused')
    directory_identity = _production_paths(study_root, before_gate=True)
    reviewed_execution_sources = copy.deepcopy(reviewed_execution_sources)
    sources = _production_sources(reviewed_execution_sources, source_root)
    sink = resolve_production_sink_factory(sink_factory)
    # No remeasurement, alternate consumer, or runtime/data supplied by caller.
    handoff = gate.prepare_production_data_v2()
    runtime_binding = _validated_gate_binding(handoff, sources)
    require(_production_paths(study_root) == directory_identity,
            'Execution identity drift during fixed gate')
    prepared = handoff['data']
    expected = build_production_expected(
        prepared=prepared,
        reviewed_execution_sources=reviewed_execution_sources,
        source_root=source_root)
    expected['runtime_gate'] = runtime_binding
    expected['execution_directory_identity'] = directory_identity
    # Rebind after expected construction, not just when the gate returned.
    require(_validated_gate_binding(handoff, sources) == runtime_binding,
            'Runtime handoff drift before paired loop')
    _check_runtime_binding(expected)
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
