"""New runtime snapshots only; never reconstruct the failed v1 process.

No launcher, provider SDK, pixels, weights, optimizer, ledger or publication.
This local preparation is not integrated into any reviewed cloud identity.
The unchanged parent equality guard is always retained after durable capture.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_pipeline as pipeline
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_runner as runner
from campaigns.elva_20261127 import mean_teacher_mount_contract as mounts
from fibroid import paired_continuation as paired

REPORT = 'RUNTIME_OBSERVATION.json'
MAX_BYTES = 65536
FROZEN_MODULES = (
    (parent, 'dropout_parent_binding.py', '2fd550d3b8d3fe162b9b3a2e959dc92c254e31a981a70bea552fc286d1e83995'),
    (pipeline, 'dropout_pipeline.py', '7cdf838a99318496e57a39a3f3c8b85d71f58dd80790d1e7fef0306cbe0c0d7d'),
    (data, 'dropout_production_data.py', '890462eb947eb4aedc4e3ff155b05e6c1b8bd50e0983fe0e075c27f93c86cfef'),
    (runner, 'dropout_runner.py', '97eedc50edfcc20213985a7b3b7a630a25fcde305ee32544189ea6df6fba0428'),
    (mounts, 'mean_teacher_mount_contract.py', 'ade137504ac07cf6a119157d02a9147685f08c3f6710bdf8f825090c52c6bc85'),
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _safe_json(value, depth=0):
    _require(depth <= 8, 'Runtime value nesting exceeds limit')
    if value is None or type(value) in (bool, int):
        if type(value) is int:
            _require(abs(value) < 2 ** 63, 'Oversized runtime integer')
        return
    if type(value) is float:
        _require(math.isfinite(value), 'Nonfinite runtime value')
        return
    # PyTorch returns TorchVersion, a str subclass. JSON represents it faithfully
    # as a string; preserve its original Python type separately and pass the
    # untouched actual object to the original guard, not this serialization.
    if isinstance(value, str):
        _require(len(value) <= 4096, 'Oversized runtime string')
        return
    _require(type(value) in (dict, list) and len(value) <= 256, 'Invalid runtime JSON type/size')
    if type(value) is dict:
        for k, v in value.items():
            _require(type(k) is str and 0 < len(k) <= 128, 'Invalid runtime key')
            _safe_json(v, depth + 1)
    else:
        for v in value:
            _safe_json(v, depth + 1)


def _runtime_dict(value):
    _require(type(value) is dict and value, 'Nonempty runtime dictionary required')
    _safe_json(value)
    return json.loads(json.dumps(value, allow_nan=False))


def field_differences(expected, observed):
    """JSON-safe typed differences; GPU names and booleans are not coerced."""
    expected, observed = _runtime_dict(expected), _runtime_dict(observed)
    rows = []
    for key in sorted(expected.keys() | observed.keys()):
        e, o = expected.get(key), observed.get(key)
        ep, op = key in expected, key in observed
        if ep != op or not _same_typed(e, o):
            rows.append(dict(field=key, expected_present=ep, observed_present=op,
                             expected=e, observed=o,
                             expected_type=type(e).__name__ if ep else None,
                             observed_type=type(o).__name__ if op else None))
    return rows


def _same_typed(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same_typed(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same_typed(a, b) for a, b in zip(left, right))
    return left == right


def _source_snapshot():
    here = Path(__file__).absolute().parent
    _require(here.resolve(strict=True) == here, 'Diagnostic source directory alias')
    result = {}
    for module, name, expected in FROZEN_MODULES:
        path = here / name
        _require(not path.is_symlink() and Path(module.__file__).absolute() == path,
                 'Runtime dependency origin changed: ' + name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        _require(digest == expected, 'Frozen runtime dependency changed: ' + name)
        result[name] = digest
    _require(paired.source_digest() == parent.SOURCE, 'Frozen fibroid source changed')
    helper = Path(__file__).absolute()
    _require(not helper.is_symlink(), 'Diagnostic helper alias')
    # This observed hash must be bound externally by a future source review.
    result[helper.name] = hashlib.sha256(helper.read_bytes()).hexdigest()
    result['fibroid'] = parent.SOURCE
    return result


def _open_parent(path):
    path = Path(path)
    _require(path.is_absolute() and path.name and '..' not in path.parts,
             'Absolute fresh diagnostic directory required')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open('/', flags)
    try:
        for name in path.parent.parts[1:]:
            nxt = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd, path.name
    except BaseException:
        os.close(fd)
        raise


def _persist_new(output_dir, packet):
    """Exclusive fresh directory, no symlinks/overwrite; retain partial failures."""
    _safe_json(packet)
    raw = (json.dumps(packet, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    _require(len(raw) <= MAX_BYTES, 'Runtime observation exceeds byte limit')
    parent_fd, name = _open_parent(output_dir)
    root_fd = None
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)  # existing identity always refuses
        root_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        created = os.fstat(root_fd)
        _require(stat.S_ISDIR(created.st_mode), 'Diagnostic root is not a directory')
        fd = os.open(REPORT, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=root_fd)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(root_fd)
        os.fsync(parent_fd)
        # Re-open through held directory FD; verify actual persisted bytes.
        fd = os.open(REPORT, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
        with os.fdopen(fd, 'rb') as stream:
            readback = stream.read(MAX_BYTES + 1)
        _require(readback == raw, 'Runtime observation readback mismatch')
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        _require((current.st_dev, current.st_ino) == (created.st_dev, created.st_ino),
                 'Diagnostic directory changed during persistence')
        return dict(path=str(Path(output_dir) / REPORT), sha256=hashlib.sha256(raw).hexdigest(),
                    bytes=len(raw), report=packet)
    finally:
        if root_fd is not None:
            os.close(root_fd)
        os.close(parent_fd)


def _packet(origin, expected=None, observed=None, sources=None, failure=None, raw_observed=None):
    diffs = None if expected is None or observed is None else {
        key: field_differences(expected[key], observed[key]) for key in ('environment', 'compute')}
    return dict(schema='dropout_runtime_observation_v1',
                observed_at=datetime.now(timezone.utc).isoformat(),
                origin=origin, synthetic_fixture=origin == 'synthetic_fixture',
                production_evidence_accepted=False, launch_approval=False,
                training_performed=False, optimizer_updates=0, pixels_read=0,
                failed_v1_values_reconstructed=False,
                note='New observation only; cannot identify the missing values of failed ordinary_dropout_v1.',
                status='measurement_failed' if failure is not None else 'runtime_observed_pending_guard',
                expected=expected, observed=observed, field_differences=diffs,
                observed_python_types=None if raw_observed is None else {
                    group: {k: type(v).__module__ + '.' + type(v).__name__ for k, v in values.items()}
                    for group, values in raw_observed.items()},
                source_sha256=sources,
                parent_files=None if origin == 'synthetic_fixture' else dict(parent.BOUND_FILES),
                failure=None if failure is None else dict(type=type(failure).__name__, message=str(failure)[:2000]))


def _finish(output_dir, packet, binding, failure, guard_observed=None):
    try:
        receipt = _persist_new(output_dir, packet)
    except BaseException as io_error:
        if failure is not None:
            failure.add_note('Runtime evidence persistence also failed: '
                             + type(io_error).__name__ + ': ' + str(io_error)[:2000])
            raise failure from io_error
        raise
    if failure is not None:
        failure.add_note('New diagnostic record: ' + receipt['path'])
        raise failure
    # The unchanged original guard runs only AFTER the record is durable/read back.
    observed = packet['observed'] if guard_observed is None else guard_observed
    parent.require_parent_runtime(binding, observed['environment'], observed['compute'])
    # Original Python equality treats True==1. Never silently accept a typed diff.
    _require(not any(packet['field_differences'].values()), 'Strict runtime type/value mismatch')
    return receipt


def record_runtime_observation(output_dir):
    """Fixed real measurement/metadata path; no supplied bindings or bypass flags.

    Future cloud integration/review is required. This function has no submitting
    CLI and must not be invoked on real mounted data by local preparation tests.
    """
    sources = expected = observed = binding = failure = raw_observed = None
    try:
        sources = _source_snapshot()
        roots = data.verified_roots()  # path/stat only, no pixel/weight decoding
        binding = parent.load_parent_binding(roots['parent'])  # hash-bound JSON only
        expected = {k: _runtime_dict(binding['config'][k]) for k in ('environment', 'compute')}
        environment, compute = pipeline.measure_runtime()
        observed = {'environment': _runtime_dict(environment), 'compute': _runtime_dict(compute)}
        raw_observed = {'environment': environment, 'compute': compute}
        _require(data.verified_roots() == roots, 'Mount roots changed during measurement')
        _require(parent.load_parent_binding(roots['parent']) == binding, 'Parent metadata changed during measurement')
        _require(_source_snapshot() == sources, 'Runtime source changed during measurement')
    except BaseException as exc:
        failure = exc
    packet = _packet('fixed_runtime_measurement', expected, observed, sources, failure, raw_observed)
    return _finish(output_dir, packet, binding, failure, raw_observed)


def record_synthetic_observation(output_dir, *, expected, observed):
    """Explicit non-production fixture entry; never usable as cloud authority."""
    expected = {k: _runtime_dict(expected[k]) for k in ('environment', 'compute')}
    observed = {k: _runtime_dict(observed[k]) for k in ('environment', 'compute')}
    packet = _packet('synthetic_fixture', expected, observed)
    return _finish(output_dir, packet, {'config': expected}, None)
