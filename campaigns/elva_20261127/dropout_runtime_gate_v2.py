"""Fixed v2 pre-data runtime capture. LOCAL preparation, not a launch entry.

The failed v1 and completed metadata probe remain immutable. Measure once,
persist before the unchanged guard, then hand those SAME objects to the fixed
original data consumer. No alternate loaders, supplied runtime, or skip flags.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from campaigns.elva_20261127 import dropout_runtime_evidence as evidence
from campaigns.elva_20261127 import dropout_pipeline as pipeline
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_parent_binding as parent

EXECUTION = 'ordinary_dropout_v2'
JOB = '20261203_ordinary_dropout_v2'
EVIDENCE_ROOT = data.CANONICAL_RUNS / 'elva_campaign_20261127' / EXECUTION / 'runtime_gate'
HELPER_SHA = '2f23d6c8e7ced06315a855866d8efdff125fffc9f548f2393c8c2086f9f8e3ec'


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sources():
    here = Path(__file__).absolute()
    helper = here.parent / 'dropout_runtime_evidence.py'
    _require(here.resolve(strict=True) == here and not here.is_symlink(), 'V2 source alias')
    _require(Path(evidence.__file__).absolute() == helper and not helper.is_symlink()
             and hashlib.sha256(helper.read_bytes()).hexdigest() == HELPER_SHA,
             'Frozen runtime evidence helper changed')
    result = evidence._source_snapshot()
    # Externally reviewed closure must bind this observed hash, not a self-hash.
    result[here.name] = hashlib.sha256(here.read_bytes()).hexdigest()
    return result


def _runtime_values(environment, compute):
    return {name: evidence._runtime_dict(value) for name, value in
            (('environment', environment), ('compute', compute))}


def _runtime_types(environment, compute):
    return {name: {key: type(value).__module__ + '.' + type(value).__name__
                   for key, value in values.items()}
            for name, values in (('environment', environment), ('compute', compute))}


def _recheck(sources, roots, binding, observed, raw_types, environment, compute):
    _require(_sources() == sources, 'V2 source drift before/around consumer')
    _require(data.verified_roots() == roots, 'V2 mount drift before/around consumer')
    _require(parent.load_parent_binding(roots['parent']) == binding,
             'V2 parent drift before/around consumer')
    _require(evidence._same_typed(_runtime_values(environment, compute), observed)
             and _runtime_types(environment, compute) == raw_types,
             'V2 measured objects changed before/around consumer')


def _close_all(fds, primary):
    for fd in reversed(fds):
        try:
            os.close(fd)
        except BaseException as exc:
            if primary is None:
                primary = exc
            else:
                primary.add_note('Secondary evidence close error: ' + repr(exc)[:2000])
    return primary


def _open_chain(path, fds):
    path = Path(path)
    _require(path.is_absolute() and '..' not in path.parts, 'Absolute evidence path required')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open('/', flags)
    fds.append(fd)
    for name in path.parts[1:]:
        fd = os.open(name, flags, dir_fd=fd)
        fds.append(fd)
    return fd


def _identity(fd):
    item = os.fstat(fd)
    return [item.st_dev, item.st_ino]


def _persist(packet):
    """Exclusive fsynced owned evidence; no overwrite or removal on failure."""
    evidence._safe_json(packet)
    raw = (json.dumps(packet, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    _require(len(raw) <= evidence.MAX_BYTES, 'V2 runtime record exceeds bound')
    fds, failure, receipt = [], None, None
    try:
        outer = _open_chain(EVIDENCE_ROOT.parent, fds)
        os.mkdir(EVIDENCE_ROOT.name, mode=0o700, dir_fd=outer)
        root = os.open(EVIDENCE_ROOT.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                       dir_fd=outer)
        fds.append(root)
        file = os.open(evidence.REPORT, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                       0o600, dir_fd=root)
        fds.append(file)
        offset = 0
        while offset < len(raw):
            written = os.write(file, raw[offset:])
            _require(written > 0, 'V2 evidence short write')
            offset += written
        for fd in (file, root, outer):
            os.fsync(fd)
        os.lseek(file, 0, os.SEEK_SET)
        _require(os.read(file, evidence.MAX_BYTES + 1) == raw, 'V2 evidence readback mismatch')
        receipt = dict(path=str(EVIDENCE_ROOT / evidence.REPORT),
                       sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                       directory_identity=_identity(root), file_identity=_identity(file))
    except BaseException as exc:
        failure = exc
    failure = _close_all(fds, failure)
    if failure is not None:
        raise failure
    _verify_receipt(receipt)
    return receipt


def _verify_bindings(names):
    """The pathname, not only an unlinked open inode, must still be owned."""
    for path, identity, file_signature in names:
        current = os.stat(path, follow_symlinks=False)
        _require([current.st_dev, current.st_ino] == identity,
                 'V2 evidence pathname binding replaced: ' + str(path))
        if file_signature is None:
            _require(stat.S_ISDIR(current.st_mode), 'V2 evidence ancestor binding changed')
        else:
            _require(stat.S_ISREG(current.st_mode)
                     and (current.st_size, current.st_mtime_ns, current.st_ctime_ns) == file_signature,
                     'V2 evidence file binding/content changed')


def _verify_receipt(receipt):
    fds, names, failure = [], [], None
    try:
        root = _open_chain(EVIDENCE_ROOT, fds)
        names = [(Path(*EVIDENCE_ROOT.parts[:index + 1]), _identity(fd), None)
                 for index, fd in enumerate(fds)]
        _require(_identity(root) == receipt['directory_identity'], 'V2 evidence directory replaced')
        file = os.open(evidence.REPORT, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root)
        fds.append(file)
        item = os.fstat(file)
        _require(stat.S_ISREG(item.st_mode)
                 and _identity(file) == receipt['file_identity'], 'V2 evidence file replaced')
        names.append((EVIDENCE_ROOT / evidence.REPORT, _identity(file),
                      (item.st_size, item.st_mtime_ns, item.st_ctime_ns)))
        raw = os.read(file, evidence.MAX_BYTES + 1)
        _require(len(raw) == receipt['bytes']
                 and hashlib.sha256(raw).hexdigest() == receipt['sha256'], 'V2 evidence bytes changed')
        _verify_bindings(names)
    except BaseException as exc:
        failure = exc
    failure = _close_all(fds, failure)
    # Cleanup itself can race a rename. Rebind every ancestor and final file
    # after descriptors close; preserve a primary IO error if this also fails.
    try:
        _verify_bindings(names)
    except BaseException as exc:
        if failure is None:
            failure = exc
        else:
            failure.add_note('Secondary evidence pathname error: ' + repr(exc)[:2000])
    if failure is not None:
        raise failure


def prepare_production_data_v2():
    """Fixed entry; caller provides no runtime, path, binding, or callback.

Its future reviewed wrapper must first create the fixed fresh v2 study root.
The receipt describes PRE-consumer observation only. A later post-consumer
check cannot retroactively establish that a drift did not affect earlier reads.
No model construction, optimizer, ledger writes, SDK or submitting CLI here.
"""
    sources = roots = binding = expected = observed = raw_types = None
    environment = compute = failure = None
    try:
        sources = _sources()
        roots = data.verified_roots()
        binding = parent.load_parent_binding(roots['parent'])
        expected = {key: evidence._runtime_dict(binding['config'][key])
                    for key in ('environment', 'compute')}
        environment, compute = pipeline.measure_runtime()  # Exactly once.
        observed = _runtime_values(environment, compute)
        raw_types = _runtime_types(environment, compute)
        _recheck(sources, roots, binding, observed, raw_types, environment, compute)
    except BaseException as exc:
        failure = exc
    try:
        packet = evidence._packet('fixed_runtime_measurement', expected, observed, sources, failure)
        packet.update(execution=EXECUTION, job=JOB, schema='dropout_runtime_gate_v2',
                      evidence_phase='BEFORE_GUARD_AND_CONSUMER', observed_python_types=raw_types)
        receipt = _persist(packet)
    except BaseException as exc:
        if failure is not None:
            failure.add_note('V2 evidence persistence also failed: ' + repr(exc)[:2000])
            raise failure from exc
        raise
    if failure is not None:
        failure.add_note('V2 pre-data record: ' + receipt['path'])
        raise failure
    try:
        _recheck(sources, roots, binding, observed, raw_types, environment, compute)
        _verify_receipt(receipt)
        parent.require_parent_runtime(binding, environment, compute)  # Untouched originals.
        _require(not any(packet['field_differences'].values()), 'Strict runtime type/value mismatch')
        # Re-check after persistence and guard, immediately before the fixed consumer.
        _recheck(sources, roots, binding, observed, raw_types, environment, compute)
        _verify_receipt(receipt)
        payload = data.prepare_production_data(environment=environment, compute=compute)
        _recheck(sources, roots, binding, observed, raw_types, environment, compute)
        _verify_receipt(receipt)
        _require(payload['binding'] == binding and payload['roots'] == roots,
                 'V2 consumer returned different binding/roots')
        return dict(data=payload, environment=environment, compute=compute,
                    runtime_receipt=receipt, execution=EXECUTION, job=JOB,
                    launch_approval=False, training_performed=False)
    except BaseException as exc:
        exc.add_note('V2 pre-data record retained: ' + receipt['path'])
        raise
