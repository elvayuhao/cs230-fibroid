"""V2 exact packaging and same-byte/namespace regressions; no provider access."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaigns.elva_20261127 import dropout_packaging_contract_v2 as pkg
from tests.test_dropout_packaging_contract_v2 import stage_tree


def check(root, base, full):
    return pkg.verify_packaging_source_files(root, base, full,
        packaging_helper_sha256=hashlib.sha256((root / pkg.PACKAGING_HELPER_REL).read_bytes()).hexdigest())


@pytest.mark.parametrize('target', ['campaign', 'fibroid'])
def test_late_extra_module_refused(tmp_path, monkeypatch, target):
    root, base, full = stage_tree(tmp_path / 'stage')
    original = pkg.read_bound
    fired = []
    def read(path, **kw):
        result = original(path, **kw)
        if Path(path).parent == root / 'fibroid' and not fired:
            fired.append(True)
            where = root / ('campaigns/elva_20261127' if target == 'campaign' else 'fibroid')
            (where / 'unexpected_late.py').write_text('# unreviewed late module')
        return result
    monkeypatch.setattr(pkg, 'read_bound', read)
    with pytest.raises(ValueError):
        check(root, base, full)
    assert fired


@pytest.mark.parametrize('future', ['modal_dropout_v2.py', 'launch_dropout_v2.py'])
def test_missing_future_is_not_a_current_launch_ready_package(tmp_path, future):
    root, base, full = stage_tree(tmp_path / 'stage')
    (root / 'campaigns/elva_20261127' / future).unlink()
    with pytest.raises((ValueError, OSError)):
        check(root, base, full)


@pytest.mark.parametrize('fault', ['base27_only', 'old21', 'bad_frozen', 'missing_v4', 'missing_audit'])
def test_full29_exact_sources(tmp_path, fault):
    root, base, full = stage_tree(tmp_path / 'stage')
    if fault == 'base27_only': full = dict(base)
    elif fault == 'old21': full = dict(list(full.items())[:21])
    elif fault == 'bad_frozen':
        name = next(iter(pkg.c.FROZEN_FILES))
        base[name] = full[name] = 'a' * 64
    elif fault == 'missing_v4': full.pop('campaigns/elva_20261127/budget_v4.py')
    elif fault == 'missing_audit': full.pop(pkg.AUDIT_PILOT_REL)
    with pytest.raises(ValueError):
        check(root, base, full)


@pytest.mark.parametrize('phase', ['read', 'parse', 'close'])
@pytest.mark.parametrize('target', ['file', 'directory', 'ancestor', 'symlink'])
def test_bound_reader_rejects_namespace_race(tmp_path, monkeypatch, phase, target):
    ancestor = tmp_path / 'ancestor'
    directory = ancestor / 'evidence'
    directory.mkdir(parents=True)
    path = directory / 'record.json'
    raw = b'{"evidence": true}'
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    inode = path.stat().st_ino
    fired = []
    def mutate():
        if fired: return
        fired.append(True)
        if target == 'file':
            path.rename(directory / 'old.json')
            path.write_bytes(raw)
        elif target == 'directory':
            directory.rename(ancestor / 'old_dir')
            directory.mkdir()
            path.write_bytes(raw)
        elif target == 'ancestor':
            ancestor.rename(tmp_path / 'old_ancestor')
            directory.mkdir(parents=True)
            path.write_bytes(raw)
        else:
            old = directory / 'old.json'
            path.rename(old)
            path.symlink_to(old)
    if phase == 'parse':
        original = pkg.json.loads
        def loads(*a, **k):
            result = original(*a, **k)
            mutate()
            return result
        monkeypatch.setattr(pkg.json, 'loads', loads)
    else:
        original = getattr(pkg.os, phase)
        def operation(fd, *a, **k):
            try: hit = os.fstat(fd).st_ino == inode
            except OSError: hit = False
            result = original(fd, *a, **k)
            if hit: mutate()
            return result
        monkeypatch.setattr(pkg.os, phase, operation)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        pkg.read_bound(path, expected_sha256=digest, parse_json=True)
    assert fired


def test_same_verified_bytes_used_for_json(tmp_path, monkeypatch):
    path = tmp_path / 'evidence.json'
    raw = b'{"old": true}'
    path.write_bytes(raw)
    seen = []
    original = pkg.json.loads
    def loads(data, **kwargs):
        seen.append(data)
        return original(data, **kwargs)
    monkeypatch.setattr(pkg.json, 'loads', loads)
    result = pkg.read_bound(path, expected_sha256=hashlib.sha256(raw).hexdigest(), parse_json=True)
    assert seen == [raw]
    assert result['json'] == {'old': True}


@pytest.mark.parametrize('raw', [b'', b'not-json', b'{}' + b' ' * (4*1024*1024)])
def test_invalid_or_oversized_json_refused(tmp_path, raw):
    path = tmp_path / 'bad.json'
    path.write_bytes(raw)
    with pytest.raises((ValueError, json.JSONDecodeError)):
        pkg.read_bound(path, parse_json=True)


def test_empty_frozen_python_is_valid_but_empty_json_is_not(tmp_path):
    path = tmp_path / '__init__.py'
    path.write_bytes(b'')
    result = pkg.read_bound(path, expected_sha256=hashlib.sha256(b'').hexdigest())
    assert result['raw'] == b''
    with pytest.raises(ValueError, match='Empty JSON'):
        pkg.read_bound(path, parse_json=True)


def test_loaded_origin_not_matching_staged_copy_refused(tmp_path):
    root, base, full = stage_tree(tmp_path / 'stage')
    with pytest.raises(ValueError, match='origin'):
        pkg.verify_loaded_modules(root, full, [pkg])
    # An actual synthetic file-origin object is only a local origin fixture.
    standin = SimpleNamespace(__file__=str(root / pkg.PACKAGING_HELPER_REL))
    pkg.verify_loaded_modules(root, full, [standin])


def test_primary_read_and_secondary_close_preserved(tmp_path, monkeypatch):
    path = tmp_path / 'record.json'
    path.write_text('{}')
    original_close = pkg.os.close
    def read(*args): raise OSError('PRIMARY_READ')
    def close(fd):
        original_close(fd)
        raise OSError('SECONDARY_CLOSE')
    monkeypatch.setattr(pkg.os, 'read', read)
    monkeypatch.setattr(pkg.os, 'close', close)
    with pytest.raises(OSError, match='PRIMARY_READ') as caught:
        pkg.read_bound(path, parse_json=True)
    assert any('SECONDARY_CLOSE' in note for note in caught.value.__notes__)
