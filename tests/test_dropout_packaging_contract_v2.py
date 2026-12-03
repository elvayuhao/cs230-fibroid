"""Offline packaging contract tests. No Modal/network/MRI/ledger/paid jobs."""
from __future__ import annotations

import copy
import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_packaging_contract_v2 as pkg
from campaigns.elva_20261127 import dropout_production_contract_v2 as c


REPO = Path(__file__).resolve().parents[1]


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def helper_sha():
    return sha_file(REPO / pkg.PACKAGING_HELPER_REL)


def stage_tree(root: Path, *, launcher='real', mutate=None):
    """Build a synthetic absolute source tree with exact 29 candidates + fibroid."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    packaging = {}
    for relative in c.FILES:
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = REPO / relative
        if relative == pkg.LAUNCHER_REL:
            if launcher == 'absent':
                continue
            if launcher == 'sentinel':
                dest.write_text(
                    '# packaging-only absent-launcher sentinel\n')
            elif src.is_file():
                dest.write_bytes(src.read_bytes())
            else:
                dest.write_text('def synthetic_launcher():\n    return None\n')
        elif src.is_file():
            dest.write_bytes(src.read_bytes())
        else:
            dest.write_text(f'# synthetic {relative}\n')
        if dest.exists():
            packaging[relative] = sha_file(dest)
    for relative in (pkg.AUDIT_PILOT_REL, pkg.PACKAGING_HELPER_REL):
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO / relative).read_bytes())
        packaging[relative] = sha_file(dest)
    shutil.copytree(
        REPO / 'fibroid', root / 'fibroid',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if mutate:
        mutate(root, packaging)
    base = {k: packaging[k] for k in c.FILES if k in packaging}
    return root, base, packaging


@pytest.fixture
def good_tree(tmp_path):
    return stage_tree(tmp_path / 'opt_elva', launcher='real')


def test_frozen_files_remain_exactly_twenty_seven():
    assert len(c.FILES) == 27
    assert 'campaigns/elva_20261127/budget_v3.py' in c.FILES
    assert pkg.PACKAGING_HELPER_REL not in c.FILES
    assert pkg.AUDIT_PILOT_REL not in c.FILES
    assert len(pkg.packaging_candidate_rels()) == 29


def test_inspected_extra_dependency_is_only_audit_pilot():
    assert pkg.INSPECTED_EXTRA_CAMPAIGN_DEPENDENCIES == (pkg.AUDIT_PILOT_REL,)
    assert sha_file(REPO / pkg.AUDIT_PILOT_REL) == pkg.AUDIT_PILOT_SHA256


def test_helper_sha_is_external_not_self_constant():
    source = Path(pkg.__file__).read_text()
    digest = helper_sha()
    assert digest not in source
    assert 'PACKAGING_HELPER_SHA' not in source


def test_positive_packaging_map_and_verify(good_tree):
    root, base, packaging = good_tree
    built = pkg.build_packaging_source_files(
        base, packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])
    assert built == packaging
    pkg.check_packaging_source_files(
        base, packaging,
        packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])
    actual = pkg.verify_packaging_source_files(
        root, base, packaging,
        packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])
    assert actual == packaging
    before = pkg.verify_packaging_before_worker(
        root, base, packaging,
        packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])
    assert before['launch_approval'] is False and before['image_activation'] is False
    after = pkg.verify_packaging_after_worker(
        root, base, packaging,
        packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL],
        expected_packaging_source_files=packaging)
    assert after['files_mutated'] is False


@pytest.mark.parametrize('fault', [
    'missing_audit_pilot', 'changed_audit_pilot', 'extra_file_in_map',
    'map_mismatch_base', 'omitted_none', 'helper_sha_wrong',
    'launcher_absent', 'launcher_sentinel', 'late_mutation',
    'symlink_file', 'symlink_parent', 'dangling_symlink',
    'fibroid_missing', 'fibroid_changed', 'fibroid_extra', 'fibroid_symlink',
    'unlisted_campaign_init',
])
def test_packaging_negatives(tmp_path, fault):
    root, base, packaging = stage_tree(tmp_path / 'tree', launcher='real')
    helper = packaging[pkg.PACKAGING_HELPER_REL]

    if fault == 'missing_audit_pilot':
        (root / pkg.AUDIT_PILOT_REL).unlink()
        with pytest.raises((ValueError, RuntimeError, FileNotFoundError, OSError)):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'changed_audit_pilot':
        (root / pkg.AUDIT_PILOT_REL).write_text('tampered audit_pilot\n')
        with pytest.raises(ValueError):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'extra_file_in_map':
        bad = dict(packaging)
        bad['campaigns/elva_20261127/unexpected_extra.py'] = 'b' * 64
        with pytest.raises(ValueError):
            pkg.check_packaging_source_files(
                base, bad, packaging_helper_sha256=helper)
    elif fault == 'map_mismatch_base':
        bad_base = dict(base)
        bad_base[c.FILES[0]] = '0' * 64
        with pytest.raises(ValueError):
            pkg.check_packaging_source_files(
                bad_base, packaging, packaging_helper_sha256=helper)
    elif fault == 'omitted_none':
        bad = dict(packaging)
        bad[pkg.AUDIT_PILOT_REL] = None
        with pytest.raises(ValueError):
            pkg.check_packaging_source_files(
                base, bad, packaging_helper_sha256=helper)
    elif fault == 'helper_sha_wrong':
        with pytest.raises(ValueError):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256='c' * 64)
    elif fault == 'launcher_absent':
        root2, base2, packaging2 = stage_tree(
            tmp_path / 'absent', launcher='absent')
        packaging2[pkg.LAUNCHER_REL] = 'd' * 64
        base2[pkg.LAUNCHER_REL] = 'd' * 64
        with pytest.raises((ValueError, RuntimeError, FileNotFoundError, OSError)):
            pkg.verify_packaging_source_files(
                root2, base2, packaging2,
                packaging_helper_sha256=packaging2[pkg.PACKAGING_HELPER_REL])
    elif fault == 'launcher_sentinel':
        root2, base2, packaging2 = stage_tree(
            tmp_path / 'sentinel', launcher='sentinel')
        with pytest.raises(ValueError, match='Diagnostic launcher|sentinel'):
            pkg.verify_packaging_source_files(
                root2, base2, packaging2,
                packaging_helper_sha256=packaging2[pkg.PACKAGING_HELPER_REL])
    elif fault == 'late_mutation':
        expected = copy.deepcopy(packaging)
        (root / 'fibroid' / 'losses.py').write_text(
            (root / 'fibroid' / 'losses.py').read_text() + '\n# late\n')
        with pytest.raises(ValueError):
            pkg.verify_packaging_after_worker(
                root, base, packaging, packaging_helper_sha256=helper,
                expected_packaging_source_files=expected)
    elif fault == 'symlink_file':
        target = tmp_path / 'outside.py'
        target.write_text('outside\n')
        path = root / pkg.AUDIT_PILOT_REL
        path.unlink()
        path.symlink_to(target)
        with pytest.raises((ValueError, RuntimeError)):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'symlink_parent':
        alias = tmp_path / 'alias_root'
        alias.symlink_to(root, target_is_directory=True)
        with pytest.raises((ValueError, RuntimeError)):
            pkg.verify_packaging_source_files(
                alias, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'dangling_symlink':
        path = root / pkg.AUDIT_PILOT_REL
        path.unlink()
        path.symlink_to(tmp_path / 'missing_target.py')
        with pytest.raises((ValueError, RuntimeError, FileNotFoundError, OSError)):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'fibroid_missing':
        (root / 'fibroid' / 'losses.py').unlink()
        with pytest.raises(ValueError):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'fibroid_changed':
        path = root / 'fibroid' / 'losses.py'
        path.write_text(path.read_text() + '\n# corrupt\n')
        with pytest.raises(ValueError):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'fibroid_extra':
        (root / 'fibroid' / 'unexpected.py').write_text('# unexpected\n')
        with pytest.raises(ValueError):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'fibroid_symlink':
        path = root / 'fibroid' / 'losses.py'
        path.unlink()
        path.symlink_to(REPO / 'fibroid' / 'losses.py')
        with pytest.raises(ValueError):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)
    elif fault == 'unlisted_campaign_init':
        (root / 'campaigns' / '__init__.py').write_text('# unreviewed\n')
        with pytest.raises(ValueError, match='Unlisted importable'):
            pkg.verify_packaging_source_files(
                root, base, packaging, packaging_helper_sha256=helper)


def test_base_twenty_seven_package_still_incomplete_without_audit_pilot(tmp_path):
    root, base, packaging = stage_tree(tmp_path / 'old18', launcher='real')
    incomplete = {k: packaging[k] for k in c.FILES}
    assert pkg.AUDIT_PILOT_REL not in incomplete
    with pytest.raises(ValueError):
        pkg.check_packaging_source_files(
            base, incomplete,
            packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])


def test_fresh_staged_scientific_import_blocks_modal(tmp_path):
    """Diagnostic: stage exact 29 + fibroid; MetaPath blocks all Modal imports."""
    stage = (tmp_path / 'packaging_image').resolve()
    stage.mkdir()
    for relative in pkg.packaging_candidate_rels():
        dest = stage / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = REPO / relative
        if relative == pkg.LAUNCHER_REL and not src.is_file():
            dest.write_text('# packaging-only absent-launcher sentinel\n')
        elif relative == pkg.LAUNCHER_REL:
            dest.write_bytes(src.read_bytes()) if src.is_file() else dest.write_text(
                'def synthetic_launcher():\n    return None\n')
        elif src.is_file():
            dest.write_bytes(src.read_bytes())
        else:
            # Future wrapper is synthetic inert fixture only, never launch evidence.
            dest.write_text('# synthetic unimplemented wrapper fixture\n')
    # If launcher still sentinel for production verify path:
    if not (REPO / pkg.LAUNCHER_REL).is_file():
        (stage / pkg.LAUNCHER_REL).write_text(
            '# packaging-only absent-launcher sentinel\n')
    else:
        (stage / pkg.LAUNCHER_REL).write_bytes(
            (REPO / pkg.LAUNCHER_REL).read_bytes())
    shutil.copytree(
        REPO / 'fibroid', stage / 'fibroid',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

    base = {rel: sha_file(stage / rel) for rel in c.FILES}
    packaging = {rel: sha_file(stage / rel)
                 for rel in pkg.packaging_candidate_rels()}
    launcher_text = (stage / pkg.LAUNCHER_REL).read_text(errors='replace')
    if any(m in launcher_text for m in pkg.DIAGNOSTIC_LAUNCHER_MARKERS):
        with pytest.raises(ValueError, match='Diagnostic launcher|sentinel'):
            pkg.verify_packaging_source_files(
                stage, base, packaging,
                packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])
    else:
        pkg.verify_packaging_source_files(
            stage, base, packaging,
            packaging_helper_sha256=packaging[pkg.PACKAGING_HELPER_REL])

    script = textwrap.dedent(r'''
        import importlib, importlib.abc, pathlib, sys
        stage = pathlib.Path(sys.argv[1]).resolve()
        repo = pathlib.Path(sys.argv[2]).resolve()
        sys.path = [str(stage)] + [
            p for p in sys.path if p and pathlib.Path(p).resolve() != repo]
        class NoModal(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'modal' or fullname.startswith('modal.'):
                    raise ImportError('MODAL_IMPORT_FORBIDDEN')
        sys.meta_path.insert(0, NoModal())
        for name in ('modal', 'modal.volume'):
            try:
                importlib.import_module(name)
            except ImportError as exc:
                assert str(exc) == 'MODAL_IMPORT_FORBIDDEN'
            else:
                raise AssertionError('Modal blocker did not fire')
        importlib.import_module('campaigns.elva_20261127.dropout_production_worker_v2')
        importlib.import_module('campaigns.elva_20261127.audit_dropout_v2')
        importlib.import_module('campaigns.elva_20261127.audit_pilot')
        importlib.import_module('campaigns.elva_20261127.dropout_packaging_contract_v2')
        for name, module in tuple(sys.modules.items()):
            assert name != 'modal' and not name.startswith('modal.'), name
            if name in ('campaigns', 'fibroid') or name.startswith(
                    ('campaigns.', 'fibroid.')):
                paths = []
                if getattr(module, '__file__', None):
                    paths.append(pathlib.Path(module.__file__))
                paths.extend(pathlib.Path(x) for x in getattr(module, '__path__', []))
                assert paths and all(
                    x.resolve().is_relative_to(stage) for x in paths), (name, paths)
        print('PACKAGING_STAGED_IMPORT_OK_MODAL_BLOCKED')
        ''')
    work = tmp_path / 'cwd'
    work.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, '-B', '-c', script, str(stage), str(REPO)],
        cwd=str(work),
        env={**os.environ, 'PYTHONPATH': str(stage)},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PACKAGING_STAGED_IMPORT_OK_MODAL_BLOCKED' in result.stdout
