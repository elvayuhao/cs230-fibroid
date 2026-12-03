"""Independent offline checks of the explicit staged-source boundary."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c


REPO = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def stage(tmp_path):
    root = (tmp_path / "source").resolve()
    for rel in pkg.packaging_candidate_rels():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel == pkg.LAUNCHER_REL and not (REPO / rel).exists():
            # Synthetic positive, never passed off as a production launcher.
            dest.write_text("def synthetic_launcher():\n    return None\n")
        else:
            shutil.copyfile(REPO / rel, dest)
    shutil.copytree(REPO / "fibroid", root / "fibroid",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    full = {rel: sha(root / rel) for rel in pkg.packaging_candidate_rels()}
    base = {rel: full[rel] for rel in c.FILES}
    return root, base, full


def verify(stage):
    root, base, full = stage
    return pkg.verify_packaging_source_files(
        root, base, full, packaging_helper_sha256=full[pkg.PACKAGING_HELPER_REL])


def test_complete_synthetic_source_is_valid(stage):
    assert verify(stage) == stage[2]


@pytest.mark.parametrize("fault", ["missing", "changed", "extra", "symlink", "dangling"])
def test_actual_staged_fibroid_is_checked_not_imported_checkout(stage, fault, tmp_path):
    root, _, _ = stage
    target = root / "fibroid" / "losses.py"
    if fault == "changed":
        target.write_text(target.read_text() + "\n# staged corruption\n")
    elif fault == "extra":
        (root / "fibroid" / "unexpected.py").write_text("# unexpected\n")
    else:
        target.unlink()
        if fault == "symlink":
            target.symlink_to(REPO / "fibroid" / "losses.py")
        elif fault == "dangling":
            target.symlink_to(tmp_path / "not_present.py")
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        verify(stage)


def test_staged_fibroid_directory_alias_refused(stage, tmp_path):
    root, _, _ = stage
    original = root / "fibroid"
    moved = tmp_path / "moved_fibroid"
    original.rename(moved)
    original.symlink_to(moved, target_is_directory=True)
    with pytest.raises((ValueError, RuntimeError)):
        verify(stage)


@pytest.mark.parametrize("rel", [
    "campaigns/__init__.py",
    "campaigns/elva_20261127/__init__.py",
    "campaigns/elva_20261127/unreviewed.py",
])
def test_unlisted_importable_staged_campaign_source_refused(stage, rel):
    root, _, _ = stage
    (root / rel).write_text("# unreviewed importable source\n")
    with pytest.raises((ValueError, RuntimeError)):
        verify(stage)


@pytest.mark.parametrize("relative", ["campaigns/hidden", "fibroid/hidden"])
def test_extra_source_directory_symlink_refused(stage, tmp_path, relative):
    root, _, _ = stage
    outside = tmp_path / "outside_sources"
    outside.mkdir()
    (outside / "__init__.py").write_text("# unreviewed package\n")
    (root / relative).symlink_to(outside, target_is_directory=True)
    with pytest.raises((ValueError, RuntimeError)):
        verify(stage)


def test_extra_nested_fibroid_source_refused(stage):
    root, _, _ = stage
    extra = root / "fibroid" / "unreviewed"
    extra.mkdir()
    (extra / "__init__.py").write_text("# unreviewed package\n")
    with pytest.raises((ValueError, RuntimeError)):
        verify(stage)


@pytest.mark.parametrize("target", ["base", "packaging", "helper"])
def test_none_evidence_refused(stage, target):
    root, base, full = stage
    helper = full[pkg.PACKAGING_HELPER_REL]
    with pytest.raises((ValueError, RuntimeError)):
        pkg.verify_packaging_source_files(
            root, None if target == "base" else base,
            None if target == "packaging" else full,
            packaging_helper_sha256=None if target == "helper" else helper)


def test_after_worker_checks_staged_fibroid_again(stage):
    root, base, full = stage
    before = pkg.verify_packaging_before_worker(
        root, base, full, packaging_helper_sha256=full[pkg.PACKAGING_HELPER_REL])
    target = root / "fibroid" / "losses.py"
    target.write_text(target.read_text() + "\n# late corruption\n")
    with pytest.raises((ValueError, RuntimeError)):
        pkg.verify_packaging_after_worker(
            root, base, full, packaging_helper_sha256=full[pkg.PACKAGING_HELPER_REL],
            expected_packaging_source_files=before["packaging_source_files"])


def test_independent_staged_worker_import_has_no_modal_or_checkout(stage, tmp_path):
    root, _, _ = stage
    script = r'''
import importlib, importlib.abc, pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
repo = pathlib.Path(sys.argv[2]).resolve()
sys.path = [str(root)] + [x for x in sys.path if x and pathlib.Path(x).resolve() != repo]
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
importlib.import_module('campaigns.elva_20261127.dropout_production_worker')
importlib.import_module('campaigns.elva_20261127.dropout_packaging_contract')
for name, module in tuple(sys.modules.items()):
    assert name != 'modal' and not name.startswith('modal.'), name
    if name in ('campaigns', 'fibroid') or name.startswith(('campaigns.', 'fibroid.')):
        paths = []
        if getattr(module, '__file__', None):
            paths.append(pathlib.Path(module.__file__))
        paths.extend(pathlib.Path(x) for x in getattr(module, '__path__', []))
        assert paths and all(x.resolve().is_relative_to(root) for x in paths), (name, paths)
print('SUPERVISOR_STAGED_SCIENTIFIC_IMPORT_OK')
'''
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(root), str(REPO)],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SUPERVISOR_STAGED_SCIENTIFIC_IMPORT_OK" in result.stdout
