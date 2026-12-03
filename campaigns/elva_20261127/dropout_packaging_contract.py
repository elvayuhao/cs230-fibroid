"""Additive packaging source-binding guard. Does not mutate frozen c.FILES shape
beyond the reviewed base19 addition of ``budget_v3.py``.

Pure validation for a 21-file campaign packaging map: production base 19
(old 18 + budget_v3) plus unchanged ``audit_pilot.py`` plus this helper. Helper
digest is supplied by an external immutable review/archive — never a
self-referential constant here. No runtime image activation or paid launch.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_production_contract as c
from fibroid import paired_continuation as p

AUDIT_PILOT_REL = 'campaigns/elva_20261127/audit_pilot.py'
AUDIT_PILOT_SHA256 = (
    '71f9a33df6fb32f068a2b70d28c0f505de1cb2c1e665ef4babe8814ad0c99d8b')
PACKAGING_HELPER_REL = 'campaigns/elva_20261127/dropout_packaging_contract.py'
LAUNCHER_REL = 'campaigns/elva_20261127/launch_dropout.py'
DIAGNOSTIC_LAUNCHER_MARKERS = (
    '# packaging-only absent-launcher sentinel',
    'packaging-only absent-launcher sentinel',
)

# Inspected campaign import closure beyond frozen FILES: only audit_pilot.
INSPECTED_EXTRA_CAMPAIGN_DEPENDENCIES = (AUDIT_PILOT_REL,)

SUPPLEMENTAL_RELS = (AUDIT_PILOT_REL, PACKAGING_HELPER_REL)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def packaging_candidate_rels():
    """Exact 21 campaign paths: base 19 + audit_pilot + this helper."""
    require(len(c.FILES) == 19, 'Production FILES must remain exactly base 19')
    require('campaigns/elva_20261127/budget_v3.py' in c.FILES,
            'budget_v3.py must be part of base 19 source map')
    require('campaigns/elva_20261127/budget_v2.py' in c.FILES,
            'budget_v2.py must remain in base map (historical authority)')
    candidates = tuple(c.FILES) + SUPPLEMENTAL_RELS
    require(len(candidates) == 21, 'Packaging candidates must be exactly 21')
    require(len(set(candidates)) == 21, 'Duplicate packaging candidate paths refused')
    require(LAUNCHER_REL in candidates, 'Launcher path must remain in packaging map')
    return candidates


def normalize_rel(relative):
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts,
            f'Unsafe packaging relative path: {relative}')
    return rel.as_posix()


def require_valid_hash(value, label):
    require(c.valid_hash(value), f'Valid SHA-256 required for {label}')
    return value


def build_packaging_source_files(base_source_files, *, packaging_helper_sha256):
    """Construct the additive 21-file map from an exact base-19 review map."""
    require(type(base_source_files) is dict, 'Base source_files dict required')
    require(set(base_source_files) == set(c.FILES),
            'Base source_files must cover exactly frozen FILES')
    require(all(c.valid_hash(h) for h in base_source_files.values()),
            'Base source_files require valid SHA-256 values')
    helper_sha = require_valid_hash(
        packaging_helper_sha256, PACKAGING_HELPER_REL)
    packaging = {normalize_rel(k): base_source_files[k] for k in c.FILES}
    packaging[AUDIT_PILOT_REL] = AUDIT_PILOT_SHA256
    packaging[PACKAGING_HELPER_REL] = helper_sha
    require(set(packaging) == set(packaging_candidate_rels()),
            'Packaging map must equal exact 21 candidates')
    return packaging


def check_packaging_source_files(base_source_files, packaging_source_files, *,
                                 packaging_helper_sha256):
    """Fail-closed map identity: base18 exact, +audit_pilot, +helper(external)."""
    require(type(packaging_source_files) is dict,
            'packaging_source_files dict required')
    require(None not in packaging_source_files.values(),
            'Omitted/None packaging evidence refused')
    require(all(v is not None for v in packaging_source_files.values()),
            'Omitted/None packaging evidence refused')
    expected = build_packaging_source_files(
        base_source_files, packaging_helper_sha256=packaging_helper_sha256)
    require(packaging_source_files == expected,
            'packaging_source_files mismatch against additive contract')
    for rel, digest in packaging_source_files.items():
        require_valid_hash(digest, rel)
        require(normalize_rel(rel) == rel, f'Non-normalized packaging path: {rel}')
    return expected


def refuse_diagnostic_launcher(path):
    raw = Path(path).read_text(errors='replace')
    for marker in DIAGNOSTIC_LAUNCHER_MARKERS:
        require(marker not in raw,
                'Diagnostic launcher sentinel refused by production packaging '
                'verification')


def staged_fibroid_digest(source_root):
    """Hash ``source_root/fibroid/*.py`` with frozen name/NUL/bytes/NUL recipe.

    Does not use the imported checkout ``p.source_digest()``. Symlinked fibroid
    directories or files (including dangling aliases), nested packages, and
    unexpected children are refused. Only top-level regular ``*.py`` participate.
    """
    root = Path(source_root)
    fibroid = root / 'fibroid'
    require(fibroid.exists(), 'Staged fibroid tree missing')
    require(not fibroid.is_symlink(), 'Staged fibroid directory symlink refused')
    require(fibroid.is_dir(), 'Staged fibroid must be a real directory')
    py_files = []
    for child in sorted(fibroid.iterdir(), key=lambda p: p.name):
        require(not child.is_symlink(),
                f'Staged fibroid symlink refused: {child.name}')
        if child.is_dir():
            if child.name == '__pycache__':
                continue
            raise ValueError(
                f'Nested staged fibroid directory refused: {child.name}')
        require(child.is_file(), f'Staged fibroid entry must be a file: {child.name}')
        if child.suffix == '.py':
            py_files.append(child)
        else:
            raise ValueError(
                f'Unexpected staged fibroid file refused: {child.name}')
    require(py_files, 'Staged fibroid Python sources missing')
    digest = hashlib.sha256()
    for path in py_files:
        digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    value = digest.hexdigest()
    require(value == parent.SOURCE,
            'Staged fibroid digest mismatch vs frozen training source')
    return value


def refuse_unlisted_campaign_python(source_root):
    """Reject extra importable campaign ``.py`` beyond the exact 21-file map.

    Directory/file symlinks under ``campaigns/`` are refused. ``__pycache__`` is
    skipped. Package ``__init__.py`` and any other unlisted module fail.
    """
    root = Path(source_root)
    campaigns = root / 'campaigns'
    require(campaigns.is_dir() and not campaigns.is_symlink(),
            'Staged campaigns directory required')
    allowed = {normalize_rel(rel) for rel in packaging_candidate_rels()}
    extras = []
    stack = [campaigns]
    while stack:
        current = stack.pop()
        for child in sorted(current.iterdir(), key=lambda p: p.name):
            relative = child.relative_to(root).as_posix()
            require(not child.is_symlink(),
                    f'Campaign source symlink refused: {relative}')
            if child.is_dir():
                if child.name == '__pycache__':
                    continue
                stack.append(child)
                continue
            if child.is_file() and child.suffix == '.py':
                if relative not in allowed:
                    extras.append(relative)
    require(not extras,
            'Unlisted importable staged campaign Python refused: '
            + ', '.join(extras))


def verify_packaging_source_files(
        source_root,
        base_source_files,
        packaging_source_files,
        *,
        packaging_helper_sha256):
    """Canonical on-disk check of the additive 21-file packaging map.

    Does not mutate ``c.FILES``. Does not create acceptance markers. Launcher
    absence or diagnostic sentinel fails closed. Helper digest must match the
    externally supplied review/archive binding. Staged fibroid is hashed in
    place; unlisted campaign Python execution sources are refused.
    """
    check_packaging_source_files(
        base_source_files, packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256)
    root = Path(source_root)
    require(root.is_absolute() and root.is_dir() and not root.is_symlink()
            and root.resolve(strict=True) == root,
            'Canonical packaging source root required')
    actual = {}
    for relative in packaging_candidate_rels():
        path = parent.child_file(root, relative)
        digest = p.file_sha256(path)
        require_valid_hash(digest, relative)
        actual[relative] = digest
        if relative == LAUNCHER_REL:
            refuse_diagnostic_launcher(path)
    require(actual == packaging_source_files,
            'On-disk packaging sources disagree with packaging_source_files map')
    require(actual[AUDIT_PILOT_REL] == AUDIT_PILOT_SHA256,
            'audit_pilot.py digest mismatch')
    require(actual[PACKAGING_HELPER_REL] == packaging_helper_sha256,
            'Packaging helper digest mismatch vs external review binding')
    for relative in c.FILES:
        require(actual[relative] == base_source_files[relative],
                f'Base19 packaging entry drifted: {relative}')
    require((root / LAUNCHER_REL).is_file() and not (root / LAUNCHER_REL).is_symlink(),
            'launch_dropout.py absence fails closed')
    refuse_unlisted_campaign_python(root)
    staged_fibroid_digest(root)
    return actual


def verify_packaging_before_worker(
        source_root,
        base_source_files,
        packaging_source_files,
        *,
        packaging_helper_sha256):
    """Supplemental guard intended for future wrapper use before reserve/worker."""
    return {
        'phase': 'before_worker',
        'packaging_source_files': verify_packaging_source_files(
            source_root, base_source_files, packaging_source_files,
            packaging_helper_sha256=packaging_helper_sha256),
        'launch_approval': False,
        'image_activation': False,
        'files_mutated': False,
    }


def verify_packaging_after_worker(
        source_root,
        base_source_files,
        packaging_source_files,
        *,
        packaging_helper_sha256,
        expected_packaging_source_files):
    """Re-bind after subprocess; refuse late source mutation including fibroid."""
    require(expected_packaging_source_files == packaging_source_files,
            'Expected packaging map drifted before after-worker check')
    actual = verify_packaging_source_files(
        source_root, base_source_files, packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256)
    require(actual == expected_packaging_source_files,
            'Late packaging source mutation refused')
    return {
        'phase': 'after_worker',
        'packaging_source_files': actual,
        'launch_approval': False,
        'image_activation': False,
        'files_mutated': False,
    }
