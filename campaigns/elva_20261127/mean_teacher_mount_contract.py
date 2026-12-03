"""Review-bound Modal mount contract — pure local resolver, not production integration.

Modal's legitimate `/runs` volume may resolve through `/__modal/volumes/...`.
This helper accepts that documented provider mount ONLY when:

1. the caller's requested root equals an independently reviewed logical root, and
2. that requested root's strict resolution equals an independently supplied
   reviewed canonical root (never inferred from the same untrusted input).

Child-path guards remain fail-closed: no parent traversal, no child symlinks
(including within-root aliases), no escaped/missing/non-regular files.

Canonical mapping must eventually live in the immutable reviewed production
manifest. This module alone does not wire production data/runner entrypoints,
launch jobs, or weaken hash/content guards. No writes, network, or pixel decode.

See CURSOR_MEAN_TEACHER_MOUNT_TASK.md, RSC_RECOVERY_V2_REVIEW.md.
"""
from __future__ import annotations

import re
from pathlib import Path

# Documented Mean Teacher logical roots (manifest binding is a later gate).
REVIEWED_LOGICAL_EVIDENCE_ROOT = Path('/runs/elva_campaign_20261127/efficiency_random_v1')
REVIEWED_LOGICAL_CACHE_ROOT = Path('/data/cache256')
REVIEWED_LOGICAL_PARENT_INVENTORY = Path(
    '/runs/elva_campaign_20261127/paired_repair_v2/results/cache_inventory.json')


def _as_absolute(path, *, label: str) -> Path:
    value = Path(path)
    if not value.is_absolute():
        raise RuntimeError(f'{label} must be an absolute path')
    return value


def validate_relative_child(relative_child: str) -> str:
    """Reject absolute paths, empty segments, and parent/self traversal."""
    if not isinstance(relative_child, str) or not relative_child:
        raise RuntimeError('relative_child must be a non-empty string')
    if relative_child.startswith(('/', '\\')) or Path(relative_child).is_absolute():
        raise RuntimeError('relative_child must be relative')
    parts = relative_child.replace('\\', '/').split('/')
    if any(part == '' or part == '.' or part == '..' for part in parts):
        raise RuntimeError('relative_child parent/self traversal refused')
    for part in parts:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', part):
            raise RuntimeError(f'Unsafe relative_child segment: {part!r}')
    normalized = '/'.join(parts)
    if Path(normalized).is_absolute() or list(Path(normalized).parts) != parts:
        raise RuntimeError('relative_child normalization mismatch')
    return normalized


def verify_reviewed_mount_roots(
        *,
        requested_root,
        reviewed_logical_root,
        approved_canonical_root):
    """Accept a reviewed mount alias only against an independently supplied canonical.

    Never derive the approved canonical from ``requested_root.resolve()`` as the
    source of truth — the caller must pass the reviewed canonical separately.
    """
    requested = _as_absolute(requested_root, label='requested_root')
    logical = _as_absolute(reviewed_logical_root, label='reviewed_logical_root')
    canonical = _as_absolute(approved_canonical_root, label='approved_canonical_root')

    if requested != logical:
        raise RuntimeError('Requested root must equal reviewed logical root')

    # Approved canonical must already be the concrete resolved directory/file root.
    try:
        canonical_resolved = canonical.resolve(strict=True)
    except FileNotFoundError as exc:
        raise RuntimeError('Approved canonical root is missing') from exc
    if canonical_resolved != canonical:
        raise RuntimeError('Approved canonical root must equal its strict resolve')
    if canonical.is_symlink():
        raise RuntimeError('Approved canonical root must not itself be a symlink')

    try:
        requested_resolved = requested.resolve(strict=True)
    except FileNotFoundError as exc:
        raise RuntimeError('Requested mount root is missing') from exc
    if requested_resolved != canonical:
        raise RuntimeError(
            'Requested root does not resolve to independently approved canonical root')

    return {
        'requested_root': str(requested),
        'reviewed_logical_root': str(logical),
        'approved_canonical_root': str(canonical),
        'requested_resolves_to_canonical': True,
        'writes': False,
        'network': False,
        'production_integration': False,
    }


def resolve_reviewed_mount_child(
        *,
        requested_root,
        reviewed_logical_root,
        approved_canonical_root,
        relative_child: str):
    """Resolve a safe relative child under a review-bound mount contract.

    Child symlinks are refused even when they stay inside the canonical root.
    Returns verified identity proof only; performs no writes or content decode
    beyond path/stat checks.
    """
    roots = verify_reviewed_mount_roots(
        requested_root=requested_root,
        reviewed_logical_root=reviewed_logical_root,
        approved_canonical_root=approved_canonical_root)
    canonical = Path(roots['approved_canonical_root'])
    if not canonical.is_dir():
        raise RuntimeError('Approved canonical root must be a directory for child resolve')

    rel = validate_relative_child(relative_child)
    candidate = canonical.joinpath(*rel.split('/'))
    if candidate.is_symlink():
        raise RuntimeError('Child path must not be a symlink')
    if not candidate.exists():
        raise RuntimeError('Child path missing')
    if not candidate.is_file() or candidate.is_symlink():
        raise RuntimeError('Child path must be a regular file')
    if candidate.name != Path(rel).name:
        raise RuntimeError('Child filename mismatch')

    resolved = candidate.resolve(strict=True)
    if resolved.is_symlink() or not resolved.is_file():
        raise RuntimeError('Resolved child must remain a regular file')
    if not resolved.is_relative_to(canonical):
        raise RuntimeError('Child path escaped approved canonical root')
    if resolved.relative_to(canonical).as_posix() != rel:
        raise RuntimeError('Resolved child relative identity mismatch')

    # Cross-check via requested logical join → same concrete file.
    via_requested = Path(roots['requested_root']).joinpath(*rel.split('/')).resolve(strict=True)
    if via_requested != resolved:
        raise RuntimeError('Requested-join child does not match canonical child')

    return {
        **roots,
        'relative_child': rel,
        'child_path': str(resolved),
        'child_name': resolved.name,
        'child_is_file': True,
        'child_is_symlink': False,
    }
