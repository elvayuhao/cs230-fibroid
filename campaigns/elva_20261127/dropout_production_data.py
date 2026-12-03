"""Fixed own-volume/parent/cache/rawW0 composition for future Dropout workers.

Read-only, no network or training. This is not a launcher or a source review.
Runtime arguments still MUST be measured inside the immutable reviewed worker.
"""
from pathlib import Path

import torch

from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127.mean_teacher_mount_contract import (
    verify_reviewed_mount_roots, resolve_reviewed_mount_child,
)
from fibroid import paired_continuation as p

INPUT_VOLUME_ID = 'vo-1IlimGZlMdtEohNPW4b0Af'
OUTPUT_VOLUME_ID = 'vo-8YwJhQf3TIVnwSXuB37IAH'
LOGICAL_DATA = Path('/data')
LOGICAL_RUNS = Path('/runs')
CANONICAL_DATA = Path('/__modal/volumes') / INPUT_VOLUME_ID
CANONICAL_RUNS = Path('/__modal/volumes') / OUTPUT_VOLUME_ID
PARENT_RELATIVE = 'elva_campaign_20261127/paired_repair_v2'
W0_RELATIVE = 'elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'
W0_SHA256 = p.W0_EXPECTED_SHA256


def directory(root, relative):
    cursor = root
    for part in relative.split('/'):
        if not part or part in ('.', '..'):
            raise ValueError('Unsafe fixed directory component')
        cursor = cursor / part
        if cursor.is_symlink() or not cursor.is_dir():
            raise ValueError('Production directory must exist without child symlinks')
    if cursor.resolve(strict=True) != cursor:
        raise ValueError('Production directory must be canonical')
    return cursor


def verified_roots():
    """Do not accept caller-controlled roots; check both known volume identities."""
    proofs = {}
    for name, logical, canonical in (
        ('input', LOGICAL_DATA, CANONICAL_DATA),
        ('output', LOGICAL_RUNS, CANONICAL_RUNS),
    ):
        proofs[name] = verify_reviewed_mount_roots(
            requested_root=logical, reviewed_logical_root=logical,
            approved_canonical_root=canonical)
        if not canonical.is_dir():
            raise ValueError('Expected a volume directory')
    cache = directory(CANONICAL_DATA, 'cache256')
    evidence = directory(CANONICAL_RUNS, PARENT_RELATIVE)
    for name in parent.BOUND_FILES:
        relative = PARENT_RELATIVE + '/' + name
        directory(CANONICAL_RUNS, str(Path(relative).parent))
        resolve_reviewed_mount_child(
            requested_root=LOGICAL_RUNS, reviewed_logical_root=LOGICAL_RUNS,
            approved_canonical_root=CANONICAL_RUNS, relative_child=relative)
    directory(CANONICAL_RUNS, str(Path(W0_RELATIVE).parent))
    w0 = resolve_reviewed_mount_child(
        requested_root=LOGICAL_RUNS, reviewed_logical_root=LOGICAL_RUNS,
        approved_canonical_root=CANONICAL_RUNS, relative_child=W0_RELATIVE)
    return dict(parent=evidence, cache=cache, w0=Path(w0['child_path']), mount_proof=proofs)


def prepare_production_data(*, environment, compute):
    """Bind mount/parent/runtime/W0 before pixel decode; known loader only.

    No callbacks/configurable path/fixture bypass exposed. Local tests patch
    known module boundaries with synthetic fixtures; production cannot inject an
    arbitrary loader to echo an asserted proof. Test cache paths are not listed
    or decoded. Frozen parent remains incomplete, completed control only.
    """
    roots = verified_roots()
    binding = parent.load_parent_binding(roots['parent'])
    parent.require_parent_runtime(binding, environment, compute)
    if p.source_digest() != parent.SOURCE:
        raise ValueError('Frozen fibroid source changed before data decode')
    if p.file_sha256(roots['w0']) != W0_SHA256:
        raise ValueError('Not the original raw W0 bytes')
    payload = torch.load(roots['w0'], map_location='cpu', weights_only=False)
    if p.file_sha256(roots['w0']) != W0_SHA256:
        raise ValueError('Raw W0 changed during decode')
    state = payload.get('model')
    if not isinstance(state, dict) or not state or not all(
            torch.is_tensor(v) and bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError('Invalid original W0 state')
    data = parent.load_production_data(roots['parent'], roots['cache'],
                                       environment=environment, compute=compute)
    if data['binding'] != binding:
        raise ValueError('Parent evidence changed between verification passes')
    if data.get('test_pixels_loaded') != 0 or data.get('writes') is not False:
        raise ValueError('Unexpected data exposure/write proof')
    # Recheck logical aliases after all reads, before returning anything to training.
    if verified_roots() != roots:
        raise ValueError('Mount/evidence roots changed during preparation')
    return {**data, 'initial_state': state, 'w0_path': roots['w0'],
            'w0_file_sha256': W0_SHA256, 'roots': roots,
            'launch_approval': False, 'network': False, 'writes': False,
            'scope': 'fixed production data binding, not immutable worker/launch review'}
