"""Fail-closed Mean Teacher DATA PREFLIGHT — local preparation only.

Binds accepted efficiency_random_v1 metadata/hashes and loads labeled +
image-only unused TRAIN cases. Not a launcher, trainer, auditor or acceptance
marker. No network, no writes, no W&B, no Modal. Production entry hard-codes
cloud evidence/cache roots; synthetic fixture helpers are separate.

See MEAN_TEACHER_PRODUCTION_PLAN.md and MEAN_TEACHER_PREPARATION.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if (REPO / 'fibroid').is_dir():
    sys.path.insert(0, str(REPO))

from fibroid.paired_continuation import file_sha256, json_sha, validate_split
from fibroid.model import UNet

try:
    from campaigns.elva_20261127 import mean_teacher_core as mt
    from campaigns.elva_20261127.efficiency_runner import parameter_digest
except ModuleNotFoundError:
    import mean_teacher_core as mt
    from efficiency_runner import parameter_digest

EXECUTION = 'efficiency_random_v1'
LABEL_PERCENT = 25
LABELED_COUNT = 51
UNUSED_COUNT = 153
VALIDATION_COUNT = 36
TEST_COUNT = 60
TRAIN_COUNT = 204

# Canonical cloud roots (production entry only).
PRODUCTION_EVIDENCE_ROOT = Path('/runs/elva_campaign_20261127/efficiency_random_v1')
PRODUCTION_CACHE_ROOT = Path('/data/cache256')
PRODUCTION_PARENT_INVENTORY = Path(
    '/runs/elva_campaign_20261127/paired_repair_v2/results/cache_inventory.json')

# Exact accepted baseline bindings from MEAN_TEACHER_PRODUCTION_PLAN.md.
ACCEPTED_FILE_SHA256 = {
    'EFFICIENCY_AUDIT.json':
        '11861ad1a46dbd04508d172f962cfb474ecbc48c983b08143589e03ec0d10536',
    'results/random_initialization.pt':
        '3411f657d419970baa7516146cfe8bb04fb4b28c927c3e8a084fd8219d149915',
    'results/labels25/config.json':
        '75d94a6b7ebad4e5496a51509f65837f2e0088a6efc2b482ce0bb8f3ad0f87c9',
    'results/labels25/COMPLETE.json':
        '20d11f3534cbee13245737145e69bd713b4a6763b7df55527ae7bd26c3975791',
    'results/parent_split.json':
        '5b6885e219fc12718684a5c63a0c1c675645f1651a86a36edf7ad8c8e90c8754',
    'results/subsets.json':
        '24e18059913a53ff0c69161710e226f0a0bd62bc60d1d9d37dd85d25454aa16c',
}
ACCEPTED_MODEL_TENSOR_SHA256 = (
    'bce29134e357eafc9293d460ce3691f2a7a07a58baf0f9714f1c258a7a63b721')
PARENT_CACHE_INVENTORY_FILE_SHA256 = (
    'ef7bca79e9fcb1b2a156e6db1c8570dd7625698e6b03f724d3f990b45038ff5d')

ACCEPTED_HYPERPARAMETERS = {
    'model_channels': [32, 64, 128, 256],
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'batch_size': 16,
    'epochs': 12,
    'steps_per_epoch': 291,
    'seed': 0,
    'fold': 0,
    'threshold': 0.5,
    'initialization': 'random',
    'pretrained': False,
    'primary_endpoint': 'final_epoch_12',
    'test_pixels_loaded': 0,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json_verified(path: Path, expected_sha: str):
    raw = path.read_bytes()
    digest = _sha256_bytes(raw)
    if digest != expected_sha:
        raise RuntimeError(f'Metadata hash mismatch: {path.name}')
    return json.loads(raw.decode()), digest


def _resolve_dir(path: Path, label: str) -> Path:
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_dir():
        raise RuntimeError(f'{label} is not a directory')
    return resolved


def _resolve_file(path: Path, label: str) -> Path:
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_file():
        raise RuntimeError(f'{label} is not a file')
    return resolved


def _require_approved_absolute(approved: Path, *, label: str) -> Path:
    """Refuse aliases/symlink components: approved absolute path must equal strict resolve."""
    approved = Path(approved)
    if not approved.is_absolute():
        raise RuntimeError(f'{label} must be an absolute approved path')
    cursor = approved
    while True:
        if cursor.is_symlink():
            raise RuntimeError(f'{label} contains symlink component: {cursor}')
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent
    resolved = approved.resolve(strict=True)
    if resolved != approved:
        raise RuntimeError(f'{label} alias/symlink refused')
    return resolved


def _safe_cache_path(cache_root: Path, patient_id: str) -> Path:
    if not isinstance(patient_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', patient_id):
        raise RuntimeError(f'Unsafe patient identity: {patient_id!r}')
    cache_root = Path(cache_root).resolve(strict=True)
    expected_name = f'{patient_id}.npz'
    candidate = cache_root / expected_name
    # Refuse ANY symlink (including within-root) before resolve loses the link.
    if candidate.is_symlink():
        raise RuntimeError(f'Cache path must not be a symlink: {patient_id}')
    if not candidate.exists():
        raise RuntimeError(f'Missing cache file: {patient_id}')
    if not candidate.is_file() or candidate.is_symlink():
        raise RuntimeError(f'Cache path must be a regular file: {patient_id}')
    if candidate.name != expected_name:
        raise RuntimeError(f'Cache filename mismatch: {patient_id}')
    path = candidate.resolve(strict=True)
    if path.parent != cache_root or path.name != expected_name:
        raise RuntimeError(f'Cache path escaped approved root: {patient_id}')
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f'Cache path must remain a regular file: {patient_id}')
    return path


def assert_inventory_paths_safe(cache_root: Path, inventory_by_patient: dict):
    """Reject escaped/symlink/missing inventory paths before any NPZ decode."""
    cache_root = _resolve_dir(cache_root, 'cache')
    for pid, row in inventory_by_patient.items():
        path = _safe_cache_path(cache_root, pid)
        digest = file_sha256(path)
        if digest != row.get('sha256'):
            raise RuntimeError(f'Inventory cache hash mismatch before decode: {pid}')


def validate_parent_cache_inventory(inventory_path: Path, split: dict, *, expected_file_sha: str):
    """Reject duplicates/missing/wrong-split rows before any NPZ decode."""
    inventory_path = _resolve_file(inventory_path, 'parent cache inventory')
    raw = inventory_path.read_bytes()
    digest = _sha256_bytes(raw)
    if digest != expected_file_sha:
        raise RuntimeError('Parent cache inventory file hash mismatch')
    payload = json.loads(raw.decode())
    files = payload.get('files')
    if not isinstance(files, list) or not files:
        raise RuntimeError('Parent cache inventory missing files')
    if payload.get('inventory_sha256') != json_sha(files):
        raise RuntimeError('Parent cache inventory_sha256 mismatch')
    validate_split(split, (TRAIN_COUNT, VALIDATION_COUNT, TEST_COUNT))
    seen = set()
    by_patient = {}
    for row in files:
        if not isinstance(row, dict):
            raise RuntimeError('Invalid inventory row')
        pid = row.get('patient')
        sha = row.get('sha256')
        group = row.get('split')
        if not isinstance(pid, str) or not isinstance(sha, str) or group not in ('train', 'validation'):
            raise RuntimeError('Inventory row missing patient/sha256/split')
        if pid in seen:
            raise RuntimeError(f'Duplicate inventory patient: {pid}')
        seen.add(pid)
        if group == 'train' and pid not in split['train']:
            raise RuntimeError(f'Train inventory patient not in split: {pid}')
        if group == 'validation' and pid not in split['validation']:
            raise RuntimeError(f'Validation inventory patient not in split: {pid}')
        if group == 'train' and pid in split['validation']:
            raise RuntimeError(f'Inventory split conflict: {pid}')
        by_patient[pid] = row
    expected_ids = set(split['train']) | set(split['validation'])
    if seen != expected_ids:
        missing = sorted(expected_ids - seen)
        extra = sorted(seen - expected_ids)
        raise RuntimeError(
            f'Inventory membership mismatch missing={missing[:5]} extra={extra[:5]}')
    # Test IDs must never appear in the inventory rows used for loading.
    if set(split['test_not_loaded']) & seen:
        raise RuntimeError('Test patients present in cache inventory')
    return payload, by_patient, digest


def validate_labels25_partition(split: dict, subsets: dict, cfg: dict):
    validate_split(split, (TRAIN_COUNT, VALIDATION_COUNT, TEST_COUNT))
    if 'subsets' not in subsets or '25' not in subsets['subsets']:
        raise RuntimeError('subsets.json missing 25% arm')
    labeled = list(subsets['subsets']['25'])
    if labeled != cfg.get('train_ids'):
        raise RuntimeError('labels25 train_ids order/identity mismatch vs subsets')
    if len(labeled) != LABELED_COUNT:
        raise RuntimeError('Labeled TRAIN count mismatch')
    unused = list(cfg.get('unused_training_ids') or [])
    if unused != sorted(set(split['train']) - set(labeled)):
        raise RuntimeError('unused_training_ids mismatch')
    if len(unused) != UNUSED_COUNT:
        raise RuntimeError('Unused TRAIN count mismatch')
    if cfg.get('validation_ids') != split['validation']:
        raise RuntimeError('validation_ids mismatch')
    if len(cfg['validation_ids']) != VALIDATION_COUNT:
        raise RuntimeError('Validation count mismatch')
    if cfg.get('test_not_loaded') != split['test_not_loaded']:
        raise RuntimeError('test_not_loaded mismatch')
    if len(cfg['test_not_loaded']) != TEST_COUNT:
        raise RuntimeError('Test count mismatch')
    if (set(labeled) | set(unused)) != set(split['train']):
        raise RuntimeError('Labeled/unused do not partition TRAIN')
    if set(labeled) & set(unused):
        raise RuntimeError('Labeled/unused overlap')
    mt.validate_partition(split, labeled, unused)
    return labeled, unused


def validate_labels25_hyperparameters(cfg: dict, *, expected_hyperparameters: dict,
                                      expected_model_sha: str):
    if cfg.get('execution') != EXECUTION or cfg.get('arm') != 'labels25':
        raise RuntimeError('labels25 identity mismatch')
    if cfg.get('label_percent') != LABEL_PERCENT:
        raise RuntimeError('label_percent mismatch')
    for key, expected in expected_hyperparameters.items():
        if cfg.get(key) != expected:
            raise RuntimeError(f'Hyperparameter mismatch: {key}')
    if cfg.get('initialization_sha256') != expected_model_sha:
        raise RuntimeError('Config initialization_sha256 mismatch')


def load_random_initialization(path: Path, *, expected_file_sha: str, expected_tensor_sha: str,
                                 model_channels):
    """Load saved RANDOM init only after trusted file hash/schema checks."""
    path = _resolve_file(path, 'random_initialization')
    digest = file_sha256(path)
    if digest != expected_file_sha:
        raise RuntimeError('random_initialization.pt file hash mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if set(payload) != {'model', 'seed', 'pretrained', 'sha256'}:
        raise RuntimeError('random_initialization schema mismatch')
    if payload['seed'] != 0 or payload['pretrained'] is not False:
        raise RuntimeError('random_initialization seed/pretrained mismatch')
    if not isinstance(payload['model'], dict) or not payload['model']:
        raise RuntimeError('random_initialization model missing')
    # Reject accidental W0 / wrong architecture by probing UNet schema.
    # Preserve caller Torch RNG; the saved accepted model is the only init used.
    rng_state = torch.get_rng_state()
    try:
        probe = UNet(1, channels=tuple(model_channels)).state_dict()
    finally:
        torch.set_rng_state(rng_state)
    if set(payload['model']) != set(probe):
        raise RuntimeError('random_initialization model schema mismatch')
    for key, tensor in payload['model'].items():
        ref = probe[key]
        if tuple(tensor.shape) != tuple(ref.shape) or tensor.dtype != ref.dtype:
            raise RuntimeError(f'random_initialization tensor schema invalid: {key}')
        if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
            raise RuntimeError(f'random_initialization nonfinite: {key}')
    model_digest = parameter_digest(payload['model'])
    if model_digest != expected_tensor_sha or payload['sha256'] != expected_tensor_sha:
        raise RuntimeError('random_initialization tensor digest mismatch')
    return copy.deepcopy(payload['model']), {
        'path': str(path),
        'file_sha256': digest,
        'tensor_sha256': model_digest,
        'seed': 0,
        'pretrained': False,
        'source': 'accepted_efficiency_random_v1',
    }


def load_labeled_cases_strict(cache_root: Path, patient_ids: list, inventory_by_patient: dict,
                              *, role: str, access_log: list):
    """Decode image+mask only for approved labeled TRAIN/validation IDs."""
    if role not in ('train', 'validation'):
        raise RuntimeError(f'Invalid labeled role: {role!r}')
    expected_split = role
    cache_root = _resolve_dir(cache_root, 'cache')
    cases = []
    for pid in patient_ids:
        if pid not in inventory_by_patient:
            raise RuntimeError(f'Missing inventory row before labeled load: {pid}')
        row = inventory_by_patient[pid]
        if row['split'] != expected_split:
            raise RuntimeError(f'Inventory split mismatch for {pid}')
        path = _safe_cache_path(cache_root, pid)
        before = file_sha256(path)
        if before != row['sha256']:
            raise RuntimeError(f'Labeled cache hash mismatch: {pid}')
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.keys())
            if 'image' not in archive or 'mask' not in archive:
                raise RuntimeError(f'Labeled archive missing image/mask: {pid}')
            image = archive['image'].copy()
            mask = archive['mask'].copy()
            voxel_ml = float(archive['voxel_ml']) if 'voxel_ml' in archive else None
        after = file_sha256(path)
        if after != before:
            raise RuntimeError(f'Labeled cache changed during load: {pid}')
        if voxel_ml is None or not np.isfinite(voxel_ml) or voxel_ml <= 0:
            raise RuntimeError(f'Invalid voxel_ml: {pid}')
        if (image.ndim != 3 or image.shape != mask.shape or min(image.shape) < 1
                or image.dtype not in (np.float16, np.float32)
                or not np.isfinite(image).all() or not np.isfinite(mask).all()
                or not set(np.unique(mask)).issubset(range(5))):
            raise RuntimeError(f'Invalid labeled cache values: {pid}')
        cases.append({
            'id': pid,
            'image': torch.from_numpy(image),
            'labels': torch.from_numpy(mask),
            'myoma': torch.from_numpy(mask == 3),
            'voxel_ml': float(voxel_ml),
        })
        access_log.append({
            'patient': pid,
            'role': f'labeled_{role}',
            'path': str(path),
            'archive_sha256_before': before,
            'archive_sha256_after': after,
            'decoded_keys': sorted(k for k in ('image', 'mask', 'voxel_ml') if k in keys),
            'shape': list(image.shape),
        })
    return cases


def assert_no_test_opens(cache_root: Path, test_ids: list, access_log: list,
                         *, allowed_patients: set):
    """Test exclusion from verified allowlists + instrumented access paths."""
    test_set = set(test_ids)
    if test_set & allowed_patients:
        raise RuntimeError('Test IDs must be excluded from load allowlist')
    opened_names = set()
    for row in access_log:
        if 'patient' in row and 'path' not in row:
            raise RuntimeError('Access record missing path for patient row')
        if 'path' not in row:
            continue
        name = Path(row['path']).name
        opened_names.add(name)
        pid = row.get('patient')
        if pid in test_set or name in {f'{t}.npz' for t in test_set}:
            raise RuntimeError(f'Test patient was opened: {pid or name}')
    for pid in test_ids:
        if f'{pid}.npz' in opened_names:
            raise RuntimeError(f'Test patient path recorded: {pid}')
    return 0


def mean_teacher_data_preflight(
        evidence_root,
        cache_root,
        parent_inventory_path,
        *,
        bindings: dict | None = None):
    """Pure helper: explicit roots for production or tiny synthetic fixtures.

    Validate all metadata hashes/status/partition/hyperparameters BEFORE any NPZ
    or model-file decode. Returns cases, initial state, immutable provenance and
    access proof. Performs no writes.
    """
    bindings = copy.deepcopy(PRODUCTION_BINDINGS if bindings is None else bindings)
    file_sha = bindings['file_sha256']
    model_sha = bindings['model_tensor_sha256']
    parent_inv_sha = bindings['parent_cache_inventory_file_sha256']
    expected_hyper = dict(bindings.get('hyperparameters') or ACCEPTED_HYPERPARAMETERS)

    evidence_root = _resolve_dir(evidence_root, 'evidence_root')
    cache_root = _resolve_dir(cache_root, 'cache_root')
    parent_inventory_path = _resolve_file(parent_inventory_path, 'parent_inventory')

    access_log = []
    # --- Metadata only (no NPZ / no model decode yet) ---
    audit, audit_sha = _read_json_verified(
        evidence_root / 'EFFICIENCY_AUDIT.json', file_sha['EFFICIENCY_AUDIT.json'])
    if audit.get('status') != 'efficiency_artifacts_passed' or audit.get('execution') != EXECUTION:
        raise RuntimeError('EFFICIENCY_AUDIT status/execution mismatch')
    complete, complete_sha = _read_json_verified(
        evidence_root / 'results/labels25/COMPLETE.json',
        file_sha['results/labels25/COMPLETE.json'])
    if (complete.get('status') != 'complete' or complete.get('completed_epochs') != 12
            or complete.get('test_pixels_loaded') != 0 or complete.get('train_patients') != LABELED_COUNT):
        raise RuntimeError('labels25 COMPLETE status mismatch')
    split, split_sha = _read_json_verified(
        evidence_root / 'results/parent_split.json',
        file_sha['results/parent_split.json'])
    subsets, subsets_sha = _read_json_verified(
        evidence_root / 'results/subsets.json',
        file_sha['results/subsets.json'])
    cfg, cfg_sha = _read_json_verified(
        evidence_root / 'results/labels25/config.json',
        file_sha['results/labels25/config.json'])
    labeled_ids, unused_ids = validate_labels25_partition(split, subsets, cfg)
    validate_labels25_hyperparameters(
        cfg, expected_hyperparameters=expected_hyper, expected_model_sha=model_sha)
    if complete.get('initialization_sha256') != model_sha:
        raise RuntimeError('COMPLETE initialization_sha256 mismatch')

    inventory_payload, inventory_by_patient, inventory_file_sha = validate_parent_cache_inventory(
        parent_inventory_path, split, expected_file_sha=parent_inv_sha)
    # Path/hash inventory proof before any NPZ or model decode.
    assert_inventory_paths_safe(cache_root, inventory_by_patient)

    # --- Trusted init load (still no patient NPZ) ---
    init_path = evidence_root / 'results/random_initialization.pt'
    initial, init_proof = load_random_initialization(
        init_path, expected_file_sha=file_sha['results/random_initialization.pt'],
        expected_tensor_sha=model_sha, model_channels=expected_hyper['model_channels'])
    access_log.append({
        'role': 'random_initialization',
        'path': init_proof['path'],
        'file_sha256': init_proof['file_sha256'],
        'tensor_sha256': init_proof['tensor_sha256'],
        'decoded_keys': ['model', 'seed', 'pretrained', 'sha256'],
    })

    # --- Labeled TRAIN + validation only ---
    train_cases = load_labeled_cases_strict(
        cache_root, labeled_ids, inventory_by_patient, role='train', access_log=access_log)
    val_cases = load_labeled_cases_strict(
        cache_root, split['validation'], inventory_by_patient, role='validation',
        access_log=access_log)
    if [c['id'] for c in train_cases] != labeled_ids:
        raise RuntimeError('Labeled case order mismatch')
    if [c['id'] for c in val_cases] != split['validation']:
        raise RuntimeError('Validation case order mismatch')

    # --- Unused TRAIN image-only via core loader ---
    expected_unused_sha = {pid: inventory_by_patient[pid]['sha256'] for pid in unused_ids}
    unlabeled_cases, unlabeled_proof = mt.load_unlabeled_images(
        cache_root, split, labeled_ids, unused_ids, expected_unused_sha)
    for row in unlabeled_proof:
        path = _safe_cache_path(cache_root, row['patient'])
        after = file_sha256(path)
        if after != row['archive_sha256']:
            raise RuntimeError(f'Unused archive hash changed after decode: {row["patient"]}')
        access_log.append({
            'patient': row['patient'],
            'role': 'unused_train_image_only',
            'path': str(path),
            'archive_sha256_before': row['archive_sha256'],
            'archive_sha256_after': after,
            'decoded_keys': list(row['decoded_keys']),
            'shape': list(row['shape']),
        })
        if row['decoded_keys'] != ['image']:
            raise RuntimeError('Unused TRAIN decoded non-image members')
    if [c['id'] for c in unlabeled_cases] != unused_ids:
        raise RuntimeError('Unused case order mismatch')
    for case in unlabeled_cases:
        if set(case) != {'id', 'image'}:
            raise RuntimeError('Unused case carries forbidden keys')

    allowed_patients = set(labeled_ids) | set(unused_ids) | set(split['validation'])
    test_files_opened = assert_no_test_opens(
        cache_root, split['test_not_loaded'], access_log, allowed_patients=allowed_patients)
    if any(row.get('patient') in split['test_not_loaded'] for row in access_log):
        raise RuntimeError('Access log mentions test patient')

    provenance = {
        'execution': EXECUTION,
        'label_percent': LABEL_PERCENT,
        'evidence_root': str(evidence_root),
        'cache_root': str(cache_root),
        'parent_inventory_path': str(parent_inventory_path),
        'file_sha256': {
            'EFFICIENCY_AUDIT.json': audit_sha,
            'results/labels25/COMPLETE.json': complete_sha,
            'results/parent_split.json': split_sha,
            'results/subsets.json': subsets_sha,
            'results/labels25/config.json': cfg_sha,
            'results/random_initialization.pt': init_proof['file_sha256'],
            'parent_cache_inventory': inventory_file_sha,
        },
        'model_tensor_sha256': init_proof['tensor_sha256'],
        'parent_cache_inventory_file_sha256': inventory_file_sha,
        'parent_cache_inventory_sha256_field': inventory_payload.get('inventory_sha256'),
        'partition': {
            'labeled_train': list(labeled_ids),
            'unused_train': list(unused_ids),
            'validation': list(split['validation']),
            'test_not_loaded': list(split['test_not_loaded']),
            'counts': {
                'labeled': len(labeled_ids),
                'unused': len(unused_ids),
                'validation': len(split['validation']),
                'test_not_loaded': len(split['test_not_loaded']),
            },
        },
        'hyperparameters': {k: cfg[k] for k in expected_hyper},
        'initialization': init_proof,
        'comparison_status': 'data_preflight_only; not launch approval',
        'writes': False,
        'network': False,
        'training': False,
    }
    access_proof = {
        'test_pixels_loaded': 0,
        'test_files_opened': test_files_opened,
        'allowed_patients': sorted(allowed_patients),
        'n_access_records': len(access_log),
        'records': access_log,
        'unused_decoded_keys_only_image': True,
        'labeled_patients_loaded': len(train_cases),
        'validation_patients_loaded': len(val_cases),
        'unused_patients_loaded': len(unlabeled_cases),
    }
    return {
        'train_cases': train_cases,
        'validation_cases': val_cases,
        'unlabeled_cases': unlabeled_cases,
        'initial_state': initial,
        'config': cfg,
        'split': split,
        'provenance': provenance,
        'access_proof': access_proof,
    }


PRODUCTION_BINDINGS = {
    'file_sha256': dict(ACCEPTED_FILE_SHA256),
    'model_tensor_sha256': ACCEPTED_MODEL_TENSOR_SHA256,
    'parent_cache_inventory_file_sha256': PARENT_CACHE_INVENTORY_FILE_SHA256,
    'hyperparameters': dict(ACCEPTED_HYPERPARAMETERS),
}


def production_mean_teacher_data_preflight():
    """Strict production entry: canonical cloud roots only. No bypass knobs."""
    evidence = _require_approved_absolute(PRODUCTION_EVIDENCE_ROOT, label='evidence_root')
    cache = _require_approved_absolute(PRODUCTION_CACHE_ROOT, label='cache_root')
    inventory = _require_approved_absolute(
        PRODUCTION_PARENT_INVENTORY, label='parent_inventory')
    if not evidence.is_dir():
        raise RuntimeError('evidence_root is not a directory')
    if not cache.is_dir():
        raise RuntimeError('cache_root is not a directory')
    if not inventory.is_file() or inventory.is_symlink():
        raise RuntimeError('parent_inventory must be a regular file')
    return mean_teacher_data_preflight(
        evidence, cache, inventory, bindings=PRODUCTION_BINDINGS)


# ---------------------------------------------------------------------------
# Synthetic fixture helpers (tests only). Not callable from production entry.
# ---------------------------------------------------------------------------

def _write_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _make_case_arrays(seed: int, depth=2, size=8):
    rng = np.random.default_rng(seed)
    image = rng.standard_normal((depth, size, size)).astype(np.float32)
    mask = np.zeros((depth, size, size), dtype=np.uint8)
    mask[:, 2:5, 2:5] = 3
    return image, mask, 0.01


def build_synthetic_mean_teacher_baseline(root: Path):
    """Create tiny evidence+cache+inventory bindings for local tests."""
    root = Path(root)
    evidence = root / 'efficiency_random_v1'
    cache = root / 'cache256'
    paired = root / 'paired_repair_v2/results'
    evidence.mkdir(parents=True)
    cache.mkdir(parents=True)
    paired.mkdir(parents=True)

    train_ids = [f'train{i:03d}' for i in range(TRAIN_COUNT)]
    val_ids = [f'val{i:03d}' for i in range(VALIDATION_COUNT)]
    test_ids = [f'test{i:03d}' for i in range(TEST_COUNT)]
    labeled = train_ids[:LABELED_COUNT]
    unused = sorted(train_ids[LABELED_COUNT:])
    split = {
        'train': list(train_ids),
        'validation': list(val_ids),
        'test_not_loaded': list(test_ids),
    }
    # Nested-style 25% subset identity used by labels25.
    subsets = {
        'seed': 20261130,
        'order': list(train_ids),
        'subsets': {
            '10': train_ids[:21],
            '25': list(labeled),
            '50': train_ids[:102],
            '100': list(train_ids),
        },
        'split_hash': 'synthetic',
        'initialization': 'identical random UNet weights; no UMD-trained W0',
        'validation_fixed': list(val_ids),
        'test_not_loaded': list(test_ids),
    }

    inventory_files = []
    for i, pid in enumerate(train_ids + val_ids):
        image, mask, voxel = _make_case_arrays(1000 + i)
        path = cache / f'{pid}.npz'
        np.savez_compressed(path, image=image, mask=mask, voxel_ml=voxel)
        inventory_files.append({
            'patient': pid,
            'split': 'train' if pid in train_ids else 'validation',
            'sha256': file_sha256(path),
            'shape': list(image.shape),
            'bytes': path.stat().st_size,
        })
    # Create test NPZs that must never be opened.
    for i, pid in enumerate(test_ids):
        image, mask, voxel = _make_case_arrays(9000 + i)
        np.savez_compressed(cache / f'{pid}.npz', image=image, mask=mask, voxel_ml=voxel)

    inventory_payload = {
        'files': inventory_files,
        'test_pixels_loaded': 0,
        'inventory_sha256': json_sha(inventory_files),
    }
    inv_path = paired / 'cache_inventory.json'
    parent_inv_sha = _write_json(inv_path, inventory_payload)

    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    # Production bindings use full UNet channels; synthetic fixtures use tiny UNet
    # and fixture-specific bindings (not production ACCEPTED_* constants).
    digest = parameter_digest(initial)
    init_payload = {
        'model': initial,
        'seed': 0,
        'pretrained': False,
        'sha256': digest,
    }
    init_path = evidence / 'results/random_initialization.pt'
    init_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(init_payload, init_path)
    init_file_sha = file_sha256(init_path)

    cfg = {
        'execution': EXECUTION,
        'arm': 'labels25',
        'label_percent': LABEL_PERCENT,
        'train_ids': list(labeled),
        'unused_training_ids': list(unused),
        'validation_ids': list(val_ids),
        'test_not_loaded': list(test_ids),
        'initialization': 'random',
        'pretrained': False,
        'initialization_sha256': digest,
        'model_channels': [2, 4],
        'seed': 0,
        'fold': 0,
        'epochs': 12,
        'steps_per_epoch': 291,
        'batch_size': 16,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'threshold': 0.5,
        'primary_endpoint': 'final_epoch_12',
        'test_pixels_loaded': 0,
        'bn_mode': 'train running statistics and affine; eval frozen',
    }
    # For synthetic fixtures, hyperparameters model_channels differ from production
    # ACCEPTED_HYPERPARAMETERS — validate via fixture bindings that swap the check.
    complete = {
        'status': 'complete',
        'completed_epochs': 12,
        'test_pixels_loaded': 0,
        'train_patients': LABELED_COUNT,
        'initialization_sha256': digest,
    }
    audit = {
        'status': 'efficiency_artifacts_passed',
        'execution': EXECUTION,
    }

    file_sha = {
        'EFFICIENCY_AUDIT.json': _write_json(evidence / 'EFFICIENCY_AUDIT.json', audit),
        'results/labels25/COMPLETE.json': _write_json(
            evidence / 'results/labels25/COMPLETE.json', complete),
        'results/parent_split.json': _write_json(
            evidence / 'results/parent_split.json', split),
        'results/subsets.json': _write_json(evidence / 'results/subsets.json', subsets),
        'results/labels25/config.json': _write_json(
            evidence / 'results/labels25/config.json', cfg),
        'results/random_initialization.pt': init_file_sha,
    }
    synthetic_hyper = {
        **ACCEPTED_HYPERPARAMETERS,
        'model_channels': [2, 4],
    }
    bindings = {
        'file_sha256': file_sha,
        'model_tensor_sha256': digest,
        'parent_cache_inventory_file_sha256': parent_inv_sha,
        'hyperparameters': synthetic_hyper,
        'synthetic': True,
    }
    return {
        'evidence_root': evidence,
        'cache_root': cache,
        'parent_inventory_path': inv_path,
        'bindings': bindings,
        'split': split,
        'labeled_ids': labeled,
        'unused_ids': unused,
        'test_ids': test_ids,
        'cfg': cfg,
        'initial_digest': digest,
    }


def mean_teacher_data_preflight_synthetic(fixture: dict):
    """Fixture-only entry wrapping the pure helper with synthetic bindings."""
    return mean_teacher_data_preflight(
        fixture['evidence_root'],
        fixture['cache_root'],
        fixture['parent_inventory_path'],
        bindings=fixture['bindings'],
    )
