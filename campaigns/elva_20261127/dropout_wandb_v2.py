"""Private own-project logger for the ordinary Dropout pilot; no launch authority.

Compatible with the frozen Dropout runner sink interface:
``PrivateSink(out, cfg)``, ``log(row)``, ``finish(out, summary, best, rows)``,
``fail()``. Import creates no run or network. Real W&B is lazy at explicit
production instantiation; tests inject a recording fake client. This module
does not mutate ledger, launcher, or campaign state and does not approve smoke.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path, PurePosixPath

from fibroid import paired_continuation as p
from fibroid.experiment import file_sha256
from fibroid.train_rsc5 import W0_EXPECTED_SHA256
from campaigns.elva_20261127.mean_teacher_mount_contract import (
    verify_reviewed_mount_roots)
from campaigns.elva_20261127.dropout_runner_v2 import (
    ARM_P,
    ARMS,
    EXECUTION,
    LEGACY_SOURCE_SHA256,
    PRODUCTION_FIXED,
)


ENTITY = 'elvayu-stanford-university'
PROJECT = 'umd-fibroid'
BASE = 'https://api.forge.coreweave.com'
CAMPAIGN = 'elva_campaign_20261127'
# Fixed own-volume mapping bound to native_detail_v1 review.json SHA
# 87b5dcdaa49f5f0ec05178b07a5a0dfe2bf5b1a332e526732dda1a67847b4574
# (canonical_cache volume prefix). Not inferred from caller paths.
REVIEWED_NATIVE_DETAIL_REVIEW_SHA256 = (
    '87b5dcdaa49f5f0ec05178b07a5a0dfe2bf5b1a332e526732dda1a67847b4574')
APPROVED_OWN_VOLUME_ID = 'vo-8YwJhQf3TIVnwSXuB37IAH'
REVIEWED_LOGICAL_RUNS_ROOT = Path('/runs')
APPROVED_CANONICAL_RUNS_ROOT = Path('/__modal/volumes') / APPROVED_OWN_VOLUME_ID
OUTPUT_RELATIVE = Path(CAMPAIGN) / EXECUTION / 'results'
OUTPUT_ROOT = REVIEWED_LOGICAL_RUNS_ROOT / OUTPUT_RELATIVE
CANONICAL_OUTPUT_ROOT = APPROVED_CANONICAL_RUNS_ROOT / OUTPUT_RELATIVE

# Production validation inventory (monkeypatched only in synthetic tests).
PRODUCTION_N_TRAIN = 204
PRODUCTION_N_VALIDATION = 36
PRODUCTION_N_TEST = 60
PRODUCTION_N_SLICES = 824
# additional_epochs * steps_per_epoch under PRODUCTION_FIXED (12 * 291).
PRODUCTION_N_BATCHES = (
    PRODUCTION_FIXED['additional_epochs'] * PRODUCTION_FIXED['steps_per_epoch'])
# Exact builder string from frozen dropout_runner.build_dropout_config.
DROPOUT_KIND = (
    'elementwise_inverted_after_every_standard_unet_relu;'
    'not_Dropout2d;not_bottleneck_RSC;not_matched_attribution_ranking')

COLUMNS = [
    'patient', 'slice', 'slice_dice', 'TP', 'FN', 'FP',
    'input_GT_prediction_errors',
]
METADATA_FILES = (
    'config.json', 'split_ids.json', 'epoch_zero.json', 'history.json',
    'best_metrics.json', 'final_metrics.json', 'TRAINING_COMPLETE.json',
    'qualitative_best.json', 'qualitative_final.json',
)
NOTES = (
    'Validation only, one fold/seed, repeatedly reused development set. '
    'Final primary; validation-selected best (epoch0 eligible) is secondary. '
    'Ordinary Dropout is an elementwise inverted keep-mask after every '
    'standard-UNet ReLU (p=0 control / p=0.1 ordinary_dropout); it is NOT a '
    'strictly matched bottleneck channel-ranking vs RSC baseline. '
    'No clinical/generalization claim. Live numerical epoch curves are pending '
    'independent artifact acceptance; this logger does not create comparison '
    'or acceptance publication.'
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def finite_json(value):
    """Refuse non-JSON objects and NaN/Inf before a network call."""
    return json.loads(json.dumps(value, allow_nan=False))


def safe_file(root, relative):
    root = Path(root).resolve(strict=True)
    rel = PurePosixPath(relative)
    require(not rel.is_absolute() and '..' not in rel.parts and '\\' not in relative,
            'Unsafe evidence path')
    path = root.joinpath(*rel.parts)
    require(path.resolve(strict=True).is_relative_to(root) and path.is_file(),
            'Evidence escaped output directory')
    require(not any(root.joinpath(*rel.parts[:i]).is_symlink()
                    for i in range(1, len(rel.parts) + 1)),
            'Symlink evidence not allowed')
    return path


def verify_own_arm_output(out, arm):
    """Accept exact logical arm path or exact approved canonical arm path.

    Requires coherent module root constants, verifies `/runs` → own-volume via
    ``verify_reviewed_mount_roots``, and refuses aliases or child symlinks under
    campaign/execution/results/arm. Returns the verified canonical directory.
    Tests may monkeypatch all four root constants together; production exposes
    no bypass API and incoherent constants always fail closed.
    """
    require(arm in ARMS, 'Unreviewed logger arm')
    out = Path(out)
    logical_arm = OUTPUT_ROOT / arm
    canonical_arm = CANONICAL_OUTPUT_ROOT / arm
    require(out == logical_arm or out == canonical_arm,
            'Canonical own output root required')
    require(
        OUTPUT_ROOT == REVIEWED_LOGICAL_RUNS_ROOT / OUTPUT_RELATIVE and
        CANONICAL_OUTPUT_ROOT == APPROVED_CANONICAL_RUNS_ROOT / OUTPUT_RELATIVE,
        'Incoherent output root constants')
    try:
        verify_reviewed_mount_roots(
            requested_root=REVIEWED_LOGICAL_RUNS_ROOT,
            reviewed_logical_root=REVIEWED_LOGICAL_RUNS_ROOT,
            approved_canonical_root=APPROVED_CANONICAL_RUNS_ROOT)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    cursor = APPROVED_CANONICAL_RUNS_ROOT
    for part in (*OUTPUT_RELATIVE.parts, arm):
        cursor = cursor / part
        require(not cursor.is_symlink(), 'Output path component must not be a symlink')
        require(cursor.is_dir(), 'Output path component must be a directory')
    require(cursor == canonical_arm, 'Arm path identity mismatch')
    try:
        resolved = out.resolve(strict=True)
        expected = canonical_arm.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError('Output root missing') from exc
    require(expected == canonical_arm,
            'Approved canonical arm must equal its strict resolve')
    require(resolved == expected,
            'Output root does not resolve to approved canonical arm')
    return expected


def is_parameter_digest(value):
    return (isinstance(value, str)
            and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def refuse_preexisting_receipts(canonical):
    """No implicit resume: any prior receipt/start marker needs manual review."""
    receipt = canonical / 'wandb.json'
    starting = canonical / 'wandb_starting.json'
    require(not receipt.exists(),
            'Preexisting wandb.json refused; no implicit resume — manual review')
    require(not starting.exists(),
            'Preexisting wandb_starting.json refused; ambiguous prior init — '
            'manual review')


def validate_preflight(out, cfg):
    """Bind runner-written preflight_binding.json before any SDK call.

    Production builder does NOT put ``initialization_sha256`` in cfg (synthetic
    only). Provenance comes from the actual preflight ``w0_parameter_digest``.
    Optional cfg digest, if present, must agree.
    """
    path = safe_file(out, 'preflight_binding.json')
    preflight = read(path)
    finite_json(preflight)
    require(preflight.get('status') == 'passed', 'Preflight status must be passed')
    require(preflight.get('fixture_mode') == 'production' == cfg.get('fixture_mode'),
            'Preflight fixture_mode must be production')
    require(preflight.get('batches') == PRODUCTION_N_BATCHES
            == cfg['additional_epochs'] * cfg['steps_per_epoch'],
            f'Preflight batches must be {PRODUCTION_N_BATCHES}')
    require(preflight.get('test_pixels_loaded') == 0,
            'Preflight test_pixels_loaded must be 0')
    require(preflight.get('test_files_opened') == 0,
            'Preflight test_files_opened must be 0')
    digest = preflight.get('w0_parameter_digest')
    require(is_parameter_digest(digest),
            'Preflight w0_parameter_digest provenance required')
    if 'initialization_sha256' in cfg:
        require(is_parameter_digest(cfg['initialization_sha256'])
                and cfg['initialization_sha256'] == digest,
                'Optional cfg initialization_sha256 must equal preflight digest')
    if 'split_hash' in preflight:
        require(preflight['split_hash'] == cfg['split_hash'],
                'Preflight split_hash drift vs config')
    return {
        'status': 'passed',
        'fixture_mode': 'production',
        'batches': preflight['batches'],
        'test_pixels_loaded': 0,
        'test_files_opened': 0,
        'w0_parameter_digest': digest,
        'preflight_sha256': file_sha256(path),
        'preflight_path': 'preflight_binding.json',
    }


def validate_config(out, cfg):
    """Validate mount/split/preflight/protocol before any W&B query or run creation.

    Runner writes ``split_ids.json``/``config.json``/``preflight_binding.json``
    before constructing the sink. This binds the actual on-disk split and
    preflight W0 digest — not a synthetic-only cfg key — and refuses preexisting
    logger receipts. Returns ``(canonical_arm, preflight_evidence)``.
    """
    finite_json(cfg)
    require(cfg.get('execution') == EXECUTION and cfg.get('arm') in ARMS,
            'Unreviewed logger execution or arm')
    require(cfg.get('fixture_mode') == 'production',
            'No synthetic-mode live upload')
    require(cfg.get('dropout_p') == ARM_P[cfg['arm']],
            'Logger arm dropout probability mismatch')
    require(cfg.get('dropout_kind') == DROPOUT_KIND,
            'Logger dropout_kind must match frozen builder')
    canonical = verify_own_arm_output(out, cfg['arm'])
    for key, value in PRODUCTION_FIXED.items():
        require(key in cfg, f'Missing production fixed field: {key}')
        actual = cfg[key]
        if key == 'model_channels':
            require(list(actual) == list(value),
                    f'Logger production protocol mismatch: {key}')
        else:
            require(actual == value, f'Logger production protocol mismatch: {key}')
    require(cfg.get('w0_sha256') == W0_EXPECTED_SHA256, 'Trusted W0 required')
    require(cfg.get('source_sha256') == LEGACY_SOURCE_SHA256,
            'Legacy source identity required')
    # Archived split_hash uses fibroid.experiment.stable_hash (16 hex); do not
    # require SHA256 length. Bind the actual split_ids.json instead.
    require(isinstance(cfg.get('split_hash'), str)
            and len(cfg['split_hash']) >= 8
            and all(c in '0123456789abcdef' for c in cfg['split_hash']),
            'Production split_hash required')
    require(cfg.get('primary_endpoint') == 'final_epoch_12',
            'Production primary endpoint must be final_epoch_12')
    require(not (canonical / 'COMPLETE.json').exists(),
            'Do not republish a complete arm')
    # Actual split + preflight evidence before any private_project / wandb.init.
    validate_split(canonical, cfg)
    preflight = validate_preflight(canonical, cfg)
    refuse_preexisting_receipts(canonical)
    return canonical, preflight


def private_project(api=None):
    import wandb
    from wandb_gql import gql
    if api is None:
        api = wandb.Api(overrides={'base_url': BASE}, timeout=30)
    result = api.client.execute(gql(
        'query { project(name: "umd-fibroid", '
        'entityName: "elvayu-stanford-university") { name access } }'))
    require(result.get('project') == {'name': PROJECT, 'access': 'PRIVATE'},
            'Own W&B project must still be PRIVATE')
    return {'entity': ENTITY, 'project': PROJECT, 'access': 'PRIVATE'}


def phase_numbers(report, phase):
    allowed = (phase, 'val') if phase == 'final' else ('best',)
    require(report.get('phase') in allowed, 'Unexpected metric report phase')
    result = {}
    for key, value in report['summary'].items():
        prefix, separator, suffix = key.partition('/')
        require(separator and prefix in allowed, 'Mixed metric phases')
        if value is None or (type(value) in (int, float) and math.isfinite(value)):
            result[f'{phase}/{suffix}'] = value
        elif suffix in ('caution', 'detection_rule') and isinstance(value, str):
            result[f'{phase}/{suffix}'] = value
        else:
            raise ValueError('Nonfinite or nonnumeric summary')
    return result


def validate_split(out, cfg):
    split = read(safe_file(out, 'split_ids.json'))
    require(set(split) == {'train', 'validation', 'test_not_loaded'},
            'Split keys required')
    train, val, test = (list(split['train']), list(split['validation']),
                        list(split['test_not_loaded']))
    require(len(train) == PRODUCTION_N_TRAIN
            and len(val) == PRODUCTION_N_VALIDATION
            and len(test) == PRODUCTION_N_TEST,
            'Expected production split counts')
    flat = train + val + test
    require(all(isinstance(pid, str) and re.fullmatch(r'[A-Za-z0-9_-]+', pid)
                for pid in flat), 'Unsafe split patient id')
    require(len(set(flat)) == len(flat), 'Split memberships must be disjoint')
    require(p.validate_split(split) == cfg['split_hash'],
            'split_ids hash drift vs config')
    return val


def prepare_exports(out, cfg, summary, best, supplied_best_rows):
    """Validate both full slice manifests BEFORE creating/uploading any image."""
    out = Path(out)
    finite_json(summary)
    for relative in METADATA_FILES:
        finite_json(read(safe_file(out, relative)))
    epochs = cfg['additional_epochs']
    steps = cfg['steps_per_epoch']
    require(summary.get('status') == 'complete'
            and summary.get('execution') == EXECUTION
            and summary.get('arm') == cfg['arm']
            and summary.get('dropout_p') == ARM_P[cfg['arm']]
            and summary.get('fixture_mode') == 'production'
            and summary.get('completed_epochs') == epochs
            and summary.get('additional_epochs') == epochs
            and summary.get('completed_updates') == epochs * steps
            and summary.get('expected_updates') == epochs * steps
            and summary.get('test_pixels_loaded') == 0
            and summary.get('primary_endpoint') == cfg['primary_endpoint']
            and summary.get('secondary_endpoint') == 'best_including_epoch0'
            and summary.get('config_sha256') == p.json_sha(cfg)
            and summary.get('acceptance_marker') is False
            and summary.get('launch_approval') is False,
            'Incomplete or drifted training summary')
    require(read(safe_file(out, 'config.json')) == cfg, 'Saved config changed')
    require(read(safe_file(out, 'TRAINING_COMPLETE.json')) == summary,
            'Summary changed')
    require(not (out / 'COMPLETE.json').exists(),
            'COMPLETE must be written after sink.finish')
    history = read(safe_file(out, 'history.json'))
    require([row.get('epoch') for row in history] == list(range(1, epochs + 1)),
            'Incomplete history epochs')
    validation_ids = validate_split(out, cfg)
    # Re-bind preflight and require summary W0 digest matches runner evidence.
    preflight = validate_preflight(out, cfg)
    phases = {}
    reports = {}
    for phase in ('best', 'final'):
        manifest = read(safe_file(out, f'qualitative_{phase}.json'))
        report = read(safe_file(out, f'{phase}_metrics.json'))
        require(report.get('patient_ids') == validation_ids, 'Metric patient order')
        require([row['id'] for row in report['patients']] == validation_ids,
                'Metric patient inventory')
        finite_json(report)
        if phase == 'best':
            require(report == p.serial_report(best), 'Supplied best report changed')
        rows = manifest.get('rows', [])
        require(manifest.get('phase') == phase
                and manifest.get('split') == 'validation'
                and manifest.get('threshold') == cfg['threshold']
                and manifest.get('n_patients') == len(validation_ids)
                and manifest.get('n_slices') == len(rows) == PRODUCTION_N_SLICES,
                'Incomplete qualitative manifest')
        if phase == 'best':
            require(rows == supplied_best_rows, 'Supplied best rows changed')
            require(summary.get('qualitative_slices') == len(rows),
                    'COMPLETE qualitative_slices != best montage count')
        seen = []
        current_patient = -1
        next_slice = 0
        image_paths = []
        for row in rows:
            pid, z = row['patient'], row['slice']
            if pid not in seen:
                current_patient += 1
                require(current_patient < len(validation_ids)
                        and pid == validation_ids[current_patient],
                        'Unexpected validation patient')
                seen.append(pid)
                next_slice = 0
            require(pid == seen[-1] and type(z) is int and z == next_slice,
                    'Slice order/coverage must be complete and contiguous')
            next_slice += 1
            require(row['image'] == f'qualitative/{phase}/{pid}_{z:03d}.jpg',
                    'Unexpected montage path')
            image_paths.append(row['image'])
            safe_file(out, row['image'])
            tp, fp, fn = (row[k] for k in ('tp', 'fp', 'fn'))
            require(all(type(v) is int and v >= 0 for v in (tp, fp, fn)),
                    'Invalid counts')
            expected = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
            require(type(row['slice_dice']) in (float, int)
                    and math.isfinite(row['slice_dice'])
                    and abs(row['slice_dice'] - expected) < 1e-12
                    and row.get('gt_pixels') == tp + fn,
                    'Slice metric mismatch')
        require(len(image_paths) == len(set(image_paths)),
                'Duplicate qualitative image paths')
        require(seen == validation_ids, 'Missing validation patient')
        phases[phase] = rows
        reports[phase] = phase_numbers(report, phase)
    require([(r['patient'], r['slice']) for r in phases['best']]
            == [(r['patient'], r['slice']) for r in phases['final']],
            'Best/final coverage differs')
    require(summary.get('w0_parameter_digest') == preflight['w0_parameter_digest'],
            'TRAINING_COMPLETE w0_parameter_digest != preflight digest')
    return phases, reports, preflight


class PrivateSink:
    """Explicit injected production sink. Never calls Modal or changes privacy.

    No implicit resume: preexisting wandb.json / wandb_starting.json are refused
    and left for manual review. A future reviewed resume policy is a separate
    action, not a permissive MeanTeacher-style branch.
    """

    def __init__(self, out, cfg):
        # Mount + split + preflight + protocol + no prior receipt — before SDK.
        canonical, preflight = validate_config(out, cfg)
        private_project()
        import wandb
        self.wandb, self.out, self.cfg = wandb, canonical, copy.deepcopy(cfg)
        self.preflight = copy.deepcopy(preflight)
        self.closed = False
        receipt = self.out / 'wandb.json'
        starting = self.out / 'wandb_starting.json'
        # Re-check immediately before creating start marker / init (TOCTOU).
        refuse_preexisting_receipts(self.out)
        identity = {
            'entity': ENTITY,
            'project': PROJECT,
            'execution': EXECUTION,
            'arm': cfg['arm'],
            'config_sha256': p.json_sha(cfg),
            'split_hash': cfg['split_hash'],
            'dropout_kind': cfg['dropout_kind'],
            'w0_sha256': cfg['w0_sha256'],
            'source_sha256': cfg['source_sha256'],
            'w0_parameter_digest': preflight['w0_parameter_digest'],
            'preflight_sha256': preflight['preflight_sha256'],
            'preflight_batches': preflight['batches'],
        }
        with starting.open('x') as handle:
            json.dump(identity, handle, sort_keys=True)
        self.run = wandb.init(
            entity=ENTITY, project=PROJECT,
            group='elva_20261127_' + EXECUTION, name=cfg['arm'], config=cfg,
            dir=str(self.out), job_type='ordinary-dropout-paired', notes=NOTES,
            settings=wandb.Settings(base_url=BASE))
        require(self.run is not None, 'W&B initialization returned no run')
        try:
            self.run.define_metric('epoch')
            for prefix in ('val/*', 'train/*', 'best/*', 'final/*'):
                self.run.define_metric(prefix, step_metric='epoch')
            p.atomic_write_json(receipt, {
                **identity,
                'id': self.run.id,
                'url': (
                    f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/'
                    f'runs/{self.run.id}'),
                'artifact_acceptance': 'pending independent full audit',
                'network': True,
                'note': (
                    'Runtime includes upload when PrivateSink is injected; '
                    'NullSink keeps the arm offline. No implicit resume. '
                    'W0 digest provenance from preflight_binding.json.'),
            })
        except BaseException:
            self.closed = True
            try:
                self.run.finish(exit_code=1)
            except Exception:
                pass
            raise

    def log(self, row):
        require(not self.closed, 'Run already closed')
        self.run.log(finite_json(row))

    def finish(self, out, summary, best, rows):
        require(not self.closed, 'Wrong/closed output')
        # Re-run the strict own-arm resolver before any finish-stage query/export.
        verified = verify_own_arm_output(out, self.cfg['arm'])
        require(verified == self.out, 'Wrong/closed output')
        phases, numbers, preflight = prepare_exports(
            self.out, self.cfg, summary, best, rows)
        require(preflight['w0_parameter_digest']
                == self.preflight['w0_parameter_digest'],
                'Preflight W0 digest drifted since init')
        require(preflight['preflight_sha256'] == self.preflight['preflight_sha256'],
                'preflight_binding.json bytes changed since init')
        require(summary.get('w0_parameter_digest')
                == self.preflight['w0_parameter_digest'],
                'TRAINING_COMPLETE w0_parameter_digest != init preflight digest')
        for phase in ('best', 'final'):
            private_project()  # before each set of MRI objects
            table = self.wandb.Table(columns=COLUMNS)
            for row in phases[phase]:
                table.add_data(
                    row['patient'], row['slice'], row['slice_dice'],
                    row['tp'], row['fn'], row['fp'],
                    self.wandb.Image(
                        str(safe_file(self.out, row['image'])),
                        caption=(
                            f'{phase}; validation MRI | GT | prediction | '
                            'TP/FN/FP')))
            private_project()
            self.run.log({f'qualitative/{phase}_all_validation_slices': table})
        private_project()
        self.run.summary.update({
            **summary, **numbers['best'], **numbers['final'],
            'artifact_acceptance': 'pending independent full audit',
            'limitations': NOTES,
            'curves_status': (
                'live numerical epoch curves pending independent '
                'artifact acceptance'),
        })
        artifact = self.wandb.Artifact(
            f'ordinary-dropout-{self.run.id}', type='validation-evidence')
        for relative in METADATA_FILES:
            artifact.add_file(str(safe_file(self.out, relative)), name=relative)
        private_project()
        self.run.log_artifact(artifact)
        self.run.finish()
        self.closed = True

    def fail(self):
        if not self.closed:
            self.run.finish(exit_code=1)
            self.closed = True
