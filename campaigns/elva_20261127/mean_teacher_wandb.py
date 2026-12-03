"""Private own-project logger for a future Mean Teacher pilot; no launch authority.

This module does not create runs on import. Production must explicitly inject
PrivateSink only after its separate data/source/resource review. Export checks
here protect uploads; they do NOT replace the independent full artifact audit.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path, PurePosixPath
import re

from fibroid import paired_continuation as p
from campaigns.elva_20261127.mean_teacher_mount_contract import (
    verify_reviewed_mount_roots)
from campaigns.elva_20261127.mean_teacher_runner import (
    PRODUCTION_DEFAULTS, production_consistency_max_weight)


ENTITY = 'elvayu-stanford-university'
PROJECT = 'umd-fibroid'
BASE = 'https://api.forge.coreweave.com'
EXECUTION = 'mean_teacher_v1'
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
INITIAL_SHA = 'bce29134e357eafc9293d460ce3691f2a7a07a58baf0f9714f1c258a7a63b721'
ARMS = ('supervised_control', 'mean_teacher')
COLUMNS = ['patient', 'slice', 'slice_dice', 'TP', 'FN', 'FP', 'input_GT_prediction_errors']
METADATA_FILES = ('config.json', 'epoch_zero.json', 'history.json',
                  'best_metrics.json', 'final_metrics.json', 'TRAINING_COMPLETE.json',
                  'qualitative_best.json', 'qualitative_final.json')
NOTES = (
    'Validation only, one fold/seed, repeatedly reused development set. '
    'Final STUDENT is primary; validation-selected best student is secondary. '
    'Equal optimizer updates do not imply equal compute: extra unlabeled student '
    'and EMA-teacher forwards are reported. No clinical/generalization claim. '
    'These are live training records, pending independent artifact acceptance.'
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
                    for i in range(1, len(rel.parts) + 1)), 'Symlink evidence not allowed')
    return path


def verify_own_arm_output(out, arm):
    """Accept exact logical arm path or exact approved canonical arm path.

    Requires coherent module root constants, verifies `/runs` → own-volume via
    ``verify_reviewed_mount_roots``, and refuses aliases or child symlinks under
    campaign/execution/results/arm. Returns the verified canonical directory for
    sink receipts/exports. No network side effects. Pure tests may monkeypatch
    all four root constants together; production exposes no bypass API and
    incoherent constants always fail closed.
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


def validate_config(out, cfg):
    """Validate mount identity and production config before any W&B side effect.

    Returns the verified canonical arm directory.
    """
    finite_json(cfg)
    require(cfg.get('execution') == EXECUTION and cfg.get('arm') in ARMS,
            'Unreviewed logger execution or arm')
    canonical = verify_own_arm_output(out, cfg['arm'])
    for key, value in PRODUCTION_DEFAULTS.items():
        if key == 'consistency_max_weight':
            continue
        require(cfg.get(key) == value, 'Logger production protocol mismatch: ' + key)
    expected_weight = production_consistency_max_weight(cfg['arm'])
    require(cfg.get('consistency_max_weight') == expected_weight,
            'Logger production protocol mismatch: consistency_max_weight')
    require(cfg.get('initialization_sha256') == INITIAL_SHA, 'Accepted RANDOM init required')
    require(cfg.get('enforce_production_identity') is True and
            cfg.get('enforce_production_counts') is True, 'Production checks required')
    groups = [cfg.get(k) for k in ('train_ids', 'unused_training_ids',
                                  'validation_ids', 'test_not_loaded')]
    require(all(isinstance(g, list) for g in groups), 'Explicit split lists required')
    require(tuple(map(len, groups)) == (51, 153, 36, 60), 'Expected label partition')
    ids = [pid for group in groups for pid in group]
    require(all(isinstance(pid, str) and re.fullmatch(r'[A-Za-z0-9_-]+', pid)
                for pid in ids) and len(set(ids)) == 300, 'Unique disjoint safe IDs required')
    require(not (canonical / 'COMPLETE.json').exists(), 'Do not republish a complete arm')
    return canonical


def private_project(api=None):
    import wandb
    from wandb_gql import gql
    if api is None:
        api = wandb.Api(overrides={'base_url': BASE}, timeout=30)
    result = api.client.execute(gql('query { project(name: "umd-fibroid", '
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
            # Preserve the metric's actual definition and non-clinical caveat.
            result[f'{phase}/{suffix}'] = value
        else:
            raise ValueError('Nonfinite or nonnumeric summary')
    return result


def prepare_exports(out, cfg, summary, best, supplied_best_rows):
    """Validate both full slice manifests BEFORE creating/uploading any image."""
    out = Path(out)
    finite_json(summary)
    for relative in METADATA_FILES:
        finite_json(read(safe_file(out, relative)))
    require(summary.get('status') == 'complete' and summary.get('arm') == cfg['arm'] and
            summary.get('completed_epochs') == cfg['epochs'] and
            summary.get('completed_updates') == cfg['epochs'] * cfg['steps_per_epoch'] and
            summary.get('test_pixels_loaded') == 0 and
            summary.get('primary_endpoint') == 'final_student' and
            summary.get('config_sha256') == p.json_sha(cfg), 'Incomplete training summary')
    require(read(safe_file(out, 'config.json')) == cfg, 'Saved config changed')
    require(read(safe_file(out, 'TRAINING_COMPLETE.json')) == summary, 'Summary changed')
    phases = {}
    reports = {}
    for phase in ('best', 'final'):
        manifest = read(safe_file(out, f'qualitative_{phase}.json'))
        report = read(safe_file(out, f'{phase}_metrics.json'))
        require(report.get('patient_ids') == cfg['validation_ids'], 'Metric patient order')
        require([row['id'] for row in report['patients']] == cfg['validation_ids'],
                'Metric patient inventory')
        finite_json(report)
        if phase == 'best':
            require(report == p.serial_report(best), 'Supplied best report changed')
        rows = manifest.get('rows', [])
        require(manifest.get('phase') == phase and manifest.get('split') == 'validation' and
                manifest.get('threshold') == cfg['threshold'] and
                manifest.get('n_patients') == len(cfg['validation_ids']) and
                manifest.get('n_slices') == len(rows) == summary['qualitative_slices'],
                'Incomplete qualitative manifest')
        if phase == 'best':
            require(rows == supplied_best_rows, 'Supplied best rows changed')
        seen = []
        current_patient = -1
        next_slice = 0
        for row in rows:
            pid, z = row['patient'], row['slice']
            if pid not in seen:
                current_patient += 1
                require(current_patient < len(cfg['validation_ids']) and
                        pid == cfg['validation_ids'][current_patient], 'Unexpected validation patient')
                seen.append(pid)
                next_slice = 0
            require(pid == seen[-1] and type(z) is int and z == next_slice,
                    'Slice order/coverage must be complete and contiguous')
            next_slice += 1
            require(row['image'] == f'qualitative/{phase}/{pid}_{z:03d}.jpg',
                    'Unexpected montage path')
            safe_file(out, row['image'])
            tp, fp, fn = (row[k] for k in ('tp', 'fp', 'fn'))
            require(all(type(v) is int and v >= 0 for v in (tp, fp, fn)), 'Invalid counts')
            expected = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
            require(type(row['slice_dice']) in (float, int) and
                    math.isfinite(row['slice_dice']) and
                    abs(row['slice_dice'] - expected) < 1e-12 and
                    row.get('gt_pixels') == tp + fn, 'Slice metric mismatch')
        require(seen == cfg['validation_ids'], 'Missing validation patient')
        phases[phase] = rows
        reports[phase] = phase_numbers(report, phase)
    require([(r['patient'], r['slice']) for r in phases['best']] ==
            [(r['patient'], r['slice']) for r in phases['final']], 'Best/final coverage differs')
    return phases, reports


class PrivateSink:
    """Explicit injected production sink. Never calls Modal or changes privacy."""
    def __init__(self, out, cfg):
        canonical = validate_config(out, cfg)
        private_project()
        import wandb
        self.wandb, self.out, self.cfg = wandb, canonical, copy.deepcopy(cfg)
        self.closed = False
        receipt = self.out / 'wandb.json'
        starting = self.out / 'wandb_starting.json'
        identity = {'entity': ENTITY, 'project': PROJECT, 'execution': EXECUTION,
                    'arm': cfg['arm'], 'config_sha256': p.json_sha(cfg)}
        options = {}
        if receipt.exists():
            saved = read(safe_file(self.out, 'wandb.json'))
            require(all(saved.get(k) == v for k, v in identity.items()) and
                    isinstance(saved.get('id'), str) and
                    re.fullmatch(r'[A-Za-z0-9_-]{1,64}', saved['id']), 'Invalid resume run receipt')
            options = {'id': saved['id'], 'resume': 'must'}
        else:
            require(not starting.exists(), 'Ambiguous earlier W&B init; manual review required')
            with starting.open('x') as handle:
                json.dump(identity, handle, sort_keys=True)
        self.run = wandb.init(entity=ENTITY, project=PROJECT,
            group='elva_20261127_' + EXECUTION, name=cfg['arm'], config=cfg,
            dir=str(self.out), job_type='mean-teacher-paired', notes=NOTES,
            settings=wandb.Settings(base_url=BASE), **options)
        require(self.run is not None, 'W&B initialization returned no run')
        try:
            self.run.define_metric('epoch')
            for prefix in ('val/*', 'train/*', 'best/*', 'final/*', 'consistency/*'):
                self.run.define_metric(prefix, step_metric='epoch')
            p.atomic_write_json(receipt, {**identity, 'id': self.run.id,
                'url': f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{self.run.id}'})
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
        # Do not accept broad Path.resolve() equality to an unreviewed alias.
        verified = verify_own_arm_output(out, self.cfg['arm'])
        require(verified == self.out, 'Wrong/closed output')
        phases, numbers = prepare_exports(self.out, self.cfg, summary, best, rows)
        for phase in ('best', 'final'):
            private_project()  # before each set of MRI objects and again before transfer
            table = self.wandb.Table(columns=COLUMNS)
            for row in phases[phase]:
                table.add_data(row['patient'], row['slice'], row['slice_dice'],
                    row['tp'], row['fn'], row['fp'], self.wandb.Image(
                        str(safe_file(self.out, row['image'])),
                        caption=f'{phase} STUDENT; validation MRI | GT | prediction | TP/FN/FP'))
            private_project()
            self.run.log({f'qualitative/{phase}_all_validation_slices': table})
        private_project()
        self.run.summary.update({**summary, **numbers['best'], **numbers['final'],
            'artifact_acceptance': 'pending independent full audit', 'limitations': NOTES})
        # Deliberate allowlist: never pick up credentials, arbitrary local files or checkpoints.
        artifact = self.wandb.Artifact(f'mean-teacher-{self.run.id}', type='validation-evidence')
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
