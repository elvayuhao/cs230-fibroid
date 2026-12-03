"""Publish accepted label-budget numbers only; never train or upload MRI images."""
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np
from campaigns.elva_20261127.audit_efficiency_v2 import require_complete
from campaigns.elva_20261127.audit_pilot import metric_prefix, paired_dice_summary
from fibroid.experiment import atomic_write_json, file_sha256

OUT = Path(__file__).resolve().parent / 'run_outputs'
EXECUTION = 'efficiency_random_v1'
ENTITY = 'elvayu-stanford-university'
PROJECT = 'umd-fibroid'
COUNTS = [(10, 21), (25, 51), (50, 102), (100, 204)]
METRICS = ['patient_dice', 'lesion_recall', 'small_voxel_proxy_recall',
           'false_positives_per_patient', 'mean_foreground_fraction_pred',
           'mean_foreground_fraction_gt', 'small_voxel_cutoff_from_training_q25',
           'n_small_voxel_proxy']


def read(path):
    return json.loads(path.read_text())


def accepted(output):
    root = output / 'remote' / EXECUTION
    require_complete(root)
    evidence = root / 'EFFICIENCY_AUDIT.json'
    audit = read(evidence)
    reference = output / f'{EXECUTION}_cpu_init_reference.json'
    amendment = output / f'{EXECUTION}_audit_v2_review.json'
    if (audit.get('status') != 'efficiency_artifacts_passed'
            or audit.get('execution') != EXECUTION
            or audit.get('primary_endpoint') != 'final_epoch_12'
            or audit.get('test_pixels_loaded') != 0
            or audit.get('initialization_reference_sha256') != file_sha256(reference)
            or audit.get('auditor_amendment_sha256') != file_sha256(amendment)
            or audit.get('initialization_sha256') != read(reference)['reference']['model_sha256']
            or [(x.get('label_percent'), x.get('train_patients')) for x in audit.get('arms', [])] != COUNTS
            or [x.get('arm') for x in audit.get('arms', [])] != [f'labels{p}' for p, _ in COUNTS]):
        raise RuntimeError('Complete, explicitly reviewed platform-bound efficiency audit required')
    patient_ids = None
    for item in audit['arms']:
        if item['complete'] != read(root / 'results' / item['arm'] / 'COMPLETE.json'):
            raise RuntimeError('Completion changed since independent audit')
        if (item['complete']['completed_epochs'] != 12
                or item['complete']['initialization_sha256'] != audit['initialization_sha256']
                or item['complete']['test_pixels_loaded'] != 0):
            raise RuntimeError('Unequal epochs, initialization or test exposure')
        for phase in ('final', 'best'):
            result = item['results'][phase]
            ids = [r['id'] for r in result['patients']]
            if patient_ids is None:
                patient_ids = ids
            if len(ids) != 36 or len(set(ids)) != 36 or ids != patient_ids:
                raise RuntimeError('Paired validation identity mismatch')
            prefix = metric_prefix(result['summary'], phase)
            values = [result['summary'][f'{prefix}/{k}'] for k in METRICS]
            if not all(v is None or np.isfinite(v) for v in values):
                raise RuntimeError('Nonfinite summary metric')
            mean = float(np.mean([p['dice'] for p in result['patients']]))
            if (not np.isfinite(mean) or abs(mean - values[0]) > 1e-9
                    or abs(mean - item['complete'][f'{phase}_dice']) > 1e-9
                    or values[6] != item['small_voxel_cutoff_subset_specific']):
                raise RuntimeError('Metrics/cutoff changed since independent audit')
    return root, evidence, audit


def paired_rows(audit):
    """Subset-minus-100% Dice only; do not pair unequal 'small' subgroups."""
    pairs = []
    reference = audit['arms'][-1]
    for phase in ('final', 'best'):
        for item in audit['arms'][:-1]:
            row = paired_dice_summary(reference, item, phase)
            row['note'] = ('Subset minus 100% label budget. Final epoch12 primary, best secondary. '
                           'Exploratory patient bootstrap; one fold/seed, no selection or seed-variance correction.')
            pairs.append(row)
    return pairs


def claim_publication(root, evidence):
    record = root / 'publication.json'
    rid = hashlib.sha256(b'elva_efficiency_random_v1_audited').hexdigest()[:12]
    receipt = {'id': rid, 'url': f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{rid}',
               'audit_sha256': file_sha256(evidence), 'status': 'starting',
               'medical_images_uploaded': False}
    # A failed or interrupted publication must be inspected, never silently rerun.
    with record.open('x') as handle:
        json.dump(receipt, handle, indent=2)
    return record, receipt


def publish(output=OUT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import wandb
    root, evidence, audit = accepted(output)
    record, receipt = claim_publication(root, evidence)
    os.environ['WANDB_BASE_URL'] = 'https://api.forge.coreweave.com'
    run = None
    try:
        run = wandb.init(entity=ENTITY, project=PROJECT, id=receipt['id'], resume='never',
            dir=str(root), name='Label budget — audited random-init 10/25/50/100%',
            group='elva_20261130_' + EXECUTION, job_type='independent-efficiency-audit',
            config={'execution': EXECUTION, 'audit_sha256': receipt['audit_sha256'],
                    'primary_endpoint': 'final_epoch_12', 'pretrained': False,
                    'fold': 0, 'seed': 0, 'validation_patients': 36, 'test_pixels_loaded': 0,
                    'limitations': audit['limitations'], 'medical_images_uploaded': False})
        table = wandb.Table(columns=['arm', 'label_percent', 'labeled_train_patients', 'checkpoint',
                                   *METRICS, 'epoch'])
        patients = wandb.Table(columns=['arm', 'checkpoint', 'patient', 'Dice', 'FP_components',
                                      'predicted_foreground'])
        histories = {}
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        curves = [('val/dice', 'Patient-mean Dice'), ('val/lesion_recall', 'Component recall'),
                  ('val/false_positives_per_patient', 'False positives per patient'),
                  ('val/mean_foreground_fraction_pred', 'Predicted foreground fraction')]
        for item in audit['arms']:
            arm = item['arm']
            histories[arm] = read(root / 'results' / arm / 'history.json')
            history = histories[arm]
            if [r['epoch'] for r in history] != list(range(1, 13)):
                raise RuntimeError('History changed after audit')
            for axis, (key, label) in zip(axes.flat, curves):
                axis.plot([r['epoch'] for r in history], [r[key] for r in history],
                          marker='.', label=f"{item['label_percent']}% ({item['train_patients']} patients)")
                axis.set(xlabel='Epoch (291 updates)', ylabel=label, xlim=(1, 12))
                axis.set_ylim(bottom=0)
                if key in ('val/dice', 'val/lesion_recall'):
                    axis.set_ylim(0, 1)
                axis.grid(alpha=.2)
            for phase in ('final', 'best'):
                result = item['results'][phase]
                prefix = metric_prefix(result['summary'], phase)
                values = [result['summary'][f'{prefix}/{k}'] for k in METRICS]
                table.add_data(arm, item['label_percent'], item['train_patients'], phase,
                               *values, 12 if phase == 'final' else item['complete']['best_epoch'])
                for key, value in zip(METRICS, values):
                    run.summary[f'{arm}/{phase}/{key}'] = value
                for patient in result['patients']:
                    patients.add_data(arm, phase, patient['id'], patient['dice'],
                                      patient['false_positives'], patient['foreground_fraction_pred'])
        axes.flat[0].legend(fontsize=8)
        fig.suptitle('Random-init label-budget baseline · one fold/seed · final epoch12 primary')
        fig.tight_layout()
        chart = root / 'audited_learning_curves.png'
        fig.savefig(chart, dpi=160)
        plt.close(fig)
        pairs = paired_rows(audit)
        paired = wandb.Table(columns=['reference', 'subset', 'checkpoint', 'mean_Dice_delta',
                                     'exploratory_95_low', 'exploratory_95_high'])
        for row in pairs:
            paired.add_data(row['control'], row['method'], row['phase'],
                            row['mean_paired_dice_delta'], *row['exploratory_patient_bootstrap_95'])
        run.define_metric('epoch')
        run.define_metric('learning/*', step_metric='epoch')
        for epoch in range(13):
            row = {'epoch': epoch}
            for item in audit['arms']:
                arm = item['arm']
                if epoch == 0:
                    row[f'learning/{arm}/val/dice'] = item['complete']['initial_random_dice']
                else:
                    for key in [k for k, _ in curves] + ['train/loss']:
                        row[f'learning/{arm}/{key}'] = histories[arm][epoch - 1][key]
            run.log(row)
        run.log({'comparison/metrics': table, 'comparison/paired_patients': patients,
                 'comparison/paired_Dice_vs100': paired, 'comparison/learning_curves': wandb.Image(str(chart))})
        artifact = wandb.Artifact('efficiency-random-v1-independent-audit', type='validation-evidence')
        artifact.add_file(str(evidence))
        artifact.add_file(str(output / f'{EXECUTION}_audit_v2_review.json'))
        run.log_artifact(artifact)
        run.summary['independent_efficiency_audit_passed'] = True
        run.summary['interpretation'] = ('Baseline label efficiency only, not RSC/counterfactual benefit. '
            'Subset-specific small cutoffs identify different groups. Fixed updates mean unequal patient repetition. '
            'One fold/seed and reused validation do not establish clinical benefit or external generalization.')
        run.finish()
        receipt.update(status='finished', metric_rows=8, paired_patient_rows=288, paired_delta_rows=6)
        atomic_write_json(record, receipt)
        print(json.dumps(receipt))
    except BaseException as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        atomic_write_json(record, receipt)
        if run is not None:
            run.finish(exit_code=1)
        raise


if __name__ == '__main__':
    publish()
