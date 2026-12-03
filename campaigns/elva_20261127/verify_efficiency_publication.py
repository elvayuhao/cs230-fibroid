"""Read back own W&B; never train, republish, or overwrite training summaries."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from campaigns.elva_20261127.publish_efficiency import accepted, METRICS, metric_prefix
from fibroid.experiment import atomic_write_json, file_sha256

OUT = Path(__file__).resolve().parent / 'run_outputs'


def check(value, message):
    if not value:
        raise RuntimeError(message)


def verify():
    import wandb
    os.environ['WANDB_BASE_URL'] = 'https://api.forge.coreweave.com'
    root, evidence, audit = accepted(OUT)
    receipt = json.loads((root / 'publication.json').read_text())
    check(receipt['status'] == 'finished', 'Publisher must finish before readback')
    check(receipt['audit_sha256'] == file_sha256(evidence), 'Publication audit hash')
    api = wandb.Api(timeout=45)
    prefix = 'elvayu-stanford-university/umd-fibroid/'
    comparison = api.run(prefix + receipt['id'])
    summary = comparison.summary._json_dict
    check(comparison.state == 'finished', 'Comparison not finished')
    check(summary.get('independent_efficiency_audit_passed') is True,
          'Audit flag not visible yet in W&B')
    history = list(comparison.scan_history(page_size=100))
    check(len(history) == 14, 'Expected 13 learning steps plus comparison payload')
    epoch_rows = {int(r['epoch']): r for r in history if r.get('epoch') is not None}
    check(set(epoch_rows) == set(range(13)), 'Missing learning epochs')
    table_counts = {}
    for key, nrows in [('comparison/metrics', 8), ('comparison/paired_patients', 288),
                       ('comparison/paired_Dice_vs100', 6)]:
        meta = summary[key]
        check(meta.get('nrows') == nrows, 'Table row count: ' + key)
        table_counts[key] = nrows
    check(summary.get('comparison/learning_curves', {}).get('_type') == 'image-file',
          'Numerical chart missing')
    native = []
    for item in audit['arms']:
        arm = item['arm']
        for phase in ('best', 'final'):
            result = item['results'][phase]
            p = metric_prefix(result['summary'], phase)
            for metric in METRICS:
                actual = summary.get(f'{arm}/{phase}/{metric}')
                expected = result['summary'][f'{p}/{metric}']
                check(actual == expected if expected is None else
                      actual is not None and abs(actual - expected) < 1e-9,
                      f'Summary mismatch {arm}/{phase}/{metric}')
        local_history = json.loads((root / 'results' / arm / 'history.json').read_text())
        for row in local_history:
            for metric in ('val/dice', 'val/lesion_recall',
                           'val/false_positives_per_patient',
                           'val/mean_foreground_fraction_pred', 'train/loss'):
                actual = epoch_rows[row['epoch']].get(f'learning/{arm}/{metric}')
                check(actual is not None and abs(actual - row[metric]) < 1e-9,
                      f'Curve mismatch {arm}/{row["epoch"]}/{metric}')
        run = api.run(prefix + item['wandb']['id'])
        hs = list(run.scan_history(page_size=100))
        last = [r for r in hs if r.get('epoch') == 12 and r.get('val/dice') is not None]
        check(run.state == 'finished' and last, f'Native completion not visible: {arm}')
        check(abs(last[-1]['val/dice'] - item['complete']['final_dice']) < 1e-9,
              'Native final metric mismatch')
        ns = run.summary._json_dict
        tables = {k: v.get('nrows') for k, v in ns.items()
                  if isinstance(v, dict) and v.get('_type') == 'table-file'}
        # The immutable training sink logs the BEST checkpoint's slice table.
        # Both phases are exported locally; do not claim a second cloud table.
        check(tables.get('qualitative/all_validation_slices') == 824,
              f'Missing native best-checkpoint slice table: {arm}: {tables}')
        local_images = {}
        for phase in ('best', 'final'):
            folder = root / 'results' / arm
            rows = json.loads((folder / f'qualitative_{phase}.json').read_text())['rows']
            check(len(rows) == 824 and all((folder / r['image']).is_file() for r in rows),
                  f'Incomplete local qualitative phase: {arm}/{phase}')
            local_images[phase] = len(rows)
        native.append({'arm': arm, 'id': run.id, 'state': run.state,
                       'final_dice': last[-1]['val/dice'], 'slice_tables': tables,
                       'cloud_qualitative_checkpoint': 'best', 'local_images': local_images})
    record = {'execution': 'efficiency_random_v1', 'checked_at': datetime.now(timezone.utc).isoformat(),
              'status': 'live_readback_verified', 'run_id': receipt['id'], 'state': comparison.state,
              'history_rows': len(history), 'table_rows': table_counts, 'native_runs': native,
              'audit_sha256': file_sha256(evidence),
              'publication_sha256': file_sha256(root / 'publication.json'),
              'medical_images_uploaded_by_numeric_publisher': False}
    path = OUT / 'efficiency_random_v1_publication_verified.json'
    if path.exists():
        check(json.loads(path.read_text())['audit_sha256'] == record['audit_sha256'],
              'Do not overwrite a different verification')
    atomic_write_json(path, record)
    print(json.dumps(record))


if __name__ == '__main__':
    verify()
