"""Numerical-only publication AFTER native artifact and supervisor acceptance.

Never trains, launches a Modal function, inspects test pixels, or creates an
acceptance marker. Failed/interrupted receipts require review, not blind retry.
"""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np
from campaigns.elva_20261127 import native_result_gate as gate

OUT = Path(__file__).resolve().parent / 'run_outputs'
ENTITY = 'elvayu-stanford-university'
PROJECT = 'umd-fibroid'
BASE = 'https://api.forge.coreweave.com'
RUN_ID = hashlib.sha256(b'elva_native_detail_v1_accepted_numeric').hexdigest()[:12]
METRICS = (*gate.METRICS, 'small_voxel_cutoff_from_training_q25', 'n_lesions', 'n_small_voxel_proxy')
TABLE_COLUMNS = {
    'metrics': ['arm', 'checkpoint', 'epoch', *METRICS],
    'patients': ['arm', 'checkpoint', 'patient', 'Dice', 'FP_components',
                 'predicted_foreground', 'reference_foreground'],
    'paired_patients': ['checkpoint', 'patient', 'control_Dice', 'native_Dice',
                        'Dice_delta', 'FP_delta', 'predicted_foreground_delta'],
    'paired_summary': ['checkpoint', 'control', 'method', 'n_patients',
                       'mean_Dice_delta', 'exploratory_95_low', 'exploratory_95_high',
                       'improved_patients', 'worse_patients'],
}
LIMITATIONS = (
    'Native-grid detail-removal ablation, not super-resolution. Final epoch12 primary; '
    'validation-selected best secondary. One fold/seed and reused validation; exploratory '
    'patient bootstrap does not account for selection or seed variability. No clinical or '
    'external-generalization claim. FP includes tiny components. Native small-voxel proxy '
    'is not a clinical size category; pixel physical sizes vary. Source MRI is not '
    'necessarily the exact reduced-detail model input; inspect separate input tiles.'
)


def acceptance_check(output, checked, audit):
    root = Path(output) / 'remote' / gate.EXECUTION
    acceptance = gate.read(root / 'supervisor_acceptance.json')
    gate.require(acceptance.get('status') == 'accepted'
        and acceptance.get('execution') == gate.EXECUTION
        and acceptance.get('audit_sha256') == checked['audit_sha256']
        and acceptance.get('app_stopped') is True
        and acceptance.get('reservation_settled') is True
        and acceptance.get('actual_checkpoints_inspected') is True,
        'Separate completed supervisor/checkpoint acceptance required')
    expected = {}
    for item in audit['results']:
        for phase, filename in (('best', 'best.pt'), ('final', 'last.pt')):
            path = item['arm'] + '/' + filename
            expected[path] = {
                'file_sha256': audit['artifact_inventory'][path],
                'model_sha256': item['results'][phase]['checkpoint_model_sha256'],
                'epoch': item['results'][phase]['epoch'],
            }
    gate.require(acceptance.get('checkpoint_bindings') == expected,
                 'Actual four-checkpoint inspection must bind audited files/models/epochs')
    return acceptance


def paired_summary(audit, phase):
    left, right = [item['results'][phase]['patients'] for item in audit['results']]
    gate.require([p['id'] for p in left] == [p['id'] for p in right], 'Paired IDs')
    delta = np.array([b['dice'] - a['dice'] for a, b in zip(left, right)])
    rng = np.random.default_rng(42)  # Does not mutate global NumPy/training RNG.
    boot = rng.choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975]).tolist()
    return [phase, *gate.ARMS, len(delta), float(delta.mean()), lo, hi,
            int((delta > 0).sum()), int((delta < 0).sum())]


def build_payload(output, app, ledger, inventory):
    """Read-only: no network, writes, training, or acceptance creation."""
    output = Path(output)
    checked = gate.inspect(output, app, ledger, inventory)
    root = output / 'remote' / gate.EXECUTION
    audit = gate.read(root / 'NATIVE_AUDIT.json')
    acceptance_check(output, checked, audit)
    tables = {k: [] for k in TABLE_COLUMNS}
    histories = {}
    for item in audit['results']:
        arm = item['arm']
        histories[arm] = gate.read(root / 'results' / arm / 'history.json')
        for phase in ('final', 'best'):
            result = item['results'][phase]
            values = [result['summary'][phase + '/' + k] for k in METRICS]
            tables['metrics'].append([arm, phase, result['epoch'], *values])
            for p in result['patients']:
                tables['patients'].append([arm, phase, p['id'], p['dice'], p['false_positives'],
                    p['foreground_fraction_pred'], p['foreground_fraction_gt']])
    for phase in ('final', 'best'):
        tables['paired_summary'].append(paired_summary(audit, phase))
        left, right = [item['results'][phase]['patients'] for item in audit['results']]
        for a, b in zip(left, right):
            tables['paired_patients'].append([phase, a['id'], a['dice'], b['dice'],
                b['dice'] - a['dice'], b['false_positives'] - a['false_positives'],
                b['foreground_fraction_pred'] - a['foreground_fraction_pred']])
    curves = []
    for epoch in range(13):
        row = {'epoch': epoch}
        for arm in gate.ARMS:
            if epoch == 0:
                values = gate.read(root / 'results' / arm / 'epoch_zero.json')['summary']
            else:
                values = histories[arm][epoch - 1]
                row[f'learning/{arm}/train/loss'] = values['train/loss']
            for metric in METRICS:
                value = values['val/' + metric]
                gate.require(value is None or math.isfinite(value), 'Finite logged numeric curve')
                row[f'learning/{arm}/val/{metric}'] = value
        curves.append(row)
    payload = {'execution': gate.EXECUTION, 'audit_sha256': checked['audit_sha256'],
        'acceptance_sha256': gate.sha(root / 'supervisor_acceptance.json'),
        'primary_endpoint': 'final_epoch12', 'grid': 'native voxel index',
        'test_pixels_loaded': 0, 'medical_images_uploaded': False,
        'limitations': LIMITATIONS, 'columns': TABLE_COLUMNS, 'tables': tables, 'curves': curves}
    # Fail before any network write on nonfinite or nonserializable output.
    json.dumps(payload, allow_nan=False)
    return payload


def fresh_snapshots(output=OUT):
    """Read-only API/CLI inspection; no Modal app/function calls or ledger edits."""
    import modal
    output = Path(output)
    launch = gate.read(output / f'{gate.EXECUTION}_launch.json')
    # Missing acceptance prevents even network checks during unfinished training.
    local = output / 'remote' / gate.EXECUTION
    gate.read(local / 'supervisor_acceptance.json')
    review = gate.read(local / 'review.json')
    from fibroid.paired_continuation import source_digest
    gate.require(source_digest() == review['training_source_sha256'], 'Original training source changed')
    for rel, digest in review['source_files'].items():
        path = (REPO / rel).resolve()
        gate.require(path.is_relative_to(REPO) and gate.sha(path) == digest,
                     'Review-bound execution file changed')
    apps = json.loads(subprocess.run([str(REPO / '.conda-env/bin/modal'), 'app', 'list',
        '--env', 'main', '--json'], cwd=REPO, check=True, capture_output=True,
        text=True, timeout=45).stdout)
    found = [a for a in apps if a['app_id'] == launch['app_id']]
    gate.require(len(found) == 1 and found[0]['state'] == 'stopped'
        and int(found[0]['tasks']) == 0, 'Exact stopped app must still be inspectable')
    vol = modal.Volume.from_name('umd-fibroid-elva-runs', environment_name='main')
    data = b''
    for chunk in vol.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'):
        data += chunk
        gate.require(len(data) <= 1024**2, 'Bounded existing ledger read')
    ledger = json.loads(data)
    prefix = '/elva_campaign_20261127/native_detail_v1/'
    for name in ('review.json', 'NATIVE_AUDIT.json'):
        digest = hashlib.sha256()
        size = 0
        for chunk in vol.read_file(prefix + name):
            size += len(chunk)
            gate.require(size <= 20*1024**2, 'Bounded final evidence read')
            digest.update(chunk)
        gate.require(digest.hexdigest() == gate.sha(local / name), 'Remote final evidence changed')
    inventory = {}
    for e in vol.listdir(prefix, recursive=True):
        path = '/' + str(e.path).lstrip('/')
        gate.require(path.startswith(prefix), 'Own native inventory only')
        rel = path[len(prefix):]
        gate.require(Path(rel).name != 'FAILED.json', 'Cloud failure retained')
        if rel.startswith('results/'):
            inventory[rel[len('results/'):]] = e.size
    return found[0], ledger, inventory


def private_project(api):
    import wandb  # Initializes this SDK's vendored GraphQL import path.
    from wandb_gql import gql
    result = api.client.execute(gql('query { project(name: "umd-fibroid", '
        'entityName: "elvayu-stanford-university") { name access } }'))
    gate.require(result.get('project') == {'name': PROJECT, 'access': 'PRIVATE'},
                 'Private own W&B required; no access-setting changes')


def write_receipt(path, obj, *, exclusive=False):
    if exclusive:
        with path.open('x') as handle:
            json.dump(obj, handle, indent=2, allow_nan=False)
    else:
        temp = path.with_suffix('.partial')
        temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
        temp.replace(path)


def verify_readback(api, payload):
    """Read numbers/tables back; a failed readback is not a reason to re-publish."""
    run = api.run(f'{ENTITY}/{PROJECT}/{RUN_ID}')
    summary = dict(run.summary)
    gate.require(summary.get('native_audit_sha256') == payload['audit_sha256']
        and summary.get('supervisor_acceptance_sha256') == payload['acceptance_sha256']
        and summary.get('primary_endpoint') == 'final_epoch12', 'W&B summary evidence binding')
    rows = list(run.scan_history(page_size=100))
    curve_rows = [r for r in rows if any(k.startswith('learning/') for k in r)]
    gate.require(len(rows) == 14 and len(curve_rows) == 13, 'Complete W&B history readback')
    for expected, actual in zip(payload['curves'], curve_rows):
        for key, value in expected.items():
            got = actual.get(key)
            gate.require(got is None if value is None else got is not None
                and math.isfinite(got) and abs(got-value) < 1e-8, 'W&B numerical curve mismatch')
    for name, table in payload['tables'].items():
        got = summary.get('comparison/' + name, {})
        gate.require(got.get('nrows') == len(table)
            and got.get('ncols') == len(TABLE_COLUMNS[name]), 'W&B table row/column readback')
    return {'history_rows': len(rows), 'curve_rows': len(curve_rows),
            'table_rows': {k: len(v) for k, v in payload['tables'].items()},
            'verification': 'Numeric curves and table sizes read back; table cells remain audit-bound locally.'}


def publish(output=OUT, *, snapshots=None, client=None, api=None):
    output = Path(output)
    root = output / 'remote' / gate.EXECUTION
    receipt_path = root / 'numeric_publication.json'
    if receipt_path.exists():
        raise FileExistsError('Existing publication receipt; inspect, never blindly rerun')
    payload = build_payload(output, *(fresh_snapshots(output) if snapshots is None else snapshots))
    if client is None:
        import wandb as client
    if api is None:
        api = client.Api(overrides={'base_url': BASE}, timeout=30)
    private_project(api)
    receipt = {'id': RUN_ID, 'url': f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{RUN_ID}',
        'execution': gate.EXECUTION, 'status': 'starting', 'audit_sha256': payload['audit_sha256'],
        'acceptance_sha256': payload['acceptance_sha256'], 'medical_images_uploaded': False}
    write_receipt(receipt_path, receipt, exclusive=True)
    run = None
    finished = False
    try:
        run = client.init(entity=ENTITY, project=PROJECT, id=RUN_ID, resume='never',
            name='Native detail — audited matched ablation', group='elva_20261130_native_detail_v1',
            job_type='accepted-native-numeric-comparison', dir=str(root),
            settings=client.Settings(base_url=BASE),
            config={k: payload[k] for k in ('execution', 'audit_sha256', 'acceptance_sha256',
                'primary_endpoint', 'grid', 'test_pixels_loaded', 'medical_images_uploaded', 'limitations')})
        run.define_metric('epoch')
        run.define_metric('learning/*', step_metric='epoch')
        for row in payload['curves']:
            run.log(row)
        tables = {}
        for name, rows in payload['tables'].items():
            t = client.Table(columns=TABLE_COLUMNS[name])
            for row in rows:
                t.add_data(*row)
            tables['comparison/' + name] = t
        run.log(tables)
        run.summary.update({'native_audit_sha256': payload['audit_sha256'],
            'supervisor_acceptance_sha256': payload['acceptance_sha256'],
            'primary_endpoint': 'final_epoch12', 'medical_images_uploaded': False,
            'limitations': LIMITATIONS})
        for row in payload['tables']['metrics']:
            arm, phase, epoch, *values = row
            run.summary[f'{arm}/{phase}/epoch'] = epoch
            for key, value in zip(METRICS, values):
                run.summary[f'{arm}/{phase}/{key}'] = value
        run.finish()
        finished = True
        receipt['status'] = 'uploaded_verification_pending'
        write_receipt(receipt_path, receipt)
        # A new API instance avoids stale summary caching in real publication.
        if hasattr(client, 'Api'):
            api = client.Api(overrides={'base_url': BASE}, timeout=30)
        receipt.update(readback=verify_readback(api, payload), status='finished_verified')
        write_receipt(receipt_path, receipt)
        return receipt
    except BaseException as exc:
        receipt.update(status='uploaded_readback_failed' if finished else 'failed',
                       error=f'{type(exc).__name__}: {exc}')
        write_receipt(receipt_path, receipt)
        if run is not None and not finished:
            try:
                run.finish(exit_code=1)
            except Exception:
                pass
        raise


if __name__ == '__main__':
    print(json.dumps(publish()))
