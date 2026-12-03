"""Local, read-only projection of native-detail evidence; never trains or publishes.

Cloud audit status is distinct from a supervisor's post-completion acceptance.
Missing local images are counted, never invented or treated as cloud failures.
"""
import hashlib
import json
import os
from pathlib import Path
try:
    from .native_failure_view import summarize_errors
except ImportError:
    from native_failure_view import summarize_errors

ARMS = ('reduced_detail', 'native_detail')
OWN_RUN = 'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/'


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def local_manifest(root, manifest):
    """Expose only locally retained jpg/png files within this exact arm folder."""
    rows = manifest.get('rows', [])
    available = []
    for row in rows:
        image = row.get('image', '')
        target = (root / image).resolve()
        if (image and target.is_relative_to(root.resolve())
                and target.suffix.lower() in ('.jpg', '.jpeg', '.png') and target.is_file()):
            available.append(row)
    return {**manifest, 'rows': available, 'cloud_manifest_rows': len(rows),
            'local_rows': len(available), 'local_complete': bool(rows) and len(rows) == len(available)}


def build_native(out, dist):
    out, dist = Path(out), Path(dist)
    root = out / 'remote/native_detail_v1'
    launch = read(out / 'native_detail_v1_launch.json', {})
    observation = read(out / 'native_detail_monitor_observation.json', {})
    if not launch.get('app_id') or observation.get('app_id') != launch.get('app_id'):
        observation = {}
    review_path = root / 'review.json'
    review = read(review_path, {})
    audit_path = root / 'NATIVE_AUDIT.json'
    audit = read(audit_path, {})
    inventory = audit.get('artifact_inventory', {})
    inventory_digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    cloud_pass = bool(audit.get('status') == 'native_artifacts_passed'
        and audit.get('execution') == 'native_detail_v1' and audit.get('test_pixels_loaded') == 0
        and digest(review_path) == launch.get('review_sha256') == audit.get('review_sha256')
        and [r.get('arm') for r in audit.get('results', [])] == list(ARMS)
        and inventory and inventory_digest == audit.get('artifact_inventory_sha256')
        and not any(root.rglob('FAILED.json')))
    acceptance = read(root / 'supervisor_acceptance.json', {})
    # Written only after independent final inventory/app/ledger inspection, not by this builder.
    accepted = bool(cloud_pass and acceptance.get('status') == 'accepted'
        and acceptance.get('execution') == 'native_detail_v1'
        and acceptance.get('audit_sha256') == digest(audit_path)
        and acceptance.get('app_stopped') is True and acceptance.get('reservation_settled') is True)
    failure = read(root / 'FAILED.json') or read(root / 'results/FAILED.json')
    runs = []
    for index, arm in enumerate(ARMS):
        folder = root / 'results' / arm
        done = read(folder / 'COMPLETE.json', {})
        trained = read(folder / 'TRAINING_COMPLETE.json', {})
        history = read(folder / 'history.json', [])
        zero = read(folder / 'epoch_zero.json', {})
        failed = read(folder / 'FAILED.json')
        complete = done.get('status') == 'complete' and done.get('completed_epochs') == 12
        if failed or failure:
            status = 'complete; pilot failed elsewhere' if complete else 'failed/stopped; evidence retained'
        elif complete:
            status = 'complete; independently accepted' if accepted else 'complete; final acceptance pending'
        elif trained:
            status = 'training complete; qualitative/W&B export pending'
        elif history:
            status = 'training; provisional metrics'
        elif zero:
            status = 'initial evaluation complete; no completed training epoch'
        elif folder.exists():
            status = 'initial native-grid evaluation; no completed training epoch'
        else:
            status = 'queued after reduced-detail arm' if index and launch else 'submitted; preflight pending' if launch else 'not launched'
        wb = read(folder / 'wandb.json', {})
        url = wb.get('url') if str(wb.get('url', '')).startswith(OWN_RUN) else None
        error_review = {}
        if accepted:
            for phase in ('best', 'final'):
                names = (f'{phase}_metrics.json', f'qualitative_{phase}.json')
                if all(digest(folder / name) == inventory.get(f'{arm}/{name}')
                       and digest(folder / name) is not None for name in names):
                    error_review[phase] = summarize_errors(read(folder / names[0]), read(folder / names[1]))
        runs.append({'arm': arm, 'status': status, 'complete': complete, 'history': history,
            'error_review': error_review,
            'initial_dice': zero.get('summary', {}).get('val/patient_dice'),
            'metrics': {phase: read(folder / f'{phase}_metrics.json') for phase in ('best', 'final')},
            'url': url, 'prefix': os.path.relpath(folder, dist).replace(os.sep, '/') + '/',
            'qualitative': {phase: local_manifest(folder, read(folder / f'qualitative_{phase}.json', {}))
                            for phase in ('best', 'final')},
            'input_views': local_manifest(folder, read(folder / 'model_input_views.json', {})),
            'small_voxel_cutoff': read(folder / 'config.json', {}).get('small_voxel_cutoff_training_only')})
    if failure:
        status = 'failed; retained'
    elif accepted:
        status = 'complete; independently accepted'
    elif cloud_pass:
        status = 'cloud artifact audit passed; supervisor acceptance pending'
    elif all(r['complete'] for r in runs):
        status = 'both arms complete; full cloud audit pending'
    else:
        status = 'sequential job in progress' if launch else 'not launched'
    return {'launch': launch, 'observation': observation, 'review': {'tests_passed': review.get('tests_passed')},
        'preflight': read(root / 'PRODUCTION_PREFLIGHT.json', {}),
        'failure': failure, 'status': status, 'runs': runs, 'cloud_audit_passed': cloud_pass,
        'accepted': accepted, 'paired': audit.get('paired', []) if accepted else []}
