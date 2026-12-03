"""Bounded local-only JPEG/PNG retrieval AFTER the native cloud artifact audit.

Default is a read-only size plan; --download fetches at most one bounded batch.
No raw arrays, checkpoint files, test pixels, W&B writes, or Modal job calls.
This is not supervisor acceptance, and it never creates such a marker.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from campaigns.elva_20261127.native_result_gate import read, sha, json_sha, require, ARMS, EXECUTION

OUT = Path(__file__).resolve().parent / 'run_outputs'
PREFIX = '/elva_campaign_20261127/native_detail_v1/'
BUFFER = 5 * 1024**3
BATCH = 512 * 1024**2
SINGLE = 16 * 1024**2
MAX_FILES = 256


def image_target(root, relative, arm, phase):
    """Only this arm's chosen phase or actual-input JPEG/PNG, never arrays."""
    p = PurePosixPath(relative)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in relative,
            'Safe relative image path required')
    require(p.suffix.lower() in ('.jpg', '.jpeg', '.png') and p.parts[0] == arm,
            'Only selected own-arm image files')
    require(p.parts[1:3] == ('qualitative', phase) or p.parts[1:2] == ('model_input_views',),
            'Selected phase/input views only')
    path = root / 'results' / relative
    require(path.resolve().is_relative_to((root / 'results' / arm).resolve()), 'Symlink image escape')
    # Do not treat a symlinked own destination as permission to write elsewhere.
    require(not any(x.is_symlink() for x in (path, *path.parents)
                    if x == root or root in x.parents), 'No symlink destinations')
    return path


def evidence(output, arm, phase):
    require(arm in ARMS and phase in ('best', 'final'), 'Known arm and phase')
    root = Path(output) / 'remote' / EXECUTION
    launch = read(Path(output) / (EXECUTION + '_launch.json'))
    audit = read(root / 'NATIVE_AUDIT.json')
    inv = audit['artifact_inventory']
    require(audit['status'] == 'native_artifacts_passed' and audit['execution'] == EXECUTION
        and audit['test_pixels_loaded'] == 0 and inv
        and audit['artifact_inventory_sha256'] == json_sha(inv)
        and sha(root / 'review.json') == audit['review_sha256'] == launch['review_sha256'],
        'Complete bound cloud audit required for image retrieval')
    require(not any(root.rglob('FAILED.json')), 'Preserved failure forbids complete-image retrieval')
    require([r['arm'] for r in audit['results']] == list(ARMS)
        and all(r['complete']['status'] == 'complete'
                and r['complete']['completed_epochs'] == 12 for r in audit['results']),
        'Both 12-epoch arms must be cloud-audited')
    ids = audit['split']['validation']
    require(len(ids) == len(set(ids)) == 36, 'Exact validation identity')
    require(set(ids).isdisjoint(audit['split']['test_not_loaded']), 'No test images')
    def bound(name):
        key = arm + '/' + name
        require(key in inv and sha(root / 'results' / key) == inv[key], 'Bound image manifest')
        return read(root / 'results' / key)
    manifest = bound('qualitative_' + phase + '.json')
    probes = bound('model_input_views.json')
    require(manifest['model_view'] == probes['arm'] == arm
        and manifest['threshold'] == .5 and 'source MRI' in manifest['panel_order'][0],
        'Correct source versus actual model-input labeling')
    rows = manifest['rows']
    require(manifest['n_patients'] == 36 and manifest['n_slices'] == len(rows)
        and len({(r['patient'], r['slice']) for r in rows}) == len(rows)
        and {r['patient'] for r in rows} == set(ids)
        and [r['patient'] for r in probes['rows']] == ids, 'Complete validation image coverage')
    relative = [arm + '/' + r['image'] for r in rows + probes['rows']]
    require(len(set(relative)) == len(relative), 'Unique image paths')
    for key in relative:
        image_target(root, key, arm, phase)
        require(key in inv and len(inv[key]) == 64, 'Cloud-audited image hash required')
    return root, audit, relative


def plan(output, arm, phase, inventory, free_bytes):
    """inventory maps relative-to-results filenames to bytes; no filesystem writes."""
    root, audit, relative = evidence(output, arm, phase)
    require(not any(PurePosixPath(k).name == 'FAILED.json' for k in inventory), 'Cloud failure retained')
    require(free_bytes >= BUFFER, 'Keep5GiBfree; no guard relaxation')
    selected = []
    missing_bytes = selected_bytes = available = 0
    missing_count = 0
    for key in relative:
        size = inventory.get(key)
        require(type(size) is int and 0 < size <= SINGLE, 'Bounded actual remote image size')
        path = image_target(root, key, arm, phase)
        digest = audit['artifact_inventory'][key]
        if path.exists():
            require(path.is_file() and path.stat().st_size == size and sha(path) == digest,
                    'Existing image differs; preserve and investigate instead of overwrite')
            available += 1
            continue
        missing_count += 1
        missing_bytes += size
        if (len(selected) < MAX_FILES and selected_bytes + size <= BATCH
                and selected_bytes + size <= free_bytes - BUFFER):
            selected.append({'path': key, 'bytes': size, 'sha256': digest})
            selected_bytes += size
    require(not missing_count or selected, 'Insufficient safe space for even one image')
    return {'execution': EXECUTION, 'arm': arm, 'phase': phase,
        'audit_sha256': sha(root / 'NATIVE_AUDIT.json'), 'cloud_images': len(relative),
        'already_local_verified': available, 'missing_images': missing_count,
        'missing_bytes': missing_bytes, 'batch_bytes': selected_bytes, 'batch': selected,
        'remaining_after_batch': missing_count-len(selected), 'supervisor_acceptance': False,
        'note': 'Audited JPEG/PNG only; final model acceptance is a separate process.'}


def fetch_batch(output, planned, volume, *, disk_free=None):
    """Own-volume reads only, verified atomic local writes; never overwrite images."""
    from PIL import Image
    output = Path(output)
    root, audit, relative = evidence(output, planned['arm'], planned['phase'])
    require(sha(root / 'NATIVE_AUDIT.json') == planned['audit_sha256'], 'Audit changed after planning')
    free = disk_free if disk_free is not None else lambda: shutil.disk_usage(output).free
    batch = planned['batch']
    require(len(batch) <= MAX_FILES and len({r['path'] for r in batch}) == len(batch)
        and sum(r['bytes'] for r in batch) == planned['batch_bytes'] <= BATCH,
        'Bounded unique planned batch')
    require(free()-planned['batch_bytes'] >= BUFFER, 'Keep5GiBfree before retrieval')
    for row in batch:
        key = row['path']
        require(key in relative and row['sha256'] == audit['artifact_inventory'][key]
            and type(row['bytes']) is int and 0 < row['bytes'] <= SINGLE, 'Immutable planned image')
        path = image_target(root, key, planned['arm'], planned['phase'])
        require(not path.exists(), 'Destination appeared; replan, never overwrite')
        data = bytearray()
        for chunk in volume.read_file(PREFIX + 'results/' + key):
            data.extend(chunk)
            require(len(data) <= row['bytes'] <= SINGLE, 'Actual image exceeds bounded size')
        require(len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256'],
                'Actual image bytes differ from cloud audit')
        with Image.open(io.BytesIO(data)) as image:
            require(image.format in ('JPEG', 'PNG'), 'Decoded JPEG/PNG required')
            image.verify()
        require(free()-len(data) >= BUFFER, 'Keep5GiBfree during retrieval')
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + '.download.partial')
        # A retained partial signals a previous failure; do not silently reuse it.
        with temp.open('xb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, path)  # Atomic no-overwrite publication of a verified image.
        temp.unlink()       # Only this invocation's temporary link; data retained.
    return {'downloaded_images': len(batch), 'downloaded_bytes': planned['batch_bytes'],
            'remaining_images': planned['remaining_after_batch'], 'audit_sha256': planned['audit_sha256'],
            'supervisor_acceptance': False, 'public_uploads': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--phase', choices=('best', 'final'), required=True)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    root, _, _ = evidence(OUT, args.arm, args.phase)  # Fail before API while unfinished.
    import modal
    volume = modal.Volume.from_name('umd-fibroid-elva-runs', environment_name='main')
    remote_audit = hashlib.sha256()
    count = 0
    for chunk in volume.read_file(PREFIX + 'NATIVE_AUDIT.json'):
        count += len(chunk)
        require(count <= 20*1024**2, 'Bounded remote audit read')
        remote_audit.update(chunk)
    require(remote_audit.hexdigest() == sha(root / 'NATIVE_AUDIT.json'), 'Remote audit changed')
    inventory = {}
    for entry in volume.listdir(PREFIX, recursive=True):
        path = '/' + str(entry.path).lstrip('/')
        require(path.startswith(PREFIX), 'Own output path only')
        rel = path[len(PREFIX):]
        require(PurePosixPath(rel).name != 'FAILED.json', 'Remote failure retained')
        if rel.startswith('results/'):
            inventory[rel[len('results/'):]] = entry.size
    planned = plan(OUT, args.arm, args.phase, inventory, shutil.disk_usage(OUT).free)
    print(json.dumps({k: v for k, v in planned.items() if k != 'batch'}))
    if args.download:
        print(json.dumps(fetch_batch(OUT, planned, volume)))


if __name__ == '__main__': main()
