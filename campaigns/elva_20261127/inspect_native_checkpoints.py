"""Bounded four-checkpoint retrieval/CPU inspection AFTER native cloud audit.

Never trains, starts a Modal job, publishes, or creates supervisor acceptance.
Default is a size plan. --download retrieves only four audit-bound own files;
--inspect verifies actual tensors against original W0 and completed metadata.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from campaigns.elva_20261127 import native_result_gate as g

OUT = Path(__file__).resolve().parent / 'run_outputs'
PREFIX = '/elva_campaign_20261127/native_detail_v1/'
BUFFER = 5 * 1024**3
SINGLE = 256 * 1024**2
TOTAL = 4 * SINGLE
KEYS = tuple(a + '/' + f for a in g.ARMS for f in ('best.pt', 'last.pt'))
W0_PATH = REPO / 'campaigns/elva_20261116/run_outputs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'


def target(root, key):
    g.require(key in KEYS, 'Only four own native checkpoints')
    path = root / 'results' / key
    g.require(path.resolve().is_relative_to((root / 'results').resolve()), 'Checkpoint path escape')
    g.require(not any(p.is_symlink() for p in (path, *path.parents)
        if p == root or root in p.parents), 'No symlink checkpoint destination')
    return path


def plan(output, app, ledger, inventory, free_bytes):
    checked = g.inspect(output, app, ledger, inventory)
    root = Path(output) / 'remote' / g.EXECUTION
    audit = g.read(root / 'NATIVE_AUDIT.json')
    rows = []
    for key in KEYS:
        size = inventory[key]
        g.require(type(size) is int and 0 < size <= SINGLE, 'Bounded checkpoint size')
        path = target(root, key)
        digest = audit['artifact_inventory'][key]
        if path.exists():
            g.require(path.is_file() and path.stat().st_size == size and g.sha(path) == digest,
                      'Existing checkpoint differs; preserve it')
        rows.append({'path': key, 'bytes': size, 'sha256': digest, 'present': path.exists()})
    missing = sum(r['bytes'] for r in rows if not r['present'])
    g.require(missing <= TOTAL and free_bytes - missing >= BUFFER, 'Keep5GiBfree; bounded retrieval')
    return {'execution': g.EXECUTION, 'audit_sha256': checked['audit_sha256'],
            'rows': rows, 'missing_bytes': missing, 'creates_acceptance': False}


def fetch(output, planned, volume, *, disk_free=None):
    root = Path(output) / 'remote' / g.EXECUTION
    audit = g.read(root / 'NATIVE_AUDIT.json')
    g.require(g.sha(root / 'NATIVE_AUDIT.json') == planned['audit_sha256'], 'Audit changed')
    g.require([r['path'] for r in planned['rows']] == list(KEYS), 'Exact four checkpoint plan')
    free = disk_free or (lambda: shutil.disk_usage(output).free)
    missing = sum(r['bytes'] for r in planned['rows'] if not r['present'])
    g.require(missing == planned['missing_bytes'] and missing <= TOTAL and free()-missing >= BUFFER,
              'Bounded checkpoint plan space')
    count = 0
    for row in planned['rows']:
        key = row['path']; path = target(root, key)
        g.require(type(row['bytes']) is int and 0 < row['bytes'] <= SINGLE
                  and row['sha256'] == audit['artifact_inventory'][key], 'Bound actual checkpoint')
        if row['present']:
            g.require(path.is_file() and path.stat().st_size == row['bytes']
                      and g.sha(path) == row['sha256'], 'Existing checkpoint changed')
            continue
        g.require(not path.exists() and free()-row['bytes'] >= BUFFER, 'No overwrite / keep5GiBfree')
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.pt.download.partial')
        digest = hashlib.sha256(); size = 0
        # Retain partials on error; never resume/overwrite them silently.
        with temp.open('xb') as handle:
            for chunk in volume.read_file(PREFIX + 'results/' + key):
                size += len(chunk)
                g.require(size <= row['bytes'] and free()-len(chunk) >= BUFFER, 'Bounded actual download')
                handle.write(chunk); digest.update(chunk)
            handle.flush(); os.fsync(handle.fileno())
        g.require(size == row['bytes'] and digest.hexdigest() == row['sha256'], 'Checkpoint bytes mismatch')
        os.link(temp, path)
        temp.unlink()  # Remove only our verified temporary link; checkpoint remains.
        count += 1
    return {'downloaded_checkpoints': count, 'creates_acceptance': False}


def inspect_state(ck, initial, cfg, complete, history, expected):
    """CPU tensor/optimizer checks; no optimizer construction or data loading."""
    import torch
    from campaigns.elva_20261127.efficiency_runner import parameter_digest
    from fibroid.frozen_bn import is_bn_running_buffer_name
    epoch = expected['epoch']
    g.require(ck['config'] == cfg and ck['epoch'] == epoch and ck['next_epoch'] == epoch+1,
              'Checkpoint config/epoch provenance')
    g.require(ck['initialization_sha256'] == cfg['initialization_sha256'] == parameter_digest(initial),
              'Original W0 tensor binding')
    g.require(set(ck['model']) == set(initial), 'Model inventory')
    for key, ref in initial.items():
        v = ck['model'][key]
        g.require(torch.is_tensor(v) and v.shape == ref.shape and v.dtype == ref.dtype
                  and bool(torch.isfinite(v).all()), 'Finite matching tensor schema')
    digest = parameter_digest(ck['model'])
    g.require(digest == expected['checkpoint_model_sha256'], 'Actual audited model tensor digest')
    buffers = {k:v for k,v in initial.items() if is_bn_running_buffer_name(k)}
    g.require(set(ck['frozen_bn']) == set(buffers), 'Frozen BN inventory')
    for k,v in buffers.items():
        g.require(torch.equal(v, ck['model'][k]) and torch.equal(v, ck['frozen_bn'][k]), 'Frozen BN changed')
    stream = g.json_sha([]) if epoch == 0 else history[epoch-1]['stream_sha256']
    g.require(ck['data_stream'] == {'next_epoch': epoch+1, 'sha256': stream}, 'Resume stream binding')
    g.require({'torch', 'numpy', 'python'} <= set(ck['rng']), 'RNG provenance')
    params = [(k,v) for k,v in initial.items() if k not in buffers]
    opt = ck['optimizer']; groups = opt['param_groups']
    ids = [i for group in groups for i in group['params']]
    g.require(len(ids) == len(set(ids)) == len(params) and len(groups) == 1, 'Optimizer parameter identity')
    g.require(all(group['lr'] == cfg['lr'] and group['weight_decay'] == cfg['weight_decay']
                  for group in groups), 'Optimizer hyperparameters')
    if epoch == 0:
        g.require(not opt['state'] and digest == parameter_digest(initial), 'Eligible W0 checkpoint')
    else:
        g.require(set(opt['state']) == set(ids), 'Complete optimizer state')
        for i, (_, ref) in zip(ids, params):
            state = opt['state'][i]
            g.require(set(state) == {'step', 'exp_avg', 'exp_avg_sq'}, 'AdamW state schema')
            g.require(float(state['step']) == epoch*cfg['steps_per_epoch'], 'Actual optimizer update count')
            for k in ('exp_avg', 'exp_avg_sq'):
                v = state[k]
                g.require(torch.is_tensor(v) and v.shape == ref.shape and v.dtype == ref.dtype
                          and bool(torch.isfinite(v).all()), 'Finite matching optimizer tensor')
    g.require(ck['best_epoch'] <= epoch and ck['best_epoch'] <= complete['best_epoch'], 'Best cursor')
    return {'model_sha256': digest, 'epoch': epoch}


def inspect_files(output, app, ledger, inventory, *, w0_path=W0_PATH):
    import torch
    g.inspect(output, app, ledger, inventory)
    root = Path(output) / 'remote' / g.EXECUTION
    audit = g.read(root / 'NATIVE_AUDIT.json')
    g.require(g.sha(w0_path) == g.W0_FILE, 'Exact original W0 file before deserialization')
    initial = torch.load(w0_path, map_location='cpu', weights_only=False)['model']
    bindings = {}
    for item in audit['results']:
        arm = item['arm']; folder = root / 'results' / arm
        cfg = g.read(folder/'config.json'); history = g.read(folder/'history.json')
        for phase, name in (('best', 'best.pt'), ('final', 'last.pt')):
            key = arm+'/'+name; path = target(root, key)
            g.require(path.stat().st_size == inventory[key] <= SINGLE
                      and g.sha(path) == audit['artifact_inventory'][key], 'Audited checkpoint bytes before load')
            ck = torch.load(path, map_location='cpu', weights_only=False)
            row = inspect_state(ck, initial, cfg, item['complete'], history, item['results'][phase])
            bindings[key] = {'file_sha256': g.sha(path), **row}
    return {'status': 'actual_checkpoints_inspected_not_supervisor_acceptance',
            'execution': g.EXECUTION, 'audit_sha256': g.sha(root/'NATIVE_AUDIT.json'),
            'checkpoint_bindings': bindings, 'creates_acceptance': False}


def snapshots(output=OUT):
    """Only read existing app/volume; no new function or reservation."""
    root = output/'remote'/g.EXECUTION
    local_audit = g.sha(root/'NATIVE_AUDIT.json')  # Before any network while incomplete.
    import modal
    launch = g.read(output/(g.EXECUTION+'_launch.json'))
    apps = json.loads(subprocess.run([str(REPO/'.conda-env/bin/modal'),'app','list','--env','main','--json'],
        cwd=REPO, capture_output=True, text=True, check=True, timeout=45).stdout)
    app = [a for a in apps if a['app_id'] == launch['app_id']]
    g.require(len(app) == 1 and app[0]['state'] == 'stopped' and int(app[0]['tasks']) == 0, 'Exact stopped app')
    vol = modal.Volume.from_name('umd-fibroid-elva-runs', environment_name='main')
    def bounded(path, limit):
        data = bytearray()
        for chunk in vol.read_file(path):
            data.extend(chunk); g.require(len(data) <= limit, 'Bounded metadata')
        return bytes(data)
    g.require(hashlib.sha256(bounded(PREFIX+'NATIVE_AUDIT.json',20*1024**2)).hexdigest() == local_audit,
              'Remote audit changed')
    ledger = json.loads(bounded('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json',1024**2))
    inventory = {}
    for e in vol.listdir(PREFIX, recursive=True):
        path = '/'+str(e.path).lstrip('/')
        g.require(path.startswith(PREFIX) and Path(path).name != 'FAILED.json', 'Own non-failed output inventory')
        rel = path[len(PREFIX):]
        if rel.startswith('results/'): inventory[rel[len('results/'):]] = e.size
    return app[0], ledger, inventory, vol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    app, ledger, inventory, vol = snapshots()
    planned = plan(OUT, app, ledger, inventory, shutil.disk_usage(OUT).free)
    print(json.dumps(planned))
    if args.download: print(json.dumps(fetch(OUT, planned, vol)))
    if args.inspect: print(json.dumps(inspect_files(OUT, app, ledger, inventory)))


if __name__ == '__main__': main()
