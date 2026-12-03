"""Read-only own-volume smoke metadata retrieval. Never starts a paid function."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parent / 'run_outputs'
PREFIX = '/elva_campaign_20261127/dropout_smoke_v1/'
LEDGER = '/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
LIMIT = 10 * 1024 ** 2
FLOOR = 5 * 1024 ** 3
FILES = frozenset({
    'review.json', 'WORKER_STARTED.json', 'FAILED.json', 'WRAPPER_FAILED.json',
    'SMOKE_COMPLETE.json', 'profile/FAILED.json', 'profile/KERNEL_PROFILE.json',
    *[f'profile/{arm}/{name}' for arm in ('control', 'ordinary_dropout')
      for name in ('PROFILE.json', 'smoke_streams.json', 'production_config_reference.json',
                   'qualitative_final.json', 'FAILED.json')],
})


def allowed(relative):
    return (isinstance(relative, str) and relative in FILES
            and str(PurePosixPath(relative)) == relative)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def bounded_read(volume, remote, remaining):
    chunks = []
    total = 0
    for block in volume.read_file(remote):
        total += len(block)
        require(total <= remaining, 'Actual metadata exceeds protected limit')
        chunks.append(block)
    data = b''.join(chunks)
    json.loads(data)
    return data


def safe_save(root, relative, data):
    path = root / relative
    require(not root.is_symlink(), 'Local destination symlink refused')
    require(not path.is_symlink(), 'Local file symlink refused')
    require(all(not p.is_symlink() for p in path.parents), 'Local parent symlink refused')
    if path.exists():
        require(path.read_bytes() == data, 'Immutable smoke evidence changed; preserve old file')
        return
    require(shutil.disk_usage(root).free - len(data) >= FLOOR, 'Retain5GiB local buffer')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def sync(volume, output_root=ROOT):
    output_root = Path(output_root)
    require(output_root.is_dir() and not output_root.is_symlink(), 'Existing own output root required')
    selected = {}
    for entry in volume.listdir(PREFIX, recursive=True):
        remote = '/' + str(entry.path).lstrip('/')
        require(remote.startswith(PREFIX), 'Remote path escaped own output identity')
        relative = remote[len(PREFIX):]
        if allowed(relative):
            require(relative not in selected, 'Duplicate remote metadata identity')
            require(type(entry.size) is int and entry.size >= 0, 'Invalid metadata size')
            selected[relative] = entry.size
    requested = sum(selected.values())
    require(requested <= LIMIT, 'Listed metadata exceeds10MiB')
    require(shutil.disk_usage(output_root).free - requested - LIMIT >= FLOOR,
            'Retain5GiB buffer including bounded ledger/read allowance')
    destination = output_root / 'remote/dropout_smoke_v1'
    require(not destination.is_symlink(), 'Destination symlink refused')
    require(all(not p.is_symlink() for p in destination.parents), 'Parent symlink refused')
    destination.mkdir(parents=True, exist_ok=True)
    total = 0
    for relative, size in sorted(selected.items()):
        data = bounded_read(volume, PREFIX + relative, LIMIT - total)
        total += len(data)
        require(len(data) == size, 'Immutable smoke metadata changed during retrieval')
        safe_save(destination, relative, data)
    ledger_bytes = bounded_read(volume, LEDGER, LIMIT - total)
    ledger = json.loads(ledger_bytes)
    digest = hashlib.sha256(ledger_bytes).hexdigest()
    safe_save(output_root, f'dropout_smoke_ledger_{digest}.json', ledger_bytes)
    summary = {
        'files': len(selected), 'bytes': total, 'ledger_sha256': digest,
        'settled': ledger['estimated_spent_usd'], 'reserved': ledger['reserved_usd'],
        'operating_available': ledger['remaining_operating_usd'],
        'worker_started': 'WORKER_STARTED.json' in selected,
        'completed_arms': [arm for arm in ('control', 'ordinary_dropout')
                           if f'profile/{arm}/PROFILE.json' in selected],
        'smoke_complete_pending_review': 'SMOKE_COMPLETE.json' in selected,
        'failure_present': any(PurePosixPath(p).name in ('FAILED.json', 'WRAPPER_FAILED.json')
                               for p in selected),
        'resource_acceptance': False, 'paid_calls': 0,
    }
    return summary


def main():
    import modal
    volume = modal.Volume.from_name('umd-fibroid-elva-runs', environment_name='main')
    print(json.dumps(sync(volume)))


if __name__ == '__main__':
    main()
