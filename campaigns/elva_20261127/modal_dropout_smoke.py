"""Bounded, no-retry resource smoke. No job is submitted on import."""
import json
import os
from pathlib import Path
import subprocess
import time

import modal

from campaigns.elva_20261127 import dropout_smoke_contract as c

REPO = Path(__file__).resolve().parents[2]
ROOT = Path('/runs') / c.CAMPAIGN
LEDGER = Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
app = modal.App('umd-fibroid-elva-dropout-smoke-v1', include_source=False)
data_volume = modal.Volume.from_name('umd-fibroid')
output_volume = modal.Volume.from_name('umd-fibroid-elva-runs')
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1', 'numpy==2.1.3', 'scipy==1.14.1',
                 'wandb==0.19.8', 'tqdm==4.67.1', 'pillow==11.0.0')
    .env({'ATEN_CPU_CAPABILITY': 'default', 'OMP_NUM_THREADS': '4',
          'MKL_NUM_THREADS': '4', 'PYTHONPATH': '/opt/elva'}))
for file in sorted((REPO / 'fibroid').glob('*.py')):
    image = image.add_local_file(file, str(c.SOURCE / 'fibroid' / file.name))
for relative in c.FILES:
    image = image.add_local_file(REPO / relative, str(c.SOURCE / relative))


def save_ledger(ledger):
    c.budget_v2.refresh(ledger)
    temporary = LEDGER.with_suffix('.tmp')
    temporary.write_text(json.dumps(ledger, indent=2, allow_nan=False))
    temporary.replace(LEDGER)
    output_volume.commit()


@app.function(image=image, gpu='A10G', timeout=c.TIMEOUT, startup_timeout=c.STARTUP,
    cpu=(4, 4), memory=(16384, 16384), retries=0, max_containers=1,
    scaledown_window=2, include_source=False,
    volumes={'/data': data_volume.with_mount_options(read_only=True), '/runs': output_volume})
def profile(review_json: str, expected_review_sha256: str):
    # No W&B secret is mounted and no SDK/API upload is part of this smoke.
    import hashlib
    c.require(hashlib.sha256(review_json.encode()).hexdigest() == expected_review_sha256,
              'Immutable requested review hash mismatch')
    review = json.loads(review_json)
    c.verify_source_files(c.SOURCE, review)
    c.check_prior(ROOT.resolve(strict=True))
    dest = ROOT / c.NAME
    ledger = json.loads(LEDGER.read_text())
    c.budget_v2.preflight(ledger, c.JOB, c.RESERVE, dest.exists() or dest.is_symlink())
    ledger['reservations'].append({'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
        'timeout_s': c.TIMEOUT + c.STARTUP, 'created_unix': time.time(),
        'purpose': 'Bounded Dropout resource measurement only; 8updates/arm; no efficacy'})
    save_ledger(ledger)
    started = time.monotonic()
    process = None
    status = 'failed'
    owned = False
    try:
        dest.mkdir(parents=True, exist_ok=False)
        owned = True
        (dest / 'review.json').write_text(review_json)
        for relative in c.FILES:
            target = dest / 'source' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((c.SOURCE / relative).read_bytes())
        output_volume.commit()
        env = dict(os.environ, PYTHONPATH='/opt/elva', ATEN_CPU_CAPABILITY='default')
        process = subprocess.Popen(['python', '-m', 'campaigns.elva_20261127.dropout_smoke_worker',
            '--review', str(dest / 'review.json'), '--expected-review-sha256', expected_review_sha256], env=env)
        last = time.monotonic()
        while process.poll() is None:
            if time.monotonic() - started > c.TIMEOUT - 120:
                raise TimeoutError('Bounded smoke deadline reached; no automatic retry')
            time.sleep(2)
            if time.monotonic() - last > 30:
                output_volume.commit()
                last = time.monotonic()
        report = dest / 'SMOKE_COMPLETE.json'
        c.require(process.returncode == 0 and report.is_file(), 'Resource worker did not complete')
        result = json.loads(report.read_text())
        c.require(result.get('status') == 'dropout_resource_smoke_complete_pending_independent_review'
                  and result.get('execution') == c.NAME
                  and result.get('smoke_weights_reused') is False,
                  'Resource evidence identity mismatch')
        status = 'complete_pending_independent_review'
        return {'status': status, 'output': str(dest), 'launch_approval': False}
    except BaseException as exc:
        if owned and dest.is_dir():
            failure = {'type': type(exc).__name__, 'error': str(exc)}
            c.p.atomic_write_json(dest / 'WRAPPER_FAILED.json', failure)
            # Keep the worker's original failure evidence when it exists.
            if not (dest / 'FAILED.json').exists():
                c.p.atomic_write_json(dest / 'FAILED.json', failure)
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)
        output_volume.commit()
        ledger = json.loads(LEDGER.read_text())
        c.check_open_reservation(ledger)
        reservation = next(r for r in ledger['reservations'] if r.get('open'))
        reservation.update(open=False, status=status, closed_unix=time.time())
        elapsed = time.monotonic() - started
        ledger['entries'].append({'job': c.JOB, 'estimated_usd': max(c.RESERVE, elapsed / 3600 * 2 + .5),
            'elapsed_s': elapsed, 'status': status, 'gpu': 'A10G', 'reserved_usd': c.RESERVE})
        save_ledger(ledger)


@app.local_entrypoint()
def launch(review_path: str, expected_review_sha256: str):
    call = profile.spawn(Path(review_path).read_text(), expected_review_sha256)
    print(json.dumps({'submitted': True, 'execution': c.NAME,
                      'function_call_id': call.object_id}), flush=True)
