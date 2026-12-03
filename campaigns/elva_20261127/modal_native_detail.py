"""One bounded native-detail production call. No launch on import."""
import json
import os
from pathlib import Path
import subprocess
import time
import modal
from campaigns.elva_20261127 import native_production_contract as c
from campaigns.elva_20261127 import budget_v2 as budget

REPO = Path(__file__).resolve().parents[2]
SOURCE = Path('/opt/elva'); ROOT = Path('/runs/elva_campaign_20261127')
LEDGER = Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
app = modal.App('umd-fibroid-elva-native-detail-v1', include_source=False)
data_vol = modal.Volume.from_name('umd-fibroid'); out_vol = modal.Volume.from_name('umd-fibroid-elva-runs')
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1', 'numpy==2.1.3', 'scipy==1.14.1', 'wandb==0.19.8', 'tqdm==4.67.1', 'pillow==11.0.0')
    .env({'ATEN_CPU_CAPABILITY': 'default', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
          'PYTHONPATH': '/opt/elva'}))
for f in sorted((REPO/'fibroid').glob('*.py')): image = image.add_local_file(f, str(SOURCE/'fibroid'/f.name))
for relative in c.FILES: image = image.add_local_file(REPO/relative, str(SOURCE/relative))


def save_ledger(ledger):
    budget.refresh(ledger)
    temp = LEDGER.with_suffix('.tmp'); temp.write_text(json.dumps(ledger, indent=2)); temp.replace(LEDGER)
    out_vol.commit()


@app.function(image=image, gpu='A10G', timeout=c.TIMEOUT, startup_timeout=c.STARTUP,
    cpu=(4,4), memory=(16384,16384), retries=0, max_containers=1, scaledown_window=2,
    include_source=False, secrets=[modal.Secret.from_name('wandb')],
    volumes={'/data': data_vol.with_mount_options(read_only=True), '/runs': out_vol})
def experiment(review_json: str):
    review = json.loads(review_json); q = c.q
    files = {f: q.patches.file_hash(SOURCE/f) for f in c.FILES}
    c.check_review(review, files); c.prior_check(ROOT, review)
    if q.p.source_digest() != q.TRAINING_SHA: raise RuntimeError('Frozen fibroid changed')
    dest = ROOT/c.NAME; ledger = json.loads(LEDGER.read_text())
    budget.preflight(ledger, c.JOB, c.RESERVE, dest.exists())
    ledger['reservations'].append({'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
        'timeout_s': c.TIMEOUT+c.STARTUP, 'created_unix': time.time(),
        'purpose': 'Two native views,12x291updates,full input/checkpoint audit; no test pixels'})
    save_ledger(ledger); start = time.monotonic(); status = 'failed'; process = None
    try:
        dest.mkdir(parents=True, exist_ok=False); (dest/'review.json').write_text(review_json)
        for relative in c.FILES:
            target = dest/'source'/relative; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((SOURCE/relative).read_bytes())
        out_vol.commit()
        env = dict(os.environ, PYTHONPATH='/opt/elva', ATEN_CPU_CAPABILITY='default',
                   WANDB_BASE_URL=q.p.BASE, WANDB_ENTITY=q.p.ENTITY, WANDB_PROJECT=q.p.PROJECT)
        process = subprocess.Popen(['python', '-m', 'campaigns.elva_20261127.native_production_worker',
                                    '--review', str(dest/'review.json')], env=env)
        last = time.monotonic()
        while process.poll() is None:
            if time.monotonic()-start > c.TIMEOUT-120: raise TimeoutError('Native production hard deadline; no retry')
            time.sleep(5)
            if time.monotonic()-last > 60: out_vol.commit(); last = time.monotonic()
        if process.returncode or not (dest/'NATIVE_AUDIT.json').is_file():
            raise RuntimeError(f'Native worker exited {process.returncode}; full audit required')
        if q.read(dest/'NATIVE_AUDIT.json')['status'] != 'native_artifacts_passed':
            raise RuntimeError('Native final audit rejected')
        status = 'complete'; return {'status': status, 'output': str(dest)}
    except BaseException as exc:
        if dest.is_dir(): q.p.atomic_write_json(dest/'FAILED.json', {'type': type(exc).__name__, 'error': str(exc)})
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=20)
            except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=15)
        out_vol.commit(); ledger = json.loads(LEDGER.read_text())
        reservation = next(r for r in ledger['reservations'] if r['job'] == c.JOB and r['open'])
        reservation.update(open=False, status=status, closed_unix=time.time())
        elapsed = time.monotonic()-start
        ledger['entries'].append({'job': c.JOB, 'estimated_usd': max(c.RESERVE, elapsed/3600*2+.5),
            'elapsed_s': elapsed, 'status': status, 'gpu': 'A10G', 'reserved_usd': c.RESERVE})
        save_ledger(ledger)


@app.local_entrypoint()
def launch(review_path: str):
    call = experiment.spawn(Path(review_path).read_text())
    print(json.dumps({'submitted': True, 'execution': c.NAME, 'function_call_id': call.object_id}), flush=True)
