"""Prepared bounded job. NOT authorized by source presence: reviewed launch only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import modal

HERE=Path(__file__).resolve().parent
NAME='efficiency_random_v1';JOB='20261130_'+NAME;TIMEOUT=7200
RESERVE=(TIMEOUT+300)/3600*2+.5
ROOT=Path('/runs/elva_campaign_20261127');LEDGER=Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
app=modal.App('umd-fibroid-elva-efficiency-random-v1')
data_vol=modal.Volume.from_name('umd-fibroid');out_vol=modal.Volume.from_name('umd-fibroid-elva-runs')
image=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1','numpy==2.1.3','scipy==1.14.1','wandb==0.19.8','tqdm==4.67.1','pillow==11.0.0')
    .env({'ATEN_CPU_CAPABILITY':'default','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
    .add_local_python_source('fibroid')
    .add_local_file(HERE/'budget_v2.py','/opt/elva/budget_v2.py')
    .add_local_file(HERE/'native_patches.py','/opt/elva/native_patches.py')
    .add_local_file(HERE/'efficiency_runner.py','/opt/elva/efficiency_runner.py'))


def save_ledger(ledger):
    import sys
    sys.path.insert(0,'/opt/elva')
    from budget_v2 import refresh
    refresh(ledger)
    temp=LEDGER.with_suffix('.tmp');temp.write_text(json.dumps(ledger,indent=2));temp.replace(LEDGER);out_vol.commit()


@app.function(image=image,gpu='A10G',timeout=TIMEOUT,startup_timeout=300,cpu=(4,4),
    memory=(16384,16384),max_containers=1,scaledown_window=2,retries=0,
    secrets=[modal.Secret.from_name('wandb')],volumes={'/data':data_vol.with_mount_options(read_only=True),'/runs':out_vol})
def experiment(review_json:str):
    import sys
    sys.path.insert(0,'/opt/elva')
    from budget_v2 import preflight
    from fibroid.paired_continuation import source_digest
    review=json.loads(review_json)
    if (review.get('status')!='approved_random_initialization_label_budget_pilot'
            or review.get('execution')!=NAME or review.get('invocation')!='spawn'
            or review.get('reservation_max_usd')!=RESERVE
            or review.get('training_source_sha256')!=source_digest()
            or review.get('pretrained') is not False or review.get('test_pixels_loaded')!=0
            or review.get('user_authorized_continuation') is not True
            or review.get('label_counts')!=[21,51,102,204]
            or set(review.get('required_evidence',{}))!={'paired_repair_v2/results/split_ids.json',
                'paired_repair_v2/results/cache_inventory.json','lr_diagnostic_v2/LR_AUDIT.json','lr_diagnostic_v2/LR_COMPLETE.json'}
            or set(review.get('runner_files',{}))!={'efficiency_runner.py','native_patches.py','budget_v2.py'}):
        raise RuntimeError('Reviewed source/protocol/authority required')
    for name,sha in review['runner_files'].items():
        if hashlib.sha256((Path('/opt/elva')/name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('Runner helper hash mismatch')
    for relative,sha in review['required_evidence'].items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise RuntimeError('Prior evidence hash/path mismatch')
    audit=json.loads((ROOT/'lr_diagnostic_v2/LR_AUDIT.json').read_text())
    if audit.get('status')!='lr_artifacts_passed':raise RuntimeError('Preceding LR audit not accepted')
    dest=ROOT/NAME;ledger=json.loads(LEDGER.read_text());preflight(ledger,JOB,RESERVE,dest.exists())
    ledger['reservations'].append({'job':JOB,'open':True,'reserved_usd':RESERVE,'timeout_s':TIMEOUT+300,
        'created_unix':time.time(),'purpose':'four nested label budgets, random init, validation only'})
    save_ledger(ledger);start=time.monotonic();status='failed';process=None
    try:
        dest.mkdir(parents=True,exist_ok=False);(dest/'review.json').write_text(review_json)
        for name in review['runner_files']:(dest/name).write_bytes((Path('/opt/elva')/name).read_bytes())
        out_vol.commit()
        env=dict(os.environ,ATEN_CPU_CAPABILITY='default',WANDB_BASE_URL='https://api.forge.coreweave.com',
            WANDB_ENTITY='elvayu-stanford-university',WANDB_PROJECT='umd-fibroid')
        parent=ROOT/'paired_repair_v2/results'
        process=subprocess.Popen(['python','/opt/elva/efficiency_runner.py','--out',str(dest/'results'),
            '--cache','/data/cache256','--split',str(parent/'split_ids.json'),
            '--inventory',str(parent/'cache_inventory.json')],env=env)
        last=time.monotonic()
        while process.poll() is None:
            if time.monotonic()-start>TIMEOUT-90:raise TimeoutError('Internal deadline; preserve, no retry')
            time.sleep(5)
            if time.monotonic()-last>45:out_vol.commit();last=time.monotonic()
        if process.returncode or not (dest/'results/EFFICIENCY_COMPLETE.json').is_file():
            raise RuntimeError(f'Efficiency runner exited {process.returncode}')
        status='complete';(dest/'EFFICIENCY_COMPLETE.json').write_text(json.dumps({'status':status,'execution':NAME}))
        return {'status':status,'output':str(dest)}
    except BaseException as exc:
        if dest.is_dir():(dest/'FAILED.json').write_text(json.dumps({'error':f'{type(exc).__name__}: {exc}'}))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=15)
        out_vol.commit();ledger=json.loads(LEDGER.read_text())
        reservation=next(r for r in ledger['reservations'] if r['job']==JOB and r['open'])
        reservation.update(open=False,status=status,closed_unix=time.time());elapsed=time.monotonic()-start
        ledger['entries'].append({'job':JOB,'estimated_usd':max(RESERVE,elapsed/3600*2+.5),
            'elapsed_s':elapsed,'status':status,'gpu':'A10G','reserved_usd':RESERVE})
        save_ledger(ledger)


@app.local_entrypoint()
def launch(review_path:str):
    call=experiment.spawn(Path(review_path).read_text())
    print(json.dumps({'submitted':True,'execution':NAME,'function_call_id':call.object_id}),flush=True)
