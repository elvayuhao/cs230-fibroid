"""Single bounded LR-only diagnostic; historical jobs are immutable."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import modal

HERE=Path(__file__).resolve().parent
NAME='lr_diagnostic_v2'
JOB='20261129_'+NAME
TIMEOUT=5400
RESERVE=(TIMEOUT+300)/3600*2+.50
ROOT=Path('/runs/elva_campaign_20261127')
PARENT=ROOT/'paired_repair_v2'
LEDGER=Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
W0='/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'
app=modal.App('umd-fibroid-elva-lr-diagnostic-v2')
data_vol=modal.Volume.from_name('umd-fibroid')
out_vol=modal.Volume.from_name('umd-fibroid-elva-runs')
image=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1','numpy==2.1.3','scipy==1.14.1','wandb==0.19.8','tqdm==4.67.1','pillow==11.0.0')
    .env({'ATEN_CPU_CAPABILITY':'default','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
    .add_local_python_source('fibroid')
    .add_local_file(HERE/'budget_v2.py','/opt/elva/budget_v2.py')
    .add_local_file(HERE/'lr_runner_v2.py','/opt/elva/lr_runner_v2.py'))


def save_ledger(ledger):
    import sys
    sys.path.insert(0,'/opt/elva')
    from budget_v2 import refresh
    refresh(ledger)
    temp=LEDGER.with_suffix('.tmp');temp.write_text(json.dumps(ledger,indent=2));temp.replace(LEDGER)
    out_vol.commit()


@app.function(image=image,gpu='A10G',timeout=TIMEOUT,startup_timeout=300,
    cpu=(4,4),memory=(16384,16384),max_containers=1,scaledown_window=2,retries=0,
    secrets=[modal.Secret.from_name('wandb')],
    volumes={'/data':data_vol.with_mount_options(read_only=True),'/runs':out_vol})
def diagnostic(review_json:str):
    import sys
    sys.path.insert(0,'/opt/elva')
    from budget_v2 import preflight
    from fibroid.paired_continuation import source_digest
    review=json.loads(review_json);runner=Path('/opt/elva/lr_runner_v2.py')
    if (review.get('status')!='approved_lr_only_pilot' or review.get('execution')!=NAME
            or review.get('reservation_max_usd')!=RESERVE
            or review.get('training_source_sha256')!=source_digest()
            or review.get('runner_sha256')!=hashlib.sha256(runner.read_bytes()).hexdigest()
            or review.get('user_authorized_continuation') is not True
            or review.get('rates')!={'lr1e4':1e-4,'lr3e5':3e-5}
            or review.get('invocation')!='spawn' or not LEDGER.is_file()):
        raise RuntimeError('LR review/source/authority/existing-ledger gate failed')
    if hashlib.sha256(Path('/opt/elva/budget_v2.py').read_bytes()).hexdigest()!=review['execution_files'].get('campaigns/elva_20261127/budget_v2.py'):
        raise RuntimeError('Budget guard source binding changed')
    dest=ROOT/NAME;ledger=json.loads(LEDGER.read_text())
    preflight(ledger,JOB,RESERVE,dest.exists())
    ledger['reservations'].append({'job':JOB,'open':True,'reserved_usd':RESERVE,
        'timeout_s':TIMEOUT+300,'created_unix':time.time(),'purpose':'explicit two-control learning-rate diagnostic'})
    save_ledger(ledger)
    start=time.monotonic();status='failed';process=None
    try:
        dest.mkdir(parents=True,exist_ok=False)
        (dest/'review.json').write_text(review_json);(dest/'lr_runner_v2.py').write_bytes(runner.read_bytes())
        out_vol.commit()
        canonical=PARENT.resolve()
        for relative,sha in review['parent_files'].items():
            path=(canonical/relative).resolve()
            if not path.is_relative_to(canonical) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
                raise RuntimeError('Archived parent hash/path mismatch: '+relative)
        (dest/'parent_preflight.json').write_text(json.dumps({'status':'passed',
            'canonical_parent':str(canonical),'files_verified':len(review['parent_files'])}))
        out_vol.commit()
        env=dict(os.environ,ATEN_CPU_CAPABILITY='default',WANDB_BASE_URL='https://api.forge.coreweave.com',
                 WANDB_ENTITY='elvayu-stanford-university',WANDB_PROJECT='umd-fibroid')
        process=subprocess.Popen(['python',str(runner),'--parent',str(PARENT),'--out',str(dest/'results'),
            '--cache','/data/cache256','--w0',W0,'--review',str(dest/'review.json')],env=env)
        last_commit=time.monotonic()
        while process.poll() is None:
            if time.monotonic()-start>TIMEOUT-90:
                raise TimeoutError('LR diagnostic internal deadline; preserve state, no retry')
            time.sleep(5)
            if time.monotonic()-last_commit>45:out_vol.commit();last_commit=time.monotonic()
        if process.returncode or not (dest/'results/LR_COMPLETE.json').is_file():
            raise RuntimeError(f'LR runner exit {process.returncode}; no blind retry')
        status='complete';(dest/'LR_COMPLETE.json').write_text(json.dumps({'status':status,'execution':NAME}))
        return {'status':status,'output':str(dest)}
    except BaseException as exc:
        if dest.is_dir():(dest/'FAILED.json').write_text(json.dumps({'error':type(exc).__name__+': '+str(exc)}))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=15)
        out_vol.commit();ledger=json.loads(LEDGER.read_text())
        reservation=next(r for r in ledger['reservations'] if r['job']==JOB and r['open'])
        reservation.update(open=False,status=status,closed_unix=time.time())
        elapsed=time.monotonic()-start
        ledger['entries'].append({'job':JOB,'estimated_usd':max(RESERVE,elapsed/3600*2+.5),
            'elapsed_s':elapsed,'status':status,'gpu':'A10G','reserved_usd':RESERVE})
        save_ledger(ledger)


@app.local_entrypoint()
def launch(review_path:str):
    # Submit durably; do not wait on a synchronous remote call from this laptop.
    call=diagnostic.spawn(Path(review_path).read_text())
    print(json.dumps({'submitted':True,'execution':NAME,'function_call_id':call.object_id}),flush=True)
