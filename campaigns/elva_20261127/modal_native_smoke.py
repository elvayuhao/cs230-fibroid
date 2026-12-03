"""ONE reviewed 30-minute real-data smoke. No full native training or retry."""
import json
import os
from pathlib import Path
import subprocess
import time
import modal

from campaigns.elva_20261127 import native_launch_contract as contract

REPO=Path(__file__).resolve().parents[2]
ROOT=Path('/runs/elva_campaign_20261127')
LEDGER=Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
W0=Path('/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt')
SOURCE=Path('/opt/elva')
app=modal.App('umd-fibroid-elva-native-resource-smoke-v1')
data_vol=modal.Volume.from_name('umd-fibroid')
out_vol=modal.Volume.from_name('umd-fibroid-elva-runs')
image=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1','numpy==2.1.3','scipy==1.14.1','wandb==0.19.8','tqdm==4.67.1','pillow==11.0.0')
    .env({'ATEN_CPU_CAPABILITY':'default','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONPATH':'/opt/elva'})
    .add_local_python_source('fibroid'))
for relative in contract.FILES:
    image=image.add_local_file(REPO/relative,str(SOURCE/relative))


def save_ledger(ledger):
    from campaigns.elva_20261127.budget_v2 import refresh
    refresh(ledger)
    temp=LEDGER.with_suffix('.tmp');temp.write_text(json.dumps(ledger,indent=2));temp.replace(LEDGER)
    out_vol.commit()


@app.function(image=image,gpu='A10G',timeout=contract.TIMEOUT,startup_timeout=contract.STARTUP,
    cpu=(4,4),memory=(16384,16384),max_containers=1,scaledown_window=2,retries=0,
    volumes={'/data':data_vol.with_mount_options(read_only=True),'/runs':out_vol})
def experiment(review_json:str):
    from campaigns.elva_20261127 import native_pipeline as q
    from campaigns.elva_20261127.budget_v2 import preflight
    review=json.loads(review_json)
    files={relative:q.patches.file_hash(SOURCE/relative) for relative in contract.FILES}
    contract.check_review(review,files);contract.check_prior(ROOT,review)
    if q.p.source_digest()!=q.TRAINING_SHA:raise RuntimeError('Native smoke frozen training digest mismatch')
    dest=ROOT/contract.smoke.NAME
    ledger=json.loads(LEDGER.read_text());preflight(ledger,contract.JOB,contract.RESERVE,dest.exists())
    ledger['reservations'].append({'job':contract.JOB,'open':True,'reserved_usd':contract.RESERVE,
        'timeout_s':contract.TIMEOUT+contract.STARTUP,'created_unix':time.time(),
        'purpose':'Native240TRAIN/validation raw audit/cache +8real optimizer updates/view +3geometry-selected inference workloads; no efficacy claim'})
    save_ledger(ledger);start=time.monotonic();status='failed';process=None
    try:
        dest.mkdir(parents=True,exist_ok=False);(dest/'review.json').write_text(review_json)
        for relative in contract.FILES:
            target=dest/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((SOURCE/relative).read_bytes())
        out_vol.commit()
        env=dict(os.environ,PYTHONPATH='/opt/elva',ATEN_CPU_CAPABILITY='default')
        command=['python','-m','campaigns.elva_20261127.native_resource_smoke',
                 '--raw-root','/data/UMD','--cache',str(dest/'cache'),'--own-root',str(ROOT),
                 '--out',str(dest/'results'),'--split',str(ROOT/contract.REQUIRED[0]),
                 '--w0',str(W0),'--review',str(dest/'review.json'),'--source-root',str(SOURCE)]
        process=subprocess.Popen(command,env=env);last=time.monotonic()
        while process.poll() is None:
            if time.monotonic()-start>contract.TIMEOUT-90:raise TimeoutError('Bounded native smoke deadline; no retry')
            time.sleep(5)
            if time.monotonic()-last>45:out_vol.commit();last=time.monotonic()
        if process.returncode or not (dest/'results/SMOKE_COMPLETE.json').is_file():
            raise RuntimeError(f'Native smoke exited {process.returncode}; evidence preserved')
        status='complete'
        return {'status':status,'output':str(dest),'note':'Inspect measured resources before a separate training review'}
    except BaseException as exc:
        if dest.is_dir():(dest/'FAILED.json').write_text(json.dumps({'type':type(exc).__name__,'error':str(exc)}))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=15)
        out_vol.commit();ledger=json.loads(LEDGER.read_text())
        reservation=next(r for r in ledger['reservations'] if r['job']==contract.JOB and r['open'])
        reservation.update(open=False,status=status,closed_unix=time.time());elapsed=time.monotonic()-start
        ledger['entries'].append({'job':contract.JOB,'estimated_usd':max(contract.RESERVE,elapsed/3600*2+.5),
            'elapsed_s':elapsed,'status':status,'gpu':'A10G','reserved_usd':contract.RESERVE})
        save_ledger(ledger)


@app.local_entrypoint()
def launch(review_path:str):
    call=experiment.spawn(Path(review_path).read_text())
    print(json.dumps({'submitted':True,'execution':contract.smoke.NAME,'function_call_id':call.object_id}),flush=True)
