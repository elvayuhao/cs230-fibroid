"""Bounded explicit recovery in Elva's output volume; never retry old identity."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import modal

HERE=Path(__file__).resolve().parent
NAME='rsc_recovery_v2'
JOB='20261129_'+NAME
TIMEOUT=5400
RESERVE=(TIMEOUT+300)/3600*2+.50
ROOT=Path('/runs/elva_campaign_20261127')
PARENT=ROOT/'paired_repair_v2'
LEDGER=Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
W0='/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'
app=modal.App('umd-fibroid-elva-rsc-recovery-v2')
data_vol=modal.Volume.from_name('umd-fibroid')
out_vol=modal.Volume.from_name('umd-fibroid-elva-runs')
image=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1','numpy==2.1.3','scipy==1.14.1','wandb==0.19.8','tqdm==4.67.1','pillow==11.0.0')
    .env({'ATEN_CPU_CAPABILITY':'default','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
    .add_local_python_source('fibroid')
    .add_local_file(HERE/'recovery_runner.py','/opt/elva/recovery_runner.py'))


def save_ledger(ledger):
    ledger['estimated_spent_usd']=sum(e['estimated_usd'] for e in ledger['entries'])
    ledger['reserved_usd']=sum(r['reserved_usd'] for r in ledger['reservations'] if r.get('open'))
    ledger['remaining_operating_usd']=40-ledger['estimated_spent_usd']-ledger['reserved_usd']
    temp=LEDGER.with_suffix('.tmp');temp.write_text(json.dumps(ledger,indent=2));temp.replace(LEDGER)
    out_vol.commit()


def verify_bound_files(parent,expected):
    canonical=Path(parent).resolve()
    if not expected:raise RuntimeError('Missing parent bindings')
    for relative,sha in expected.items():
        path=(canonical/relative).resolve()
        if not path.is_relative_to(canonical):
            raise RuntimeError(f'Parent path escaped canonical root: {relative}')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f'Parent content digest mismatch: {relative}')
    return {'requested_parent':str(parent),'canonical_parent':str(canonical),'files_verified':len(expected)}


@app.function(image=image,gpu='A10G',timeout=TIMEOUT,startup_timeout=300,
    cpu=(4,4),memory=(16384,16384),max_containers=1,scaledown_window=2,retries=0,
    secrets=[modal.Secret.from_name('wandb')],volumes={'/data':data_vol.with_mount_options(read_only=True),'/runs':out_vol})
def recover(review_json:str):
    from fibroid.continuation_budget import preflight
    from fibroid.paired_continuation import source_digest
    review=json.loads(review_json)
    runner=Path('/opt/elva/recovery_runner.py')
    if (review.get('status')!='approved_explicit_two_arm_recovery'
            or review.get('execution')!=NAME or review.get('reservation_max_usd')!=RESERVE
            or review.get('training_source_sha256')!=source_digest()
            or review.get('runner_sha256')!=hashlib.sha256(runner.read_bytes()).hexdigest()
            or review.get('user_authorized_restart') is not True or not LEDGER.is_file()):
        raise RuntimeError('Recovery review/source/authority/existing-ledger gate failed')
    dest=ROOT/NAME;ledger=json.loads(LEDGER.read_text())
    preflight(ledger,JOB,RESERVE,dest.exists())
    ledger['reservations'].append({'job':JOB,'open':True,'reserved_usd':RESERVE,
        'timeout_s':TIMEOUT+300,'created_unix':time.time(),'purpose':'explicit restart of two unfinished RSC arms only'})
    save_ledger(ledger)
    start=time.monotonic();status='failed';process=None
    try:
        dest.mkdir(parents=True,exist_ok=False)
        (dest/'review.json').write_text(review_json)
        (dest/'recovery_runner.py').write_bytes(runner.read_bytes())
        out_vol.commit()
        # Canonicalize BOTH sides: Modal mounts may resolve through another path.
        # Never relax content hashes; preflight failures are now in the reserved scope.
        proof=verify_bound_files(PARENT,review['parent_files'])
        (dest/'parent_preflight.json').write_text(json.dumps(proof,indent=2))
        print(json.dumps({'parent_preflight':proof}),flush=True)
        out_vol.commit()
        env=dict(os.environ,ATEN_CPU_CAPABILITY='default',WANDB_BASE_URL='https://api.forge.coreweave.com',
                 WANDB_ENTITY='elvayu-stanford-university',WANDB_PROJECT='umd-fibroid')
        process=subprocess.Popen(['python',str(runner),'--parent',str(PARENT),'--out',str(dest/'results'),
            '--cache','/data/cache256','--w0',W0,'--review',str(dest/'review.json')],env=env)
        last_commit=time.monotonic()
        while process.poll() is None:
            if time.monotonic()-start>TIMEOUT-90:
                raise TimeoutError('Recovery internal deadline; preserve state, no retry')
            time.sleep(5)
            if time.monotonic()-last_commit>45:
                out_vol.commit();last_commit=time.monotonic()
        if process.returncode or not (dest/'results/RECOVERY_COMPLETE.json').is_file():
            raise RuntimeError(f'Recovery runner exit {process.returncode}; no blind retry')
        status='complete'
        (dest/'RECOVERY_COMPLETE.json').write_text(json.dumps({'status':status,'execution':NAME}))
        return {'status':status,'output':str(dest)}
    except BaseException as exc:
        if dest.is_dir():(dest/'FAILED.json').write_text(json.dumps({'error':type(exc).__name__+': '+str(exc)}))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=15)
        out_vol.commit()
        ledger=json.loads(LEDGER.read_text())
        reservation=next(r for r in ledger['reservations'] if r['job']==JOB and r['open'])
        reservation.update(open=False,status=status,closed_unix=time.time())
        elapsed=time.monotonic()-start
        ledger['entries'].append({'job':JOB,'estimated_usd':max(RESERVE,elapsed/3600*2+.5),
            'elapsed_s':elapsed,'status':status,'gpu':'A10G','reserved_usd':RESERVE})
        save_ledger(ledger)


@app.local_entrypoint()
def launch(review_path:str):
    print(json.dumps(recover.remote(Path(review_path).read_text())),flush=True)
