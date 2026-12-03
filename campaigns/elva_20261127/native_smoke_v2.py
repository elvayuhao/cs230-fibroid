"""Reviewed-repair candidate: explicit source files, NO implicit package mount.

The failed v1 source/review/archive remain unchanged. This new identity requires
its own full test report, review, immutable archive and fresh budget/app gates.
No launch approval is implied by implementing this file.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import modal
import numpy as np
import torch

from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_resource_smoke as base
from campaigns.elva_20261127 import native_launch_contract as old_contract
from campaigns.elva_20261127 import native_store as s
from campaigns.elva_20261127 import budget_v2 as budget

NAME='native_smoke_v2';JOB='20261130_'+NAME
TIMEOUT=old_contract.TIMEOUT;STARTUP=old_contract.STARTUP;RESERVE=old_contract.RESERVE
RELATIVE='campaigns/elva_20261127/native_smoke_v2.py'
FILES=old_contract.FILES+(RELATIVE,'campaigns/elva_20261127/launch_native_smoke_v2.py')
REPO=Path(__file__).resolve().parents[2]
ROOT=Path('/runs/elva_campaign_20261127')
SOURCE=Path('/opt/elva')
LEDGER=Path('/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')
W0=Path('/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt')


def check_review(review,files,*,tests=None,junit_sha=None):
    if (review.get('execution')!=NAME or review.get('source_files')!=files or set(files)!=set(FILES)
            or review.get('include_source') is not False or review.get('repair_of')!='native_smoke_v1'
            or not isinstance(review.get('prior_failure_sha256'),str) or len(review['prior_failure_sha256'])!=64):
        raise ValueError('Explicit v2 packaging repair review required')
    # Inherit every original scientific/resource/test guard, without editing v1
    # or relaxing its inventory. Additional v2 source is checked separately.
    prior_files={f:files[f] for f in old_contract.FILES}
    prior_view={**review,'execution':base.NAME,'source_files':prior_files}
    old_contract.check_review(prior_view,prior_files,tests=tests,junit_sha=junit_sha)
    for name in FILES:
        if len(files[name])!=64 or any(c not in '0123456789abcdef' for c in files[name]):
            raise ValueError('v2 repair source hash invalid')


def worker(review_path):
    """Same data/profile math as v1; only exclusive output identity changes."""
    review=q.read(review_path)
    files={f:q.patches.file_hash(SOURCE/f) for f in FILES};check_review(review,files)
    if q.p.source_digest()!=q.TRAINING_SHA:raise RuntimeError('Frozen training source changed')
    old_contract.check_prior(ROOT,review)
    split_path=ROOT/old_contract.REQUIRED[0]
    split=q.read(split_path);q.p.validate_split(split,(204,36,60))
    initial=q.load_initial(W0);dest=ROOT/NAME;cache=dest/'cache';out=dest/'results'
    if out.exists() or cache.exists():raise RuntimeError('No repeated v2 smoke/cache identity')
    out.mkdir(parents=True,exist_ok=False)
    try:
        start=time.monotonic()
        manifest=s.build_cache('/data/UMD',cache,split,allowed_output=ROOT,max_array_bytes=base.MAX_CACHE_BYTES)
        cache_seconds=time.monotonic()-start;q.manifest_check(manifest,split)
        train=s.NativeStore(cache,split['train'],role='train');val=s.NativeStore(cache,split['validation'],role='validation')
        metadata,cutoff=train.training_metadata();census=base.workload(manifest)
        q.p.atomic_write_json(out/'WORKLOAD.json',census)
        if census['validation_probability_bytes']>base.MAX_PROBABILITY_BYTES:raise MemoryError('Native validation RAM bound')
        timings=base.profile(train,val,metadata,cutoff,initial,census,out/'profile',device='cuda')
        train.verify_all();val.verify_all();raw=s.verify_sources('/data/UMD',manifest)
        q.verify_source_files(SOURCE,files)
        report={'status':'native_resource_smoke_complete','execution':NAME,
            'cache_manifest_sha256':q.patches.file_hash(cache/'MANIFEST.json'),
            'w0_file_sha256':q.p.W0_EXPECTED_SHA256,'review_sha256':q.patches.file_hash(review_path),
            'source_files_sha256':q.p.json_sha(files),'split_sha256':q.p.json_sha(split),
            'test_pixels_loaded':0,'raw_source_check':raw,'processed_array_bytes':manifest['array_bytes'],
            'canonical_cache':str(cache.resolve()),'cache_preparation_seconds':cache_seconds,
            'workload':census,'timing':timings,'estimate':base.estimate_bound(timings,census),
            'environment':q.p.numerical_environment(),'gpu_name':torch.cuda.get_device_name(),
            'small_voxel_cutoff_training_only':cutoff,'geometry_caution':s.GEOMETRY_CAUTION,
            'purpose':'Resource feasibility only; never reuse these smoke weights in production.'}
        q.p.atomic_write_json(out/'SMOKE_COMPLETE.json',report)
    except BaseException as exc:
        q.p.atomic_write_json(out/'FAILED.json',{'type':type(exc).__name__,'error':str(exc)})
        raise


# Explicit allowlist means no run_outputs/, local MRI, launch.json or changing
# logs can become source. This setting is scoped to THIS app, not global security.
app=modal.App('umd-fibroid-elva-native-resource-smoke-v2',include_source=False)
data_vol=modal.Volume.from_name('umd-fibroid');out_vol=modal.Volume.from_name('umd-fibroid-elva-runs')
image=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1','numpy==2.1.3','scipy==1.14.1','wandb==0.19.8','tqdm==4.67.1','pillow==11.0.0')
    .env({'ATEN_CPU_CAPABILITY':'default','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONPATH':'/opt/elva'})
    .add_local_python_source('fibroid'))
for relative in FILES:image=image.add_local_file(REPO/relative,str(SOURCE/relative))


def save_ledger(ledger):
    budget.refresh(ledger)
    temp=LEDGER.with_suffix('.tmp');temp.write_text(json.dumps(ledger,indent=2));temp.replace(LEDGER);out_vol.commit()


@app.function(image=image,gpu='A10G',timeout=TIMEOUT,startup_timeout=STARTUP,cpu=(4,4),
    memory=(16384,16384),max_containers=1,scaledown_window=2,retries=0,include_source=False,
    volumes={'/data':data_vol.with_mount_options(read_only=True),'/runs':out_vol})
def experiment(review_json:str):
    review=json.loads(review_json);files={f:q.patches.file_hash(SOURCE/f) for f in FILES}
    check_review(review,files);old_contract.check_prior(ROOT,review)
    if q.p.source_digest()!=q.TRAINING_SHA:raise RuntimeError('Native v2 frozen source changed')
    dest=ROOT/NAME;ledger=json.loads(LEDGER.read_text());budget.preflight(ledger,JOB,RESERVE,dest.exists())
    ledger['reservations'].append({'job':JOB,'open':True,'reserved_usd':RESERVE,'timeout_s':TIMEOUT+STARTUP,
        'created_unix':time.time(),'purpose':'v2 explicit-package repair;240case audit and bounded resource smoke only'})
    save_ledger(ledger);start=time.monotonic();status='failed';process=None
    try:
        dest.mkdir(parents=True,exist_ok=False);(dest/'review.json').write_text(review_json)
        for relative in FILES:
            target=dest/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((SOURCE/relative).read_bytes())
        out_vol.commit()
        process=subprocess.Popen(['python','-m','campaigns.elva_20261127.native_smoke_v2',
            '--worker-review',str(dest/'review.json')],env=dict(os.environ,PYTHONPATH='/opt/elva',ATEN_CPU_CAPABILITY='default'))
        last=time.monotonic()
        while process.poll() is None:
            if time.monotonic()-start>TIMEOUT-90:raise TimeoutError('Native v2 smoke deadline; no retry')
            time.sleep(5)
            if time.monotonic()-last>45:out_vol.commit();last=time.monotonic()
        if process.returncode or not (dest/'results/SMOKE_COMPLETE.json').is_file():
            raise RuntimeError(f'Native v2 smoke exited {process.returncode}')
        status='complete';return {'status':status,'output':str(dest)}
    except BaseException as exc:
        if dest.is_dir():(dest/'FAILED.json').write_text(json.dumps({'type':type(exc).__name__,'error':str(exc)}))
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


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker-review',required=True);args=parser.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    q.p.require_pinned_remote_cpu()
    if not torch.cuda.is_available():raise RuntimeError('Reviewed CUDA smoke required')
    worker(args.worker_review)
