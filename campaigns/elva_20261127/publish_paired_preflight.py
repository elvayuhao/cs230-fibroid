"""Publish CPU-only repair evidence to own W&B; no images or model training."""
import hashlib
import json
import os
from pathlib import Path
import sys

import wandb

REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from fibroid.experiment import atomic_write_json, file_sha256

ROOT=Path(__file__).resolve().parent/'run_outputs/paired_preflight'
ENTITY='elvayu-stanford-university';PROJECT='umd-fibroid'


def main():
    report=json.loads((ROOT/'PAIRED_STREAM_PREFLIGHT.json').read_text())
    remote=json.loads((ROOT/'remote_fixture.json').read_text())
    fixture=json.loads(remote['stdout'])
    if (report['status']!='local_cpu_pairing_passed' or report['batches']!=291
            or len(set(report['matched_center_sha256']))!=1
            or report['test_pixels_loaded']!=0 or report['validation_pixels_loaded']!=0
            or remote['returncode']!=0 or fixture['status']!='existing_container_pinned_cpu_fixture_passed'):
        raise RuntimeError('Incomplete paired preflight evidence')
    record=ROOT/'wandb.json'
    if record.exists():raise RuntimeError('Publication record exists; inspect before retry')
    run_id=hashlib.sha256(b'elva_20261127_paired_stream_preflight_v2').hexdigest()[:12]
    provenance={'id':run_id,'status':'requested','url':f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{run_id}'}
    atomic_write_json(record,provenance)
    os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
    run=None
    try:
        run=wandb.init(entity=ENTITY,project=PROJECT,id=run_id,resume='never',
            group='elva_20261127_stream_repair',name='Paired augmentation v2 — CPU evidence only',
            job_type='reproducibility-preflight',dir=str(ROOT),config={
                'model_training':False,'prior_comparison_rehabilitated':False,
                'augmentation_source_sha256':file_sha256(REPO/'fibroid/paired_augmentation.py'),
                'local_environment':report['numerical_environment'],
                'remote_fixture_environment':fixture['environment'],
                'cache_manifest_sha256':report['cache_manifest_sha256'],
                'scope':'Only 204 training patients; no validation/test pixels or new Modal app'})
        table=wandb.Table(columns=['batch','channels','center_matched','augmented_center_sha256','augmented_targets_sha256'])
        for row in report['rows']:
            for evidence in row['records']:
                table.add_data(row['step'],evidence['channels'],row['matched_center'],
                               evidence['augmented_center'],evidence['augmented_targets'])
        run.log({'preflight/paired_batches':table,'preflight/batches':report['batches'],
                 'preflight/patients':report['n_training_patients'],
                 'preflight/sampled_examples':report['sampled_examples'],
                 'preflight/exact_center_matching':True,'preflight/remote_fixture_passed':True})
        run.summary['test_pixels_loaded']=0
        run.summary['new_gpu_training']=False
        run.summary['prior_v1_comparison_status']='BLOCKED; repair evidence does not retroactively change old training.'
        run.summary['next_gate']='Reviewed isolated runner/integration tests, then pinned remote full-stream gate before training.'
        artifact=wandb.Artifact('paired-center-v2-cpu-evidence',type='reproducibility-evidence')
        for name in ['PAIRED_STREAM_PREFLIGHT.json','cache_manifest.json','remote_fixture.json']:
            artifact.add_file(str(ROOT/name))
        artifact.add_file(str(REPO/'fibroid/paired_augmentation.py'))
        run.log_artifact(artifact);run.finish()
        provenance['status']='finished';atomic_write_json(record,provenance)
        print(json.dumps(provenance))
    except BaseException as exc:
        provenance.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        atomic_write_json(record,provenance)
        if run is not None:run.finish(exit_code=1)
        raise


if __name__=='__main__':main()
