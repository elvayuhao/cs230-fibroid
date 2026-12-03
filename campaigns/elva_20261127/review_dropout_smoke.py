"""Independent supervisor review of bounded Dropout resource evidence.

Own-volume metadata and two exact small checkpoints only. No new paid function,
optimizer, dataset pixel decode, W&B upload, or production launch approval.
Full data/prediction re-inference remains evidenced by the immutable cloud
worker; this supervisor separately inspects saved checkpoint tensors and masks.
"""
import argparse
import copy
import json
import math
from pathlib import Path, PurePosixPath
import shutil

import torch
from campaigns.elva_20261127 import budget_v2, dropout_checkpoint_audit as ca
from campaigns.elva_20261127 import dropout_mask_audit as ma
from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_runner as runner
from campaigns.elva_20261127 import dropout_smoke_contract as c
from campaigns.elva_20261127 import dropout_resource_bounds as bounds
from campaigns.elva_20261127 import sync_dropout_smoke as sync
from fibroid import paired_continuation as p

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'run_outputs'
ROOT = OUT / 'remote/dropout_smoke_v1'
W0 = REPO / 'campaigns/elva_20261116/run_outputs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def validate_metadata(report, review, binding):
    require(report.get('status') == 'dropout_resource_smoke_complete_pending_independent_review'
            and report.get('execution') == c.NAME, 'Wrong smoke completion identity')
    require(report.get('kind') == 'raw_dropout_resource_smoke_evidence_not_reviewed',
            'Raw evidence cannot self-approve')
    for key in ('smoke_weights_reused','efficacy_claim','network','network_uploads',
                'shared_input_writes','ledger_writes','launch_approval','resource_acceptance',
                'reviewed_real_dropout_resource_smoke','private_logging_was_measured'):
        require(report.get(key) is False, 'Unexpected smoke authority/exposure: '+key)
    require(report.get('own_output_writes') is True and report.get('test_pixels_loaded') == 0,
            'Unexpected input writes/exposure')
    require(report.get('training_source_sha256') == parent.SOURCE
            and report.get('w0_file_sha256') == p.W0_EXPECTED_SHA256,
            'Original source/W0 binding mismatch')
    require(report.get('environment') == binding['config']['environment']
            and report.get('compute') == binding['config']['compute'], 'Actual runtime mismatch')
    require(report.get('counts') == {'batch_size':16,'input_shape':[1,256,256],
        'train':204,'validation':36,'unopened_test':60,'validation_slices':824,
        'test_pixels_loaded':0}, 'Actual workload mismatch')
    require(report.get('resources') == c.RESOURCES
            and report.get('timeout_seconds') == c.TIMEOUT
            and report.get('startup_seconds') == c.STARTUP
            and report.get('reservation_max_usd') == c.RESERVE, 'Resource identity mismatch')
    require(c.valid_hash(report.get('actual_tensor_inventory_sha256'))
            and report['actual_tensor_inventory_sha256'] == report.get('reload_tensor_inventory_sha256'),
            'Whole-cache independent reload differs')
    require(report.get('source_files_sha256') == p.json_sha(review['source_files']),
            'Source inventory digest mismatch')
    require(set(report.get('arms',{})) == set(runner.ARMS), 'Missing smoke arm')
    kernel=report['kernel_profile']
    require(kernel.get('mode')=='real_data' and kernel.get('execution')==c.NAME
            and kernel.get('test_pixels_loaded')==0, 'Not real bounded cloud kernels')
    require(kernel.get('status')=='dropout_resource_kernels_measured_not_reviewed'
            and kernel.get('launch_approval') is False, 'Kernel self-approval refused')
    inventories=report['artifact_inventory']
    for name,row in inventories.items():
        rel=PurePosixPath(name)
        require(not rel.is_absolute() and '..' not in rel.parts and str(rel)==name,
                'Unsafe artifact inventory path')
        require(type(row.get('bytes')) is int and row['bytes']>=0
                and c.valid_hash(row.get('sha256')), 'Invalid artifact bytes/hash')
        require(not name.endswith(('FAILED.json','WRAPPER_FAILED.json')), 'Failure in inventory')
    initial=[]
    for arm in runner.ARMS:
        a=report['arms'][arm]; k=kernel['arms'][arm]
        aliases={'validation_all_36_seconds':'validation_all_supplied_seconds',
                 'export_all_824_slices_seconds':'export_all_supplied_slices_seconds',
                 'audit_infer_all_36_seconds':'audit_infer_and_decode_all_supplied_seconds'}
        require(all(a[key]==k.get(aliases.get(key,key)) for key in a), 'Arm/kernel summary mismatch')
        require(a['measured_updates']==8 and k['preflight_batches']==291,
                'Insufficient actual update/preflight count')
        observed=k['update_observations_seconds']
        require(len(observed)==8 and all(type(x) in (int,float) and math.isfinite(x) and x>0
                                         for x in observed), 'Invalid measured updates')
        require(a['update_seconds']==max(observed), 'Must bound by slowest observed update')
        require(a['smoke_weights_reused'] is False, 'Smoke reuse refused')
        initial.append(a['initialization_sha256'])
        audit=a['output_audit']; cp=a['checkpoint_inspection']
        require(audit['probability_volumes']==36 and audit['decoded_montages']==824
                and audit['maximum_reinference_error']==0, 'Cloud full-output audit incomplete')
        require(cp['optimizer_steps_per_parameter']==8 and cp['frozen_bn_buffers']==42
                and cp['parameter_states']==50 and cp['optimizer_updates_performed_by_auditor']==0,
                'Cloud actual checkpoint audit mismatch')
        prefix=f'profile/{arm}/'
        images={n[len(prefix):]:v['sha256'] for n,v in inventories.items()
                if n.startswith(prefix+'qualitative/final/') and n.endswith('.jpg')}
        probabilities=[n for n in inventories if n.startswith(prefix+'qualitative/final/')
                       and n.endswith('.npz')]
        require(len(images)==824 and images==audit['image_hashes'] and len(probabilities)==36,
                'Full image/probability inventory mismatch')
        require(inventories[prefix+'smoke.pt']['sha256']==a['checkpoint_sha256'],
                'Checkpoint inventory binding mismatch')
    require(len(set(initial))==1 and c.valid_hash(initial[0]), 'Cross-arm rawW0 parity mismatch')
    return {'images':1648,'probability_volumes':72,'updates_per_arm':8,
            'initialization_sha256':initial[0]}


def retrieve_checkpoints(volume, report):
    """Only two23MB saved smoke checkpoints, with strict size/hash/buffer checks."""
    selected={f'profile/{arm}/smoke.pt':report['artifact_inventory'][f'profile/{arm}/smoke.pt']
              for arm in runner.ARMS}
    total=sum(row['bytes'] for row in selected.values())
    require(total<=64*1024**2 and shutil.disk_usage(OUT).free-total>=sync.FLOOR,
            'Checkpoint retrieval exceeds64MiB/5GiB guard')
    for name,expected in selected.items():
        path=ROOT/name
        require(not path.is_symlink() and all(not x.is_symlink() for x in path.parents),
                'Local checkpoint symlink refused')
        if path.exists():
            require(path.stat().st_size==expected['bytes'] and p.file_sha256(path)==expected['sha256'],
                    'Existing checkpoint differs; preserve it')
            continue
        chunks=[]; size=0
        for block in volume.read_file(sync.PREFIX+name):
            size+=len(block)
            require(size<=expected['bytes'], 'Checkpoint grew during retrieval')
            chunks.append(block)
        raw=b''.join(chunks)
        import hashlib
        require(size==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256'],
                'Actual checkpoint hash/size differs')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as handle: handle.write(raw)
    return total


def inspect_saved_checkpoints(report,binding):
    require(p.file_sha256(W0)==p.W0_EXPECTED_SHA256, 'Actual local originalW0 bytes differ')
    initial=torch.load(W0,map_location='cpu',weights_only=False)['model']
    require(runner.parameter_digest(initial)==report['arms']['control']['initialization_sha256'],
            'OriginalW0 parameter identity differs')
    findings={}
    for arm in runner.ARMS:
        directory=ROOT/'profile'/arm
        cfg=runner.build_dropout_config(binding['config'],arm=arm,fixture_mode='production')
        require(read(directory/'production_config_reference.json')==cfg,
                'Actual production config differs from independent parent builder')
        rows=read(directory/'smoke_streams.json')
        require(len(rows)==8,'Actual smoke stream coverage differs')
        for step,row in enumerate(rows):
            runner.assert_common_stream_match(binding['parent_streams']['1'][step],row)
            ma.verify_batch_masks(row['dropout_mask_records'],arm=arm,
                seed=cfg['matched_dropout_seed'],epoch=1,step=step,
                model_channels=cfg['model_channels'],input_shape=[16,1,256,256])
        expected={**cfg,'execution':c.NAME,'fixture_mode':'resource_smoke',
                  'additional_epochs':1,'steps_per_epoch':8,'smoke_weights_reused':False}
        path=directory/'smoke.pt'
        require(p.file_sha256(path)==report['arms'][arm]['checkpoint_sha256'],
                'Saved actual checkpoint hash mismatch')
        payload=torch.load(path,map_location='cpu',weights_only=False)
        # Best metric is not an efficacy claim; verify against exported slice counts.
        manifest=read(directory/'qualitative_final.json')
        require(manifest['n_patients']==36 and manifest['n_slices']==824,'Manifest coverage mismatch')
        counts={pid:[0,0,0] for pid in binding['split']['validation']}
        for row in manifest['rows']:
            for i,key in enumerate(('tp','fn','fp')): counts[row['patient']][i]+=row[key]
        dice=sum((2*t/(2*t+n+f) if 2*t+n+f else 1.) for t,n,f in counts.values())/36
        findings[arm]=ca.inspect_checkpoint(payload,initial_state=initial,
            expected_config=expected,expected_epoch=1,expected_best_epoch=1,
            expected_best_dice=dice,expected_stream_sha256=p.json_sha(rows))
        require(findings[arm]==report['arms'][arm]['checkpoint_inspection'],
                'Independent actual checkpoint findings differ from cloud')
    return findings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieve-checkpoints',action='store_true')
    args=parser.parse_args()
    review=read(OUT/'dropout_smoke_v1_review.json')
    launch=read(OUT/'dropout_smoke_v1_launch.json')
    report=read(ROOT/'SMOKE_COMPLETE.json')
    require(launch['review_sha256']==p.file_sha256(ROOT/'review.json')==p.file_sha256(OUT/'dropout_smoke_v1_review.json')
            ==report['review_sha256'],'Review/launch binding mismatch')
    require(p.file_sha256(OUT/'dropout_smoke_v1_source.tar.gz')==launch['source_archive_sha256'],
            'Immutable launch archive changed')
    files=c.verify_source_files(REPO,review)
    binding=parent.load_parent_binding((OUT/'remote/paired_repair_v2').resolve())
    metadata=validate_metadata(report,review,binding)
    for name,sha in files.items():
        require(report['artifact_inventory']['source/'+name]['sha256']==sha,'Cloud staged source mismatch')
    for file in ROOT.rglob('*.json'):
        rel=str(file.relative_to(ROOT))
        require(not file.name.endswith('FAILED.json'),'Local smoke failure present')
        if rel!='SMOKE_COMPLETE.json':
            require(report['artifact_inventory'][rel]['sha256']==p.file_sha256(file),
                    'Local metadata differs from final inventory')
    import modal
    volume=modal.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    entries=volume.listdir(sync.PREFIX,recursive=True)
    # Modal enums vary in representation; use listed inventory lookup for every file,
    # and independently reject any failure name in all entries.
    listed={str(e.path).lstrip('/'):e.size for e in entries}
    require(not any(PurePosixPath(k).name.endswith('FAILED.json') for k in listed),
            'Remote failure marker present')
    for name,row in report['artifact_inventory'].items():
        require(listed.get(sync.PREFIX.lstrip('/')+name)==row['bytes'],
                'Cloud artifact missing/size differs: '+name)
    raw=sync.bounded_read(volume,sync.LEDGER,sync.LIMIT)
    ledger=json.loads(raw);budget_v2.validate_authority(ledger)
    require(not any(row.get('open') for row in ledger['reservations']), 'Reservation not settled')
    rows=[row for row in ledger['reservations'] if row['job']==c.JOB]
    require(len(rows)==1 and rows[0]['open'] is False,'Exact completed smoke lease missing')
    costs=[row for row in ledger['entries'] if row['job']==c.JOB]
    require(len(costs)==1 and abs(costs[0]['estimated_usd']-c.RESERVE)<1e-8,
            'Exact conservative smoke settlement missing')
    import subprocess
    apps=json.loads(subprocess.check_output([str(REPO/'.conda-env/bin/modal'),
        'app','list','--env','main','--json'],text=True,cwd=REPO))
    current=[a for a in apps if a['app_id']==launch['app_id']]
    require(len(current)==1 and current[0]['state']=='stopped' and str(current[0]['tasks'])=='0',
            'Actual smoke app not explicitly stopped/zero tasks')
    if args.retrieve_checkpoints: retrieve_checkpoints(volume,report)
    findings=inspect_saved_checkpoints(report,binding)
    evidence=copy.deepcopy(report)
    evidence.update(kind='reviewed_real_dropout_resource_smoke',source_binding_verified=True,
        artifact_audit_passed=True,smoke_artifact_sha256=p.file_sha256(ROOT/'SMOKE_COMPLETE.json'))
    proposal=bounds.estimate_with_logging_deadlines(evidence,ledger)
    result={'status':'bounded_dropout_resource_smoke_supervisor_checked',
        'execution':c.NAME,'smoke_artifact_sha256':evidence['smoke_artifact_sha256'],
        'review_sha256':launch['review_sha256'],'source_archive_sha256':launch['source_archive_sha256'],
        'ledger_sha256':__import__('hashlib').sha256(raw).hexdigest(),
        'app':current[0],'metadata':metadata,'actual_checkpoint_inspection':findings,
        'resource_proposal':proposal,'launch_approval':False,'efficacy_claim':False,
        'local_dataset_pixels_opened':0,'local_optimizer_updates':0,
        'scope':'Same-assistant separate supervisor check; full data/input/probability replay evidenced by immutable cloud worker; local actual checkpoints/masks independently checked.',
        'reviewed_resource_evidence':evidence}
    target=OUT/'dropout_smoke_v1_supervisor_review.json'
    require(not target.exists(),'Do not overwrite completed supervisor evidence')
    p.atomic_write_json(target,result)
    print(json.dumps({k:v for k,v in result.items() if k!='reviewed_resource_evidence'},indent=2))


if __name__=='__main__':main()
