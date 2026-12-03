"""Independent recovery acceptance; never marks cancelled parent complete."""
import json
from pathlib import Path
import sys
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from campaigns.elva_20261127.audit_paired import _audit,inspect_completed_arm,OUT
from campaigns.elva_20261127.audit_pilot import paired_dice_summary
from campaigns.elva_20261127.recovery_runner import verify_parent_files,ARMS,RECOVERY,ORIGINAL_SOURCE
from fibroid.experiment import file_sha256,atomic_write_json


def audit():
    root=OUT/'remote'/RECOVERY
    launch=json.loads((OUT/f'{RECOVERY}_launch.json').read_text())
    local_review=OUT/f'{RECOVERY}_review.json'
    review=json.loads(local_review.read_text())
    assert file_sha256(local_review)==launch['review_sha256']
    assert json.loads((root/'review.json').read_text())==review
    assert review['training_source_sha256']==launch['source_sha256']==ORIGINAL_SOURCE
    assert not (root/'FAILED.json').exists(), 'Recovery failed; no full recovery acceptance'
    for path in [root/'RECOVERY_COMPLETE.json',root/'results/RECOVERY_COMPLETE.json']:
        done=json.loads(path.read_text());assert done['status']=='complete' and done['execution']==RECOVERY
    execution=json.loads((root/'results/EXECUTION.json').read_text())
    assert execution['execution']==RECOVERY and execution['arms']==list(ARMS)
    assert execution['same_container_as_parent'] is False and execution['test_pixels_loaded']==0
    assert execution['runner_sha256']==review['runner_sha256']
    assert execution['parent_files']==review['parent_files']
    verify_parent_files(OUT/'remote/paired_repair_v2',review['parent_files'])
    # Rerun all artifact/probability checks, not merely trust prior summary values.
    control=inspect_completed_arm('control')['arms'][0]
    r=_audit(ARMS,require_pilot_complete=False,recovery_root=root/'results')
    paired=[paired_dice_summary(control,a,p) for a in r['arms'] for p in ('best','final')]
    paired += [paired_dice_summary(r['arms'][0],r['arms'][1],p) for p in ('best','final')]
    return {'status':'recovery_artifacts_passed','execution':RECOVERY,'protocol':'paired_repair_v2',
        'control':control,'arms':r['arms'],'paired':paired,'test_pixels_loaded':0,
        'cancelled_parent_status':'unchanged; incomplete, no full-pilot acceptance marker',
        'limitations':['Recovery uses a different container with exactly matched recorded config and input streams',
                      'One fold/seed and repeated validation selection','Small voxel proxy is not clinical size']}


if __name__=='__main__':
    path=OUT/'remote'/RECOVERY/'RECOVERY_AUDIT.json'
    if path.exists():raise RuntimeError('Recovery audit exists; inspect, do not overwrite')
    result=audit()
    atomic_write_json(path,result)
    print(json.dumps({'status':result['status'],'paired':result['paired']},indent=2))
