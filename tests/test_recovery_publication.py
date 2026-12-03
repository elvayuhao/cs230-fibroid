import json
import pytest
from campaigns.elva_20261127.publish_recovery import resolve_recovery
from tests.test_paired_dashboard import write, build


def fixture(tmp_path):
    root=tmp_path/'remote/rsc_recovery_v2'
    entry=lambda arm:{'arm':arm,'complete':{'completed_epochs':12}}
    audit={'status':'recovery_artifacts_passed','execution':'rsc_recovery_v2',
           'protocol':'paired_repair_v2','control':entry('control'),
           'arms':[entry('rsc_continuous'),entry('rsc_schedule')],'test_pixels_loaded':0,'paired':[]}
    write(root/'RECOVERY_AUDIT.json',audit)
    for f in ['RECOVERY_COMPLETE.json','results/RECOVERY_COMPLETE.json']:
        write(root/f,{'status':'complete','execution':'rsc_recovery_v2'})
    return root,audit


def test_only_recovery_evidence_is_accepted(tmp_path):
    root,_=fixture(tmp_path)
    actual,_,_,entries=resolve_recovery(tmp_path)
    assert actual==root and [x['arm'] for x in entries]==['control','rsc_continuous','rsc_schedule']
    assert not (tmp_path/'remote/paired_repair_v2/AUDIT_PASSED.json').exists()


@pytest.mark.parametrize('fault',['status','execution','arm_order','test','failed','epoch','missing_done'])
def test_incomplete_or_cross_execution_rejected(tmp_path,fault):
    root,audit=fixture(tmp_path)
    if fault=='status':audit['status']='passed'
    elif fault=='execution':audit['execution']='paired_repair_v2'
    elif fault=='arm_order':audit['arms'].reverse()
    elif fault=='test':audit['test_pixels_loaded']=1
    elif fault=='failed':write(root/'FAILED.json',{})
    elif fault=='epoch':audit['arms'][0]['complete']['completed_epochs']=11
    elif fault=='missing_done':(root/'results/RECOVERY_COMPLETE.json').unlink()
    write(root/'RECOVERY_AUDIT.json',audit)
    with pytest.raises((RuntimeError,FileNotFoundError)):resolve_recovery(tmp_path)


def test_dashboard_recovery_does_not_validate_cancelled_parent(tmp_path,monkeypatch):
    root,_=fixture(tmp_path)
    write(tmp_path/'remote/paired_repair_v2/FAILED.json',{'error':'cancelled'})
    write(tmp_path/'rsc_recovery_v2_launch.json',{'app_id':'recovery'})
    for arm in ('rsc_continuous','rsc_schedule'):
        write(root/f'results/{arm}/COMPLETE.json',{'status':'complete'})
        write(root/f'results/{arm}/qualitative_best.json',{'rows':[{'image':'not-downloaded.jpg'}]})
    data=build(tmp_path,monkeypatch)
    assert data['recovery_audit']['status']=='recovery_artifacts_passed'
    assert data['repair_audit'] is None and data['repair_failed']
    assert all(x['status']=='stopped; pilot failed' for x in data['repaired'])
    assert data['recovery'][0]['reference_only'] is True
    assert all(x['qualitative']['best']=={} for x in data['recovery'])
    assert data['audits']==[]
