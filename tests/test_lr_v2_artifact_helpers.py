"""Postlaunch helper guards, separate from immutable 281-test launch evidence."""
import pytest
from campaigns.elva_20261127.audit_lr_v2 import require_complete, EXECUTION, RATES
from tests.test_paired_dashboard import write, build


def evidence(tmp_path):
    root=tmp_path/'remote'/EXECUTION
    for name in ('LR_COMPLETE.json','results/LR_COMPLETE.json'):
        write(root/name,{'status':'complete','execution':EXECUTION})
    execution={'arms':list(RATES),'rates':RATES,'primary_endpoint':'final_epoch_12',
               'test_pixels_loaded':0,'same_container_between_new_arms':True}
    write(root/'results/EXECUTION.json',execution)
    for arm in RATES:
        write(root/f'results/{arm}/COMPLETE.json',{'status':'complete','completed_epochs':12})
    return root,execution


def test_lr_complete_gate_and_separate_identity(tmp_path):
    root,execution=evidence(tmp_path)
    assert require_complete(root)==execution
    assert not (tmp_path/'remote/paired_repair_v2/AUDIT_PASSED.json').exists()


@pytest.mark.parametrize('fault',['failure','missing_arm','missing_root','test','endpoint','container','rates','epoch'])
def test_lr_incomplete_evidence_rejected(tmp_path,fault):
    root,e=evidence(tmp_path)
    if fault=='failure':write(root/'FAILED.json',{'error':'cancelled'})
    elif fault=='missing_arm':(root/'results/lr3e5/COMPLETE.json').unlink()
    elif fault=='missing_root':(root/'LR_COMPLETE.json').unlink()
    elif fault=='test':e['test_pixels_loaded']=1
    elif fault=='endpoint':e['primary_endpoint']='best'
    elif fault=='container':e['same_container_between_new_arms']=False
    elif fault=='rates':e['rates']={}
    elif fault=='epoch':write(root/'results/lr1e4/COMPLETE.json',{'status':'complete','completed_epochs':11})
    write(root/'results/EXECUTION.json',e)
    with pytest.raises((AssertionError,FileNotFoundError)):require_complete(root)


def test_lr_dashboard_retains_failure_and_new_budget(tmp_path,monkeypatch):
    write(tmp_path/'lr_diagnostic_v2_launch.json',{'app_id':'v2'})
    write(tmp_path/'lr_diagnostic_v1_launch.json',{'app_id':'v1'})
    write(tmp_path/'remote/lr_diagnostic_v1/FAILED.json',{'error':'cancelled'})
    write(tmp_path/'ledger_latest.json',{'authorized_total_usd':100,'operating_cap_usd':90,
                                      'buffer_usd':10,'remaining_operating_usd':52.833333})
    data=build(tmp_path,monkeypatch)
    assert data['lr_launch']['app_id']=='v2' and data['lr_previous_failure']['launch']['app_id']=='v1'
    assert data['lr_previous_failure']['failure'] and data['lr_audit'] is None
    assert data['budget']['total']==100 and data['budget']['operating_cap']==90
    assert all(not a['complete'] and a['pilot']==EXECUTION for a in data['lr_diagnostic'])
