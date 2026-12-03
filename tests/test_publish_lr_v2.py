import pytest
from tests.test_paired_dashboard import write
from tests.test_lr_v2_artifact_helpers import evidence
from campaigns.elva_20261127.publish_lr_v2 import accepted


def fixture(tmp_path):
    root,_=evidence(tmp_path)
    a={'status':'lr_artifacts_passed','execution':'lr_diagnostic_v2',
       'primary_endpoint':'final_epoch_12','test_pixels_loaded':0,'same_container_between_new_arms':True,
       'arms':[{'arm':n,'complete':{'completed_epochs':12}} for n in ('lr1e4','lr3e5')],
       'paired':[{'phase':p} for p in ('final','best')]}
    write(root/'LR_AUDIT.json',a)
    return root,a


def test_accepts_complete_audit(tmp_path):
    root,a=fixture(tmp_path)
    assert accepted(tmp_path)[2]==a


@pytest.mark.parametrize('fault',['endpoint','test','arms','epochs','paired','status'])
def test_rejects_incorrect_audit(tmp_path,fault):
    root,a=fixture(tmp_path)
    if fault=='endpoint':a['primary_endpoint']='best'
    elif fault=='test':a['test_pixels_loaded']=1
    elif fault=='arms':a['arms'].reverse()
    elif fault=='epochs':a['arms'][1]['complete']['completed_epochs']=11
    elif fault=='paired':a['paired'].reverse()
    elif fault=='status':a['status']='pending'
    write(root/'LR_AUDIT.json',a)
    with pytest.raises(RuntimeError):accepted(tmp_path)
