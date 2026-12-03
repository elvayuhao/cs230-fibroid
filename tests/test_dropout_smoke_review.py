"""Saved scalar/hash evidence regression checks; no MRI pixel decode or network."""
import copy
import pytest
from campaigns.elva_20261127 import review_dropout_smoke as r


@pytest.fixture
def evidence():
    return (r.read(r.ROOT/'SMOKE_COMPLETE.json'),
            r.read(r.OUT/'dropout_smoke_v1_review.json'),
            r.parent.load_parent_binding((r.OUT/'remote/paired_repair_v2').resolve()))


def test_observed_real_metadata(evidence):
    actual=r.validate_metadata(*evidence)
    assert actual['images']==1648 and actual['probability_volumes']==72


@pytest.mark.parametrize('field,value',[
    ('smoke_weights_reused',True),('efficacy_claim',True),('network',True),
    ('launch_approval',True),('resource_acceptance',True),('private_logging_was_measured',True),
    ('test_pixels_loaded',1),('w0_file_sha256','0'*64),('source_files_sha256','0'*64),
    ('reload_tensor_inventory_sha256','0'*64),('execution','wrong'),
    ('kind','reviewed_real_dropout_resource_smoke'),('compute',{}),('counts',{}),
    ('resources',{}),('timeout_seconds',3600)])
def test_rejects_changed_binding(evidence,field,value):
    report,review,binding=evidence
    report[field]=value
    with pytest.raises(ValueError):r.validate_metadata(report,review,binding)


@pytest.mark.parametrize('kind',['missing_arm','updatecount','preflight','observation',
    'checkpointsha','imagehash','probabilitymissing','unsafe','failure','reinference'])
def test_rejects_incomplete_artifacts(evidence,kind):
    report,review,binding=evidence
    arm='ordinary_dropout'
    a=report['arms'][arm]; k=report['kernel_profile']['arms'][arm]
    if kind=='missing_arm': del report['arms'][arm]
    elif kind=='updatecount': a['measured_updates']=k['measured_updates']=7
    elif kind=='preflight': k['preflight_batches']=290
    elif kind=='observation': k['update_observations_seconds'][0]=float('nan')
    elif kind=='checkpointsha': report['artifact_inventory'][f'profile/{arm}/smoke.pt']['sha256']='0'*64
    elif kind=='imagehash': next(iter(a['output_audit']['image_hashes'].values())); a['output_audit']['image_hashes']={}
    elif kind=='probabilitymissing':
        key=next(n for n in report['artifact_inventory'] if n.endswith('.npz'))
        del report['artifact_inventory'][key]
    elif kind=='unsafe': report['artifact_inventory']['../escape']={'bytes':1,'sha256':'0'*64}
    elif kind=='failure': report['artifact_inventory']['FAILED.json']={'bytes':1,'sha256':'0'*64}
    elif kind=='reinference':
        a['output_audit']['maximum_reinference_error']=k['output_audit']['maximum_reinference_error']=.1
    with pytest.raises(ValueError):r.validate_metadata(report,review,binding)
