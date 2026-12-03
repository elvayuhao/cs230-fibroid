import copy
import pytest
from campaigns.elva_20261127.native_failure_view import summarize_errors


def fixture():
    report={'phase':'final','patients':[
        {'id':'a','dice':0.,'lesions':[{'detected':False}], 'false_positives':2},
        {'id':'b','dice':.5,'lesions':[{'detected':True}], 'false_positives':1}]}
    base={'slice':0,'fp_background':0,'fp_wall':0}
    qualitative={'phase':'final','threshold':.5,'n_patients':2,'n_slices':2,'rows':[
        {**base,'patient':'a','tp':0,'fn':10,'fp':2,'gt_pixels':10,'fp_background':2},
        {**base,'patient':'b','tp':5,'fn':5,'fp':5,'gt_pixels':10,'fp_wall':5}]}
    return report,qualitative


def test_whole_volume_counts_and_distinct_component_voxel_metrics():
    r,q=fixture(); saved=copy.deepcopy((r,q)); out=summarize_errors(r,q)
    assert (r,q)==saved
    assert out['zero_overlap_patients']==['a']
    assert not out['threshold_changed'] and not out['clinical_cause_inferred']
    assert out['rows'][0]['voxel_precision']==0
    assert out['rows'][1]['components_detected']==1
    assert out['rows'][1]['voxel_recall']==.5


@pytest.mark.parametrize('mutation',['phase','threshold','missing','duplicate','gap','negative','gt','fp','dice','patient'])
def test_disagreeing_or_partial_evidence_rejected(mutation):
    r,q=fixture()
    if mutation=='phase':q['phase']='best'
    if mutation=='threshold':q['threshold']=.1
    if mutation=='missing':q['rows'].pop()
    if mutation=='duplicate':q['rows'][1]=copy.deepcopy(q['rows'][0])
    if mutation=='gap':q['rows'][0]['slice']=2
    if mutation=='negative':q['rows'][0]['fp']=-1
    if mutation=='gt':q['rows'][0]['gt_pixels']=11
    if mutation=='fp':q['rows'][0]['fp_wall']=1
    if mutation=='dice':r['patients'][0]['dice']=.4
    if mutation=='patient':q['rows'][0]['patient']='outside'
    with pytest.raises(ValueError):summarize_errors(r,q)


def test_dashboard_requires_accepted_matching_artifact_hashes(tmp_path):
    import json
    from campaigns.elva_20261127 import native_dashboard_data as n
    from tests.test_native_dashboard import audit_fixture, view
    from tests.test_paired_dashboard import write
    root,audit,receipt=audit_fixture(tmp_path)
    report,qualitative=fixture()
    for name,value in [('final_metrics.json',report),('qualitative_final.json',qualitative)]:
        path=root/'results/native_detail'/name
        write(path,value)
        audit['artifact_inventory']['native_detail/'+name]=n.digest(path)
    import hashlib
    audit['artifact_inventory_sha256']=hashlib.sha256(json.dumps(audit['artifact_inventory'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write(root/'NATIVE_AUDIT.json',audit)
    assert not view(tmp_path)['runs'][1]['error_review']
    write(root/'supervisor_acceptance.json',{**receipt,'audit_sha256':n.digest(root/'NATIVE_AUDIT.json')})
    assert view(tmp_path)['runs'][1]['error_review']['final']['zero_overlap_patients']==['a']
    report['patients'][0]['dice']=.9
    write(root/'results/native_detail/final_metrics.json',report)
    assert not view(tmp_path)['runs'][1]['error_review']
