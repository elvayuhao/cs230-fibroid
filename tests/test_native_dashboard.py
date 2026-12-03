"""No patient data or cloud writes: native UI must separate evidence and claims."""
import hashlib
import json
from pathlib import Path

import pytest
from campaigns.elva_20261127 import native_dashboard_data as n
from tests.test_paired_dashboard import build, write


def fixture(tmp_path):
    root=tmp_path/'remote/native_detail_v1'
    review=root/'review.json'
    write(review,{'execution':'native_detail_v1','tests_passed':517})
    sha=n.digest(review)
    write(tmp_path/'native_detail_v1_launch.json',{'execution':'native_detail_v1','review_sha256':sha})
    return root,sha


def view(tmp_path):
    return n.build_native(tmp_path,tmp_path/'dashboard/dist')


def test_submission_is_not_training_or_audit(tmp_path):
    fixture(tmp_path);d=view(tmp_path)
    assert d['runs'][0]['status']=='submitted; preflight pending'
    assert d['runs'][1]['status']=='queued after reduced-detail arm'
    assert not d['cloud_audit_passed'] and not d['accepted'] and not d['paired']
    assert d['runs'][0]['initial_dice'] is None


def test_native_initial_dice_is_own_metric_not_historical(tmp_path):
    root,_=fixture(tmp_path)
    write(root/'results/reduced_detail/epoch_zero.json',{'summary':{'val/patient_dice':.234}})
    d=view(tmp_path);assert d['runs'][0]['initial_dice']==.234
    assert 'no completed training epoch' in d['runs'][0]['status']
    assert d['runs'][1]['initial_dice'] is None


def test_native_live_epochs_and_private_run_link(tmp_path):
    root,_=fixture(tmp_path);arm=root/'results/reduced_detail'
    write(arm/'history.json',[{'epoch':1,'val/dice':.4}])
    write(arm/'wandb.json',{'url':n.OWN_RUN+'fixture'})
    d=view(tmp_path);assert d['runs'][0]['status']=='training; provisional metrics'
    assert not d['runs'][0]['complete'] and d['runs'][0]['url']==n.OWN_RUN+'fixture'
    write(arm/'wandb.json',{'url':'https://example.invalid/another-project'})
    assert view(tmp_path)['runs'][0]['url'] is None


def test_partial_local_images_and_probe_counts_are_explicit(tmp_path):
    root,_=fixture(tmp_path);arm=root/'results/reduced_detail'
    image=arm/'qualitative/best/p1.jpg';image.parent.mkdir(parents=True);image.write_bytes(b'fixture')
    rows=[{'patient':'fixture1','slice':0,'image':'qualitative/best/p1.jpg'},
          {'patient':'fixture2','slice':0,'image':'qualitative/best/not_local.jpg'}]
    write(arm/'qualitative_best.json',{'rows':rows,'grid':'native voxel index'})
    write(arm/'model_input_views.json',{'rows':[{'image':'not_local.jpg'}]})
    r=view(tmp_path)['runs'][0];m=r['qualitative']['best']
    assert m['rows']==rows[:1] and m['local_rows']==1 and m['cloud_manifest_rows']==2
    assert not m['local_complete'] and r['input_views']['local_rows']==0
    assert r['input_views']['cloud_manifest_rows']==1 and r['qualitative']['final']['rows']==[]


@pytest.mark.parametrize('image',['../../../../escape.jpg','/tmp/escape.jpg','not_image.npy'])
def test_unsafe_image_paths_never_exposed(tmp_path,image):
    root=tmp_path/'arm';root.mkdir()
    assert n.local_manifest(root,{'rows':[{'image':image}]})['rows']==[]


def test_symlink_image_escape_not_exposed(tmp_path):
    root=tmp_path/'arm';root.mkdir();other=tmp_path/'outside.jpg';other.write_bytes(b'fixture')
    (root/'link.jpg').symlink_to(other)
    assert n.local_manifest(root,{'rows':[{'image':'link.jpg'}]})['rows']==[]


def audit_fixture(tmp_path):
    root,sha=fixture(tmp_path)
    inventory={'reduced_detail/best.pt':'fixture'}
    audit={'status':'native_artifacts_passed','execution':'native_detail_v1','test_pixels_loaded':0,
           'review_sha256':sha,'results':[{'arm':x} for x in n.ARMS],
           'artifact_inventory':inventory,'artifact_inventory_sha256':hashlib.sha256(json.dumps(
               inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
           'paired':[{'phase':'final','mean_paired_dice_delta':.01}]}
    write(root/'NATIVE_AUDIT.json',audit)
    receipt={'status':'accepted','execution':'native_detail_v1','audit_sha256':n.digest(root/'NATIVE_AUDIT.json'),
             'app_stopped':True,'reservation_settled':True}
    return root,audit,receipt


def test_cloud_audit_is_not_yet_supervisor_acceptance(tmp_path):
    root,audit,receipt=audit_fixture(tmp_path);d=view(tmp_path)
    assert d['cloud_audit_passed'] and not d['accepted'] and d['paired']==[]
    write(root/'supervisor_acceptance.json',receipt);d=view(tmp_path)
    assert d['accepted'] and d['paired']==audit['paired']


@pytest.mark.parametrize('change',[{'execution':'wrong'},{'review_sha256':'wrong'},
    {'artifact_inventory_sha256':'wrong'},{'test_pixels_loaded':1},{'results':[{'arm':'native_detail'}]}])
def test_wrong_cloud_audit_cannot_enable_comparison(tmp_path,change):
    root,audit,receipt=audit_fixture(tmp_path);write(root/'NATIVE_AUDIT.json',{**audit,**change})
    write(root/'supervisor_acceptance.json',{**receipt,'audit_sha256':n.digest(root/'NATIVE_AUDIT.json')})
    d=view(tmp_path);assert not d['cloud_audit_passed'] and not d['accepted'] and not d['paired']


@pytest.mark.parametrize('change',[{'app_stopped':False},{'reservation_settled':False},{'audit_sha256':'wrong'}])
def test_unsettled_or_unbound_acceptance_never_compares(tmp_path,change):
    root,_,receipt=audit_fixture(tmp_path);write(root/'supervisor_acceptance.json',{**receipt,**change})
    assert not view(tmp_path)['accepted'] and not view(tmp_path)['paired']


def test_failure_preserved_and_no_queued_arm_running_claim(tmp_path):
    root,_=fixture(tmp_path);write(root/'FAILED.json',{'error':'fixture'})
    d=view(tmp_path);assert d['status']=='failed; retained'
    assert all('failed/stopped' in r['status'] for r in d['runs'])


def test_current_budget_and_tests_without_historical_overwrite(tmp_path,monkeypatch):
    fixture(tmp_path)
    write(tmp_path/'native_detail_v1_review.json',{'tests_passed':517})
    write(tmp_path/'native_detail_ledger_latest.json',{'remaining_operating_usd':6,
        'authorized_total_usd':100,'operating_cap_usd':90,'buffer_usd':10,
        'estimated_spent_usd':46.833333333,'reserved_usd':37.166666667})
    write(tmp_path/'remote/paired_repair_v2/results/control/COMPLETE.json',{'status':'complete'})
    d=build(tmp_path,monkeypatch)
    assert d['tests']==517 and d['budget']['remaining']==6 and d['budget']['total']==100
    assert d['budget']['reserved']==37.166666667
    assert len(d['native_detail']['runs'])==2 and d['repaired'][0]['arm']=='control'
    assert d['queue'][0]['id']=='ordinarydropout' and d['queue'][1]['id']=='nativedetail'
    assert 'Kuba' not in d['native_detail']['status']
    assert 'Partly complete' in d['research_steps'][1]['status']
    assert 'NOT launched' in d['queue'][0]['status']
    assert (tmp_path/'dashboard/dist/native-detail.js').is_file()


def test_native_ui_has_no_old_initial_metric_or_resized_small_definition():
    js=(Path(n.__file__).parent/'dashboard/native-detail.js').read_text()
    assert '.517' not in js and 'resized-voxel proxy' not in js
    assert 'run.initial_dice??null' in js and 'native-voxel proxy' in js
    assert 'native source MRI' in js and 'actual model input tile' in js
    assert 'mean_foreground_fraction_pred' in js and 'mean_foreground_fraction_gt' in js
    assert 'native-phase' in js and 'value="final"' in js and 'value="best"' in js


def test_live_monitor_note_never_substitutes_artifact_acceptance(tmp_path):
    root,_=fixture(tmp_path)
    launch=tmp_path/'native_detail_v1_launch.json'
    write(launch,{**n.read(launch),'app_id':'fixture-app'})
    write(tmp_path/'native_detail_monitor_observation.json',{'app_id':'fixture-app','note':'Cloud checked; disk guard blocked sync'})
    d=view(tmp_path)
    assert d['observation']['note'] and not d['accepted'] and not d['cloud_audit_passed']
    assert d['runs'][0]['initial_dice'] is None and not d['runs'][0]['complete']
    write(tmp_path/'native_detail_monitor_observation.json',{'app_id':'different-app','note':'stale'})
    assert not view(tmp_path)['observation']
