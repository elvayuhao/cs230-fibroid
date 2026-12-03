import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import audit_native as a
from campaigns.elva_20261127 import native_store as s
from campaigns.elva_20261127 import native_resource_smoke as smoke
from fibroid.model import UNet
from fibroid.experiment import atomic_write_json
from test_native_store import build
from test_native_runner import Sink


def fixture(tmp_path):
    raw,cache,split,manifest=build(tmp_path)
    tr=s.NativeStore(cache,split['train'],role='train');va=s.NativeStore(cache,split['validation'],role='validation')
    meta,cutoff=tr.training_metadata();torch.manual_seed(0)
    initial=copy.deepcopy(UNet(1,channels=(2,4)).state_dict())
    protocol={**q.PROTOCOL,'model_channels':[2,4],'epochs':2,'steps_per_epoch':2,
              'batch_size':2,'patch_size':16,'stride':8}
    binding={'review_sha256':'fixture-only'}
    configs=[q.config(arm,split,q.patches.file_hash(cache/'MANIFEST.json'),initial,cutoff,binding,
                      protocol=protocol) for arm in q.patches.ARMS]
    return raw,cache,manifest,tr,va,meta,cutoff,initial,configs


def completed(tmp_path):
    f=fixture(tmp_path);_,_,_,tr,va,meta,cutoff,initial,cfg=f
    root=tmp_path/'results'
    q.execute_two_arms(tr,va,meta,cutoff,initial,root,cfg,device='cpu',sink_factory=Sink)
    return root,f


def test_real_raw_to_two_arms_and_independent_model_tensor_audit(tmp_path):
    root,f=completed(tmp_path);raw,cache,manifest,tr,va,meta,cutoff,initial,cfg=f
    result=a.inspect_artifacts(root,tr,va,meta,cutoff,initial,cfg)
    assert len(result)==2 and all(r['replayed_tensor_batches']==4 for r in result)
    assert result[0]['model_output_verification']['final']['max_absolute_error']==0.
    assert s.verify_sources(raw,manifest)['raw_files']==6
    assert not (root.parent/'NATIVE_AUDIT.json').exists()  # test fixture is never production acceptance
    assert not (raw/'TEST').exists()
    with pytest.raises(FileExistsError):
        q.execute_two_arms(tr,va,meta,cutoff,initial,root,cfg,device='cpu',sink_factory=Sink)


@pytest.mark.parametrize('fault',['reverse','unpaired'])
def test_orchestration_protocol_guard_before_output(tmp_path,fault):
    _,_,_,tr,va,meta,cutoff,initial,cfg=fixture(tmp_path)
    if fault=='reverse':cfg.reverse()
    else:cfg[1]['lr']=.001
    with pytest.raises(ValueError,match='matched'):
        q.execute_two_arms(tr,va,meta,cutoff,initial,tmp_path/'bad',cfg,device='cpu',sink_factory=Sink)
    assert not (tmp_path/'bad').exists()


def test_orchestration_failure_preserves_and_cannot_be_accepted(tmp_path):
    _,_,_,tr,va,meta,cutoff,initial,cfg=fixture(tmp_path)
    class Fails(Sink):
        def log(self,row):raise RuntimeError('fixture logger failure')
    out=tmp_path/'failure'
    with pytest.raises(RuntimeError):
        q.execute_two_arms(tr,va,meta,cutoff,initial,out,cfg,device='cpu',sink_factory=Fails)
    assert (out/'FAILED.json').exists() and (out/'reduced_detail/best.pt').exists()
    assert not (out/'native_detail').exists() and not (out/'TWO_ARMS_COMPLETE.json').exists()


def test_actual_tensor_hash_replay_detects_consistently_rehashed_logs(tmp_path):
    root,f=completed(tmp_path);_,_,_,tr,va,meta,cutoff,initial,cfg=f
    path=root/'reduced_detail/streams/epoch_01.json';rows=q.read(path)
    rows[0]['source_native_sha256']='f'*64
    atomic_write_json(path,rows)
    with pytest.raises(AssertionError,match='source tensor replay'):
        a.audit_tensor_streams(root/'reduced_detail',tr,meta,cfg[0])


def test_prediction_linkage_detects_valid_but_unrelated_probability(tmp_path):
    root,f=completed(tmp_path);_,_,_,_,va,_,_,initial,cfg=f
    path=root/'reduced_detail/qualitative/final/V.npz'
    with np.load(path) as saved:prob=saved['probability'].copy()
    prob[0,0,0]=1-prob[0,0,0]
    np.savez_compressed(path,probability=prob)
    with pytest.raises(AssertionError,match='checkpoint/probability linkage'):
        a.audit_model_outputs(root/'reduced_detail',va,initial,cfg[0])


def test_raw_w0_identity_and_architecture(tmp_path):
    path=tmp_path/'W0.pt';initial=UNet(1,channels=(2,4)).state_dict();torch.save({'model':initial},path)
    sha=q.patches.file_hash(path)
    assert q.parameter_digest(q.load_initial(path,expected_sha=sha,channels=(2,4)))==q.parameter_digest(initial)
    with pytest.raises(ValueError,match='original|Original'):q.load_initial(path)
    with pytest.raises(RuntimeError):q.load_initial(path,expected_sha=sha)


def test_canonical_source_paths_and_tamper(tmp_path):
    real=tmp_path/'real';real.mkdir();(real/'source.py').write_text('x=1')
    alias=tmp_path/'alias';alias.symlink_to(real,target_is_directory=True)
    inv={'source.py':q.patches.file_hash(real/'source.py')}
    assert q.verify_source_files(alias,inv)==q.p.json_sha(inv)
    with pytest.raises(ValueError,match='escapes'):q.child(alias,'../other')
    (real/'source.py').write_text('x=2')
    with pytest.raises(ValueError,match='source changed'):q.verify_source_files(alias,inv)
    with pytest.raises(ValueError):q.verify_source_files(alias,{})


@pytest.mark.parametrize('fault',['normalization','test','ids','spacing','voxel','role'])
def test_manifest_binding_guards(tmp_path,fault):
    _,_,split,manifest=build(tmp_path)
    if fault=='normalization':manifest['normalization']='global normalization'
    if fault=='test':manifest['test_pixels_loaded']=1
    if fault=='ids':manifest['patients'][0]['id']='TEST'
    if fault=='spacing':manifest['patients'][0]['spacing_xyz'][0]=0
    if fault=='voxel':manifest['patients'][0]['voxel_ml']=float('nan')
    if fault=='role':manifest['patients'][0]['split']='validation'
    with pytest.raises(ValueError):q.manifest_check(manifest,split)


def test_geometry_only_workload_and_resource_estimate(tmp_path):
    _,_,_,manifest=build(tmp_path)
    census=smoke.workload(manifest,size=16,stride=8)
    assert census['profile_validation_ids']==['V'] and census['validation_tiles']==12
    assert census['validation_probability_bytes']==2*29*23*4
    timings={arm:{'optimizer_updates':8,'train_seconds':4.,'validation_cases':[
        {'patient':'V','tiles':12,'seconds':2.}]} for arm in q.patches.ARMS}
    result=smoke.estimate_bound(timings,census)
    assert result['measured_extrapolated_seconds']==2*(.5*291*12+2*16)
    assert result['candidate_timeout_seconds']%300==0
    timings['native_detail']['optimizer_updates']=7
    with pytest.raises(ValueError,match='timing incomplete'):smoke.estimate_bound(timings,census)


def test_real_data_smoke_optimizer_inference_and_no_model_efficacy_claim(tmp_path):
    _,_,manifest,tr,va,meta,cutoff,initial,cfg=fixture(tmp_path)
    census=smoke.workload(manifest,size=16,stride=8)
    timing=smoke.profile(tr,va,meta,cutoff,initial,census,tmp_path/'profile',device='cpu',protocol=cfg[0])
    assert all(t['optimizer_updates']==8 for t in timing.values())
    assert all(t['train_seconds']>0 and t['process_peak_rss_bytes']>0 for t in timing.values())
    assert all(t['initialization_sha256']==q.parameter_digest(initial) for t in timing.values())
    assert 'dice' not in json.dumps(timing).lower()
    assert (tmp_path/'profile/native_detail_smoke_last.pt').exists()
    assert not (tmp_path/'profile/SMOKE_COMPLETE.json').exists() # helper is not production gate


def test_production_and_smoke_reject_without_review_before_io(tmp_path):
    with pytest.raises(ValueError,match='review'):
        q.production_preflight({},source_root=tmp_path,raw_root=tmp_path/'input',cache=tmp_path/'cache',
            own_root=tmp_path/'own',out=tmp_path/'out',split_path=tmp_path/'missing',w0=tmp_path/'missing')
    review=tmp_path/'review.json';review.write_text('{}')
    with pytest.raises(ValueError,match='review'):
        smoke.run(tmp_path/'raw',tmp_path/'cache',tmp_path/'own',tmp_path/'out',tmp_path/'split',
                  tmp_path/'w0',review,tmp_path)
    assert not (tmp_path/'out').exists()
