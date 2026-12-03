"""Independent tiny actual-loop and pipeline failure guards; no paid/network work."""
import copy
import json
import pytest
import torch
from campaigns.elva_20261127 import dropout_pipeline as pipe
from campaigns.elva_20261127 import dropout_runner as d
from fibroid import paired_continuation as p
from fibroid.model import UNet


@pytest.fixture
def fixture(tmp_path):
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        initial=copy.deepcopy(UNet(1,channels=(2,4)).state_dict())
    def case(pid,seed):
        image=torch.randn(2,16,16,generator=torch.Generator().manual_seed(seed))
        labels=torch.zeros(2,16,16,dtype=torch.uint8);labels[:,4:10,6:12]=3
        return dict(id=pid,image=image,labels=labels,myoma=labels==3,voxel_ml=.01)
    train,val=[case('tr',1)],[case('va',2)]
    split=dict(train=['tr'],validation=['va'],test_not_loaded=['unopened'])
    w0=tmp_path/'w0.pt';torch.save({'model':initial},w0)
    base=p.make_config('control',split,{'inventory_sha256':'synthetic'},w0,
        epochs=2,batch_size=2,steps=2,channels=(2,4),source_commit='synthetic')
    overrides=dict(initialization_sha256=d.parameter_digest(initial),matched_dropout_seed=0)
    streams=d.build_parent_streams_from_cases(train,d.build_dropout_config(base,
        arm='control',fixture_mode='synthetic',synthetic_overrides=overrides))
    expected=pipe.build_synthetic_expected(parent_control_config=base,parent_streams=streams,
        split=split,initial_state=initial,synthetic_overrides=overrides)
    return dict(train_cases=train,val_cases=val,parent_control_config=base,parent_streams=streams,
        split=split,expected=expected,synthetic_overrides=overrides,w0_state=initial)


def test_real_pair_then_readonly_audit(fixture,tmp_path):
    state=d.capture_full_rng()
    result=pipe.run_dropout_pipeline(tmp_path/'pipeline',**fixture)
    assert result['audit']['optimizer_updates_performed_by_auditor']==0
    assert result['audit']['status']=='dropout_artifacts_checked_local_preparation'
    assert not result['launch_approval']
    assert torch.equal(state['torch'],d.capture_full_rng()['torch'])


@pytest.mark.parametrize('mutation',['status','arms','optimizer'])
def test_incomplete_auditor_return_cannot_complete(fixture,tmp_path,monkeypatch,mutation):
    real=pipe.audit.audit_dropout_study
    def altered(*args,**kwargs):
        result=real(*args,**kwargs)
        if mutation=='status':result['status']='partial'
        elif mutation=='arms':result['arms']={}
        else:result['optimizer_updates_performed_by_auditor']=1
        return result
    monkeypatch.setattr(pipe.audit,'audit_dropout_study',altered)
    root=tmp_path/'pipeline'
    with pytest.raises((ValueError,RuntimeError)):
        pipe.run_dropout_pipeline(root,**fixture)
    assert not (root/pipe.COMPLETE_NAME).exists()
    assert (root/pipe.FAILED_NAME).exists()


def test_failure_record_error_does_not_hide_original(fixture,tmp_path,monkeypatch):
    def original(*args,**kwargs):raise RuntimeError('ORIGINAL_TRAIN_FAILURE')
    def io_failure(*args,**kwargs):raise OSError('FAILURE_RECORD_IO')
    monkeypatch.setattr(d,'run_dropout_pair',original)
    monkeypatch.setattr(pipe,'_write_pipeline_failure',io_failure)
    with pytest.raises(RuntimeError,match='ORIGINAL_TRAIN_FAILURE'):
        pipe.run_dropout_pipeline(tmp_path/'pipeline',**fixture)


def test_source_parent_symlink_rejected(tmp_path):
    source=tmp_path/'source';source.mkdir()
    (source/'real').mkdir();(source/'real/x.py').write_text('fixture')
    (source/'alias').symlink_to(source/'real',target_is_directory=True)
    with pytest.raises(ValueError,match='symlink|canonical|Canonical'):
        pipe.verify_reviewed_sources({'alias/x.py':p.file_sha256(source/'real/x.py')},source)


@pytest.mark.parametrize('factory',[d.NullSink,lambda *a:None])
def test_production_rejects_nonbounded_sink(factory):
    with pytest.raises(ValueError):pipe.resolve_production_sink_factory(factory)
