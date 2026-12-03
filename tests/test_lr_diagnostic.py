"""Real optimizer integration and fail-closed LR-only provenance checks."""
import copy
import json
import pytest
import torch
from test_paired_continuation import fixture, run, config, Sink, assert_nested_equal
from campaigns.elva_20261127 import lr_runner as lr
from campaigns.elva_20261127 import launch_lr as launch


def test_lr_controls_real_optimizer_and_same_streams(fixture):
    f=fixture
    parent,_=run(f,'control',epochs=2)
    original=copy.deepcopy(config(f,'control',epochs=2))
    bound={str(p.relative_to(parent)):lr.p.file_sha256(p) for p in parent.rglob('*') if p.is_file()}
    gate=lr.full_stream_preflight(f['tr'],parent,epochs=2,steps=2,batch_size=2)
    assert gate['batches']==4 and gate['test_pixels_loaded']==0
    outputs={}
    for name,rate in lr.RATES.items():
        cfg=lr.lr_config(original,name)
        dest=f['root']/name
        done=lr.p.train_arm(f['tr'],f['va'],f['split'],f['proof'],f['w0'],dest,cfg,f['gate'],
            device='cpu',expected_w0_dice=f['expected'],sink_factory=Sink)
        proof=lr.verify_streams(dest,parent,epochs=2,steps=2)
        assert proof['batches']==4 and done['completed_epochs']==2
        assert done['best_dice']>=f['expected'] and done['test_pixels_loaded']==0
        ckpt=torch.load(dest/'last.pt',map_location='cpu',weights_only=False)
        assert all(g['lr']==rate for g in ckpt['optimizer']['param_groups'])
        raw=torch.load(f['w0'],weights_only=False)['model']
        assert all(torch.equal(value,raw[key]) for key,value in ckpt['frozen_bn'].items())
        outputs[name]=ckpt
    # Unchanged rate reproduces actual optimizer and model despite descriptive config metadata.
    old=torch.load(parent/'last.pt',weights_only=False)
    for key in ('model','optimizer','rng','data_stream'):
        assert_nested_equal(old[key],outputs['lr1e4'][key])
    assert any(not torch.equal(outputs['lr1e4']['model'][k],outputs['lr3e5']['model'][k])
               for k in outputs['lr1e4']['model'])
    lr.verify_streams(f['root']/'lr3e5',f['root']/'lr1e4',epochs=2,steps=2)
    lr.verify_files(parent,bound)
    assert original==config(f,'control',epochs=2)  # No mutation of defaults.


@pytest.mark.parametrize('key',['weight_decay','slices','auxiliary_weight','batch_size',
    'steps_per_epoch','additional_epochs','threshold','compute','environment','source_sha256','split_hash'])
def test_lr_rejects_other_config_changes(fixture,key):
    base=config(fixture,'control');cfg=lr.lr_config(base,'lr3e5');cfg[key]='bad'
    with pytest.raises(RuntimeError,match='drift'):lr.check_config(cfg,base)


@pytest.mark.parametrize('key',['lr','arm','pilot','comparison_arm','primary_endpoint'])
def test_lr_rejects_wrong_protocol(fixture,key):
    base=config(fixture,'control');cfg=lr.lr_config(base,'lr3e5');cfg[key]='bad'
    with pytest.raises(RuntimeError,match='protocol'):lr.check_config(cfg,base)


def test_lr_stream_corruption_and_suppression_rejected(fixture):
    f=fixture;parent,_=run(f,'control',epochs=1)
    cfg=lr.lr_config(config(f,'control',epochs=1),'lr3e5')
    folder,_=run(f,'control',name='lr3e5',epochs=1,cfg=cfg)
    path=folder/'streams/epoch_01.json';rows=json.loads(path.read_text())
    rows[0]['center_noise']='corrupt';path.write_text(json.dumps(rows))
    with pytest.raises(AssertionError):lr.verify_streams(folder,parent,epochs=1,steps=2)
    rows=json.loads((parent/'streams/epoch_01.json').read_text())
    rows[0]['suppression_active']=True;path.write_text(json.dumps(rows))
    with pytest.raises(RuntimeError,match='suppression'):lr.verify_streams(folder,parent,epochs=1,steps=2)
    rows.pop();path.write_text(json.dumps(rows))
    with pytest.raises(RuntimeError,match='Incomplete'):lr.verify_streams(folder,parent,epochs=1,steps=2)


def valid_review():
    files={k:'sha' for k in launch.EXECUTION_FILES}
    return {'status':'approved_lr_only_pilot','execution':lr.EXECUTION,'rates':lr.RATES,
        'user_authorized_continuation':True,'training_source_sha256':lr.SOURCE,
        'execution_files':files,'runner_sha256':'sha','test_report_sha256':'junit',
        'tests_passed':250,'tests_failed':0,'reservation_max_usd':launch.RESERVE,
        'primary_endpoint':'final_epoch_12','legacy_comparison_status':'BLOCKED; unchanged'}


@pytest.mark.parametrize('key',['execution','rates','user_authorized_continuation','training_source_sha256',
    'runner_sha256','execution_files','test_report_sha256','tests_failed','reservation_max_usd','primary_endpoint'])
def test_lr_launch_review_fail_closed(key):
    review=valid_review();files=copy.deepcopy(review['execution_files'])
    launch.check_review(review,files,'junit',250)
    review[key]='wrong'
    with pytest.raises(RuntimeError,match='review'):launch.check_review(review,files,'junit',250)


def test_lr_rejects_unapproved_arm_and_path(fixture):
    with pytest.raises(ValueError):lr.lr_config(config(fixture,'control'),'sweep')
    with pytest.raises(ValueError):lr.lr_config(config(fixture,'anatomy'),'lr3e5')
    with pytest.raises(RuntimeError):lr.verify_files(fixture['root'],{})
    with pytest.raises(RuntimeError):lr.verify_files(fixture['root'],{'../escape':'bad'})
