"""Restart gates plus real tiny optimization with an archived control."""
import copy
import json
import pytest
import torch
from test_paired_continuation import fixture,run,config
from campaigns.elva_20261127 import recovery_runner as r
from campaigns.elva_20261127 import launch_rsc_recovery as launch
from campaigns.elva_20261127.modal_recovery import verify_bound_files


def test_recovery_reuses_control_without_modifying_it(fixture):
    f=fixture
    parent,_=run(f,'control',epochs=2)
    hashes={str(p.relative_to(parent)):r.p.file_sha256(p) for p in parent.rglob('*') if p.is_file()}
    reference=json.loads((parent/'config.json').read_text())
    r.require_same_gate(f['gate'],copy.deepcopy(f['gate']))
    for arm in r.ARMS:
        cfg=config(f,arm,epochs=2)
        r.require_same_config(cfg,reference)
        folder,_=run(f,arm,name='recovered_'+arm,epochs=2,reference=parent,cfg=cfg)
        ckpt=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        assert ckpt['epoch']==2
        assert json.loads((folder/'COMPLETE.json').read_text())['test_pixels_loaded']==0
    r.verify_parent_files(parent,hashes)


@pytest.mark.parametrize('key',['environment','batches','sampled_examples','channels','status'])
def test_recovery_rejects_gate_drift(fixture,key):
    altered=copy.deepcopy(fixture['gate']);altered[key]='changed'
    with pytest.raises(RuntimeError,match='gate differs'):r.require_same_gate(altered,fixture['gate'])


def test_recovery_rejects_input_drift(fixture):
    altered=copy.deepcopy(fixture['gate']);altered['rows'][0]['center_noise']='changed'
    with pytest.raises(AssertionError,match='center_noise'):r.require_same_gate(altered,fixture['gate'])


@pytest.mark.parametrize('key',['compute','lr','source_sha256','split_hash','cache_inventory_sha256','environment'])
def test_recovery_rejects_config_drift(fixture,key):
    cfg=config(fixture,'rsc_continuous');cfg[key]='changed'
    with pytest.raises(RuntimeError,match='differs'):r.require_same_config(cfg,config(fixture,'control'))


def test_recovery_rejects_wrong_arm_and_parent_mutation(fixture):
    with pytest.raises(RuntimeError,match='unfinished'):r.require_same_config(config(fixture,'anatomy'),config(fixture,'control'))
    with pytest.raises(RuntimeError,match='Missing'):r.verify_parent_files(fixture['root'],{})
    with pytest.raises(RuntimeError,match='mismatch'):r.verify_parent_files(fixture['root'],{'../escape':'bad'})
    with pytest.raises(RuntimeError,match='mismatch'):r.verify_parent_files(fixture['root'],{'w0.pt':'bad'})


def valid_review():
    return {'status':'approved_explicit_two_arm_recovery','execution':r.RECOVERY,
        'arms':list(r.ARMS),'user_authorized_restart':True,'training_source_sha256':r.ORIGINAL_SOURCE,
        'execution_files':{'runner':'sha'},'test_report_sha256':'junit','tests_passed':200,'tests_failed':0,
        'reservation_max_usd':launch.RESERVE,'prior_v1_comparison_status':'BLOCKED'}


@pytest.mark.parametrize('key',['execution','arms','user_authorized_restart','training_source_sha256',
    'execution_files','test_report_sha256','tests_failed','reservation_max_usd','prior_v1_comparison_status'])
def test_recovery_review_fail_closed(key):
    review=valid_review();launch.check_review(review,r.ORIGINAL_SOURCE,{'runner':'sha'},'junit',200)
    review[key]='wrong'
    with pytest.raises(RuntimeError,match='review'):launch.check_review(review,r.ORIGINAL_SOURCE,{'runner':'sha'},'junit',200)


def test_remote_mount_symlink_compares_canonical_roots(tmp_path):
    real=tmp_path/'physical';real.mkdir()
    linked=tmp_path/'mount';linked.symlink_to(real,target_is_directory=True)
    f=real/'proof.json';f.write_text('{}')
    # The v1 containment expression incorrectly rejects this valid mount.
    assert not (linked/'proof.json').resolve().is_relative_to(linked)
    result=verify_bound_files(linked,{'proof.json':r.p.file_sha256(f)})
    assert result['canonical_parent']==str(real) and result['files_verified']==1
    with pytest.raises(RuntimeError,match='digest mismatch'):
        verify_bound_files(linked,{'proof.json':'wrong'})
    outside=tmp_path/'outside';outside.write_text('secret fixture')
    (real/'escape').symlink_to(outside)
    with pytest.raises(RuntimeError,match='escaped'):
        verify_bound_files(linked,{'escape':r.p.file_sha256(outside)})
