"""Separate supervisor adversarial checks; synthetic local cases only."""
import hashlib
import copy
import json
import pytest
import torch
from campaigns.elva_20261127 import mean_teacher_runner as m
from test_mean_teacher_runner import fixture


def bytes_snapshot(folder):
    return {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}


@pytest.mark.parametrize('fault', ['one_step_larger','fractional_step','missing_parameter',
    'nonfinite_moment','wrong_lr','changed_report','changed_zero','best_weight_changed'])
def test_resume_refuses_corruption_before_any_existing_bytes_change(tmp_path, fault):
    train,val,unused,initial,cfg=fixture()
    out=tmp_path/'arm'
    m.train_arm(train,val,unused,initial,out,cfg,stop_after_epoch=1)
    path=out/'last.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
    first=next(iter(ck['optimizer']['state']))
    if fault=='one_step_larger':ck['optimizer']['state'][first]['step']+=1
    elif fault=='fractional_step':ck['optimizer']['state'][first]['step']+=.5
    elif fault=='missing_parameter':ck['optimizer']['state'].pop(first)
    elif fault=='nonfinite_moment':ck['optimizer']['state'][first]['exp_avg'].flatten()[0]=float('nan')
    elif fault=='wrong_lr':ck['optimizer']['param_groups'][0]['lr']=.5
    elif fault=='changed_report':
        p=out/'epoch_01.json';r=json.loads(p.read_text());r['patients'][0]['dice']=.999
        p.write_text(json.dumps(r))
    elif fault=='changed_zero':
        p=out/'epoch_zero.json';r=json.loads(p.read_text());r['patients'][0]['dice']=.999
        p.write_text(json.dumps(r))
    elif fault=='best_weight_changed':
        p=out/'best.pt';b=torch.load(p,map_location='cpu',weights_only=False)
        next(v for v in b['student'].values() if torch.is_floating_point(v)).flatten()[0]+=1
        torch.save(b,p)
    if fault not in ('changed_report','changed_zero','best_weight_changed'):torch.save(ck,path)
    before=bytes_snapshot(out)
    with pytest.raises((ValueError,RuntimeError,KeyError)):
        m.train_arm(train,val,unused,initial,out,cfg,resume_from=path)
    assert bytes_snapshot(out)==before, 'Corrupt resume must be rejected before writing failure/output records'


def test_resumed_compute_counts_cover_the_whole_run(tmp_path):
    args=fixture();train,val,unused,initial,cfg=args
    out=tmp_path/'arm'
    m.train_arm(train,val,unused,initial,out,cfg,stop_after_epoch=1)
    done=m.train_arm(train,val,unused,initial,out,cfg,resume_from=out/'last.pt')
    expected=cfg['epochs']*cfg['steps_per_epoch']
    assert done['compute_disclosure']['labeled_student_forwards']==expected
    assert done['compute_disclosure']['unlabeled_student_forwards']==expected
    assert done['compute_disclosure']['unlabeled_teacher_forwards']==expected


@pytest.mark.parametrize('fault', ['top_level', 'last_epoch', 'both_consistent_but_wrong'])
def test_resume_recomputes_forward_totals_from_validated_history(tmp_path, fault):
    train,val,unused,initial,cfg=fixture()
    out=tmp_path/'arm'
    m.train_arm(train,val,unused,initial,out,cfg,stop_after_epoch=1)
    path=out/'resume_manifest.json'
    manifest=json.loads(path.read_text())
    if fault in ('top_level','both_consistent_but_wrong'):
        manifest['forward_totals']['unlabeled_teacher']=0
    if fault in ('last_epoch','both_consistent_but_wrong'):
        manifest['epochs']['1']['forward_totals']['unlabeled_teacher']=0
    path.write_text(json.dumps(manifest))
    before=bytes_snapshot(out)
    with pytest.raises((ValueError,RuntimeError,KeyError)):
        m.train_arm(train,val,unused,initial,out,cfg,resume_from=out/'last.pt')
    assert bytes_snapshot(out)==before


def test_consistency_max_weight_scales_whole_ramp():
    assert m.consistency_weight(3,2,max_weight=.5,ramp_epochs=3)==pytest.approx(.25)


def test_no_zero_teacher_collapse_flag_when_teacher_predicts_half():
    # A teacher at exactly .5 has foreground pixels under >=.5 but no accepted
    # confident pixels at .8; empty-confidence does not imply no foreground.
    from campaigns.elva_20261127.mean_teacher_core import consistency_loss
    logits=torch.zeros(1,1,4,4,requires_grad=True)
    _,diag=consistency_loss(logits,torch.full_like(logits,.5),confidence=.8)
    assert 'empty_confident_set' in m._collapse_flags(diag,1.,unlabeled_path_active=True)
    assert 'teacher_foreground_collapse' not in m._collapse_flags(diag,1.,unlabeled_path_active=True)


def test_actual_nonzero_consistency_changes_student_but_not_labeled_streams(tmp_path):
    train,val,unused,initial,cfg=fixture()
    # Synthetic confident teacher; not clinical efficacy or production initialization.
    initial['head.bias'].fill_(2.)
    cfg['initialization_sha256']=m.parameter_digest(initial)
    zero=copy.deepcopy(cfg);zero['consistency_max_weight']=0.
    m.train_arm(train,val,unused,initial,tmp_path/'with',cfg)
    m.train_arm(train,val,unused,initial,tmp_path/'without',zero)
    h=json.loads((tmp_path/'with/history.json').read_text())
    assert any(r['train/consistency_loss']>0 for r in h)
    assert any(r['train/accepted_foreground_pixels']>0 for r in h)
    a=torch.load(tmp_path/'with/last.pt',weights_only=False)
    b=torch.load(tmp_path/'without/last.pt',weights_only=False)
    assert m.parameter_digest(a['student'])!=m.parameter_digest(b['student'])
    for epoch in (1,2):
        assert json.loads((tmp_path/f'with/streams/epoch_{epoch:02d}.json').read_text())==json.loads(
            (tmp_path/f'without/streams/epoch_{epoch:02d}.json').read_text())
