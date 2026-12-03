import copy
import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import mean_teacher_core as m
from fibroid.model import UNet


def split():
    return {'train': ['labeled', 'unused'], 'validation': ['val'], 'test_not_loaded': ['test']}


@pytest.mark.parametrize('labeled,unlabeled', [([], ['unused']), (['labeled'], []),
    (['labeled'], ['labeled']), (['labeled'], ['val']), (['labeled'], ['test']),
    (['labeled'], ['../unused']), (['labeled'], ['unused', 'unused'])])
def test_invalid_partition(labeled, unlabeled):
    with pytest.raises(ValueError):
        m.validate_partition(split(), labeled, unlabeled)


def test_image_loader_never_decodes_labels(tmp_path, monkeypatch):
    path = tmp_path/'unused.npz'
    # Object mask would fail allow_pickle=False if anyone decoded it.
    np.savez(path, image=np.ones((2,16,16), np.float32), mask=np.array([object()]))
    original = np.lib.npyio.NpzFile.__getitem__
    reads = []
    def guarded(self, key):
        reads.append(key)
        assert key == 'image'
        return original(self, key)
    monkeypatch.setattr(np.lib.npyio.NpzFile, '__getitem__', guarded)
    cases, proof = m.load_unlabeled_images(tmp_path, split(), ['labeled'], ['unused'],
                                          {'unused': m.file_sha256(path)})
    assert reads == ['image'] and set(cases[0]) == {'id','image'}
    assert proof[0]['decoded_keys'] == ['image']
    assert cases[0]['image'].shape == (2,16,16)


@pytest.mark.parametrize('fault', ['inventory','hash','symlink','bad_image','heldout'])
def test_unlabeled_guards(tmp_path, fault):
    cache = tmp_path/'cache';cache.mkdir()
    path = cache/'unused.npz'
    image = np.ones((2,16,16), np.float32)
    if fault == 'bad_image': image[0,0,0] = np.nan
    if fault == 'symlink':
        outside = tmp_path/'outside.npz';np.savez(outside,image=image)
        path.symlink_to(outside)
    else: np.savez(path,image=image)
    expected = {'unused': m.file_sha256(path)}
    if fault == 'inventory':expected = {}
    if fault == 'hash':expected['unused'] = 'bad'
    with pytest.raises(ValueError):
        m.load_unlabeled_images(cache,split(),['labeled'],
                                ['test'] if fault == 'heldout' else ['unused'],expected)


def test_real_student_update_teacher_ema_and_bn_policy():
    torch.set_num_threads(2);torch.manual_seed(7)
    student = UNet(1,channels=(2,4));teacher = m.make_teacher(student)
    original = copy.deepcopy(student.state_dict())
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    optimizer = torch.optim.AdamW(student.parameters(), lr=.001)
    student.train();x = torch.randn(2,1,16,16)
    supervised = student(x).square().mean()
    bn_after_labeled = {k:v.clone() for k,v in student.named_buffers()}
    with torch.no_grad(): target = teacher(x+.03).sigmoid()
    with m.fixed_bn_stats(student):
        consistency, _ = m.consistency_loss(student(x-.03),target,confidence=.5)
    assert all(torch.equal(v,bn_after_labeled[k]) for k,v in student.named_buffers())
    optimizer.zero_grad();(supervised + consistency).backward();optimizer.step()
    alpha = m.update_teacher(student,teacher,completed_updates=1)
    assert alpha == .5
    for k,p in teacher.named_parameters():
        assert torch.allclose(p, original[k]*.5+student.state_dict()[k]*.5)
        assert p.grad is None and not p.requires_grad
    for k,b in teacher.named_buffers():
        assert torch.equal(b,bn_after_labeled[k])
    assert any(not torch.equal(v,original[k]) for k,v in student.named_parameters())
    assert all(mod.training for mod in student.modules() if isinstance(mod,torch.nn.BatchNorm2d))


def test_bn_modes_restored_on_exception():
    model=UNet(1,channels=(2,4));model.train()
    modules=[x for x in model.modules() if isinstance(x,torch.nn.BatchNorm2d)]
    modules[0].eval();before=[x.training for x in modules]
    with pytest.raises(RuntimeError), m.fixed_bn_stats(model):
        assert not any(x.training for x in modules)
        raise RuntimeError('synthetic failure')
    assert [x.training for x in modules]==before


def test_no_running_stats_bn_rejected():
    with pytest.raises(ValueError), m.fixed_bn_stats(torch.nn.BatchNorm2d(2,track_running_stats=False)):
        pass


def test_zero_consistency_weight_exact_supervised_parameter_and_optimizer_parity():
    torch.manual_seed(13)
    control=UNet(1,channels=(2,4));student=copy.deepcopy(control)
    teacher=m.make_teacher(student)
    optimizers=[torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
                for net in (control,student)]
    for step in range(3):
        x=torch.randn(2,1,16,16);target=torch.rand(2,1,16,16)
        for net,optimizer in zip((control,student),optimizers):
            net.train();optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x),target)
            if net is student:
                a,b,_=m.paired_unlabeled_views(x,seed=100+step)
                with torch.no_grad():teacher_prob=teacher(b).sigmoid()
                with m.fixed_bn_stats(student):
                    extra,_=m.consistency_loss(student(a),teacher_prob,confidence=.5)
                loss=loss+0*extra
            loss.backward();optimizer.step()
        m.update_teacher(student,teacher,completed_updates=step+1)
        assert all(torch.equal(v,control.state_dict()[k]) for k,v in student.state_dict().items())
        a,b=[opt.state_dict()['state'] for opt in optimizers]
        assert all(torch.equal(v,b[k][key]) for k,row in a.items() for key,v in row.items())


@pytest.mark.parametrize('fault',['count','decay','mode','grad','schema','nan'])
def test_ema_rejects_before_mutation(fault):
    student=UNet(1,channels=(2,4));teacher=m.make_teacher(student)
    args={'completed_updates':1,'decay':.999}
    if fault=='count':args['completed_updates']=0
    if fault=='decay':args['decay']=1.
    if fault=='mode':teacher.train()
    if fault=='grad':next(teacher.parameters()).requires_grad_(True)
    if fault=='schema':student.register_buffer('extra',torch.ones(1))
    if fault=='nan':
        with torch.no_grad():next(student.parameters()).fill_(float('nan'))
    before=copy.deepcopy(teacher.state_dict())
    with pytest.raises(ValueError):m.update_teacher(student,teacher,**args)
    assert all(torch.equal(v,before[k]) for k,v in teacher.state_dict().items())


def test_views_share_geometry_and_preserve_global_rng_and_source():
    x=torch.arange(2*16*16,dtype=torch.float32).reshape(2,1,16,16)/512
    before=x.clone();rng=torch.get_rng_state().clone()
    a,b,spatial=m.paired_unlabeled_views(x,seed=19,noise_std=0)
    assert torch.equal(rng,torch.get_rng_state()) and torch.equal(before,x)
    assert not torch.equal(a,b)
    aa,bb,ss=m.paired_unlabeled_views(x,seed=19,noise_std=0)
    assert torch.equal(a,aa) and torch.equal(b,bb) and torch.equal(spatial,ss)
    # Positive affine photometry preserves rank within the exact shared geometry.
    for i in range(2):
        assert torch.equal(a[i].flatten().argsort(),spatial[i].flatten().argsort())
        assert torch.equal(b[i].flatten().argsort(),spatial[i].flatten().argsort())


def test_consistency_detaches_teacher_and_handles_no_confident_pixels():
    student=torch.zeros(2,1,4,4,requires_grad=True)
    teacher=torch.full_like(student,.5,requires_grad=True)
    loss,diagnostics=m.consistency_loss(student,teacher)
    loss.backward()
    assert loss==0 and torch.equal(student.grad,torch.zeros_like(student))
    assert teacher.grad is None and diagnostics['accepted_fraction']==0
    student.grad=None
    teacher=torch.full_like(student,.9,requires_grad=True)
    loss,diagnostics=m.consistency_loss(student,teacher)
    loss.backward()
    assert torch.all(student.grad<0) and teacher.grad is None
    assert diagnostics['accepted_foreground_pixels']==32
    assert diagnostics['accepted_background_pixels']==0


@pytest.mark.parametrize('fault',['nan','range','shape','confidence'])
def test_consistency_invalid(fault):
    student=torch.zeros(2,1,4,4,requires_grad=True);teacher=torch.full_like(student,.9)
    confidence=.8
    if fault=='nan':teacher.fill_(float('nan'))
    if fault=='range':teacher.fill_(1.1)
    if fault=='shape':teacher=teacher[:1]
    if fault=='confidence':confidence=.1
    with pytest.raises(ValueError):m.consistency_loss(student,teacher,confidence=confidence)
