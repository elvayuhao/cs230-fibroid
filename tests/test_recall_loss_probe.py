import pytest
import torch
from fibroid.losses import DiceBCELoss
from campaigns.elva_20261127.recall_loss_probe import BCETverskyLoss

@pytest.mark.parametrize('seed',range(3))
def test_half_weight_equals_current_dice_bce_loss_and_gradients(seed):
    g=torch.Generator().manual_seed(seed)
    a=torch.randn(2,1,9,9,generator=g,requires_grad=True)
    b=a.detach().clone().requires_grad_();y=(torch.rand(2,1,9,9,generator=g)>.8).float()
    x=DiceBCELoss()(a,y);z=BCETverskyLoss(.5)(b,y)
    x.backward();z.backward()
    assert torch.allclose(x,z,atol=1e-6) and torch.allclose(a.grad,b.grad,atol=1e-7)

def test_more_fn_weight_increases_penalty_for_matched_fn_error():
    y=torch.tensor([1.,1.,0.,0.]);pred=torch.tensor([.9,.2,.01,.01])
    a=BCETverskyLoss(.5)(torch.logit(pred),y);b=BCETverskyLoss(.7)(torch.logit(pred),y)
    assert b>a

@pytest.mark.parametrize('target_value',[0.,1.])
def test_empty_or_full_target_finite_actual_optimizer_step(target_value):
    layer=torch.nn.Conv2d(1,1,3,padding=1);opt=torch.optim.AdamW(layer.parameters(),lr=1e-3)
    x=torch.randn(2,1,12,12);y=torch.full_like(x,target_value);before=layer.weight.detach().clone()
    loss=BCETverskyLoss()(layer(x),y);loss.backward();opt.step()
    assert torch.isfinite(loss) and all(torch.isfinite(v).all() for v in layer.parameters())
    assert not torch.equal(before,layer.weight)

@pytest.mark.parametrize('value',[0,1,float('nan'),-1])
def test_bad_weight_rejected(value):
    with pytest.raises(ValueError):BCETverskyLoss(value)

def test_bad_target_rejected_before_loss():
    with pytest.raises(ValueError):BCETverskyLoss()(torch.zeros(1),torch.tensor([3.]))
