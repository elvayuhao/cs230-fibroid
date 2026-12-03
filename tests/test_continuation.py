import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import WeightedRandomSampler
from fibroid.continuation import (AnatomyUNet,AnatomySlices,sampling_weights,augment_seeded,
    load_w0,suppressed,export_qualitative,save_checkpoint)
from fibroid.continuation_budget import preflight
from fibroid.model import UNet
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.rsc_suppress import ChannelRSCSuppressor

def case(name,depth):
    labels=torch.zeros(depth,32,32,dtype=torch.uint8)
    labels[:,2:8,2:8]=1;labels[:,10:12,10:12]=2
    labels[1,16:18,16:18]=3
    return {"id":name,"labels":labels,"myoma":labels==3,"image":torch.randn(depth,32,32),"voxel_ml":1.}

def test_balancing_equal_patient_mass_and_negative_support():
    cases=[case("a",3),case("b",9)]
    for mode in ["patient_uniform","lesion_balanced"]:
        w=sampling_weights(cases,mode)
        assert float(w[:3].sum())==pytest.approx(.5)
        assert float(w[3:].sum())==pytest.approx(.5)
        assert torch.all(w>0)
    w=sampling_weights(cases,"slice_uniform")
    assert float(w[:3].sum())==pytest.approx(.25)
    w=sampling_weights(cases,"lesion_balanced")
    assert w[4] > w[3]  # positive slice upweighted, negatives still retained.

def test_component_distribution_not_pixel_area():
    c=case("a",5);c["labels"].zero_()
    c["labels"][0,1,1]=3;c["labels"][4,10:20,10:20]=3;c["myoma"]=c["labels"]==3
    w=sampling_weights([c],"lesion_balanced")
    assert w[0]==w[4]  # one-voxel and 100-voxel components equal probability.

def test_absent_strata_safe():
    c=case("a",4);c["labels"].zero_();c["myoma"].zero_()
    np.testing.assert_allclose(sampling_weights([c],"lesion_balanced"),.25)

def test_seeded_augment_shared_masks_and_rng():
    x=torch.randn(3,1,32,32);y=torch.ones(3,3,32,32)
    before=torch.get_rng_state().clone()
    a,b=augment_seeded(x,y,7)
    assert torch.equal(before,torch.get_rng_state())
    c,d=augment_seeded(x,y,7)
    assert torch.equal(a,c) and torch.equal(b,d) and torch.equal(b[:,0],b[:,1])

def test_dataset_context_and_targets():
    c=case("a",3);ds=AnatomySlices([c],3)
    x,y=ds[0]
    assert x.shape==(3,32,32) and y.shape==(3,32,32)
    assert torch.equal(x[0],x[1])
    assert torch.equal(y[0].bool(),c["myoma"][0])

@pytest.mark.parametrize("slices",[1,3])
def test_w0_exact_forward_and_frozen_bn(tmp_path,slices):
    torch.set_num_threads(2);torch.manual_seed(42)
    original=UNet(1,channels=(4,8,16,32)).eval()
    path=tmp_path/"w0.pt";torch.save({"model":original.state_dict()},path)
    model=AnatomyUNet(slices,channels=(4,8,16,32))
    load_w0(model,path,slices);model.eval()
    x=torch.randn(2,slices,32,32)
    with torch.no_grad():
        torch.testing.assert_close(model(x),original(x[:,slices//2:slices//2+1]),atol=1e-7,rtol=1e-6)
    bn=FrozenBNRunningStats(model);model.train();bn.enforce(model)
    pred=model(x);loss=pred.mean()+.2*model.aux_logits.mean();loss.backward()
    assert model.anatomy_head.weight.grad is not None
    assert model.encoders[0][0].weight.grad is not None
    bn.assert_unchanged(model)

def test_uniform_comparison_input_stream():
    cs=[case("a",4),case("b",6)]
    w=sampling_weights(cs,"slice_uniform")
    def ids():return list(WeightedRandomSampler(w,20,True,generator=torch.Generator().manual_seed(2)))
    assert ids()==ids()

def test_schedule_has_equal_total_epochs():
    assert [e for e in range(1,13) if suppressed("rsc_schedule",e)]==list(range(4,10))
    assert all(suppressed("rsc_continuous",e) for e in range(1,13))
    assert not any(suppressed("slice_uniform",e) for e in range(1,13))

def test_qualitative_all_slices_and_no_overwrite(tmp_path):
    c=case("a",3);prob=c["myoma"].numpy().astype(np.float32)
    rows=export_qualitative(tmp_path,[c],{"probabilities":[prob]},"best")
    assert len(rows)==3 and all(r["slice_dice"]==1 for r in rows)
    assert all((tmp_path/r["image"]).is_file() for r in rows)
    with pytest.raises(FileExistsError):export_qualitative(tmp_path,[c],{"probabilities":[prob]},"best")

def test_budget_same_ledger_fail_closed():
    ledger={"entries":[{"job":"old","estimated_usd":11.5}],"reservations":[],"estimated_spent_usd":11.5}
    assert preflight(ledger,"new",3.6666667)==pytest.approx(24.8333333)
    with pytest.raises(RuntimeError):preflight(ledger,"old",1)
    with pytest.raises(RuntimeError):preflight(ledger,"new",30)
    with pytest.raises(RuntimeError):preflight(ledger,"new",1,True)
    bad=copy.deepcopy(ledger);bad["reservations"]=[{"job":"active","open":True}]
    with pytest.raises(RuntimeError):preflight(bad,"new",1)
    with pytest.raises(RuntimeError):preflight({},"new",1)

def test_snapshot_has_optimizer_rng_and_bn(tmp_path):
    model=AnatomyUNet(1,channels=(4,8,16,32));bn=FrozenBNRunningStats(model)
    opt=torch.optim.AdamW(model.parameters());gen=torch.Generator().manual_seed(1)
    sup=ChannelRSCSuppressor.from_arm("rsc5",mask_seed=1)
    save_checkpoint(tmp_path/"last.pt",model,opt,2,1,.5,{},gen,sup,bn)
    obj=torch.load(tmp_path/"last.pt",weights_only=False)
    assert {"optimizer","torch_rng","numpy_rng","python_rng","loader_rng","mask_stream","frozen_bn"}<=obj.keys()

def test_no_test_loader_and_no_legacy_source_edits():
    import inspect
    from fibroid.continuation import train_experiment
    src=inspect.getsource(train_experiment)
    assert "load_labeled_cases(args.cache, test_ids)" not in src
    assert "load_labeled_cases(args.cache, train_ids)" in src
    assert "load_labeled_cases(args.cache, val_ids)" in src

@pytest.mark.parametrize("arm",["slice_uniform","patient_uniform","lesion_balanced","anatomy","context3","rsc_schedule","rsc_continuous"])
def test_actual_twelve_epoch_runner_with_mocked_remote_and_parity_fixture(tmp_path,monkeypatch,arm):
    """Real optimization/export/checkpoints; tiny fixtures, not scientific metrics."""
    import fibroid.continuation as c
    from types import SimpleNamespace
    torch.set_num_threads(2)
    trids=[f"t{i}" for i in range(204)];vaids=[f"v{i}" for i in range(36)];teids=[f"x{i}" for i in range(60)]
    monkeypatch.setattr(c,"load_meta",lambda _: {})
    monkeypatch.setattr(c,"split_patients",lambda *_:(trids,vaids,teids))
    loaded=[]
    def load(_,ids):
        loaded.append(ids);assert ids in [trids,vaids]
        return [case(ids[0],3),case(ids[1],3)]
    monkeypatch.setattr(c,"load_labeled_cases",load)
    original_class=c.AnatomyUNet
    monkeypatch.setattr(c,"AnatomyUNet",lambda slices:original_class(slices,channels=(4,8,16,32)))
    w0=tmp_path/"w0.pt";torch.save({"model":UNet(1,channels=(4,8,16,32)).state_dict()},w0)
    monkeypatch.setattr(c,"W0_EXPECTED_SHA256",c.file_sha256(w0))
    actual_eval=c.evaluate
    calls=[]
    def eval_fixture(*a,**kw):
        result=actual_eval(*a,**kw);calls.append(1)
        if len(calls)==1:
            for row in result["patients"]:row["dice"]=.5170988943
        return result
    monkeypatch.setattr(c,"evaluate",eval_fixture)
    import wandb
    run=SimpleNamespace(id="test",summary={},define_metric=lambda *a,**k:None,
        log=lambda *a,**k:None,log_artifact=lambda *a,**k:None,finish=lambda *a,**k:None)
    monkeypatch.setattr(wandb,"init",lambda **_:run)
    args=SimpleNamespace(arm=arm,fold=0,epochs=12,out=str(tmp_path/arm),w0=str(w0),cache="fixture",
        batch_size=3,seed=0,source_commit="0"*40,source_sha256="a"*64,device="cpu",group="test")
    c.train_experiment(args)
    assert loaded==[trids,vaids]
    summary=json.loads((tmp_path/arm/"COMPLETE.json").read_text())
    assert summary["completed_epochs"]==12 and summary["test_pixels_loaded"]==0
    assert summary["qualitative_slices"]==6
    assert len(json.loads((tmp_path/arm/"history.json").read_text()))==12
    for name in ["best.pt","last.pt"]:
        ckpt=torch.load(tmp_path/arm/name,weights_only=False)
        assert "optimizer" in ckpt and "mask_stream" in ckpt
