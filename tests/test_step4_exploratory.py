"""Offline synthetic checks. No MRI/checkpoint/cloud reads in these tests."""
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("step4_candidate", ROOT / "campaigns/elva_20261127/step4_exploratory.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads(); torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def condition():
    rng = np.random.default_rng(10); raw = rng.uniform(.1, 1, (4, 256)); denom = np.ones(256) * 2
    norm = raw / denom
    return dict(measured_rms={k: .1 for k in m.ROLES}, sensitivity={
        "roles": {k: dict(raw_abs_diff=raw[i].tolist(), normalized=norm[i].tolist(), denom=denom.tolist()) for i,k in enumerate(m.ROLES)},
        "contrast_raw": (raw[0]-np.median(raw[1:], axis=0)).tolist(),
        "contrast_normalized": (norm[0]-np.median(norm[1:], axis=0)).tolist()})


def test_condition_actual_recomputation():
    d = condition(); raw, normalized, sham = m.validate_condition(d)
    np.testing.assert_allclose(raw / 2, normalized)
    assert sham.shape == (256,)


@pytest.mark.parametrize("mutation", ["nan", "dimension", "negative", "normalization", "contrast", "energy", "denominator"])
def test_condition_rejects(mutation):
    d = condition(); r = d["sensitivity"]["roles"]["lesion"]
    if mutation == "nan": r["raw_abs_diff"][0] = float("nan")
    if mutation == "dimension": r["normalized"].pop()
    if mutation == "negative": r["raw_abs_diff"][0] = -1
    if mutation == "normalization": r["normalized"][0] += 1
    if mutation == "contrast": d["sensitivity"]["contrast_raw"][0] += 1
    if mutation == "energy": d["measured_rms"]["sham0"] = .5
    if mutation == "denominator": r["denom"][0] = 0
    with pytest.raises(ValueError): m.validate_condition(d)


def test_ranking_loo_excludes_self_all_conditions_and_no_rng_consumption():
    rng = np.random.default_rng(0); scores = rng.normal(size=(12, 256)); sham = rng.normal(size=(12, 256))
    np.random.seed(99); before = np.random.get_state()
    p, s = m.build_protections(scores, sham)
    assert np.array_equal(before[1], np.random.get_state()[1])
    changed = scores.copy(); changed[3] += np.arange(256)*1e6
    p2, _ = m.build_protections(changed, sham)
    assert p["counterfactual"][3] == p2["counterfactual"][3]
    assert p["random"] == p2["random"] and len(set(p["random"][0])) == 13
    assert all(p["random"][0] == x for x in p["random"])
    assert p["sham"][0] == m.top_indices(np.median(sham[1:], axis=0), 13)
    assert len(s) == 12


def test_negative_and_tie_rules():
    p, signs = m.build_protections(-np.ones((12, 256)), -np.ones((12, 256)))
    assert p["counterfactual"][0] == list(range(13))
    assert all(s["protection_sign_mostly_negative"] for s in signs)
    with pytest.raises(ValueError): m.top_indices([1, float("nan")], 1)
    with pytest.raises(ValueError): m.build_protections(np.ones((2,256)), np.ones((2,256)))


def make_model():
    torch.manual_seed(3); model=m.UNet(1, channels=(2,4,8,16)); model.train(); m.FrozenBNRunningStats(model)
    return model


def test_exact_ordinary_rsc_parity_and_grad_flags():
    model=make_model(); x=torch.randn(2,1,16,16); y=(x > 0).float()
    for p in model.parameters(): p.grad=torch.ones_like(p)
    grads=[p.grad.clone() for p in model.parameters()]; flags=[v.training for v in model.modules()]
    old=m.ChannelRSCSuppressor("rsc5", mask_seed=m.SEED); old.set_target(y)
    new=m.ProtectedRSC([[],[]], count=1); new.set_target(y)
    a=model(x, suppress_fn=old); b=model(x, suppress_fn=new)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert old.last_stats == new.last_stats
    assert flags == [v.training for v in model.modules()]
    assert all(torch.equal(a,p.grad) for a,p in zip(grads,model.parameters()))


def test_protected_excluded_equal_count_eval_off():
    model=make_model(); x=torch.randn(2,1,16,16); y=(x > 0).float()
    s=m.ProtectedRSC([list(range(14)),list(range(14))],count=2); s.set_target(y)
    model(x,suppress_fn=s)
    assert sorted(map(len,s.actual_drops)) == [0,2]
    assert all(set(v) <= {14,15} for v in s.actual_drops)
    model.eval(); before=copy.deepcopy(s.state_dict())
    torch.testing.assert_close(model(x,suppress_fn=s),model(x),rtol=0,atol=0)
    assert s.state_dict() == before


@pytest.mark.parametrize("groups", [[[1,1],[]], [[-1],[]], [[17],[]], [[True],[]], [[],[],[]], [list(range(16)),[]]])
def test_invalid_protection_before_score(groups):
    model=make_model(); x=torch.randn(2,1,16,16)
    s=m.ProtectedRSC(groups,count=1); s.set_target((x>0).float())
    with pytest.raises(ValueError): model(x,suppress_fn=s)


def test_actual_five_arm_training_checkpoint_and_common_streams(tmp_path):
    model=make_model(); initial={k:v.clone() for k,v in model.state_dict().items()}; h=m.state_hash(initial)
    rng=np.random.default_rng(1); x=rng.normal(size=(4,1,16,16)).astype(np.float32); y=(x>.5).astype(np.float32)
    plans,_=m.build_protections(rng.normal(size=(4,16)),rng.normal(size=(4,16)),count=1)
    results, checkpoints=m.train_pair(x,y,initial,plans,widths=(2,4,8,16),count=1)
    assert m.state_hash(initial) == h
    assert sum(r["updates"] for r in results.values()) == 20
    comparable=lambda r:[(s["indices"],s["input_sha256"],s["target_sha256"],s["gate"]) for s in r["streams"]]
    for arm,r in results.items():
        assert r["initial_state_sha256"]==h and r["final_state_sha256"] != h
        assert r["optimizer_initially_empty"] and r["bn_buffers_unchanged"]
        assert comparable(r)==comparable(results["clean"])
        for selection in ("best","final"):
            path=tmp_path/f"{arm}_{selection}.pt"; torch.save(checkpoints[arm][selection],path)
            saved=torch.load(path,weights_only=True); assert saved["scientific_gate_cleared"] is False
            model.load_state_dict(saved["model"]); metrics,prob=m.measure(model,torch.from_numpy(x),torch.from_numpy(y))
            assert np.array_equal(prob,r[f"{selection}_probabilities"])
            assert metrics==r[selection]
        assert all(p["step"].item()==4 for p in checkpoints[arm]["final"]["optimizer"]["state"].values())


@pytest.mark.parametrize("problem", ["odd", "nan", "target", "plans", "epochs"])
def test_training_input_refusals(problem):
    x=np.ones((4,1,16,16),np.float32); y=x.copy(); plans={a:[[] for _ in range(4)] for a in m.ARMS}; epochs=2
    if problem=="odd": x=x[:3];y=y[:3]
    if problem=="nan": x[0,0,0,0]=np.nan
    if problem=="target": y[0,0,0,0]=2
    if problem=="plans": plans.pop("random")
    if problem=="epochs": epochs=3
    with pytest.raises(ValueError): m.train_pair(x,y,{},plans,epochs=epochs)


def test_files_hash_and_duplicate_refusal(tmp_path):
    p=tmp_path/'x.json';m.write_json(p,dict(value=1))
    assert m.read_json(p)["train_resubstitution_only"]
    with pytest.raises(FileExistsError): m.write_json(p,{})
    with pytest.raises(ValueError):m.read_bytes(p,'0'*64)
    with pytest.raises(ValueError):m.read_bytes(p,maximum=1)
    alias=tmp_path/'alias';alias.symlink_to(p)
    with pytest.raises(ValueError):m.read_bytes(alias)


@pytest.mark.parametrize("flag", list(m.FLAGS))
def test_result_labels_cannot_be_overridden(tmp_path, flag):
    path=tmp_path/'dishonest.json'
    with pytest.raises(ValueError, match="Required result label"):
        m.write_json(path,{flag:not m.FLAGS[flag]})
    assert not path.exists()


def test_scientific_import_does_not_import_network_sdk():
    import subprocess
    script='''import sys,importlib.abc,runpy
class Refuse(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,*args):
  if fullname.split('.')[0] in {'modal','wandb'}: raise RuntimeError('forbidden SDK '+fullname)
sys.meta_path.insert(0,Refuse())
runpy.run_path('campaigns/elva_20261127/step4_exploratory.py',run_name='not_main')
'''
    result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stderr
