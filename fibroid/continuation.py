"""New isolated continuation experiments; legacy training entry points unchanged.

Fixed fold-0 W0 -> train/validation only. Supports three sampling arms, auxiliary
anatomy, center-initialized 2.5D context and an RSC schedule. No test inference,
no implicit resume, no counterfactual efficacy or limited-data claim.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import SliceDataset, augment, load_cases, load_meta, split_patients
from .experiment import atomic_write_json, file_sha256, split_hash
from .frozen_bn import FrozenBNRunningStats
from .losses import DiceBCELoss
from .model import UNet
from .rsc_suppress import ChannelRSCSuppressor
from .train import predict_volume
from .train_rsc5 import (W0_EXPECTED_SHA256, assert_finite_parameters,
    assert_finite_gradients, build_report_from_probabilities, digest_tensor_batch)

ARMS = ("slice_uniform", "patient_uniform", "lesion_balanced", "anatomy", "context3", "rsc_schedule", "rsc_continuous")
ENTITY = "elvayu-stanford-university"
PROJECT = "umd-fibroid"
BASE = "https://api.forge.coreweave.com"


class AnatomyUNet(UNet):
    """Same binary main head and W0; aux head cannot constrain inference masks."""
    def __init__(self, slices=1, channels=(32, 64, 128, 256)):
        super().__init__(slices, channels=channels)
        self.anatomy_head = nn.Conv2d(channels[0], 2, 1)
        self.aux_logits = None

    def decode_from_bottleneck(self, x, skips):
        for up, dec, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        self.aux_logits = self.anatomy_head(x) if self.training else None
        return self.head(x)


def load_w0(model, path, slices):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    weights = dict(ckpt["model"])
    key = "encoders.0.0.weight"
    if slices != 1:
        old = weights[key]
        expanded = torch.zeros(old.shape[0], slices, *old.shape[2:], dtype=old.dtype)
        expanded[:, slices // 2] = old[:, 0]
        weights[key] = expanded
    incompat = model.load_state_dict(weights, strict=False)
    if set(incompat.missing_keys) != {"anatomy_head.weight", "anatomy_head.bias"} or incompat.unexpected_keys:
        raise RuntimeError(f"W0 architecture mismatch: {incompat}")


class AnatomySlices(SliceDataset):
    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        c, z = self.index[index]
        mask = self.cases[c]["labels"][z]
        # Separate binary targets; each warped identically to myoma by augment().
        extra = torch.stack([mask == 1, mask == 2]).float()
        return image, torch.cat([target, extra])


def load_labeled_cases(cache, ids):
    cases = load_cases(cache, ids)
    for case in cases:
        with np.load(Path(cache) / f"{case['id']}.npz") as data:
            case["labels"] = torch.from_numpy(data["mask"].copy())
    return cases


def sampling_weights(cases, mode):
    """Train-only distribution. Component balancing does not consult val labels.

    Balanced: 50% patient-uniform slices, 25% patient/component-uniform lesion
    slices, 25% patient-uniform negative slices containing wall/cavity. Missing
    strata fall back to that patient's uniform distribution. No hard-negative
    prediction mining; 'negative' here means annotation-negative for myoma.
    """
    chunks = []
    for case in cases:
        truth = case["myoma"].numpy().astype(bool)
        depth = len(truth)
        uniform = np.ones(depth, np.float64) / depth
        if mode == "slice_uniform":
            chunks.append(np.ones(depth, np.float64))
            continue
        if mode != "lesion_balanced":
            chunks.append(uniform)
            continue
        components, n = ndimage.label(truth)  # 3D six-connectivity as existing metrics.
        component_dist = np.zeros(depth, np.float64)
        for k in range(1, n + 1):
            zs = np.flatnonzero((components == k).any(axis=(1, 2)))
            component_dist[zs] += 1.0 / (n * len(zs))
        if not n:
            component_dist = uniform.copy()
        labels = case["labels"].numpy()
        negative = ~truth.any(axis=(1, 2)) & np.isin(labels, [1, 2]).any(axis=(1, 2))
        negative_dist = negative / negative.sum() if negative.any() else uniform
        chunks.append(.50 * uniform + .25 * component_dist + .25 * negative_dist)
    weights = np.concatenate(chunks)
    weights /= weights.sum()
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise RuntimeError("Invalid sampler weights")
    return torch.from_numpy(weights)


def augment_seeded(images, targets, seed):
    """Augmentation stream independent of sampler, model, auxiliary head and logs."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return augment(images, targets)


def suppressed(arm, epoch):
    return arm == "rsc_continuous" or (arm == "rsc_schedule" and 4 <= epoch <= 9)


def numeric_summary(report):
    return {k: v for k, v in report["summary"].items() if isinstance(v, (int, float))}


def evaluate(model, cases, train_cases, slices, device, bn, criterion, phase):
    model.eval(); bn.enforce(model)
    probabilities, losses = [], []
    for case in cases:
        prob = predict_volume(model, case, slices, device)
        if not np.isfinite(prob).all():
            raise FloatingPointError("Nonfinite predictions")
        probabilities.append(prob)
        p = torch.from_numpy(prob).float().clamp(1e-7, 1-1e-7)
        y = case["myoma"].float()
        losses.append(float(F.binary_cross_entropy(p, y) + 1 - (2*(p*y).sum()+1)/(p.sum()+y.sum()+1)))
    bn.assert_unchanged(model, label=phase)
    report = build_report_from_probabilities(cases, probabilities, train_cases, phase=phase)
    report["summary"][f"{phase}/loss_patient_mean"] = float(np.mean(losses))
    return report


def save_checkpoint(path, model, optimizer, epoch, best_epoch, best_dice, config, generator, suppressor, bn):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
        "best_epoch": best_epoch, "best_dice": best_dice, "config": config,
        "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_rng": generator.get_state(), "mask_stream": suppressor.state_dict(),
        "frozen_bn": {k: v.detach().cpu().clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}}
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp); temp.replace(path)


def serial_report(report):
    return {k: v for k, v in report.items() if k not in ("probabilities", "overlays")}


def export_qualitative(out, cases, report, phase):
    """Complete slice evidence, not only selected good examples. No test cases."""
    folder = out / "qualitative" / phase
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, prob in zip(cases, report["probabilities"]):
        pid = case["id"]
        truth = case["myoma"].numpy()
        images = case["image"].float().numpy()
        labels = case["labels"].numpy()
        np.savez_compressed(folder / f"{pid}.npz", probability=prob.astype(np.float32))
        low, high = np.percentile(images, [.5, 99.5])
        pred = prob >= .5
        for z in range(len(images)):
            gray = (np.clip((images[z]-low)/max(high-low,1e-8),0,1)*255).astype(np.uint8)
            rgb = np.repeat(gray[...,None], 3, axis=-1)
            gt, pd = truth[z], pred[z]
            panels = [rgb.copy() for _ in range(4)]
            def tint(panel, mask, color):
                panel[mask] = (.45 * panel[mask] + .55*np.array(color)).astype(np.uint8)
            tint(panels[1], gt, (40,210,240)); tint(panels[2], pd, (255,205,35))
            tint(panels[3], gt & pd, (40,240,100))
            tint(panels[3], gt & ~pd, (40,210,240)); tint(panels[3], ~gt & pd, (255,65,165))
            montage = Image.fromarray(np.concatenate(panels, axis=1))
            relative = f"qualitative/{phase}/{pid}_{z:03d}.jpg"
            montage.save(out / relative, quality=88)
            tp = int((gt & pd).sum()); fp = int((~gt & pd).sum()); fn = int((gt & ~pd).sum())
            rows.append({"patient":pid, "slice":z, "image":relative,
                "slice_dice": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0,
                "tp":tp,"fp":fp,"fn":fn,"gt_pixels":int(gt.sum()),
                "fp_wall":int((pd & ~gt & (labels[z]==1)).sum()),
                "fp_background":int((pd & ~gt & (labels[z]==0)).sum())})
    atomic_write_json(out / f"qualitative_{phase}.json", {"phase":phase,"split":"validation","threshold":.5,
        "panel_order":["input", "ground truth (cyan)","prediction (yellow)","TP green/FN cyan/FP pink"],
        "n_patients":len(cases),"n_slices":len(rows),"rows":rows})
    return rows


def train_experiment(args):
    if args.arm not in ARMS or args.fold != 0 or args.epochs != 12:
        raise ValueError("Only pre-specified fold-0 twelve-epoch pilot supported")
    out = Path(args.out)
    if out.exists():
        raise RuntimeError(f"No overwrite or implicit resume: {out}")
    if file_sha256(args.w0) != W0_EXPECTED_SHA256:
        raise RuntimeError("Immutable W0 checksum mismatch")
    train_ids, val_ids, test_ids = split_patients(load_meta(args.cache), 0)
    if (len(train_ids),len(val_ids),len(test_ids)) != (204,36,60):
        raise RuntimeError("Unexpected splits")
    if set(train_ids)&set(val_ids) or set(train_ids+val_ids)&set(test_ids):
        raise RuntimeError("Split leakage")
    # Only training/validation pixels are loaded; test IDs only validate disjointness.
    train_cases = load_labeled_cases(args.cache, train_ids)
    val_cases = load_labeled_cases(args.cache, val_ids)
    slices = 3 if args.arm == "context3" else 1
    sampling = args.arm if args.arm in ("slice_uniform","patient_uniform","lesion_balanced") else "slice_uniform"
    dataset = AnatomySlices(train_cases, slices)
    steps_per_epoch = len(dataset) // args.batch_size
    weights = sampling_weights(train_cases, sampling)
    config = {"campaign":"elva_20261127", "arm":args.arm,"fold":0,"seed":args.seed,
        "slices":slices,"sampling":sampling,"replacement":True,"additional_epochs":args.epochs,
        "batch_size":args.batch_size,"steps_per_epoch":steps_per_epoch,"lr":1e-4,"weight_decay":1e-4,
        "frozen_bn_running_stats":True,"bn_affine_trainable":True,"validation_only":True,
        "n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients_not_loaded":len(test_ids),
        "split_hash":split_hash(train_ids,val_ids,test_ids),"w0_sha256":file_sha256(args.w0),
        "source_commit":args.source_commit,"source_sha256":args.source_sha256,
        "auxiliary_weight":.2 if args.arm == "anatomy" else 0.,"threshold":.5,
        "sampler_weights_sha256":hashlib.sha256(weights.numpy().tobytes()).hexdigest(),
        "context_initialization":"center-only W0, zero neighbor kernels",
        "note":"New replacement-sampling control, NOT numerically identical to historical shuffled control."
    }
    out.mkdir(parents=True, exist_ok=False)
    atomic_write_json(out / "config.json",config)
    atomic_write_json(out / "split_ids.json", {"train":train_ids,"validation":val_ids,"test_not_loaded":test_ids})
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = AnatomyUNet(slices).to(device)
    load_w0(model,args.w0,slices)
    bn = FrozenBNRunningStats(model); bn.enforce(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4,weight_decay=1e-4)
    criterion = DiceBCELoss()
    generator = torch.Generator().manual_seed(args.seed)
    suppressor = ChannelRSCSuppressor.from_arm("rsc5", mask_seed=args.seed)
    # Initialize and verify logging before spending on training; fail closed on auth.
    import wandb
    run = wandb.init(entity=ENTITY,project=PROJECT,group=args.group,name=args.arm,
        config=config,dir=str(out),settings=wandb.Settings(base_url=BASE),job_type="continuation_train")
    atomic_write_json(out / "wandb.json", {"id":run.id,"entity":ENTITY,"project":PROJECT,
        "url":f"https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{run.id}"})
    history = []
    best_dice, best_epoch = -1., 0
    try:
        initial = evaluate(model,val_cases,train_cases,slices,device,bn,criterion,"val")
        initial_dice = float(np.mean([p["dice"] for p in initial["patients"]]))
        if abs(initial_dice-.5170988943) > 1e-4:
            raise RuntimeError(f"W0 parity failed: {initial_dice}")
        best_dice = initial_dice
        atomic_write_json(out / "epoch_zero.json",serial_report(initial))
        save_checkpoint(out/"best.pt",model,optimizer,0,0,best_dice,config,generator,suppressor,bn)
        run.define_metric("epoch")
        run.define_metric("val/*",step_metric="epoch")
        run.define_metric("train/*",step_metric="epoch")
        run.log({"epoch":0,"val/dice":initial_dice,**numeric_summary(initial)})
        for epoch in range(1,args.epochs+1):
            start = time.time()
            # Fresh keyed RNG: every arm shares augmentation seeds and sampler uniforms.
            generator.manual_seed(args.seed*100000 + epoch)
            sampler = WeightedRandomSampler(weights,steps_per_epoch*args.batch_size,True,generator=generator)
            loader = DataLoader(dataset,batch_size=args.batch_size,sampler=sampler,num_workers=0)
            model.train(); bn.enforce(model); suppressor.set_epoch(epoch)
            total,aux_total,stream = 0.,0.,hashlib.sha256()
            for step,(images,all_targets) in enumerate(loader):
                images,all_targets = augment_seeded(images,all_targets,args.seed*1000000+epoch*10000+step)
                stream.update(digest_tensor_batch(images,all_targets).encode())
                images,all_targets = images.to(device),all_targets.to(device)
                targets = all_targets[:,:1]
                optimizer.zero_grad(set_to_none=True)
                suppressor.set_target(targets)
                logits = model(images,suppress_fn=suppressor if suppressed(args.arm,epoch) else None)
                loss = criterion(logits,targets)
                aux = F.binary_cross_entropy_with_logits(model.aux_logits,all_targets[:,1:]) if args.arm == "anatomy" else loss.new_zeros(())
                loss = loss + config["auxiliary_weight"]*aux
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite forward")
                loss.backward(); assert_finite_gradients(model,f"epoch{epoch}")
                optimizer.step(); assert_finite_parameters(model,f"epoch{epoch}")
                bn.assert_unchanged(model,label=f"epoch{epoch}")
                total += float(loss.detach()); aux_total += float(aux.detach())
            report = evaluate(model,val_cases,train_cases,slices,device,bn,criterion,"val")
            dice = float(np.mean([p["dice"] for p in report["patients"]]))
            if dice > best_dice:
                best_dice,best_epoch=dice,epoch
                save_checkpoint(out/"best.pt",model,optimizer,epoch,best_epoch,best_dice,config,generator,suppressor,bn)
            save_checkpoint(out/"last.pt",model,optimizer,epoch,best_epoch,best_dice,config,generator,suppressor,bn)
            row = {"epoch":epoch,"train/loss":total/steps_per_epoch,"train/aux_loss":aux_total/steps_per_epoch,
                "val/dice":dice,"best/val_dice":best_dice,"best/epoch":best_epoch,"steps":steps_per_epoch,
                "stream_digest":stream.hexdigest(),"seconds":time.time()-start,**numeric_summary(report)}
            history.append(row)
            atomic_write_json(out/"history.json",history)
            atomic_write_json(out/f"epoch_{epoch:02d}.json",serial_report(report))
            run.log(row)
            print(json.dumps(row),flush=True)
        final = report
        atomic_write_json(out/"final_metrics.json",serial_report(final))
        export_qualitative(out,val_cases,final,"final")
        model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=False)["model"])
        best = evaluate(model,val_cases,train_cases,slices,device,bn,criterion,"best")
        atomic_write_json(out/"best_metrics.json",serial_report(best))
        rows = export_qualitative(out,val_cases,best,"best")
        table = wandb.Table(columns=["patient","slice","slice_dice","TP","FN","FP","input_GT_prediction_errors"])
        for row in rows:
            table.add_data(row["patient"],row["slice"],row["slice_dice"],row["tp"],row["fn"],row["fp"],
                wandb.Image(str(out/row["image"]),caption="Validation only: input | GT cyan | pred yellow | TP green/FN cyan/FP pink"))
        run.log({"qualitative/all_validation_slices":table,**numeric_summary(best)})
        for key,value in numeric_summary(best).items(): run.summary[key]=value
        run.summary["completed_epochs"]=args.epochs
        run.summary["best_epoch"]=best_epoch
        run.summary["qualitative_slices"]=len(rows)
        run.summary["w0_parity_dice"]=initial_dice
        run.summary["test_pixels_loaded"]=0
        artifact=wandb.Artifact(f"continuation-{args.arm}-{run.id}",type="validation-evidence")
        for p in sorted(out.glob("*.json")): artifact.add_file(str(p))
        run.log_artifact(artifact)
        run.finish()
        atomic_write_json(out/"COMPLETE.json", {"completed_epochs":args.epochs,"best_epoch":best_epoch,
            "best_dice":best_dice,"final_dice":dice,"w0_parity_dice":initial_dice,
            "qualitative_slices":len(rows),"test_pixels_loaded":0,"status":"complete"})
    except BaseException as exc:
        atomic_write_json(out/"FAILED.json", {"error":type(exc).__name__+": "+str(exc),"history_epochs":len(history)})
        run.finish(exit_code=1)
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--cache",required=True);p.add_argument("--w0",required=True);p.add_argument("--out",required=True)
    p.add_argument("--fold",type=int,default=0);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--epochs",type=int,default=12);p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--device",default="cuda");p.add_argument("--group",required=True)
    p.add_argument("--source-commit",required=True);p.add_argument("--source-sha256",required=True)
    train_experiment(p.parse_args())

if __name__ == "__main__": main()
