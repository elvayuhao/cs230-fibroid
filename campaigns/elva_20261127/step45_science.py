"""Full exploratory Step4/5 scientific loop; no cloud/budget/live entry point.

The production worker (separate scope) must seal rankings before loading any
validation pixels, bind raw W0/data/source and enforce all launch/runtime gates.
Synthetic tests execute this same loop at small spatial/model/batch dimensions,
but retain all nine arms and twelve epochs. Nothing here launches a provider.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from fibroid.model import UNet
from fibroid.losses import DiceBCELoss
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.paired_continuation import batches, assert_batch_match, validate_split
from fibroid.continuation import evaluate, serial_report
from fibroid.paired_augmentation import tensor_digest
from fibroid.rsc_suppress import select_gated_indices
from fibroid.train import capture_rng
from fibroid.train_rsc5 import assert_finite_gradients, assert_finite_parameters, W0_EXPECTED_VAL_DICE
from campaigns.elva_20261127.step4_exploratory import (
    ProtectedRSC, validate_condition, top_indices, state_hash, PIDS, METHODS, DOSES,
)

IDENTITY = "step45_full_v1"
ARMS = ("clean", "rsc_continuous", "cf_continuous", "sham_continuous", "random_continuous",
        "rsc_schedule", "cf_schedule", "sham_schedule", "random_schedule")
PRIMARY = (("cf_continuous", "rsc_continuous"), ("cf_schedule", "rsc_schedule"))
FLAGS = dict(exploratory_full_study=True, train_resubstitution_only=False,
             scientific_gate_cleared=False, healthy_tissue_verified=False,
             does_not_supersede_stage3b_hold=True)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def labeled(value, synthetic_only):
    if type(synthetic_only) is not bool:
        raise ValueError("Explicit boolean synthetic provenance required")
    required = {**FLAGS, "synthetic_only": synthetic_only}
    for k, v in required.items():
        if k in value and value[k] is not v:
            raise ValueError(f"Conflicting required label: {k}")
    return {**value, **required}


@dataclass(frozen=True)
class Settings:
    synthetic_only: bool = False

    def __post_init__(self):
        if type(self.synthetic_only) is not bool:
            raise ValueError("Explicit synthetic status required")

    @property
    def widths(self): return (2, 4, 8, 16) if self.synthetic_only else (32, 64, 128, 256)
    @property
    def steps(self): return 2 if self.synthetic_only else 291
    @property
    def batch(self): return 2 if self.synthetic_only else 16
    @property
    def count(self): return 1 if self.synthetic_only else 13
    @property
    def size(self): return 16 if self.synthetic_only else 256
    @property
    def cohort(self): return ("train0", "train1", "train2") if self.synthetic_only else PIDS


def active(arm, epoch):
    if arm not in ARMS or type(epoch) is not int or not 1 <= epoch <= 12:
        raise ValueError("Unknown arm/epoch")
    return arm != "clean" and (arm.endswith("_continuous") or 4 <= epoch <= 9)


def _kind(arm):
    if arm not in ARMS: raise ValueError("Unknown arm")
    return arm.split("_")[0]


def build_ranking(records, split, settings=Settings()):
    """IDs and saved numeric records ONLY. Caller must hash raw input bytes.

    Mapping keys: (patient, editor). All doses/roles recomputed, not accepted
    summary vectors. Does not read MRI or any validation/test labels.
    """
    validate_split(split)
    cohort = settings.cohort
    if not set(cohort) <= set(split["train"]):
        raise ValueError("Ranking cohort must be entirely TRAIN")
    if set(records) != {(pid, method) for pid in cohort for method in METHODS}:
        raise ValueError("Exact ranking patient/editor membership required")
    normalized, sham, raw_hashes = [], [], {}
    for pid in cohort:
        nv, sv = [], []
        for method in METHODS:
            d = records[pid, method]
            if (d.get("id") != pid or d.get("method") != method or d.get("status") != "complete"
                    or set(d.get("dose_results", {})) != set(DOSES)):
                raise ValueError("Ranking record identity/dose mismatch")
            raw_hashes[f"{pid}/{method}"] = sha(json_bytes(d))
            for dose in DOSES:
                _, n, s = validate_condition(d["dose_results"][dose], settings.widths[-1])
                nv.append(n); sv.append(s)
        normalized.append(np.mean(nv, axis=0)); sham.append(np.mean(sv, axis=0))
    normalized, sham = np.array(normalized), np.array(sham)
    random_set = np.random.default_rng(20261203).choice(settings.widths[-1], settings.count, replace=False).tolist()
    plans, signs = {}, {}
    for pid in split["train"]:
        indices = [i for i, other in enumerate(cohort) if other != pid]
        cf = np.median(normalized[indices], axis=0); sh = np.median(sham[indices], axis=0)
        chosen = top_indices(cf, settings.count)
        plans[pid] = dict(clean=[], rsc=[], cf=chosen, sham=top_indices(sh, settings.count), random=list(random_set))
        signs[pid] = dict(ranking_patients=[cohort[i] for i in indices], selected_scores=cf[chosen].tolist(),
                          negative_count=int((cf[chosen] < 0).sum()))
    return labeled(dict(schema="step45-ranking-v1", cohort=list(cohort), split=copy.deepcopy(split),
        channels=settings.widths[-1], protect_count=settings.count, methods=list(METHODS), doses=list(DOSES),
        plans=plans, signs=signs, record_content_sha256=raw_hashes,
        historical_immutable_numeric_archive_verified=False), settings.synthetic_only)


def decode_ranking(raw, expected_sha, split, settings):
    if type(raw) is not bytes or len(raw) > 4 * 1024**2 or sha(raw) != expected_sha:
        raise ValueError("Sealed ranking bytes differ")
    d = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if d != labeled(d, settings.synthetic_only) or d.get("schema") != "step45-ranking-v1":
        raise ValueError("Ranking labels/schema missing")
    if (d["split"] != split or d["cohort"] != list(settings.cohort)
            or d["channels"] != settings.widths[-1] or d["protect_count"] != settings.count
            or d["methods"] != list(METHODS) or d["doses"] != list(DOSES)
            or set(d["plans"]) != set(split["train"])):
        raise ValueError("Ranking membership/settings mismatch")
    validate_split(split)
    if not set(settings.cohort) <= set(split["train"]): raise ValueError("Ranking leakage")
    for pid, plan in d["plans"].items():
        if set(plan) != {"clean", "rsc", "cf", "sham", "random"}: raise ValueError("Ranking kinds")
        for k, values in plan.items():
            n = 0 if k in ("clean", "rsc") else settings.count
            if len(values) != n or len(set(values)) != n or any(type(x) is not int or not 0 <= x < settings.widths[-1] for x in values):
                raise ValueError("Invalid protected channel inventory")
        expected_cohort = [x for x in settings.cohort if x != pid]
        if d["signs"][pid]["ranking_patients"] != expected_cohort: raise ValueError("LOO membership")
    return d


def validate_cases(train, val, split, settings):
    counts = (4, 2, 1) if settings.synthetic_only else (204, 36, 60)
    validate_split(split, counts)
    for cases, group in ((train, "train"), (val, "validation")):
        if [c["id"] for c in cases] != split[group]: raise ValueError("Loaded membership/order")
        for c in cases:
            x, y, labels = c["image"], c["myoma"], c["labels"]
            if (x.ndim != 3 or len(x) < 1 or x.shape[1:] != (settings.size, settings.size)
                    or x.shape != y.shape or x.shape != labels.shape or x.device.type != "cpu"
                    or y.device.type != "cpu" or labels.device.type != "cpu"
                    or x.dtype not in (torch.float16, torch.float32) or y.dtype != torch.bool
                    or not torch.isfinite(x).all() or not torch.isfinite(labels).all()
                    or not set(labels.unique().tolist()) <= set(range(5)) or not torch.equal(y, labels == 3)
                    or not np.isfinite(c["voxel_ml"]) or c["voxel_ml"] <= 0):
                raise ValueError("Invalid case arrays/labels/geometry")
    if not settings.synthetic_only and sum(len(c["image"]) for c in val) != 824:
        raise ValueError("Expected complete 824-slice validation")


def _write(path, raw):
    """Exclusive owned-child write; caller's worker holds the enclosing namespace."""
    path = Path(path)
    if path.is_symlink() or any(p.is_symlink() for p in path.parents):
        raise ValueError("Aliased output namespace")
    with path.open("xb") as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    if path.read_bytes() != raw: raise IOError("Output readback mismatch")
    return sha(raw)


def write_json(path, obj, settings):
    return _write(path, json_bytes(labeled(obj, settings.synthetic_only)))


def _checkpoint(path, model, optimizer, epoch, arm, ranking_sha, settings, best_epoch):
    import io
    rng = capture_rng()
    if next(model.parameters()).device.type == "mps":
        rng["mps"] = torch.mps.get_rng_state().clone()
    payload = labeled(dict(identity=IDENTITY, arm=arm, epoch=epoch, best_epoch=best_epoch,
        model=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
        rng=rng, state_sha256=state_hash(model.state_dict()), ranking_sha256=ranking_sha,
        settings=dict(widths=list(settings.widths), batch=settings.batch, steps=settings.steps, epochs=12,
                      lr=1e-4, weight_decay=1e-4, seed=0, threshold=.5)), settings.synthetic_only)
    buffer = io.BytesIO(); torch.save(payload, buffer)
    return _write(path, buffer.getvalue())


def _measure(model, val, train, bn):
    # No suppressor is supplied; predict_volume/evaluate force eval and frozen BN.
    with torch.no_grad():
        report = evaluate(model, val, train, 1, next(model.parameters()).device, bn, DiceBCELoss(), "val")
    dice = float(np.mean([p["dice"] for p in report["patients"]]))
    if not np.isfinite(dice): raise FloatingPointError("Nonfinite patient Dice")
    return report, dice


def _deadline(deadline):
    if not np.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError("Scientific deadline; no resume/retry")


def _export(out, cases, report, phase, settings):
    """Every slice, same four-panel convention as the frozen continuation code."""
    directory = out / "qualitative" / phase; directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for c, prob in zip(cases, report["probabilities"]):
        truth = c["myoma"].numpy(); images = c["image"].float().numpy(); labels = c["labels"].numpy()
        import io
        buff = io.BytesIO(); np.savez_compressed(buff, probability=prob.astype(np.float32))
        _write(directory / f"{c['id']}.npz", buff.getvalue())
        lo, hi = np.percentile(images, [.5, 99.5]); pred = prob >= .5
        for z in range(len(images)):
            gray = (np.clip((images[z]-lo)/max(hi-lo,1e-8), 0, 1)*255).astype(np.uint8)
            rgb = np.repeat(gray[..., None], 3, axis=-1); panels = [rgb.copy() for _ in range(4)]
            gt, pd = truth[z], pred[z]
            for index, mask, color in ((1,gt,(40,210,240)),(2,pd,(255,205,35)),
                    (3,gt&pd,(40,240,100)),(3,gt&~pd,(40,210,240)),(3,~gt&pd,(255,65,165))):
                panels[index][mask] = (.45*panels[index][mask]+.55*np.array(color)).astype(np.uint8)
            buff = io.BytesIO(); Image.fromarray(np.concatenate(panels, axis=1)).save(buff, format="JPEG", quality=88)
            name = f"{c['id']}_{z:03d}.jpg"; _write(directory/name, buff.getvalue())
            rows.append(dict(patient=c["id"], slice=z, image=f"qualitative/{phase}/{name}",
                tp=int((gt&pd).sum()), fp=int((~gt&pd).sum()), fn=int((gt&~pd).sum()),
                fp_wall=int((pd&~gt&(labels[z]==1)).sum()), fp_background=int((pd&~gt&(labels[z]==0)).sum())))
    write_json(out/f"qualitative_{phase}.json", dict(phase=phase, split="validation", threshold=.5,
        panels=["actual input", "GT cyan", "prediction yellow", "TP green / FN cyan / FP pink"], rows=rows), settings)


def run_study(train, val, split, initial, ranking_raw, ranking_sha, out, *, settings=Settings(), device="cpu", deadline):
    """All nine arms. Synthetic-only dimension switch is fixed, not an arm/epoch override.

    This pure scientific entry is NOT launch authorization or a data loader.
    The later fixed worker must bind source, trusted W0 bytes, runtime and IO order.
    """
    ranking = decode_ranking(ranking_raw, ranking_sha, split, settings)
    validate_cases(train, val, split, settings); _deadline(deadline)
    out = Path(out)
    if out.is_symlink() or any(p.is_symlink() for p in out.parents): raise ValueError("Aliased output")
    out.mkdir(exist_ok=False)
    initial_hash = state_hash(initial); common = {}; clean_states = {}; clean_reports = {}; all_results = {}
    write_json(out/"STARTED.json", dict(identity=IDENTITY, arms=list(ARMS), ranking_sha256=ranking_sha,
        initial_state_sha256=initial_hash, split=split, optimizer_updates_per_arm=12*settings.steps), settings)
    _write(out/"ranking.json", ranking_raw)
    try:
        for arm in ARMS:
            _deadline(deadline); dest=out/arm; dest.mkdir(); (dest/"streams").mkdir(); (dest/"epochs").mkdir()
            torch.manual_seed(0); np.random.seed(0); random.seed(0)
            model=UNet(1, channels=settings.widths).to(device); model.load_state_dict(initial, strict=True)
            bn=FrozenBNRunningStats(model); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
            if optimizer.state or state_hash(model.state_dict()) != initial_hash: raise RuntimeError("W0/optimizer mismatch")
            criterion=DiceBCELoss(); history=[]; checkpoints={}; best_epoch=0
            report, best_dice=_measure(model,val,train,bn)
            if not settings.synthetic_only and abs(best_dice-W0_EXPECTED_VAL_DICE)>1e-4:
                raise RuntimeError("Original W0 validation parity failed")
            initial_dice=best_dice
            for epoch in range(13):
                _deadline(deadline); started=time.monotonic(); rows=[]; loss_total=0.
                if epoch:
                    model.train();bn.enforce(model)
                    for step,(x,y,record) in enumerate(batches(train,1,settings.batch,epoch,0,settings.steps)):
                        _deadline(deadline)
                        if arm=="clean": common[epoch,step]=copy.deepcopy(record)
                        else: assert_batch_match(common[epoch,step],record)
                        if tensor_digest(x)!=record["full_augmented_input"] or tensor_digest(y)!=record["augmented_targets"]:
                            raise RuntimeError("Actual training batch differs from stream")
                        protected=[ranking["plans"][pid][_kind(arm)] for pid,_ in record["identities"]]
                        gate=select_gated_indices(settings.batch,base_seed=0,epoch=epoch,batch_idx=step).tolist()
                        s=ProtectedRSC(protected,mask_seed=0,count=settings.count)
                        s.set_epoch(epoch);s.batch_idx=step;s.set_target(y[:,:1].to(device))
                        optimizer.zero_grad(set_to_none=True)
                        is_active=active(arm,epoch)
                        logits=model(x.to(device),suppress_fn=s if is_active else None)
                        loss=criterion(logits,y[:,:1].to(device))
                        if not torch.isfinite(logits).all() or not torch.isfinite(loss): raise FloatingPointError("Nonfinite forward")
                        drops=s.actual_drops if is_active else [[] for _ in protected]
                        if is_active and (s.last_stats["gated_indices"]!=gate or s.last_gate_hash!=record["gate_hash"]
                            or any(len(drops[i])!=(settings.count if i in gate else 0) or set(drops[i])&set(protected[i]) for i in range(len(protected)))):
                            raise RuntimeError("Suppression/protection/gate mismatch")
                        loss.backward();assert_finite_gradients(model,f"{arm}/{epoch}/{step}")
                        optimizer.step();assert_finite_parameters(model,f"{arm}/{epoch}/{step}");bn.assert_unchanged(model)
                        record.update(active=is_active,protected=protected,drops=drops,gate=gate,loss=float(loss.detach()))
                        rows.append(record);loss_total+=float(loss.detach())
                    if len(rows)!=settings.steps: raise RuntimeError("Incomplete optimizer stream")
                    write_json(dest/"streams"/f"epoch_{epoch:02d}.json",dict(rows=rows),settings)
                    report,dice=_measure(model,val,train,bn)
                    if dice>best_dice:best_dice,best_epoch=dice,epoch
                else: dice=initial_dice
                state=state_hash(model.state_dict()); serial=serial_report(report)
                if epoch<=3:
                    if arm=="clean": clean_states[epoch]=state;clean_reports[epoch]=copy.deepcopy(serial)
                    elif arm.endswith("_schedule") and (state!=clean_states[epoch] or serial!=clean_reports[epoch]):
                        raise RuntimeError("Scheduled arm not identical to clean through epoch3")
                if epoch==0 and state!=initial_hash: raise RuntimeError("Initialization changed")
                checkpoints[epoch]=_checkpoint(dest/"epochs"/f"epoch_{epoch:02d}.pt",model,optimizer,epoch,arm,ranking_sha,settings,best_epoch)
                row=dict(epoch=epoch,patient_mean_dice=dice,best_epoch=best_epoch,best_dice=best_dice,
                    state_sha256=state,updates=epoch*settings.steps,active_batches=sum(r["active"] for r in rows),
                    mean_train_loss=loss_total/len(rows) if rows else None,seconds=time.monotonic()-started)
                history.append(row);write_json(dest/"epochs"/f"epoch_{epoch:02d}.json",dict(report=serial,history=row),settings)
                print(json.dumps(labeled(dict(arm=arm,**row),settings.synthetic_only)),flush=True)
            for selection,epoch in (("best",best_epoch),("final",12)):
                path=dest/"epochs"/f"epoch_{epoch:02d}.pt";raw=path.read_bytes()
                if sha(raw)!=checkpoints[epoch]: raise RuntimeError("Saved checkpoint changed")
                import io
                saved=torch.load(io.BytesIO(raw),map_location=device,weights_only=False)
                model.load_state_dict(saved["model"],strict=True);bn.assert_unchanged(model)
                actual,value=_measure(model,val,train,bn)
                if state_hash(model.state_dict())!=history[epoch]["state_sha256"] or value!=history[epoch]["patient_mean_dice"]:
                    raise RuntimeError("Saved checkpoint reinference mismatch")
                _write(dest/f"{selection}.pt",raw)
                write_json(dest/f"{selection}_metrics.json",dict(epoch=epoch,report=serial_report(actual)),settings)
                _export(dest,val,actual,selection,settings);_deadline(deadline)
            result=dict(identity=IDENTITY,arm=arm,status="TRAINED_PENDING_INDEPENDENT_AUDIT",history=history,
                best_epoch=best_epoch,best_dice=best_dice,final_epoch=12,final_dice=history[-1]["patient_mean_dice"],
                updates=12*settings.steps,ranking_sha256=ranking_sha,initial_state_sha256=initial_hash,
                checkpoint_sha256=checkpoints,bn_buffers_unchanged=True,optimizer_initially_empty=True)
            write_json(dest/"TRAINED.json",result,settings);all_results[arm]=result
            if state_hash(initial)!=initial_hash: raise RuntimeError("Original initialization mutated")
            del model,optimizer,report,actual,saved
        if set(all_results)!=set(ARMS): raise RuntimeError("Missing arms")
        write_json(out/"TRAINING_COMPLETE_PENDING_AUDIT.json",dict(identity=IDENTITY,arms=all_results,
            primary_contrasts=PRIMARY,optimizer_updates_total=9*12*settings.steps,full_study_accepted=False),settings)
        return all_results
    except BaseException as exc:
        try: write_json(out/"FAILED.json",dict(error=f"{type(exc).__name__}: {exc}",no_automatic_retry=True),settings)
        except BaseException as second: raise BaseExceptionGroup("Scientific failure and failure-record error",[exc,second])
        raise
